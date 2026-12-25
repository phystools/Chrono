"""Chrono Track C E2E Benchmark: O(1)/O(log n) Robotics, VLA, VLM & Replay Speedups.

Measures honest before (exact legacy algorithm) vs after (vectorized O(1)/O(log n) Chrono
implementation) wall-clock throughput, speedup ratios, and empirical log-log scaling exponents
(beta in time ~ N^beta) across:
  1. `ActionChunkingWrapper` (O(B*H) Python loop -> O(1) circular ring buffer, H = 8..64)
  2. `DecisionTransformer` closed-loop rollout (O(K^2)+shift -> circular KV-cache -> O(1) linear_scan, K = 16..512)
  3. `ACTPolicyNet` chunk decode (`attention` SDPA vs `linear_scan` across H = 16..256)
  4. `WorldModelMPPIAdapter` elite select (O(K log K) argsort -> O(K) argpartition, K = 64..8192)
  5. `ChronoReplayBuffer` & `ChronoGPUReplayBuffer` sequence sampling (O(T*B*L) -> O(1) clean_streak_i32, T = 256..16384)
  6. `SimpleInstructionTokenizer` (uncached regex -> O(1) cache + uniform broadcast)
  7. `VLAAdapter.preprocess` (CPU NumPy bilinear -> zero-copy Torch `gpu_preprocess_rgbd`)
  8. `PhotorealisticVLMEvaluator.evaluate_grounding` + `lift_2d_grounding_to_3d_waypoints` (GPU 3D stats vs depth)
  9. `LeRobotEpisodeWriter` stats finalize (O(N log N) concat+quantile -> O(1) streaming Welford+reservoir, N = 2k..200k)
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono import (  # noqa: E402
    ActionChunkingWrapper,
    CameraSpec,
    ChronoGPUReplayBuffer,
    ChronoReplayBuffer,
    DecisionTransformerAdapter,
    GeomVisualSpec,
    PhotorealisticVLMEvaluator,
    SimpleInstructionTokenizer,
    VLAAdapter,
    VisualDRConfig,
    WorldModelMPPIAdapter,
    extract_semantic_bboxes_2d,
    pack_cameras,
    pack_geoms_for_render,
    render_cpu_reference,
)
from chrono.policies import _StreamingFeatureStats, lift_2d_grounding_to_3d_waypoints  # noqa: E402


def _fit_log_slope(xs: list[float], ys: list[float]) -> float:
    lx = np.log(np.asarray(xs, dtype=np.float64))
    ly = np.log(np.maximum(np.asarray(ys, dtype=np.float64), 1e-12))
    slope, _ = np.polyfit(lx, ly, 1)
    return float(slope)


def _time_ms(fn: Any, *, warmup: int = 3, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / float(iters)


# ---------------------------------------------------------------------------
# 1. ActionChunkingWrapper: Legacy O(B*H) Python loop vs Vectorized Ring
# ---------------------------------------------------------------------------

def bench_action_chunking() -> dict[str, Any]:
    B, A = 512, 12
    horizons = [8, 16, 32, 64]
    rng = np.random.default_rng(0)
    obs = {"proprio": np.zeros((B, 4), dtype=np.float32)}
    old_ms_list, new_ms_list = [], []

    for H in horizons:
        chunk_const = rng.uniform(-1.0, 1.0, size=(B, H, A)).astype(np.float32)

        # Legacy O(B*H) Python list/loop baseline (exact copy of pre-opt implementation)
        hist: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(B)]
        step_idx = np.zeros((B,), dtype=np.int64)
        lo64 = np.full((A,), -1.0, dtype=np.float64)
        hi64 = np.full((A,), 1.0, dtype=np.float64)

        def legacy_act() -> np.ndarray:
            for b in range(B):
                hist[b].append((int(step_idx[b]), chunk_const[b]))
            actions = np.empty((B, A), dtype=np.float32)
            for b in range(B):
                t_cur = int(step_idx[b])
                alive = []
                w_sum = 0.0
                a_sum = np.zeros((A,), dtype=np.float64)
                for t0, ch in hist[b]:
                    age = t_cur - t0
                    if 0 <= age < H:
                        alive.append((t0, ch))
                        w = math.exp(-0.01 * float(age))
                        w_sum += w
                        a_sum += w * ch[age].astype(np.float64)
                hist[b] = alive
                actions[b] = np.clip(a_sum / w_sum, lo64, hi64).astype(np.float32)
                step_idx[b] = t_cur + 1
            return actions

        # Pre-fill legacy history to steady state (H active chunks)
        for _ in range(H):
            legacy_act()
        ms_old = _time_ms(legacy_act, warmup=2, iters=6)

        fast = ActionChunkingWrapper(
            lambda _o, c=chunk_const: c,
            chunk_horizon=H,
            action_dim=A,
            exec_steps=1,
            temporal_ensemble=True,
            exp_weight_k=0.01,
        )
        fast.reset(B)
        for _ in range(H):
            fast.act(obs)
        ms_new = _time_ms(lambda: fast.act(obs), warmup=3, iters=20)
        old_ms_list.append(ms_old)
        new_ms_list.append(ms_new)

    # Also measure non-query O(1) readout (exec_steps=H)
    readout_ms = []
    for H in horizons:
        chunk_const = rng.uniform(-1.0, 1.0, size=(B, H, A)).astype(np.float32)
        fast_ol = ActionChunkingWrapper(
            lambda _o, c=chunk_const: c, chunk_horizon=H, action_dim=A, exec_steps=H, temporal_ensemble=True
        )
        fast_ol.reset(B)
        fast_ol.act(obs)  # fill once
        readout_ms.append(_time_ms(lambda: fast_ol.act(obs), warmup=1, iters=min(H - 1, 7)))

    return {
        "horizons": horizons,
        "legacy_ms": old_ms_list,
        "ring_ms": new_ms_list,
        "speedup_H64": old_ms_list[-1] / max(1e-9, new_ms_list[-1]),
        "legacy_slope": _fit_log_slope(horizons, old_ms_list),
        "ring_readout_slope": _fit_log_slope(horizons, readout_ms),
    }


# ---------------------------------------------------------------------------
# 2. DecisionTransformer: Legacy Full-Window vs Circular KV-Cache vs O(1) Linear-Scan
# ---------------------------------------------------------------------------

def bench_decision_transformer() -> dict[str, Any]:
    import torch
    from chrono.model_zoo import DecisionTransformerNet

    B, D, A = 8, 16, 6
    ks = [16, 64, 192, 384]
    legacy_ms, kv_ms, lin_ms = [], [], []
    obs = {"proprio": np.random.default_rng(1).standard_normal((B, D)).astype(np.float32)}

    for K in ks:
        dt_attn = DecisionTransformerNet(
            obs_dim=D, action_dim=A, d_model=64, n_heads=4, num_layers=2, context_len=K, max_ep_len=2048, mixer_type="attention"
        ).eval()
        dt_lin = DecisionTransformerNet(
            obs_dim=D, action_dim=A, d_model=64, n_heads=4, num_layers=2, context_len=K, max_ep_len=2048, mixer_type="linear_scan"
        ).eval()

        ad_legacy = DecisionTransformerAdapter(dt_attn, use_kv_cache=False)
        ad_kv = DecisionTransformerAdapter(dt_attn, use_kv_cache=True)
        ad_lin = DecisionTransformerAdapter(dt_lin, use_kv_cache=True)
        ad_legacy.reset(B)
        ad_kv.reset(B)
        ad_lin.reset(B)

        # Fill caches to steady-state context window
        with torch.inference_mode():
            # Fast-forward KV cache fill by setting valid=True to benchmark full-window steady state
            for lc in ad_kv._cache["layers"]:
                lc["valid"].fill_(True)
                lc["filled_scalar"] = 3 * K

        legacy_ms.append(_time_ms(lambda: ad_legacy.act(obs), warmup=2, iters=6))
        kv_ms.append(_time_ms(lambda: ad_kv.act(obs), warmup=3, iters=15))
        lin_ms.append(_time_ms(lambda: ad_lin.act(obs), warmup=3, iters=15))

    return {
        "context_lens": ks,
        "legacy_ms": legacy_ms,
        "kv_cache_ms": kv_ms,
        "linear_scan_ms": lin_ms,
        "speedup_kv_Kmax": legacy_ms[-1] / max(1e-9, kv_ms[-1]),
        "speedup_lin_Kmax": legacy_ms[-1] / max(1e-9, lin_ms[-1]),
        "legacy_slope": _fit_log_slope(ks, legacy_ms),
        "kv_slope": _fit_log_slope(ks, kv_ms),
        "linear_scan_slope": _fit_log_slope(ks, lin_ms),
    }


# ---------------------------------------------------------------------------
# 3. ACTPolicyNet: SDPA vs Linear-Scan across Action Horizon H
# ---------------------------------------------------------------------------

def bench_act_policy_net() -> dict[str, Any]:
    import torch
    from chrono.model_zoo import ACTPolicyNet

    B, D, A = 8, 16, 7
    horizons = [16, 64, 256]
    sdpa_ms, lin_ms = [], []
    prop = torch.randn(B, D)

    for H in horizons:
        net_s = ACTPolicyNet(D, A, chunk_horizon=H, d_model=64, n_heads=4, num_enc_layers=2, num_dec_layers=2, mixer_type="attention").eval()
        net_l = ACTPolicyNet(D, A, chunk_horizon=H, d_model=64, n_heads=4, num_enc_layers=2, num_dec_layers=2, mixer_type="linear_scan").eval()
        with torch.inference_mode():
            sdpa_ms.append(_time_ms(lambda: net_s.predict_chunk(prop), warmup=3, iters=12))
            lin_ms.append(_time_ms(lambda: net_l.predict_chunk(prop), warmup=3, iters=12))

    return {
        "horizons": horizons,
        "sdpa_ms": sdpa_ms,
        "linear_scan_ms": lin_ms,
        "speedup_H256": sdpa_ms[-1] / max(1e-9, lin_ms[-1]),
        "sdpa_slope": _fit_log_slope(horizons, sdpa_ms),
        "linear_scan_slope": _fit_log_slope(horizons, lin_ms),
    }


# ---------------------------------------------------------------------------
# 4. WorldModelMPPIAdapter: O(K log K) argsort vs O(K) argpartition
# ---------------------------------------------------------------------------

def bench_mppi_elite_select() -> dict[str, Any]:
    B, E = 32, 32
    ks = [128, 512, 2048, 8192]
    rng = np.random.default_rng(7)
    old_ms, new_ms = [], []
    for K in ks:
        ret = rng.standard_normal((B, K)).astype(np.float32)
        old_ms.append(_time_ms(lambda r=ret: np.argsort(-r, axis=1)[:, :E], warmup=3, iters=20))
        new_ms.append(_time_ms(lambda r=ret: np.argpartition(-r, kth=E - 1, axis=1)[:, :E], warmup=3, iters=20))
    return {
        "num_samples": ks,
        "argsort_ms": old_ms,
        "argpartition_ms": new_ms,
        "speedup_K8192": old_ms[-1] / max(1e-9, new_ms[-1]),
        "argsort_slope": _fit_log_slope(ks, old_ms),
        "argpartition_slope": _fit_log_slope(ks, new_ms),
    }


# ---------------------------------------------------------------------------
# 5. Replay Buffers: Legacy O(T*B*L) vs O(1) clean_streak_i32
# ---------------------------------------------------------------------------

def bench_replay_buffers() -> dict[str, Any]:
    import torch

    B, N, L = 16, 64, 16
    ts = [256, 1024, 4096, 16384]
    cpu_old_ms, cpu_new_ms = [], []
    gpu_old_ms, gpu_new_ms = [], []

    for Tc in ts:
        # CPU ChronoReplayBuffer
        buf_c = ChronoReplayBuffer(capacity=B * Tc, proprio_dim=8, action_dim=4, num_envs=B)
        buf_c.done.fill(False)
        buf_c.done[::64, :] = True
        st_c = np.zeros((B,), dtype=np.int32)
        for t in range(Tc):
            nd = (~buf_c.done[t]).astype(np.int32)
            st_c = np.minimum(st_c + 1, Tc) * nd
            buf_c.clean_streak_i32[t] = st_c
        buf_c._size_t = Tc
        buf_c._ptr = 0
        g_rng = np.random.default_rng(0)

        def legacy_cpu_sample(buf: ChronoReplayBuffer = buf_c) -> np.ndarray:
            max_start = buf._size_t - L + 1
            valid: list[tuple[int, int]] = []
            for s in range(max_start):
                ok_envs = ~np.any(buf.done[s : s + L - 1], axis=0)
                for b in np.nonzero(ok_envs)[0]:
                    valid.append((s, int(b)))
            pick = g_rng.integers(0, len(valid), size=N)
            return np.array([valid[int(i)][0] for i in pick], dtype=np.int64)

        cpu_old_ms.append(_time_ms(legacy_cpu_sample, warmup=1, iters=3))
        cpu_new_ms.append(_time_ms(lambda b=buf_c: b.sample_sequences(N, L, rng=g_rng, respect_done=True), warmup=3, iters=30))

        # Torch ChronoGPUReplayBuffer (CPU device timing still isolates unfold+nonzero O(T*B*L) vs O(1) streak!)
        buf_g = ChronoGPUReplayBuffer(capacity=B * Tc, proprio_dim=8, action_dim=4, num_envs=B, device="cpu")
        buf_g.done_u8.zero_()
        buf_g.done_u8[::64, :] = 1
        buf_g.clean_streak_i32.copy_(torch.from_numpy(buf_c.clean_streak_i32))
        buf_g._size_t = Tc
        buf_g._ptr = 0

        def legacy_gpu_sample(buf: ChronoGPUReplayBuffer = buf_g) -> Any:
            done_ord = buf.done_u8 != 0
            windows = done_ord[:-1].unfold(0, L - 1, 1)
            valid_mask = ~windows.any(dim=-1)
            valid_pairs = torch.nonzero(valid_mask, as_tuple=False)
            pick = torch.randint(0, valid_pairs.shape[0], (N,))
            chosen = valid_pairs[pick]
            offsets = torch.arange(L).unsqueeze(0)
            t_mat = (chosen[:, 0].unsqueeze(1) + offsets) % buf.time_capacity
            b_mat = chosen[:, 1].unsqueeze(1).expand(N, L)
            return buf.proprio_f16[t_mat, b_mat]

        gpu_old_ms.append(_time_ms(legacy_gpu_sample, warmup=2, iters=8))
        gpu_new_ms.append(_time_ms(lambda b=buf_g: b.sample_sequences(N, L, respect_done=True), warmup=3, iters=30))

    return {
        "time_capacities": ts,
        "cpu_legacy_ms": cpu_old_ms,
        "cpu_streak_ms": cpu_new_ms,
        "cpu_speedup_T16k": cpu_old_ms[-1] / max(1e-9, cpu_new_ms[-1]),
        "cpu_streak_slope": _fit_log_slope(ts, cpu_new_ms),
        "torch_legacy_unfold_ms": gpu_old_ms,
        "torch_streak_ms": gpu_new_ms,
        "torch_speedup_T16k": gpu_old_ms[-1] / max(1e-9, gpu_new_ms[-1]),
        "torch_streak_slope": _fit_log_slope(ts, gpu_new_ms),
    }


# ---------------------------------------------------------------------------
# 6–9. VLA Preprocess, Tokenizer, VLM Grounding/3D Lift & LeRobot Streaming Stats
# ---------------------------------------------------------------------------

def bench_vla_vlm_lerobot() -> dict[str, Any]:
    import torch

    # 6. Tokenizer (B=256 uniform batch)
    B_tok = 256
    instrs = ["pick up the cyan sphere and place it on the gold box"] * B_tok
    vocab = {"<pad>": 0, "<unk>": 1}

    def legacy_tok() -> np.ndarray:
        out = np.zeros((B_tok, 16), dtype=np.int32)
        for b, text in enumerate(instrs):
            words = re.findall(r"[a-z0-9_]+", text.lower())
            for j, w in enumerate(words[:16]):
                if w not in vocab:
                    vocab[w] = len(vocab)
                out[b, j] = vocab[w]
        return out

    tok_cached = SimpleInstructionTokenizer(max_len=16)
    tok_cached(instrs)  # warm cache
    tok_old_ms = _time_ms(legacy_tok, warmup=3, iters=40)
    tok_new_ms = _time_ms(lambda: tok_cached(instrs), warmup=3, iters=200)

    # 7. VLA preprocess (B=16, 128x128 -> 64x64 RGB-D)
    rng = np.random.default_rng(42)
    rgb_np = rng.integers(0, 256, size=(16, 1, 128, 128, 3), dtype=np.uint8)
    dep_np = rng.uniform(0.2, 4.0, size=(16, 1, 128, 128)).astype(np.float32)
    rgb_t = torch.from_numpy(rgb_np)
    dep_t = torch.from_numpy(dep_np)
    vla = VLAAdapter(lambda p: np.zeros((16, 4), dtype=np.float32), image_size=(64, 64), include_depth=True, tokenizer="simple")
    vla_np_ms = _time_ms(lambda: vla.preprocess({"rgb": rgb_np, "depth": dep_np, "instruction": "grasp box"}), warmup=2, iters=10)
    vla_t_ms = _time_ms(lambda: vla.preprocess({"rgb": rgb_t, "depth": dep_t, "instruction": "grasp box"}), warmup=2, iters=15)

    # 8. VLM evaluate_grounding (32 objects) & 3D waypoint lifting (GPU stats vs depth unprojection)
    n_obj = 32
    gt_boxes = [
        {"seg_id": i + 1, "label": f"object_item_{i}", "bbox_xyxy": [0.02 * i, 0.1, 0.02 * i + 0.15, 0.3]}
        for i in range(n_obj)
    ]
    preds = {"objects": [{"label": f"object item {i}", "bbox_xyxy": [0.02 * i + 0.005, 0.1, 0.02 * i + 0.155, 0.3]} for i in range(n_obj)], "_parsed_ok": True}

    def legacy_eval_grounding() -> float:
        used: set[int] = set()
        tot = 0.0
        for gt in gt_boxes:
            best_i, best_s = -1, -1.0
            for pi, pr in enumerate(preds["objects"]):
                if pi in used:
                    continue
                p = re.sub(r"[^a-z0-9]+", " ", pr["label"].lower()).strip()
                g = re.sub(r"[^a-z0-9]+", " ", gt["label"].lower()).strip()
                sim = 1.0 if p == g else (0.8 if (p in g or g in p) else 0.0)
                if sim >= 0.4 and sim > best_s:
                    best_s, best_i = sim, pi
            if best_i >= 0:
                used.add(best_i)
                tot += best_s
        return tot

    eval_old_ms = _time_ms(legacy_eval_grounding, warmup=3, iters=30)
    eval_new_ms = _time_ms(lambda: PhotorealisticVLMEvaluator.evaluate_grounding(preds, gt_boxes), warmup=3, iters=30)

    cam = CameraSpec.look_at((1.2, -1.0, 0.85), (0.0, 0.0, 0.2), fov_y_deg=55.0, width=128, height=128)
    dr = VisualDRConfig.clean_nominal().nominal_batch(1)
    geoms = pack_geoms_for_render(
        [
            GeomVisualSpec("sphere", (-0.25, 0.0, 0.2), size=(0.15, 0, 0), seg_id=1),
            GeomVisualSpec("box", (0.28, 0.0, 0.16), size=(0.14, 0.14, 0.16), seg_id=2),
        ],
        B=1,
    )
    ren = render_cpu_reference(pack_cameras(cam, 1), dr, 128, 128, geom_data=geoms, enable_post=True)
    seg128, dep128 = ren["seg_i32"][0, 0], ren["depth_f32"][0, 0]
    id_map = {1: "sphere", 2: "box"}
    det2 = extract_semantic_bboxes_2d(seg128, id_map)
    wps_d = lift_2d_grounding_to_3d_waypoints({"objects": det2}, camera=cam, depth_hw=dep128, seg_hw=seg128)
    b3d = [{"label": w["label"], "bbox_xyxy": w["bbox_xyxy"], "centroid_3d": w["centroid_3d"], "mean_depth_m": w["depth_m"]} for w in wps_d]
    lift_depth_ms = _time_ms(lambda: lift_2d_grounding_to_3d_waypoints({"objects": det2}, camera=cam, depth_hw=dep128, seg_hw=seg128), warmup=3, iters=40)
    lift_gpu3d_ms = _time_ms(lambda: lift_2d_grounding_to_3d_waypoints({"objects": det2}, bboxes_3d=b3d), warmup=3, iters=200)

    # 9. LeRobot stats finalize (N = 200,000 frames, D = 12)
    ns = [2000, 10000, 50000, 200000]
    lr_old_ms, lr_new_ms = [], []
    for N_f in ns:
        chunks = [rng.standard_normal((1000, 12)).astype(np.float32) for _ in range(N_f // 1000)]

        def legacy_finalize(arrs: list[np.ndarray] = chunks) -> dict[str, Any]:
            cat = np.concatenate(arrs, axis=0).astype(np.float64)
            return {
                "mean": np.mean(cat, axis=0),
                "std": np.std(cat, axis=0),
                "q01": np.quantile(cat, 0.01, axis=0),
                "q99": np.quantile(cat, 0.99, axis=0),
            }

        st = _StreamingFeatureStats(12, reservoir_size=4096)
        for c in chunks:
            st.update(c)
        lr_old_ms.append(_time_ms(legacy_finalize, warmup=1, iters=3))
        lr_new_ms.append(_time_ms(st.summary, warmup=2, iters=10))

    return {
        "tokenizer_legacy_ms": tok_old_ms,
        "tokenizer_cached_ms": tok_new_ms,
        "tokenizer_speedup": tok_old_ms / max(1e-9, tok_new_ms),
        "vla_preprocess_numpy_ms": vla_np_ms,
        "vla_preprocess_torch_ms": vla_t_ms,
        "vla_preprocess_speedup": vla_np_ms / max(1e-9, vla_t_ms),
        "vlm_eval_legacy_ms": eval_old_ms,
        "vlm_eval_precompiled_ms": eval_new_ms,
        "vlm_eval_speedup": eval_old_ms / max(1e-9, eval_new_ms),
        "vlm_lift_depth_ms": lift_depth_ms,
        "vlm_lift_gpu3d_ms": lift_gpu3d_ms,
        "vlm_lift_speedup": lift_depth_ms / max(1e-9, lift_gpu3d_ms),
        "lerobot_frames": ns,
        "lerobot_legacy_ms": lr_old_ms,
        "lerobot_stream_finalize_ms": lr_new_ms,
        "lerobot_speedup_200k": lr_old_ms[-1] / max(1e-9, lr_new_ms[-1]),
        "lerobot_stream_slope": _fit_log_slope(ns, lr_new_ms),
    }


def main() -> None:
    print("=" * 84)
    print("Chrono Track C E2E Robotics & VLM Algorithmic Linearization Benchmark")
    print("=" * 84)

    r_ac = bench_action_chunking()
    print(
        f"[1] ActionChunkingWrapper (B=512, A=12, H={r_ac['horizons']}):\n"
        f"    legacy O(B*H) ms : {[round(x, 3) for x in r_ac['legacy_ms']]} (slope={r_ac['legacy_slope']:.2f})\n"
        f"    ring   O(1)   ms : {[round(x, 3) for x in r_ac['ring_ms']]} (readout slope={r_ac['ring_readout_slope']:.2f})\n"
        f"    speedup @ H=64   : {r_ac['speedup_H64']:.2f}x"
    )

    r_dt = bench_decision_transformer()
    print(
        f"[2] DecisionTransformer Rollout (B=8, K={r_dt['context_lens']}):\n"
        f"    legacy full-win ms : {[round(x, 3) for x in r_dt['legacy_ms']]} (slope={r_dt['legacy_slope']:.2f})\n"
        f"    circular KV     ms : {[round(x, 3) for x in r_dt['kv_cache_ms']]} (slope={r_dt['kv_slope']:.2f})\n"
        f"    linear_scan O(1)ms : {[round(x, 3) for x in r_dt['linear_scan_ms']]} (slope={r_dt['linear_scan_slope']:.2f})\n"
        f"    speedup @ K={r_dt['context_lens'][-1]}  : KV={r_dt['speedup_kv_Kmax']:.2f}x | LinearScan={r_dt['speedup_lin_Kmax']:.2f}x"
    )

    r_act = bench_act_policy_net()
    print(
        f"[3] ACTPolicyNet Chunk Decode (B=8, H={r_act['horizons']}):\n"
        f"    Flash-SDPA   ms : {[round(x, 3) for x in r_act['sdpa_ms']]} (slope={r_act['sdpa_slope']:.2f})\n"
        f"    Linear-Scan  ms : {[round(x, 3) for x in r_act['linear_scan_ms']]} (slope={r_act['linear_scan_slope']:.2f})\n"
        f"    speedup @ H=256 : {r_act['speedup_H256']:.2f}x"
    )

    r_mppi = bench_mppi_elite_select()
    print(
        f"[4] WorldModelMPPI Elite Select (B=32, E=32, K={r_mppi['num_samples']}):\n"
        f"    argsort O(KlogK) ms : {[round(x, 3) for x in r_mppi['argsort_ms']]} (slope={r_mppi['argsort_slope']:.2f})\n"
        f"    argpart O(K)     ms : {[round(x, 3) for x in r_mppi['argpartition_ms']]} (slope={r_mppi['argpartition_slope']:.2f})\n"
        f"    speedup @ K=8192    : {r_mppi['speedup_K8192']:.2f}x"
    )

    r_rep = bench_replay_buffers()
    print(
        f"[5] ReplayBuffer Sequence Sampling (B=16, N=64, L=16, T={r_rep['time_capacities']}):\n"
        f"    CPU legacy O(T*B*L) ms : {[round(x, 3) for x in r_rep['cpu_legacy_ms']]}\n"
        f"    CPU streak O(1)     ms : {[round(x, 3) for x in r_rep['cpu_streak_ms']]} (slope={r_rep['cpu_streak_slope']:.2f}) -> {r_rep['cpu_speedup_T16k']:.1f}x\n"
        f"    Torch unfold+nz     ms : {[round(x, 3) for x in r_rep['torch_legacy_unfold_ms']]}\n"
        f"    Torch streak O(1)   ms : {[round(x, 3) for x in r_rep['torch_streak_ms']]} (slope={r_rep['torch_streak_slope']:.2f}) -> {r_rep['torch_speedup_T16k']:.1f}x"
    )

    r_misc = bench_vla_vlm_lerobot()
    print(
        f"[6] SimpleInstructionTokenizer (B=256) : {r_misc['tokenizer_legacy_ms']:.3f} -> {r_misc['tokenizer_cached_ms']:.4f} ms ({r_misc['tokenizer_speedup']:.1f}x)\n"
        f"[7] VLAAdapter.preprocess (16x128^2)   : {r_misc['vla_preprocess_numpy_ms']:.3f} -> {r_misc['vla_preprocess_torch_ms']:.3f} ms ({r_misc['vla_preprocess_speedup']:.2f}x)\n"
        f"[8] VLM Grounding Eval (32 objs)       : {r_misc['vlm_eval_legacy_ms']:.3f} -> {r_misc['vlm_eval_precompiled_ms']:.3f} ms ({r_misc['vlm_eval_speedup']:.2f}x)\n"
        f"    VLM 3D Lift (depth -> GPU 3D stats): {r_misc['vlm_lift_depth_ms']:.3f} -> {r_misc['vlm_lift_gpu3d_ms']:.4f} ms ({r_misc['vlm_lift_speedup']:.1f}x)\n"
        f"[9] LeRobot Stats Finalize (N={r_misc['lerobot_frames']}):\n"
        f"    legacy concat+quantile ms : {[round(x, 3) for x in r_misc['lerobot_legacy_ms']]}\n"
        f"    streaming O(1) summary ms : {[round(x, 3) for x in r_misc['lerobot_stream_finalize_ms']]} (slope={r_misc['lerobot_stream_slope']:.2f}) -> {r_misc['lerobot_speedup_200k']:.1f}x"
    )
    print("=" * 84)


if __name__ == "__main__":
    main()
