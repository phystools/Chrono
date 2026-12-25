"""Chrono Track C Verification Suite: O(1)/O(log n) Robotics & VLM Linearizations.

Verifies exact numerical parity, formal safety bounds, gradient correctness, lazy PyTorch
import hygiene, and empirical O(1)/O(log n) scaling across:
  1. Zero eager top-level `torch` import across all Chrono robotics modules
  2. `ActionChunkingWrapper` vectorized circular ring buffer + `keep_on_gpu` torch path (< 1e-6 parity)
  3. `ChronoLinearScanBlock` O(log T) parallel scan vs O(1) `forward_step` + autograd & live GPU `ChronoMLOps`
  4. `DecisionTransformerNet` & `DecisionTransformerAdapter` (`attention` circular KV-cache & `linear_scan` O(1) decode)
  5. `ACTPolicyNet` CUDA-Graph-safe Flash-SDPA & `linear_scan` modes (CVAE + encoder + decoder grad flow)
  6. `WorldModelMPPIAdapter` O(K) `np.argpartition` & `radix_topk` GPU hook parity
  7. `ChronoReplayBuffer` & `ChronoGPUReplayBuffer` O(1) incremental `clean_streak_i32` (dense, sparse, wrap-around)
  8. `SimpleInstructionTokenizer` O(1) cache & uniform broadcast + `VLAAdapter.preprocess` zero-copy torch fast path
  9. `OpenWeightsVLMClient.query_batch`, `VLMPlannerAdapter` batched replan, `lift_2d_grounding_to_3d_waypoints`
     (both GPU 3D stats and vectorized pinhole depth unprojection), and precompiled `evaluate_grounding`
 10. `LeRobotEpisodeWriter` O(1)-memory streaming Welford + bounded reservoir stats
 11. `ChronoVecEnv.step` reusable buffers & `step_gpu` zero-copy/fallback parity
 12. Empirical O(1) scaling checks for linear-scan DT decode & `clean_streak_i32` replay sampling
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chrono  # noqa: E402
from chrono import (  # noqa: E402
    ACTPolicyAdapter,
    ActionChunkingWrapper,
    ActionNormalizer,
    CameraSpec,
    ChronoGPUReplayBuffer,
    ChronoReplayBuffer,
    ChronoVecEnv,
    DecisionTransformerAdapter,
    GeomVisualSpec,
    LeRobotEpisodeWriter,
    OpenWeightsVLMClient,
    PhotorealisticVLMEvaluator,
    SimpleInstructionTokenizer,
    VLAAdapter,
    VLMPlannerAdapter,
    VisualDRConfig,
    WorldModelMPPIAdapter,
    extract_semantic_bboxes_2d,
    pack_cameras,
    pack_geoms_for_render,
    render_cpu_reference,
)
from chrono.policies import lift_2d_grounding_to_3d_waypoints  # noqa: E402


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# 1. Zero Eager Top-Level Torch Import Invariant
# ---------------------------------------------------------------------------

def test_zero_eager_torch_import_all_robotics_modules() -> None:
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import chrono, chrono.policies, chrono.model_zoo, chrono.torch_bridge, chrono.gym_env; "
        "assert 'torch' not in sys.modules, f'torch eagerly imported: {sys.modules.get(\"torch\")}'; "
        "print('ZERO_TORCH_OK')"
    ) % str(ROOT)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ZERO_TORCH_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. ActionChunkingWrapper: Circular Ring Buffer & GPU Tensor Path Parity
# ---------------------------------------------------------------------------

class _ReferenceActionChunker:
    """Exact reference O(B*H) Python-list ActionChunkingWrapper for parity verification."""

    def __init__(
        self,
        chunk_policy: Any,
        chunk_horizon: int,
        action_dim: int,
        *,
        exec_steps: int = 1,
        temporal_ensemble: bool = True,
        exp_weight_k: float = 0.01,
        action_low: Any = -1.0,
        action_high: Any = 1.0,
    ) -> None:
        self.chunk_policy = chunk_policy
        self.H = int(chunk_horizon)
        self.A = int(action_dim)
        self.exec_steps = int(exec_steps)
        self.temporal_ensemble = bool(temporal_ensemble)
        self.k = float(exp_weight_k)
        self.lo = np.broadcast_to(np.asarray(action_low, dtype=np.float32), (self.A,)).copy()
        self.hi = np.broadcast_to(np.asarray(action_high, dtype=np.float32), (self.A,)).copy()
        self._B = 0
        self._step = np.zeros((0,), dtype=np.int64)
        self._hist: list[list[tuple[int, np.ndarray]]] = []

    def reset(self, B: int, env_mask: np.ndarray | None = None) -> None:
        if env_mask is None or B != self._B:
            self._B = int(B)
            self._step = np.zeros((self._B,), dtype=np.int64)
            self._hist = [[] for _ in range(self._B)]
        else:
            for b in np.nonzero(np.asarray(env_mask, dtype=bool))[0]:
                self._step[int(b)] = 0
                self._hist[int(b)].clear()

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        B = int(obs["proprio"].shape[0])
        if B != self._B:
            self.reset(B)
        need = np.array([(len(self._hist[b]) == 0) or (int(self._step[b]) % self.exec_steps == 0) for b in range(B)], dtype=bool)
        if np.any(need):
            ch = np.clip(self.chunk_policy(obs), self.lo[None, None, :], self.hi[None, None, :])
            for b in np.nonzero(need)[0]:
                bi = int(b)
                if not self.temporal_ensemble:
                    self._hist[bi].clear()
                self._hist[bi].append((int(self._step[bi]), ch[bi]))
        out = np.empty((B, self.A), dtype=np.float32)
        lo64, hi64 = self.lo.astype(np.float64), self.hi.astype(np.float64)
        for b in range(B):
            t_cur = int(self._step[b])
            alive = []
            w_sum = 0.0
            a_sum = np.zeros((self.A,), dtype=np.float64)
            for t0, c in self._hist[b]:
                age = t_cur - t0
                if 0 <= age < self.H:
                    alive.append((t0, c))
                    if self.temporal_ensemble:
                        w = math.exp(-self.k * float(age))
                        w_sum += w
                        a_sum += w * c[age].astype(np.float64)
            self._hist[b] = alive
            if self.temporal_ensemble:
                out[b] = np.clip(a_sum / w_sum, lo64, hi64).astype(np.float32)
            else:
                t0, c = alive[-1]
                out[b] = np.clip(c[t_cur - t0].astype(np.float64), lo64, hi64).astype(np.float32)
            self._step[b] = t_cur + 1
        return out


@pytest.mark.parametrize("temporal_ensemble", [True, False])
@pytest.mark.parametrize("exec_steps", [1, 2, 4])
def test_action_chunking_ring_exact_parity_vs_reference(temporal_ensemble: bool, exec_steps: int) -> None:
    B, H, A = 8, 8, 5
    lo = np.array([-0.8, -1.5, -0.2, 0.0, -2.0], dtype=np.float32)
    hi = np.array([0.6, 1.2, 0.9, 1.5, 2.0], dtype=np.float32)

    # Pre-generate deterministic wild chunks [-25, +25] per call index
    rng = np.random.default_rng(1234 + exec_steps * 17 + (1 if temporal_ensemble else 0))
    seq_chunks = [rng.uniform(-25.0, 25.0, size=(B, H, A)).astype(np.float32) for _ in range(40)]
    idx_fast = {"i": 0}
    idx_ref = {"i": 0}

    def pol_fast(obs: dict[str, Any]) -> np.ndarray:
        out = seq_chunks[idx_fast["i"]]
        idx_fast["i"] += 1
        return out

    def pol_ref(obs: dict[str, Any]) -> np.ndarray:
        out = seq_chunks[idx_ref["i"]]
        idx_ref["i"] += 1
        return out

    fast = ActionChunkingWrapper(
        pol_fast,
        chunk_horizon=H,
        action_dim=A,
        exec_steps=exec_steps,
        temporal_ensemble=temporal_ensemble,
        exp_weight_k=0.15,
        action_low=lo,
        action_high=hi,
    )
    ref = _ReferenceActionChunker(
        pol_ref,
        chunk_horizon=H,
        action_dim=A,
        exec_steps=exec_steps,
        temporal_ensemble=temporal_ensemble,
        exp_weight_k=0.15,
        action_low=lo,
        action_high=hi,
    )

    fast.reset(B)
    ref.reset(B)
    assert fast._ring_chunks.shape == (B, H // exec_steps + 2, H, A)
    assert fast._ring_t0.shape == (B, H // exec_steps + 2)
    assert fast._ring_head.shape == (B,)
    assert fast._exp_lut.shape == (H,)

    obs = {"proprio": np.zeros((B, 3), dtype=np.float32)}
    max_diff = 0.0
    for step in range(24):
        if step == 7:
            mask = np.array([True, False, True, False, False, True, False, False])
            fast.reset(B, env_mask=mask)
            ref.reset(B, env_mask=mask)
        if step == 15:
            mask = np.array([False, True, False, True, True, False, True, False])
            fast.reset(B, env_mask=mask)
            ref.reset(B, env_mask=mask)
        af = fast.act(obs)
        ar = ref.act(obs)
        assert af.shape == (B, A) and af.dtype == np.float32
        assert np.all(af >= lo[None, :] - 1e-6) and np.all(af <= hi[None, :] + 1e-6)
        max_diff = max(max_diff, float(np.max(np.abs(af - ar))))

    assert idx_fast["i"] == idx_ref["i"]
    assert max_diff < 1e-6, f"Ring ActionChunkingWrapper parity diff {max_diff:.2e} >= 1e-6"


@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
@pytest.mark.parametrize("temporal_ensemble", [True, False])
def test_action_chunking_keep_on_gpu_torch_parity(temporal_ensemble: bool) -> None:
    import torch

    B, H, A, exec_steps = 6, 8, 4, 2
    lo = np.array([-0.5, -1.0, 0.1, -2.0], dtype=np.float32)
    hi = np.array([0.7, 0.8, 1.4, 2.0], dtype=np.float32)
    rng = np.random.default_rng(77)
    seq_chunks = [rng.uniform(-10.0, 10.0, size=(B, H, A)).astype(np.float32) for _ in range(30)]
    ic, ir = {"i": 0}, {"i": 0}

    def pol_t(obs: dict[str, Any]) -> Any:
        out = torch.from_numpy(seq_chunks[ic["i"]].copy())
        ic["i"] += 1
        return out

    def pol_r(obs: dict[str, Any]) -> np.ndarray:
        out = seq_chunks[ir["i"]]
        ir["i"] += 1
        return out

    w_t = ActionChunkingWrapper(
        pol_t,
        chunk_horizon=H,
        action_dim=A,
        exec_steps=exec_steps,
        temporal_ensemble=temporal_ensemble,
        exp_weight_k=0.2,
        action_low=lo,
        action_high=hi,
        keep_on_gpu=True,
    )
    w_r = _ReferenceActionChunker(
        pol_r,
        chunk_horizon=H,
        action_dim=A,
        exec_steps=exec_steps,
        temporal_ensemble=temporal_ensemble,
        exp_weight_k=0.2,
        action_low=lo,
        action_high=hi,
    )
    w_t.reset(B)
    w_r.reset(B)
    obs_t = {"proprio": torch.zeros((B, 2), dtype=torch.float32)}
    obs_n = {"proprio": np.zeros((B, 2), dtype=np.float32)}

    for step in range(18):
        if step == 5:
            m = np.array([True, False, True, False, False, True])
            w_t.reset(B, env_mask=m)
            w_r.reset(B, env_mask=m)
        at = w_t.act(obs_t)
        ar = w_r.act(obs_n)
        assert isinstance(at, torch.Tensor)
        at_np = at.detach().cpu().numpy()
        assert np.all(at_np >= lo[None, :] - 1e-6) and np.all(at_np <= hi[None, :] + 1e-6)
        np.testing.assert_allclose(at_np, ar, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. ChronoLinearScanBlock: O(log T) Parallel vs O(1) Step & Autograd Parity
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
@pytest.mark.parametrize("T", [1, 7, 32, 65])
def test_chrono_linear_scan_block_parallel_vs_step_and_grad(T: int) -> None:
    import torch
    from chrono.model_zoo import ChronoLinearScanBlock

    torch.manual_seed(11 + T)
    B, D = 4, 32
    blk = ChronoLinearScanBlock(D, dropout=0.0, use_mlp=True, mlp_ratio=2)
    blk.eval()

    x = torch.randn(B, T, D, requires_grad=True)
    h0 = torch.randn(B, D, requires_grad=True)

    # Parallel O(log T) forward
    y_par, hf_par = blk(x, state=h0, return_state=True)

    # Step-by-step O(1) rollout
    st = h0
    ys = []
    for t in range(T):
        yt, st = blk.forward_step(x[:, t, :], st)
        ys.append(yt)
    y_step = torch.stack(ys, dim=1)

    assert torch.allclose(y_par, y_step, atol=1e-5), f"max diff={float((y_par - y_step).abs().max()):.2e}"
    assert torch.allclose(hf_par, st, atol=1e-5)

    # Verify gradients match between parallel O(log T) scan and step-by-step recurrence
    g_out = torch.randn_like(y_par)
    g_fin = torch.randn_like(hf_par)
    loss_par = (y_par * g_out).sum() + (hf_par * g_fin).sum()
    gx_par, gh_par, *gp_par = torch.autograd.grad(loss_par, [x, h0, *blk.parameters()])

    loss_step = (y_step * g_out).sum() + (st * g_fin).sum()
    gx_step, gh_step, *gp_step = torch.autograd.grad(loss_step, [x, h0, *blk.parameters()])

    assert torch.allclose(gx_par, gx_step, atol=1e-4)
    assert torch.allclose(gh_par, gh_step, atol=1e-4)
    for gp1, gp2 in zip(gp_par, gp_step):
        assert torch.allclose(gp1, gp2, atol=1e-4)


@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_chrono_linear_scan_block_native_ml_ops_fwd_bwd() -> None:
    import torch
    from chrono.ml_ops import ChronoMLOps
    from chrono.model_zoo import ChronoLinearScanBlock

    try:
        ops = ChronoMLOps(arena_mb=8.0)
    except Exception as exc:
        pytest.skip(f"ChronoMLOps native GPU unavailable: {exc}")

    try:
        torch.manual_seed(99)
        B, T, D = 3, 24, 32
        blk_ref = ChronoLinearScanBlock(D, dropout=0.0, use_mlp=False, ml_ops=None)
        blk_nat = ChronoLinearScanBlock(D, dropout=0.0, use_mlp=False, ml_ops=ops)
        blk_nat.load_state_dict(blk_ref.state_dict())

        x1 = torch.randn(B, T, D, requires_grad=True)
        h1 = torch.randn(B, D, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        h2 = h1.detach().clone().requires_grad_(True)

        y1, hf1 = blk_ref(x1, state=h1, return_state=True)
        y2, hf2 = blk_nat(x2, state=h2, return_state=True)
        assert torch.allclose(y1, y2, atol=1e-4)
        assert torch.allclose(hf1, hf2, atol=1e-4)

        g_y = torch.randn_like(y1)
        g_h = torch.randn_like(hf1)
        ((y1 * g_y).sum() + (hf1 * g_h).sum()).backward()
        ((y2 * g_y).sum() + (hf2 * g_h).sum()).backward()
        assert torch.allclose(x1.grad, x2.grad, atol=1e-4)
        assert torch.allclose(h1.grad, h2.grad, atol=1e-4)
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 4. DecisionTransformerNet & Adapter: Circular KV-Cache & Linear-Scan O(1)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
@pytest.mark.parametrize("mixer_type", ["attention", "linear_scan"])
def test_decision_transformer_causality_and_stateful_decode_parity(mixer_type: str) -> None:
    import torch
    from chrono.model_zoo import DecisionTransformerNet

    torch.manual_seed(21)
    B, K, D, A = 4, 6, 8, 3
    dt = DecisionTransformerNet(
        obs_dim=D, action_dim=A, d_model=64, n_heads=4, num_layers=2, context_len=K, mixer_type=mixer_type  # type: ignore[arg-type]
    ).eval()

    rtg = torch.randn(B, K, 1)
    states = torch.randn(B, K, D)
    actions = torch.tanh(torch.randn(B, K, A))
    ts = torch.arange(K).unsqueeze(0).expand(B, K)

    # 1. Strict causality
    out_full = dt(rtg, states, actions, ts)
    states_mod = states.clone()
    states_mod[:, 3:, :] += 7.0
    out_mod = dt(rtg, states_mod, actions, ts)
    assert torch.allclose(out_full[:, :3, :], out_mod[:, :3, :], atol=1e-5)

    # 2. Exact parity between full-sequence forward() and incremental forward_step() + commit_action()
    cache = dt.init_cache(B)
    step_preds = []
    for t in range(K):
        pred_t, cache = dt.forward_step(rtg[:, t, :], states[:, t, :], ts[:, t], cache=cache)
        step_preds.append(pred_t)
        dt.commit_action(actions[:, t, :], ts[:, t], cache)
    out_inc = torch.stack(step_preds, dim=1)
    max_err = float((out_full - out_inc).detach().abs().max())
    assert max_err < 1e-5, f"{mixer_type} stateful decode parity err={max_err:.2e}"

    # 3. Long rollout beyond context_len (circular KV-cache wrap-around / unbounded linear_scan) + partial reset
    adapter = DecisionTransformerAdapter(dt, target_return=20.0, return_scale=2.0, use_kv_cache=True)
    adapter.reset(B)
    rng = np.random.default_rng(9)
    for step in range(K * 2 + 4):
        if step == K + 1:
            adapter.reset(B, env_mask=np.array([True, False, True, False]))
        obs = {"proprio": rng.standard_normal((B, D)).astype(np.float32)}
        a = adapter.act(obs)
        assert a.shape == (B, A) and np.all(np.isfinite(a))
        assert float(np.min(a)) >= -1.0 - 1e-6 and float(np.max(a)) <= 1.0 + 1e-6

    # 4. For linear_scan, verify exact parity even across T = 2*K + 3 (no truncation!)
    if mixer_type == "linear_scan":
        T_long = 2 * K + 3
        rtg_l = torch.randn(B, T_long, 1)
        st_l = torch.randn(B, T_long, D)
        act_l = torch.tanh(torch.randn(B, T_long, A))
        ts_l = torch.arange(T_long).unsqueeze(0).expand(B, T_long)
        full_l = dt(rtg_l, st_l, act_l, ts_l)
        c_l = dt.init_cache(B)
        preds_l = []
        for t in range(T_long):
            p_t, c_l = dt.forward_step(rtg_l[:, t, :], st_l[:, t, :], ts_l[:, t], cache=c_l)
            preds_l.append(p_t)
            dt.commit_action(act_l[:, t, :], ts_l[:, t], c_l)
        assert torch.allclose(full_l, torch.stack(preds_l, dim=1), atol=1e-5)

    # 5. Verify partial reset in circular KV-cache isolates reset env cleanly
    c_iso = dt.init_cache(2)
    c_fresh = dt.init_cache(1)
    for t in range(K + 2):
        _, c_iso = dt.forward_step(rtg[:2, t % K], states[:2, t % K], torch.full((2,), t), cache=c_iso)
        dt.commit_action(actions[:2, t % K], torch.full((2,), t), c_iso)
    dt.reset_cache(c_iso, env_mask=np.array([True, False]))
    p_iso, _ = dt.forward_step(rtg[:2, 0], states[:2, 0], torch.zeros((2,), dtype=torch.long), cache=c_iso)
    p_ref, _ = dt.forward_step(rtg[:1, 0], states[:1, 0], torch.zeros((1,), dtype=torch.long), cache=c_fresh)
    assert torch.allclose(p_iso[0], p_ref[0], atol=1e-5), "Partial cache reset leaked stale history!"


# ---------------------------------------------------------------------------
# 5. ACTPolicyNet: Flash-SDPA & Linear-Scan Modes
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
@pytest.mark.parametrize("mixer_type", ["attention", "linear_scan"])
def test_act_policy_net_sdpa_and_linear_scan(mixer_type: str) -> None:
    import torch
    from chrono.model_zoo import ACTPolicyNet

    torch.manual_seed(33)
    B, H, A, D = 4, 12, 5, 10
    net = ACTPolicyNet(
        obs_dim=D,
        action_dim=A,
        chunk_horizon=H,
        d_model=64,
        n_heads=4,
        num_enc_layers=2,
        num_dec_layers=2,
        img_channels=4,
        mixer_type=mixer_type,  # type: ignore[arg-type]
    )
    prop = torch.randn(B, D)
    img = torch.randn(B, 4, 24, 24)
    tgt = torch.tanh(torch.randn(B, H, A))

    loss, info = net.compute_loss(prop, tgt, image=img, kl_weight=1.0)
    assert torch.isfinite(loss) and info["l1_loss"] >= 0.0 and info["kl_loss"] >= 0.0
    loss.backward()
    # Ensure CVAE action encoder receives non-zero gradient in BOTH attention & causal linear_scan modes!
    assert net.action_proj.weight.grad is not None and float(net.action_proj.weight.grad.abs().sum()) > 0.0
    assert net.visual_enc is not None

    net.eval()
    adapter = ACTPolicyAdapter(net, exec_steps=2, temporal_ensemble=True)
    adapter.reset(B)
    a = adapter.act({"proprio": prop.numpy(), "rgbd": img.numpy()})
    assert a.shape == (B, A) and np.all(np.isfinite(a))


# ---------------------------------------------------------------------------
# 6. WorldModelMPPIAdapter: O(K) argpartition & radix_topk Hook
# ---------------------------------------------------------------------------

def test_world_model_mppi_argpartition_parity_and_full_elites() -> None:
    B, A = 4, 3
    target_a = np.array([[0.55, -0.45, 0.35]] * B, dtype=np.float32)

    class _QuadWM:
        action_dim = A

        def encode(self, obs: np.ndarray) -> np.ndarray:
            return obs

        def imagine_rollout(self, z0: np.ndarray, action_seqs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            diff = action_seqs - target_a[:, None, None, :]
            r_traj = -np.sum(diff * diff, axis=-1)
            return z0, r_traj, np.sum(r_traj, axis=-1)

    # Compare argpartition planner against mock radix_topk (using exact sorted argsort) with identical seed
    calls = {"n": 0}

    class _MockRadixMLOps:
        def radix_topk(self, scores: np.ndarray, *, k: int, largest: bool = True, sorted: bool = False) -> tuple[np.ndarray, np.ndarray]:
            calls["n"] += 1
            order = np.argsort(-scores if largest else scores, axis=1)[:, :k]
            rows = np.arange(scores.shape[0])[:, None]
            return scores[rows, order], order

    p_part = WorldModelMPPIAdapter(
        _QuadWM(), horizon=4, num_samples=512, num_iters=3, num_elites=32, temperature=3.0, momentum=0.0, seed=42
    )
    p_radix = WorldModelMPPIAdapter(
        _QuadWM(),
        horizon=4,
        num_samples=512,
        num_iters=3,
        num_elites=32,
        temperature=3.0,
        momentum=0.0,
        seed=42,
        ml_ops=_MockRadixMLOps(),
    )
    obs = {"proprio": np.zeros((B, 4), dtype=np.float32)}
    a_part = p_part.act(obs)
    a_radix = p_radix.act(obs)
    assert calls["n"] == 3
    np.testing.assert_allclose(a_part, a_radix, atol=1e-5)
    assert float(np.mean(np.abs(a_part - target_a))) < 0.1

    # Edge case: num_elites == num_samples
    p_all = WorldModelMPPIAdapter(_QuadWM(), horizon=3, num_samples=16, num_iters=2, num_elites=16, seed=0)
    a_all = p_all.act(obs)
    assert a_all.shape == (B, A) and np.all(np.isfinite(a_all))


@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_world_model_mppi_torch_radix_topk_hook() -> None:
    import torch
    from chrono.model_zoo import LatentRSSMWorldModel

    torch.manual_seed(5)
    B, D, A = 2, 6, 3
    wm = LatentRSSMWorldModel(obs_dim=D, action_dim=A, latent_dim=16, hidden_dim=32).eval()
    hook_calls = {"n": 0}

    class _TorchRadixHook:
        def radix_topk(self, scores: Any, *, k: int, largest: bool = True, sorted: bool = False) -> tuple[Any, Any]:
            hook_calls["n"] += 1
            return torch.topk(scores, k=k, dim=1, largest=largest, sorted=sorted)

    planner = WorldModelMPPIAdapter(
        wm, horizon=3, num_samples=512, num_iters=2, num_elites=32, ml_ops=_TorchRadixHook()
    )
    a = planner.act({"proprio": np.zeros((B, D), dtype=np.float32)})
    assert hook_calls["n"] == 2
    assert a.shape == (B, A) and np.all(np.isfinite(a))


# ---------------------------------------------------------------------------
# 7. Replay Buffers: O(1) Incremental clean_streak_i32 & Zero unfold/nonzero
# ---------------------------------------------------------------------------

def test_cpu_replay_buffer_clean_streak_dense_sparse_and_empty() -> None:
    B, Tc = 4, 12
    buf = ChronoReplayBuffer(capacity=B * Tc, proprio_dim=3, action_dim=2, num_envs=B)
    rng = np.random.default_rng(101)
    # Insert 25 steps (> 2x wrap-around) with random dones
    for t in range(25):
        done = rng.random(B) < 0.25
        buf.add_batch(
            np.full((B, 3), float(t), dtype=np.float32),
            np.full((B, 2), float(t), dtype=np.float32),
            np.ones((B,), dtype=np.float32),
            done,
        )
    # Verify exact clean_streak equivalence against brute-force window check for L = 4
    L = 4
    oldest = buf._oldest_t()
    t_all = (oldest + np.arange(buf._size_t)) % Tc
    done_ord = buf.done[t_all]
    max_start = buf._size_t - L + 1
    expected_valid = np.zeros((max_start, B), dtype=bool)
    for s in range(max_start):
        expected_valid[s] = ~np.any(done_ord[s : s + L - 1], axis=0)
    t_ends = (oldest + (L - 2) + np.arange(max_start)) % Tc
    streak_valid = buf.clean_streak_i32[t_ends] >= (L - 1)
    np.testing.assert_array_equal(streak_valid, expected_valid)

    seq = buf.sample_sequences(batch_size=64, seq_len=L, rng=0, respect_done=True)
    assert not np.any(seq["done"][:, :-1])

    # Sparse regime: only ONE valid sequence of length 5 across entire buffer
    buf_sp = ChronoReplayBuffer(capacity=2 * 20, proprio_dim=2, action_dim=1, num_envs=2)
    for t in range(20):
        # Env 0: done every step; Env 1: done everywhere except t=10..13 (so t=10..14 is the ONLY valid L=5 window!)
        d0 = True
        d1 = not (10 <= t <= 13)
        buf_sp.add_batch(np.full((2, 2), float(t)), np.zeros((2, 1)), np.zeros((2,)), np.array([d0, d1]))
    seq_sp = buf_sp.sample_sequences(batch_size=16, seq_len=5, rng=1, respect_done=True)
    assert not np.any(seq_sp["done"][:, :-1])
    np.testing.assert_allclose(seq_sp["proprio"][:, 0, 0], 10.0)

    # Empty valid regime -> raises RuntimeError
    buf_empty = ChronoReplayBuffer(capacity=2 * 8, proprio_dim=2, action_dim=1, num_envs=2)
    for t in range(8):
        buf_empty.add_batch(np.zeros((2, 2)), np.zeros((2, 1)), np.zeros((2,)), np.ones((2,), dtype=bool))
    with pytest.raises(RuntimeError, match="No episode-clean sequences"):
        buf_empty.sample_sequences(batch_size=4, seq_len=3, respect_done=True)


@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_gpu_replay_buffer_clean_streak_dense_sparse_and_empty() -> None:
    import torch

    B, Tc = 4, 12
    buf = ChronoGPUReplayBuffer(capacity=B * Tc, proprio_dim=3, action_dim=2, num_envs=B, device="cpu")
    torch.manual_seed(202)
    for t in range(25):
        done = (torch.rand(B) < 0.25).to(torch.uint8)
        buf.add_batch(torch.full((B, 3), float(t)), torch.full((B, 2), float(t)), torch.ones(B), done)

    L = 4
    oldest = buf._oldest_t()
    t_all = (oldest + torch.arange(buf._size_t)) % Tc
    done_ord = (buf.done_u8[t_all] != 0).numpy()
    max_start = buf._size_t - L + 1
    expected_valid = np.zeros((max_start, B), dtype=bool)
    for s in range(max_start):
        expected_valid[s] = ~np.any(done_ord[s : s + L - 1], axis=0)
    t_ends = (oldest + (L - 2) + torch.arange(max_start)) % Tc
    streak_valid = (buf.clean_streak_i32[t_ends] >= (L - 1)).numpy()
    np.testing.assert_array_equal(streak_valid, expected_valid)

    seq = buf.sample_sequences(batch_size=64, seq_len=L, respect_done=True)
    assert int(seq["done"][:, :-1].sum()) == 0

    # Sparse single valid sequence
    buf_sp = ChronoGPUReplayBuffer(capacity=2 * 20, proprio_dim=2, action_dim=1, num_envs=2, device="cpu")
    for t in range(20):
        d = torch.tensor([1, 0 if (10 <= t <= 13) else 1], dtype=torch.uint8)
        buf_sp.add_batch(torch.full((2, 2), float(t)), torch.zeros((2, 1)), torch.zeros((2,)), d)
    seq_sp = buf_sp.sample_sequences(batch_size=16, seq_len=5, respect_done=True)
    assert int(seq_sp["done"][:, :-1].sum()) == 0
    np.testing.assert_allclose(seq_sp["proprio"][:, 0, 0].numpy(), 10.0)

    # Zero valid sequences -> RuntimeError
    buf_empty = ChronoGPUReplayBuffer(capacity=2 * 8, proprio_dim=2, action_dim=1, num_envs=2, device="cpu")
    for t in range(8):
        buf_empty.add_batch(torch.zeros((2, 2)), torch.zeros((2, 1)), torch.zeros((2,)), torch.ones((2,), dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="No episode-clean sequences"):
        buf_empty.sample_sequences(batch_size=4, seq_len=3, respect_done=True)


# ---------------------------------------------------------------------------
# 8. SimpleInstructionTokenizer Cache & VLAAdapter GPU Tensor Fast Path
# ---------------------------------------------------------------------------

def test_instruction_tokenizer_cache_and_uniform_broadcast() -> None:
    tok = SimpleInstructionTokenizer(vocab=["pick", "red"], max_len=8)
    # fit=False maps unknown word to <unk>=1 without polluting _cache
    u1 = tok(["pick blue cube", "pick blue cube"], fit=False)
    assert u1.shape == (2, 8)
    assert u1[0, 0] == tok.vocab["pick"] and u1[0, 1] == 1 and u1[0, 2] == 1
    np.testing.assert_array_equal(u1[0], u1[1])

    # Adding 'blue' invalidates _cache_nofit
    tok.add_token("blue")
    u2 = tok(["pick blue cube"], fit=False)
    assert u2[0, 1] == tok.vocab["blue"] and u2[0, 2] == 1

    # fit=True populates _cache and uniform batch returns writable broadcast copy
    f1 = tok(["pick red apple"] * 16, fit=True)
    assert "pick red apple" in tok._cache
    assert f1.shape == (16, 8) and f1.flags["WRITEABLE"]
    f1[0, 0] = 999  # mutating returned array must NOT corrupt internal cache!
    f2 = tok(["pick red apple"], fit=True)
    assert f2[0, 0] == tok.vocab["pick"]


@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_vla_adapter_torch_zero_copy_preprocess_and_patch_hook() -> None:
    import torch

    hook_called = {"n": 0}

    class _MockFusedMLOps:
        def fused_rgbd_patch_norm(
            self,
            rgb_u8: Any,
            depth_f32: Any = None,
            *,
            norm_stats: Any = None,
            patch_size: int = 16,
            **kwargs: Any,
        ) -> Any:
            hook_called["n"] += 1
            assert norm_stats is not None and len(norm_stats) == 6
            B, H, W, _ = rgb_u8.shape
            return np.zeros((B, (H // patch_size) * (W // patch_size), 16), dtype=np.float32)

    vla = VLAAdapter(
        lambda payload: torch.zeros((payload["image"].shape[0], 3), dtype=torch.float32),
        action_dim=3,
        image_size=(32, 32),
        channel_first=True,
        include_depth=True,
        depth_scale=0.5,
        tokenizer="simple",
        ml_ops=_MockFusedMLOps(),
        patch_size=8,
        keep_on_gpu=True,
    )
    rng = np.random.default_rng(7)
    rgb_np = rng.integers(0, 256, size=(3, 1, 32, 32, 3), dtype=np.uint8)
    dep_np = rng.uniform(0.2, 3.0, size=(3, 1, 32, 32)).astype(np.float32)
    prop_np = rng.standard_normal((3, 6)).astype(np.float32)

    p_np = vla.preprocess({"rgb": rgb_np, "depth": dep_np, "proprio": prop_np, "instruction": "grasp cube"})
    p_t = vla.preprocess(
        {
            "rgb": torch.from_numpy(rgb_np),
            "depth": torch.from_numpy(dep_np),
            "proprio": torch.from_numpy(prop_np),
            "instruction": "grasp cube",
        }
    )

    assert isinstance(p_t["image"], torch.Tensor)
    assert isinstance(p_t["depth"], torch.Tensor)
    assert isinstance(p_t["rgbd"], torch.Tensor)
    assert isinstance(p_t["proprio"], torch.Tensor)
    assert hook_called["n"] == 1 and tuple(p_t["patch_tokens"].shape) == (3, 16, 16)
    np.testing.assert_allclose(p_t["image"].numpy(), p_np["image"], atol=1e-5)
    np.testing.assert_allclose(p_t["depth"].numpy(), p_np["depth"], atol=1e-5)
    np.testing.assert_allclose(p_t["rgbd"].numpy(), p_np["rgbd"], atol=1e-5)


# ---------------------------------------------------------------------------
# 9. VLM Batch Query, 3D Grounding Waypoints & Precompiled Evaluator
# ---------------------------------------------------------------------------

def test_vlm_query_batch_3d_grounding_lift_and_planner() -> None:
    # 1. OpenWeightsVLMClient.query_batch dispatches batched callable in 1 call
    batch_calls = {"n": 0}

    def _batch_fn(imgs: Any, prompts: Any) -> list[str]:
        batch_calls["n"] += 1
        return [json.dumps({"subgoal": f"goal_{i}", "waypoint": [0.1 * i, 0.2, 0.3]}) for i in range(len(prompts))]

    client = OpenWeightsVLMClient("mock-vlm", backend="callable", infer_batch_fn=_batch_fn)
    dummy_imgs = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(4)]
    resps = client.query_batch(dummy_imgs, ["p0", "p1", "p2", "p3"])
    assert batch_calls["n"] == 1 and len(resps) == 4

    # 2. VLMPlannerAdapter uses query_batch for all replanning envs in 1 batched call
    planner = VLMPlannerAdapter(
        client,
        lambda aug: np.array([sg["waypoint"][:2] for sg in aug["subgoal"]], dtype=np.float32),
        replan_interval=4,
        include_scene_graph=False,
    )
    obs = {"rgb": np.zeros((4, 1, 16, 16, 3), dtype=np.uint8), "instruction": ["a", "b", "c", "d"]}
    a0 = planner.act(obs)
    assert batch_calls["n"] == 2 and a0.shape == (4, 2)
    np.testing.assert_allclose(a0[2], [0.2, 0.2], atol=1e-6)
    # Non-replan step does NOT call VLM
    _ = planner.act(obs)
    assert batch_calls["n"] == 2

    # 3. lift_2d_grounding_to_3d_waypoints: both pinhole depth unprojection & GPU 3D stats
    W, H = 64, 64
    cam = CameraSpec.look_at((1.2, -1.0, 0.85), (0.0, 0.0, 0.20), fov_y_deg=55.0, width=W, height=H)
    dr = VisualDRConfig.clean_nominal().nominal_batch(1)
    sphere_pos = np.array([-0.25, 0.05, 0.22], dtype=np.float32)
    box_pos = np.array([0.28, -0.05, 0.16], dtype=np.float32)
    geoms = pack_geoms_for_render(
        [
            GeomVisualSpec("sphere", sphere_pos, size=(0.15, 0, 0), albedo=(0.88, 0.2, 0.2), seg_id=1),
            GeomVisualSpec("box", box_pos, size=(0.12, 0.12, 0.16), albedo=(0.2, 0.6, 0.9), seg_id=2),
        ],
        B=1,
    )
    ren = render_cpu_reference(pack_cameras(cam, 1), dr, W, H, geom_data=geoms, enable_post=True)
    seg = ren["seg_i32"][0, 0]
    dep = ren["depth_f32"][0, 0]
    id_map = {1: "red_sphere", 2: "blue_box"}
    gt_boxes = extract_semantic_bboxes_2d(seg, id_map)

    # Path B: vectorized pinhole depth unprojection
    wps_depth = lift_2d_grounding_to_3d_waypoints(
        {"objects": gt_boxes}, camera=cam, depth_hw=dep, seg_hw=seg, z_offset=0.05
    )
    assert len(wps_depth) == 2
    by_lbl = {w["label"]: w for w in wps_depth}
    assert by_lbl["red_sphere"]["source"] == "depth_unprojection"
    # Front visible surface centroid of sphere radius 0.15 lies strictly within 0.15m of sphere center!
    dist_sp = float(np.linalg.norm(np.array(by_lbl["red_sphere"]["centroid_3d"]) - sphere_pos))
    assert dist_sp < 0.15, f"Unprojected sphere centroid too far from center: {dist_sp:.3f}m"
    assert abs(by_lbl["red_sphere"]["waypoint_3d"][2] - (by_lbl["red_sphere"]["centroid_3d"][2] + 0.05)) < 1e-6

    # Path A: GPU 3D stats (raw bbox_u32 & moments_f32 matching Track A layout)
    bbox_u32 = np.zeros((4, 6), dtype=np.uint32)
    moments_f32 = np.zeros((4, 6), dtype=np.float32)
    for b in gt_boxes:
        sid = int(b["seg_id"])
        cnt = int(b["pixel_area"])
        x0, y0, x1, y1 = b["bbox_px"]
        bbox_u32[sid] = [cnt, x0, y0, x1, y1, 0]
        c_ref = by_lbl[b["label"]]["centroid_3d"]
        moments_f32[sid] = [0.0, 0.0, float(by_lbl[b["label"]]["depth_m"]) * cnt, c_ref[0] * cnt, c_ref[1] * cnt, c_ref[2] * cnt]

    wps_gpu = PhotorealisticVLMEvaluator.lift_2d_grounding_to_3d_waypoints(
        {"objects": gt_boxes}, seg_stats_3d=(bbox_u32, moments_f32), id_to_label=id_map, image_wh=(W, H), z_offset=0.05
    )
    assert len(wps_gpu) == 2
    for w_g in wps_gpu:
        assert w_g["source"] == "gpu_3d_stats"
        np.testing.assert_allclose(w_g["waypoint_3d"], by_lbl[w_g["label"]]["waypoint_3d"], atol=1e-5)

    # Verify precompiled evaluate_grounding exact match
    g_res = PhotorealisticVLMEvaluator.evaluate_grounding({"objects": gt_boxes, "_parsed_ok": True}, seg, id_map)
    assert g_res["mean_iou"] > 0.999 and g_res["acc_at_50"] == 1.0


# ---------------------------------------------------------------------------
# 10. LeRobotEpisodeWriter: O(1)-Memory Streaming Welford + Reservoir Stats
# ---------------------------------------------------------------------------

def test_lerobot_streaming_welford_and_reservoir_stats(tmp_path: Path) -> None:
    rng = np.random.default_rng(314)
    all_acts = []
    all_states = []
    ds_dir = tmp_path / "lerobot_stream"

    # 30 episodes x 400 steps = 12,000 frames (> reservoir_size=2048 to exercise reservoir sampling!)
    with LeRobotEpisodeWriter(ds_dir, fps=20.0, stats_reservoir_size=2048) as writer:
        for ep in range(30):
            acts = rng.uniform(-2.0, 3.0, size=(400, 4)).astype(np.float32)
            states = rng.normal(loc=1.5, scale=0.75, size=(400, 6)).astype(np.float32)
            all_acts.append(acts)
            all_states.append(states)
            writer.write_episode(actions=acts, proprio=states, task="stream_task")

        # Verify strictly bounded reservoir memory (O(1) in total frames N)
        assert writer._action_stats is not None and writer._action_stats._reservoir.shape == (2048, 4)
        assert writer._action_stats.count == 12000

    stats = json.loads((ds_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    cat_a = np.concatenate(all_acts, axis=0).astype(np.float64)
    cat_s = np.concatenate(all_states, axis=0).astype(np.float64)

    # Exact Welford mean, std, min, max
    np.testing.assert_allclose(stats["action"]["mean"], np.mean(cat_a, axis=0), atol=1e-5)
    np.testing.assert_allclose(stats["action"]["std"], np.std(cat_a, axis=0), atol=1e-5)
    np.testing.assert_allclose(stats["action"]["min"], np.min(cat_a, axis=0), atol=1e-6)
    np.testing.assert_allclose(stats["action"]["max"], np.max(cat_a, axis=0), atol=1e-6)
    np.testing.assert_allclose(stats["observation.state"]["mean"], np.mean(cat_s, axis=0), atol=1e-5)
    np.testing.assert_allclose(stats["observation.state"]["std"], np.std(cat_s, axis=0), atol=1e-5)

    # Accurate bounded-reservoir q01/q99 quantiles
    np.testing.assert_allclose(stats["action"]["q01"], np.quantile(cat_a, 0.01, axis=0), atol=0.12)
    np.testing.assert_allclose(stats["action"]["q99"], np.quantile(cat_a, 0.99, axis=0), atol=0.12)


# ---------------------------------------------------------------------------
# 11. ChronoVecEnv: Reusable Buffers & step_gpu
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_chrono_vec_env_reusable_buffers_and_step_gpu() -> None:
    import torch
    from chrono.model_extractor import ChronoModelData

    z1 = np.zeros((1,), dtype=np.int32)
    z13 = np.zeros((1, 3), dtype=np.float32)
    q1 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    z73 = np.zeros((73,), dtype=np.float32)
    md = ChronoModelData(
        nb=1, nq=7, nv=6, nu=2,
        body_parent=np.array([-1], dtype=np.int32),
        body_jnt_type=np.array([0], dtype=np.int32),
        body_qpos_adr=np.array([0], dtype=np.int32),
        body_dof_adr=np.array([0], dtype=np.int32),
        body_act_idx=np.array([0], dtype=np.int32),
        body_pos=np.array([[0.0, 0.0, 0.42]], dtype=np.float32),
        body_quat=q1.copy(), body_ipos=z13.copy(), body_iquat=q1.copy(),
        body_mass=np.array([1.0], dtype=np.float32),
        body_inertia=np.array([[0.01, 0.01, 0.01]], dtype=np.float32),
        jnt_axis=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        jnt_lo=z73.copy(), jnt_hi=z73.copy(), kp=z73.copy(), kd=z73.copy(),
        tau_lim=z73.copy(), armature=z73.copy(), damping=z73.copy(),
        n_rob_geom=0, rg_body=z1.copy(), rg_type=z1.copy(), rg_pos=z13.copy(),
        rg_quat=q1.copy(), rg_size=z13.copy(), rg_limb=z1.copy(), rg_part=z1.copy(),
        rg_finger=z1.copy(), rg_side=z1.copy(), rg_palmar_n=z13.copy(),
        rg_contype=z1.copy(), rg_conaffinity=z1.copy(),
        n_hold_geom=0, hg_pos=np.zeros((0, 3), np.float32), hg_quat=np.zeros((0, 4), np.float32),
        hg_size=np.zeros((0, 3), np.float32), hg_slot=np.zeros((0,), np.int32), hg_mu=1.0,
        n_wall_geom=0, wg_pos=np.zeros((0, 3), np.float32), wg_quat=np.zeros((0, 4), np.float32),
        wg_size=np.zeros((0, 3), np.float32), wg_mu=1.0,
        grid_min=np.zeros((3,), np.float32), grid_inv_cell=np.ones((3,), np.float32),
        grid_counts=z1.copy(), grid_items=np.zeros((1, 1), np.int32),
        has_floor=1, floor_z=0.0, floor_mu=1.0,
        tracked_bodies=np.zeros((14,), np.int32),
        ee_site_bodies=np.zeros((8,), np.int32), ee_site_pos=np.zeros((8, 3), np.float32),
        ee_site_offsets=np.zeros((5,), np.int32), foot_ankle_bodies=np.zeros((2,), np.int32),
        total_mass=1.0, dt=0.004, gravity_z=-9.81,
    )

    class _SpySim:
        backend_name = "mock"
        device_name = "mock"
        has_zero_copy_ptrs = False

        def __init__(self, B: int) -> None:
            self.B = B
            self.qpos_uploads = 0
            self.qpos = np.tile(np.array([0.0, 0.0, 0.38, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), (B, 1))
            self.qvel = np.zeros((B, 6), dtype=np.float32)

        def set_state(self, q, v, c, *, clear_ws: bool = True) -> None:
            if q is not None:
                self.qpos = q.copy()
                self.qpos_uploads += 1
            if v is not None:
                self.qvel = v.copy()

        def step(self, *args: Any, **kwargs: Any) -> None:
            self.qvel[:, 0] = 0.25

        def get_state(self) -> dict[str, np.ndarray]:
            return {
                "qpos": self.qpos.copy(),
                "qvel": self.qvel.copy(),
                "ncon": np.zeros((self.B,), dtype=np.int32),
                "max_pen": np.zeros((self.B,), dtype=np.float32),
                "com": np.zeros((self.B, 3), dtype=np.float32),
            }

    env = ChronoVecEnv.__new__(ChronoVecEnv)
    env.md = md
    env.num_envs = 4
    env.decimation = 1
    env.pg_iters = 4
    env.max_episode_steps = 100
    env.action_scale = 0.5
    env.task_name = "quadruped"
    env._rng = np.random.default_rng(0)
    env.sim = _SpySim(4)  # type: ignore[assignment]
    env.dr = None
    env.dr_strength = 0.0
    env.qpos0 = np.array([0.0, 0.0, 0.42, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    env.obs_dim = 13
    env.act_dim = 2
    env._step_count = np.zeros((4,), dtype=np.int32)
    env._qpos = np.tile(env.qpos0, (4, 1))
    env._qvel = np.zeros((4, 6), dtype=np.float32)
    env._ctrl = np.zeros((4, 2), dtype=np.float32)

    obs1, rew1, term1, trunc1, _ = env.step(np.zeros((4, 2), dtype=np.float32), reuse_buffers=True)
    obs2, rew2, term2, trunc2, info2 = env.step_gpu(torch.zeros((4, 2), dtype=torch.float32))
    assert env.sim.qpos_uploads == 0, "Non-done steps must NOT upload qpos/qvel!"
    assert isinstance(obs2, torch.Tensor) and tuple(obs2.shape) == (4, 13)
    assert isinstance(rew2, torch.Tensor) and not bool(term2.any()) and not bool(trunc2.any())
    np.testing.assert_allclose(obs2.numpy(), obs1, atol=1e-6)
    np.testing.assert_allclose(rew2.numpy(), rew1, atol=1e-6)
    assert info2["zero_copy_gpu"] is False


# ---------------------------------------------------------------------------
# 12. Empirical O(1) Scaling Invariants
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_empirical_o1_scaling_replay_and_linear_scan_dt() -> None:
    import torch
    from chrono.model_zoo import DecisionTransformerNet

    # 1. Replay sequence sampling O(1) in time_capacity T (256 vs 8192 = 32x larger!)
    B = 8
    times = []
    for Tc in (256, 8192):
        buf = ChronoGPUReplayBuffer(capacity=B * Tc, proprio_dim=8, action_dim=4, num_envs=B, device="cpu")
        buf.done_u8.zero_()
        buf.done_u8[::50, :] = 1
        # Populate clean_streak_i32 directly
        streak = torch.zeros((B,), dtype=torch.int32)
        for t in range(Tc):
            nd = (buf.done_u8[t] == 0).to(torch.int32)
            streak = torch.clamp(streak + 1, max=Tc) * nd
            buf.clean_streak_i32[t] = streak
        buf._size_t = Tc
        buf._ptr = 0
        # Warmup
        _ = buf.sample_sequences(64, 16, respect_done=True)
        t0 = time.perf_counter()
        for _ in range(30):
            _ = buf.sample_sequences(64, 16, respect_done=True)
        times.append((time.perf_counter() - t0) / 30.0)
    # 32x larger T should stay ~O(1) (< 3.0x wall time even with cache effects)
    ratio_replay = times[1] / max(1e-9, times[0])
    assert ratio_replay < 3.0, f"Replay sampling scaled worse than O(1): 32x T ratio={ratio_replay:.2f}x"

    # 2. Linear-scan DecisionTransformer forward_step O(1) across context_len K=16 vs K=512 (32x larger!)
    dt_times = []
    for K in (16, 512):
        dt = DecisionTransformerNet(
            obs_dim=8, action_dim=4, d_model=64, n_heads=4, num_layers=2, context_len=K, mixer_type="linear_scan"
        ).eval()
        cache = dt.init_cache(4)
        rtg = torch.ones(4, 1)
        st = torch.randn(4, 8)
        act = torch.zeros(4, 4)
        ts = torch.zeros(4, dtype=torch.long)
        with torch.inference_mode():
            for _ in range(5):
                a, cache = dt.forward_step(rtg, st, ts, cache=cache)
                dt.commit_action(act, ts, cache)
            t0 = time.perf_counter()
            for _ in range(40):
                a, cache = dt.forward_step(rtg, st, ts, cache=cache)
                dt.commit_action(act, ts, cache)
            dt_times.append((time.perf_counter() - t0) / 40.0)
    ratio_dt = dt_times[1] / max(1e-9, dt_times[0])
    assert ratio_dt < 2.5, f"Linear-scan DT forward_step scaled with K: 32x K ratio={ratio_dt:.2f}x"


# ---------------------------------------------------------------------------
# 13. DtInvariantSmoother & ConvShift2d Sim2Real Utilities
# ---------------------------------------------------------------------------

def test_dt_invariant_smoother_semigroup_vel_clamp_and_partial_reset() -> None:
    from chrono.policies import DtInvariantSmoother

    # 1. Exact dt-invariance semigroup property: 2x step(dt/2) == step(dt) (and 10x step(dt/10) == step(dt))
    tau = np.array([0.05, 0.2, 1.0, 0.0], dtype=np.float64)
    y0 = np.array([[0.0, -1.0, 2.5, 0.3], [1.0, 0.5, -0.5, -0.4]], dtype=np.float64)
    u = np.array([[1.0, 2.0, -1.5, 0.9], [-2.0, 1.5, 3.0, 0.7]], dtype=np.float64)
    dt = 0.05  # 20 Hz vs 40 Hz vs 200 Hz

    s_full = DtInvariantSmoother(tau)
    s_full.reset(init_state=y0)
    y_full = s_full.step(u, dt)

    s_half = DtInvariantSmoother(tau)
    s_half.reset(init_state=y0)
    y_half = s_half.step(u, dt * 0.5)
    y_half = s_half.step(u, dt * 0.5)
    np.testing.assert_allclose(y_half, y_full, atol=1e-12)

    s_tenth = DtInvariantSmoother(tau)
    s_tenth.reset(init_state=y0)
    y_ten = y0
    for _ in range(10):
        y_ten = s_tenth.step(u, dt * 0.1)
    np.testing.assert_allclose(y_ten, y_full, atol=1e-12)
    # tau=0 channel snaps immediately to u
    np.testing.assert_allclose(y_full[:, 3], u[:, 3], atol=1e-12)

    # dt == 0 leaves state untouched
    y_zero = s_full.step(u * 100.0, 0.0)
    np.testing.assert_allclose(y_zero, y_full, atol=1e-12)

    # 2. Physical velocity reachability clamping: |y_new - y_prev| <= max_vel * dt
    max_vel = np.array([2.0, 5.0, 1.0], dtype=np.float32)
    s_vel = DtInvariantSmoother(tau=0.01, max_vel=max_vel, action_low=-3.0, action_high=3.0)
    prev = np.zeros((4, 3), dtype=np.float32)
    s_vel.reset(init_state=prev)
    big_target = np.array([[10.0, -10.0, 5.0]] * 4, dtype=np.float32)
    step_dt = 0.02
    for _ in range(5):
        nxt = s_vel.step(big_target, step_dt)
        delta = np.abs(nxt - prev)
        assert np.all(delta <= max_vel[None, :] * step_dt + 1e-6)
        assert np.all(nxt >= -3.0 - 1e-6) and np.all(nxt <= 3.0 + 1e-6)
        prev = nxt

    # 3. Partial reset(env_mask) snaps ONLY reset envs cleanly on next step
    s_pr = DtInvariantSmoother(tau=0.5)
    s_pr.reset(init_state=np.zeros((4, 2), dtype=np.float32))
    y1 = s_pr.step(np.ones((4, 2), dtype=np.float32), 0.1)
    s_pr.reset(env_mask=np.array([True, False, True, False]))
    y2 = s_pr.step(np.full((4, 2), 5.0, dtype=np.float32), 0.1)
    # Reset envs (0, 2) snap immediately to 5.0; non-reset envs (1, 3) smooth from y1 toward 5.0
    np.testing.assert_allclose(y2[[0, 2]], 5.0, atol=1e-6)
    expected_cont = y1[1] + (1.0 - math.exp(-0.1 / 0.5)) * (5.0 - y1[1])
    np.testing.assert_allclose(y2[1], expected_cont, atol=1e-6)
    np.testing.assert_allclose(y2[3], expected_cont, atol=1e-6)

    # 4. Unbatched 1D [D] support
    s_1d = DtInvariantSmoother(tau=0.1)
    s_1d.reset(init_state=np.zeros((3,), dtype=np.float32))
    out_1d = s_1d(np.ones((3,), dtype=np.float32), 0.1)
    assert out_1d.shape == (3,)
    np.testing.assert_allclose(out_1d, 1.0 - math.exp(-1.0), atol=1e-6)


@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_dt_invariant_smoother_torch_zero_copy_parity() -> None:
    import torch
    from chrono.policies import DtInvariantSmoother

    tau = [0.05, 0.25, 0.0]
    max_vel = [4.0, 2.0, 10.0]
    s_np = DtInvariantSmoother(tau, max_vel=max_vel)
    s_t = DtInvariantSmoother(tau, max_vel=max_vel)

    y0 = np.array([[0.2, -0.5, 0.1], [-0.3, 0.4, 0.8], [0.0, 0.0, 0.0]], dtype=np.float32)
    s_np.reset(init_state=y0)
    s_t.reset(init_state=torch.from_numpy(y0.copy()))

    rng = np.random.default_rng(77)
    for k in range(10):
        if k == 4:
            m = np.array([True, False, True])
            s_np.reset(env_mask=m)
            s_t.reset(env_mask=torch.as_tensor(m))
        u = rng.uniform(-3.0, 3.0, size=(3, 3)).astype(np.float32)
        dt = 0.02 if (k % 2 == 0) else 0.05
        yn = s_np.step(u, dt)
        yt = s_t.step(torch.from_numpy(u), dt)
        assert isinstance(yt, torch.Tensor) and yt.dtype == torch.float32
        np.testing.assert_allclose(yt.numpy(), yn, atol=1e-6)

    # Semigroup dt-invariance on torch tensors (2x step(dt/2) == step(dt))
    st1 = DtInvariantSmoother(0.1)
    st2 = DtInvariantSmoother(0.1)
    z0 = torch.zeros((2, 4), dtype=torch.float32)
    tgt = torch.ones((2, 4), dtype=torch.float32)
    st1.reset(init_state=z0)
    st2.reset(init_state=z0)
    o1 = st1.step(tgt, 0.04)
    _ = st2.step(tgt, 0.02)
    o2 = st2.step(tgt, 0.02)
    assert torch.allclose(o1, o2, atol=1e-6)


@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
@pytest.mark.parametrize("channels", [1, 3, 8])
@pytest.mark.parametrize("mode", ["shift", "diff"])
def test_conv_shift_2d_exact_parity_vs_manual_slice_pad(channels: int, mode: str) -> None:
    import torch
    import torch.nn.functional as F
    from chrono.model_zoo import ConvShift2d

    torch.manual_seed(17 + channels)
    B, H, W = 2, 11, 13
    x = torch.randn(B, channels, H, W, dtype=torch.float32, requires_grad=True)

    # Manual slice/pad ground truth for [N, S, E, W]
    xp = F.pad(x, (1, 1, 1, 1), mode="constant", value=0.0)
    x_n = xp[:, :, 0:H, 1 : W + 1]       # North: y - 1
    x_s = xp[:, :, 2 : H + 2, 1 : W + 1] # South: y + 1
    x_e = xp[:, :, 1 : H + 1, 2 : W + 2] # East:  x + 1
    x_w = xp[:, :, 1 : H + 1, 0:W]       # West:  x - 1
    if mode == "shift":
        ref_4c = torch.stack([x_n, x_s, x_e, x_w], dim=1)  # [B, 4, C, H, W]
    else:
        ref_4c = torch.stack([x - x_n, x - x_s, x - x_e, x - x_w], dim=1)

    # 1. Default grouped layout [B, 4*C, H, W] where channel c occupies [4*c .. 4*c+3]
    op_grp = ConvShift2d(channels, mode=mode, layout="grouped")  # type: ignore[arg-type]
    assert len(list(op_grp.parameters())) == 0, "ConvShift2d weights must be non-trainable buffers!"
    assert not op_grp.weight.requires_grad
    y_grp = op_grp(x)
    assert tuple(y_grp.shape) == (B, 4 * channels, H, W)
    ref_grp = ref_4c.transpose(1, 2).reshape(B, 4 * channels, H, W)
    assert torch.allclose(y_grp, ref_grp, atol=1e-6), f"max diff={float((y_grp - ref_grp).detach().abs().max()):.2e}"

    # 2. dir_major layout [B, 4*C, H, W] & unflatten [B, 4, C, H, W]
    op_dir = ConvShift2d(channels, mode=mode, layout="dir_major")  # type: ignore[arg-type]
    op_unf = ConvShift2d(channels, mode=mode, unflatten=True)  # type: ignore[arg-type]
    assert torch.allclose(op_dir(x), ref_4c.reshape(B, 4 * channels, H, W), atol=1e-6)
    assert torch.allclose(op_unf(x), ref_4c, atol=1e-6)

    # 3. Autograd flows cleanly into x without creating parameter grads
    g = torch.randn_like(y_grp)
    gx_conv = torch.autograd.grad((y_grp * g).sum(), x, retain_graph=True)[0]
    gx_ref = torch.autograd.grad((ref_grp * g).sum(), x)[0]
    assert torch.allclose(gx_conv, gx_ref, atol=1e-5)
    assert op_grp.weight.grad is None

