#!/usr/bin/env python3
"""Chrono V4.1 — Non-PPO Embodied-AI Model Acceleration Benchmark (Colab GPU Ready).

Compares V4.0 Baseline (FP32 eager + CPU NumPy image resize/staging + 10-step Rectified Flow
+ CPU Replay Buffer) against Chrono V4.1 Accelerated (Zero-Copy CUDA tensor views + Fused GPU
RGB-D preprocessing + BF16/FP16 AMP + CUDA Graphs / `torch.compile` + 1-step & 2-step Shortcut
Consistency Flow + GPU-Batched MPPI + 100% VRAM `ChronoGPUReplayBuffer`) across ALL 6 model
families at `B=64` and `B=256`:

  1. ACT (Action Chunking with Transformers)
  2. Diffusion 10-Step RF vs Shortcut Consistency Flow (1-Step & 2-Step)
  3. VLA (Vision-Language-Action with Zero-Copy GPU RGB-D Preprocess)
  4. World Model + GPU-Batched MPPI / CEM (`K=64, H=8`)
  5. FastTD3 / SAC + 100% VRAM `ChronoGPUReplayBuffer`
  6. Decision Transformer (Causal Context Window)

Outputs structured JSON (`--out <path>`) ready for charting and architecture documentation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn

from chrono import (  # noqa: E402
    ACTPolicyNet,
    CameraSpec,
    ChronoGPUReplayBuffer,
    ChronoRendererGPU,
    ChronoReplayBuffer,
    CompiledPolicyAccelerator,
    DecisionTransformerNet,
    FastTD3SACAgent,
    GeomVisualSpec,
    LatentRSSMWorldModel,
    ShortcutConsistencyFlowNet,
    VisualDRConfig,
    gpu_preprocess_rgbd,
    is_gpu_render_available,
    pack_geoms_for_render,
)
from chrono.policies import _resize_images_bilinear  # noqa: E402


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_fn(fn: Callable[[], Any], *, device: torch.device, warmup: int, iters: int) -> tuple[float, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    _sync(device)
    dt_s = max(1e-9, time.perf_counter() - t0)
    return (dt_s * 1e3) / float(iters), out


class _LiteVLANet(nn.Module):
    """Representative compact RGB-D + Proprio + Language-Token VLA policy network."""

    def __init__(self, in_ch: int = 4, obs_dim: int = 18, vocab_size: int = 128, action_dim: int = 7, d_model: int = 192) -> None:
        super().__init__()
        self.vis = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, d_model, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.proprio_proj = nn.Linear(obs_dim, d_model)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.trunk = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, action_dim), nn.Tanh())

    def forward(self, rgbd: torch.Tensor, proprio: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        # rgbd: [B, 4, H, W]
        v = self.vis(rgbd).flatten(2).transpose(1, 2)  # [B, 4, D]
        p = self.proprio_proj(proprio).unsqueeze(1)  # [B, 1, D]
        l = self.tok_emb(tokens)  # [B, T_lang, D]
        h = self.trunk(torch.cat([v, p, l], dim=1))
        return self.head(h[:, 0, :])


def _cpu_preprocess_rgbd_numpy(
    rgb_np: np.ndarray,
    dep_np: np.ndarray,
    out_hw: tuple[int, int],
    depth_max: float = 4.0,
) -> np.ndarray:
    """V4.0 baseline CPU NumPy bilinear resize + ImageNet normalize + RGBD concat (`[B, 4, H, W]`)."""
    # rgb_np: [B, 1, H, W, 3] uint8, dep_np: [B, 1, H, W] float32
    rgb_f = rgb_np[:, 0].astype(np.float32) * (1.0 / 255.0)
    dep_f = np.clip(dep_np[:, 0, :, :, None], 0.0, depth_max) * (1.0 / depth_max)
    rgb_r = _resize_images_bilinear(rgb_f, out_hw[0], out_hw[1])
    dep_r = _resize_images_bilinear(dep_f, out_hw[0], out_hw[1])
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)
    rgb_n = (rgb_r - mean) / std
    rgbd = np.concatenate([rgb_n, dep_r], axis=-1)
    return np.ascontiguousarray(np.transpose(rgbd, (0, 3, 1, 2)), dtype=np.float32)


def _setup_renderer_or_synthetic(
    B: int,
    res_in: int,
    backend: str,
    device: torch.device,
) -> tuple[ChronoRendererGPU | None, dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    """Return `(optional_renderer, gpu_views, host_rgb_np, host_dep_np)`."""
    if device.type == "cuda" and is_gpu_render_available(backend=backend):
        try:
            cam = CameraSpec.look_at((1.5, -1.2, 1.0), (0.0, 0.0, 0.2), width=res_in, height=res_in)
            specs = [
                GeomVisualSpec("sphere", (0.2, 0.0, 0.2), size=(0.15, 0, 0), albedo=(0.85, 0.25, 0.25), seg_id=1, material_mode="marble"),
                GeomVisualSpec("box", (-0.2, 0.1, 0.15), size=(0.12, 0.12, 0.15), albedo=(0.55, 0.35, 0.20), seg_id=2, material_mode="wood"),
                GeomVisualSpec("cylinder", (0.0, 0.35, 0.2), size=(0.08, 0.18, 0), albedo=(0.78, 0.80, 0.84), seg_id=3, material_mode="brushed_metal"),
            ]
            geoms = pack_geoms_for_render(specs, B=B)
            ren = ChronoRendererGPU(B=B, n_cams=1, width=res_in, height=res_in, max_geoms=8, backend=backend)
            ren.set_cameras(cam)
            ren.set_visual_dr(VisualDRConfig.clean_nominal().nominal_batch(B))
            ren.set_geoms(geoms)
            ren.render(frame_seed=0, enable_mesh=False, enable_post=2, aces_tonemap=True)
            views = ren.torch_views()
            rgb_np = ren.read_rgb_u8()
            dep_np = ren.read_depth_f32()
            return ren, views, rgb_np, dep_np
        except Exception:
            pass

    rng = np.random.default_rng(42 + B)
    rgb_np = rng.integers(0, 255, size=(B, 1, res_in, res_in, 3), dtype=np.uint8)
    dep_np = rng.uniform(0.3, 3.5, size=(B, 1, res_in, res_in)).astype(np.float32)
    views = {
        "rgb_u8": torch.from_numpy(rgb_np).to(device),
        "depth_f32": torch.from_numpy(dep_np).to(device),
    }
    return None, views, rgb_np, dep_np


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    is_cuda = device.type == "cuda"
    use_bf16 = is_cuda and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
    amp_dtype_str = "bfloat16" if use_bf16 else ("float16" if is_cuda else "float32")
    gpu_name = torch.cuda.get_device_name(device) if is_cuda else "CPU"

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    res_in = int(args.res_in)
    res_out = int(args.res_out)
    obs_dim = 18
    act_dim = 7
    chunk_h = 8
    warmup = int(args.warmup)
    iters = int(args.iters)
    use_graph = is_cuda and (not args.no_cuda_graph)

    print(
        f"=== Chrono V4.1 Model Acceleration Benchmark | device={device} ({gpu_name}) | "
        f"amp={amp_dtype_str} | cuda_graph={use_graph} | compile={args.compile} | B={batches} ==="
    )

    model_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    preprocess_rows: list[dict[str, Any]] = []

    for B in batches:
        torch.manual_seed(0)
        ren, views, rgb_np_init, dep_np_init = _setup_renderer_or_synthetic(B, res_in, args.backend, device)
        using_live_ren = ren is not None
        try:
            prop_np = np.random.default_rng(1).standard_normal((B, obs_dim)).astype(np.float32)
            prop_gpu = torch.from_numpy(prop_np).to(device)
            tok_np = np.random.default_rng(2).integers(1, 64, size=(B, 8), dtype=np.int64)
            tok_gpu = torch.from_numpy(tok_np).to(device)

            # ---------------------------------------------------------------
            # Microbenchmark A: RGB-D Preprocessing (CPU NumPy vs Zero-Copy GPU)
            # ---------------------------------------------------------------
            def _prep_base() -> torch.Tensor:
                r_host = ren.read_rgb_u8() if ren is not None else rgb_np_init
                d_host = ren.read_depth_f32() if ren is not None else dep_np_init
                arr = _cpu_preprocess_rgbd_numpy(r_host, d_host, (res_out, res_out))
                return torch.from_numpy(arr).to(device)

            def _prep_accel() -> torch.Tensor:
                return gpu_preprocess_rgbd(
                    views["rgb_u8"],
                    views["depth_f32"],
                    out_hw=(res_out, res_out),
                    depth_max=4.0,
                    dr_jitter=False,
                )[:, 0]

            ms_prep_base, rgbd_fp32_sample = _time_fn(_prep_base, device=device, warmup=warmup, iters=iters)
            ms_prep_acc, rgbd_fast_sample = _time_fn(_prep_accel, device=device, warmup=warmup, iters=iters)
            assert torch.isfinite(rgbd_fast_sample).all()
            preprocess_rows.append(
                {
                    "B": B,
                    "res_in": res_in,
                    "res_out": res_out,
                    "live_renderer_zero_copy": using_live_ren,
                    "baseline_cpu_numpy_ms": ms_prep_base,
                    "accel_gpu_fused_ms": ms_prep_acc,
                    "speedup": ms_prep_base / max(1e-9, ms_prep_acc),
                }
            )
            print(
                f"[PREPROC RGBD] B={B:3d} ({res_in}->{res_out}, live_ren={using_live_ren}) | "
                f"base={ms_prep_base:7.3f}ms -> accel={ms_prep_acc:6.3f}ms | {ms_prep_base/ms_prep_acc:6.2f}x"
            )

            # ---------------------------------------------------------------
            # Model 1: ACT (Action Chunking with Transformers)
            # ---------------------------------------------------------------
            act_net = ACTPolicyNet(
                obs_dim=obs_dim,
                action_dim=act_dim,
                chunk_horizon=chunk_h,
                d_model=128,
                n_heads=4,
                num_enc_layers=2,
                num_dec_layers=2,
                img_channels=4,
            ).to(device).eval()

            def _act_base() -> torch.Tensor:
                rgbd_t = _prep_base()
                p_t = torch.from_numpy(prop_np).to(device)
                with torch.inference_mode():
                    return act_net.predict_chunk(p_t, image=rgbd_t)

            act_accel = CompiledPolicyAccelerator(
                lambda rgb_t, dep_t, p: act_net.predict_chunk(
                    p,
                    image=gpu_preprocess_rgbd(rgb_t, dep_t, out_hw=(res_out, res_out), dr_jitter=False)[:, 0],
                ),
                amp=is_cuda,
                amp_dtype=amp_dtype_str,
                compile_model=args.compile,
                use_cuda_graph=use_graph,
                warmup_iters=3,
            )

            def _act_acc() -> torch.Tensor:
                return act_accel(views["rgb_u8"], views["depth_f32"], prop_gpu)

            ms_b, out_b = _time_fn(_act_base, device=device, warmup=warmup, iters=iters)
            ms_a, out_a = _time_fn(_act_acc, device=device, warmup=warmup, iters=iters)
            assert torch.isfinite(out_b).all() and torch.isfinite(out_a).all()
            model_rows.append(
                {
                    "family": "ACT",
                    "B": B,
                    "baseline_label": "FP32 Eager + CPU NumPy Staging",
                    "accel_label": f"Zero-Copy GPU + {amp_dtype_str.upper()}" + (" + CUDA Graph" if act_accel.stats["cuda_graph_captured"] else ""),
                    "baseline_ms": ms_b,
                    "accel_ms": ms_a,
                    "baseline_env_steps_per_s": float(B) / (ms_b * 1e-3),
                    "accel_env_steps_per_s": float(B) / (ms_a * 1e-3),
                    "speedup": ms_b / max(1e-9, ms_a),
                    "cuda_graph_captured": bool(act_accel.stats["cuda_graph_captured"]),
                }
            )
            print(f"[1. ACT       ] B={B:3d} | base={ms_b:7.3f}ms -> accel={ms_a:6.3f}ms | {ms_b/ms_a:6.2f}x | graph={act_accel.stats['cuda_graph_captured']}")

            # ---------------------------------------------------------------
            # Model 2: Diffusion 10-Step RF vs Shortcut Consistency Flow (1-Step & 2-Step)
            # ---------------------------------------------------------------
            flow_net = ShortcutConsistencyFlowNet(
                cond_dim=obs_dim,
                action_dim=act_dim,
                chunk_horizon=chunk_h,
                hidden_dim=256,
                num_blocks=3,
            ).to(device).eval()
            fixed_noise = torch.randn((B, chunk_h, act_dim), device=device, dtype=torch.float32)

            def _rf10_base() -> torch.Tensor:
                p_t = torch.from_numpy(prop_np).to(device)
                with torch.inference_mode():
                    return flow_net.sample(p_t, n_steps=10, init_noise=fixed_noise)

            flow_1step_acc = CompiledPolicyAccelerator(
                lambda p, z: flow_net.sample(p, n_steps=1, init_noise=z),
                amp=is_cuda,
                amp_dtype=amp_dtype_str,
                compile_model=args.compile,
                use_cuda_graph=use_graph,
                warmup_iters=3,
            )
            flow_2step_acc = CompiledPolicyAccelerator(
                lambda p, z: flow_net.sample(p, n_steps=2, init_noise=z),
                amp=is_cuda,
                amp_dtype=amp_dtype_str,
                compile_model=args.compile,
                use_cuda_graph=use_graph,
                warmup_iters=3,
            )

            ms_rf10, out_rf10 = _time_fn(_rf10_base, device=device, warmup=warmup, iters=iters)
            ms_cf1, out_cf1 = _time_fn(lambda: flow_1step_acc(prop_gpu, fixed_noise), device=device, warmup=warmup, iters=iters)
            ms_cf2, out_cf2 = _time_fn(lambda: flow_2step_acc(prop_gpu, fixed_noise), device=device, warmup=warmup, iters=iters)
            assert torch.isfinite(out_rf10).all() and torch.isfinite(out_cf1).all() and torch.isfinite(out_cf2).all()
            model_rows.append(
                {
                    "family": "ConsistencyFlow_1Step_vs_RF10",
                    "B": B,
                    "baseline_label": "10-Step Rectified Flow FP32",
                    "accel_label": f"1-Step Shortcut Flow + {amp_dtype_str.upper()}" + (" + CUDA Graph" if flow_1step_acc.stats["cuda_graph_captured"] else ""),
                    "baseline_ms": ms_rf10,
                    "accel_ms": ms_cf1,
                    "accel_2step_ms": ms_cf2,
                    "speedup_2step": ms_rf10 / max(1e-9, ms_cf2),
                    "baseline_env_steps_per_s": float(B) / (ms_rf10 * 1e-3),
                    "accel_env_steps_per_s": float(B) / (ms_cf1 * 1e-3),
                    "speedup": ms_rf10 / max(1e-9, ms_cf1),
                    "cuda_graph_captured": bool(flow_1step_acc.stats["cuda_graph_captured"]),
                }
            )
            print(
                f"[2. CONSIST-1S] B={B:3d} | RF10={ms_rf10:7.3f}ms -> 1step={ms_cf1:6.3f}ms ({ms_rf10/ms_cf1:5.2f}x) | "
                f"2step={ms_cf2:6.3f}ms ({ms_rf10/ms_cf2:5.2f}x)"
            )

            # ---------------------------------------------------------------
            # Model 3: VLA (RGB-D + Proprio + Language Tokens)
            # ---------------------------------------------------------------
            vla_net = _LiteVLANet(in_ch=4, obs_dim=obs_dim, vocab_size=128, action_dim=act_dim, d_model=192).to(device).eval()

            def _vla_base() -> torch.Tensor:
                rgbd_t = _prep_base()
                p_t = torch.from_numpy(prop_np).to(device)
                t_t = torch.from_numpy(tok_np).to(device)
                with torch.inference_mode():
                    return vla_net(rgbd_t, p_t, t_t)

            vla_accel = CompiledPolicyAccelerator(
                lambda rgb_t, dep_t, p, tok: vla_net(
                    gpu_preprocess_rgbd(rgb_t, dep_t, out_hw=(res_out, res_out), dr_jitter=False)[:, 0],
                    p,
                    tok,
                ),
                amp=is_cuda,
                amp_dtype=amp_dtype_str,
                compile_model=args.compile,
                use_cuda_graph=use_graph,
                warmup_iters=3,
            )

            def _vla_acc() -> torch.Tensor:
                return vla_accel(views["rgb_u8"], views["depth_f32"], prop_gpu, tok_gpu)

            ms_b, out_b = _time_fn(_vla_base, device=device, warmup=warmup, iters=iters)
            ms_a, out_a = _time_fn(_vla_acc, device=device, warmup=warmup, iters=iters)
            assert torch.isfinite(out_b).all() and torch.isfinite(out_a).all()
            model_rows.append(
                {
                    "family": "VLA",
                    "B": B,
                    "baseline_label": "FP32 + CPU NumPy Resize/Staging",
                    "accel_label": f"Zero-Copy GPU RGB-D + {amp_dtype_str.upper()}" + (" + CUDA Graph" if vla_accel.stats["cuda_graph_captured"] else ""),
                    "baseline_ms": ms_b,
                    "accel_ms": ms_a,
                    "baseline_env_steps_per_s": float(B) / (ms_b * 1e-3),
                    "accel_env_steps_per_s": float(B) / (ms_a * 1e-3),
                    "speedup": ms_b / max(1e-9, ms_a),
                    "cuda_graph_captured": bool(vla_accel.stats["cuda_graph_captured"]),
                }
            )
            print(f"[3. VLA       ] B={B:3d} | base={ms_b:7.3f}ms -> accel={ms_a:6.3f}ms | {ms_b/ms_a:6.2f}x | graph={vla_accel.stats['cuda_graph_captured']}")

            # ---------------------------------------------------------------
            # Model 4: World Model + GPU-Batched MPPI / CEM (`K=64, H=8`)
            # ---------------------------------------------------------------
            wm_net = LatentRSSMWorldModel(obs_dim=obs_dim, action_dim=act_dim, latent_dim=128, hidden_dim=256).to(device).eval()
            K_samples, H_plan, num_mppi_iters = 64, 8, 3
            mppi_eps = torch.randn((num_mppi_iters, B, K_samples, H_plan, act_dim), device=device, dtype=torch.float32)

            # Baseline: FP32 unbatched-over-K sequential rollouts (per-candidate loop, standard naive MPPI)
            def _wm_mppi_base() -> torch.Tensor:
                p_t = torch.from_numpy(prop_np).to(device)
                with torch.inference_mode():
                    z0 = wm_net.encode(p_t)
                    mean = torch.zeros((B, H_plan, act_dim), device=device, dtype=torch.float32)
                    std = torch.full((B, H_plan, act_dim), 0.5, device=device, dtype=torch.float32)
                    for it in range(num_mppi_iters):
                        rets = []
                        cands = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * mppi_eps[it], -1.0, 1.0)
                        # Naive sequential candidate chunks (8 chunks of K/8 in FP32)
                        for k0 in range(0, K_samples, 8):
                            _, _, r_chunk = wm_net.imagine_rollout(z0, cands[:, k0 : k0 + 8])
                            rets.append(r_chunk)
                        returns = torch.cat(rets, dim=1)
                        vals, idx = torch.topk(returns, k=16, dim=1)
                        elites = torch.gather(cands, 1, idx.unsqueeze(-1).unsqueeze(-1).expand(B, 16, H_plan, act_dim))
                        w = torch.softmax(0.5 * (vals - vals.max(dim=1, keepdim=True).values), dim=1).view(B, 16, 1, 1)
                        mean = (w * elites).sum(dim=1)
                    return mean[:, 0, :]

            # V4.1 Accelerated: Fully Batched GPU `[B*K]` MPPI + BF16 AMP + CUDA Graph
            def _wm_mppi_batched_fn(p_t: torch.Tensor, eps_all: torch.Tensor) -> torch.Tensor:
                z0 = wm_net.encode(p_t)
                mean = torch.zeros((B, H_plan, act_dim), device=p_t.device, dtype=torch.float32)
                std = torch.full((B, H_plan, act_dim), 0.5, device=p_t.device, dtype=torch.float32)
                for it in range(num_mppi_iters):
                    cands = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * eps_all[it], -1.0, 1.0)
                    _, _, returns = wm_net.imagine_rollout(z0, cands)
                    vals, idx = torch.topk(returns.to(torch.float32), k=16, dim=1)
                    elites = torch.gather(cands, 1, idx.unsqueeze(-1).unsqueeze(-1).expand(B, 16, H_plan, act_dim))
                    w = torch.softmax(0.5 * (vals - vals.max(dim=1, keepdim=True).values), dim=1).view(B, 16, 1, 1)
                    mean = (w * elites).sum(dim=1)
                return mean[:, 0, :]

            wm_accel = CompiledPolicyAccelerator(
                _wm_mppi_batched_fn,
                amp=is_cuda,
                amp_dtype=amp_dtype_str,
                compile_model=args.compile,
                use_cuda_graph=use_graph,
                warmup_iters=2,
            )
            ms_b, out_b = _time_fn(_wm_mppi_base, device=device, warmup=max(2, warmup // 2), iters=max(10, iters // 2))
            ms_a, out_a = _time_fn(lambda: wm_accel(prop_gpu, mppi_eps), device=device, warmup=max(2, warmup // 2), iters=max(10, iters // 2))
            assert torch.isfinite(out_b).all() and torch.isfinite(out_a).all()
            model_rows.append(
                {
                    "family": "WorldModel_MPPI",
                    "B": B,
                    "K_samples": K_samples,
                    "horizon": H_plan,
                    "baseline_label": "FP32 Chunked MPPI + H2D Copy",
                    "accel_label": f"Batched GPU MPPI (K={K_samples}, H={H_plan}) + {amp_dtype_str.upper()}" + (" + CUDA Graph" if wm_accel.stats["cuda_graph_captured"] else ""),
                    "baseline_ms": ms_b,
                    "accel_ms": ms_a,
                    "baseline_env_steps_per_s": float(B) / (ms_b * 1e-3),
                    "accel_env_steps_per_s": float(B) / (ms_a * 1e-3),
                    "speedup": ms_b / max(1e-9, ms_a),
                    "cuda_graph_captured": bool(wm_accel.stats["cuda_graph_captured"]),
                }
            )
            print(f"[4. WORLD-MPPI] B={B:3d} | base={ms_b:7.3f}ms -> accel={ms_a:6.3f}ms | {ms_b/ms_a:6.2f}x | graph={wm_accel.stats['cuda_graph_captured']}")

            # ---------------------------------------------------------------
            # Model 5: FastTD3 / SAC + 100% VRAM ChronoGPUReplayBuffer
            # ---------------------------------------------------------------
            sac_agent = FastTD3SACAgent(obs_dim=obs_dim, action_dim=act_dim, hidden_dim=256, algo="sac").to(device)
            cpu_buf = ChronoReplayBuffer(capacity=B * 32, proprio_dim=obs_dim, action_dim=act_dim, num_envs=B)
            gpu_buf = ChronoGPUReplayBuffer(
                capacity=B * 32,
                proprio_dim=obs_dim,
                action_dim=act_dim,
                num_envs=B,
                device=device,
            )
            act_np = np.random.default_rng(3).uniform(-1, 1, size=(B, act_dim)).astype(np.float32)
            rew_np = np.ones((B,), dtype=np.float32)
            done_np = np.zeros((B,), dtype=bool)
            act_gpu = torch.from_numpy(act_np).to(device)
            rew_gpu = torch.from_numpy(rew_np).to(device)
            done_gpu = torch.zeros((B,), dtype=torch.uint8, device=device)
            for _ in range(24):
                cpu_buf.add_batch(prop_np, act_np, rew_np, done_np)
                gpu_buf.add_batch(prop_gpu, act_gpu, rew_gpu, done_gpu)

            # Microbenchmark B: Replay Buffer insert + sequence sample (CPU vs 100% VRAM GPU)
            def _buf_cpu() -> Any:
                cpu_buf.add_batch(prop_np, act_np, rew_np, done_np)
                seq = cpu_buf.sample_sequences(batch_size=64, seq_len=16, respect_done=True)
                return torch.from_numpy(seq["proprio"]).to(device)

            def _buf_gpu() -> Any:
                gpu_buf.add_batch(prop_gpu, act_gpu, rew_gpu, done_gpu)
                return gpu_buf.sample_sequences(batch_size=64, seq_len=16, respect_done=True)["proprio"]

            ms_buf_cpu, _ = _time_fn(_buf_cpu, device=device, warmup=5, iters=iters)
            ms_buf_gpu, _ = _time_fn(_buf_gpu, device=device, warmup=5, iters=iters)
            replay_rows.append(
                {
                    "B": B,
                    "seq_len": 16,
                    "sample_batch": 64,
                    "baseline_cpu_replay_ms": ms_buf_cpu,
                    "accel_gpu_vram_replay_ms": ms_buf_gpu,
                    "speedup": ms_buf_cpu / max(1e-9, ms_buf_gpu),
                    "gpu_buffer_mb": gpu_buf.memory_bytes / float(1024 ** 2),
                }
            )
            print(
                f"[REPLAY BUF   ] B={B:3d} | CPU+H2D={ms_buf_cpu:7.3f}ms -> VRAM={ms_buf_gpu:6.3f}ms | {ms_buf_cpu/ms_buf_gpu:6.2f}x"
            )

            # FastTD3/SAC closed-loop rollout + replay insert
            sac_agent.eval()

            def _sac_base() -> torch.Tensor:
                p_t = torch.from_numpy(prop_np).to(device)
                with torch.inference_mode():
                    a_t = sac_agent(p_t)
                a_host = a_t.cpu().numpy()
                cpu_buf.add_batch(prop_np, a_host, rew_np, done_np)
                return a_t

            sac_accel = CompiledPolicyAccelerator(
                sac_agent,
                amp=is_cuda,
                amp_dtype=amp_dtype_str,
                compile_model=args.compile,
                use_cuda_graph=use_graph,
                warmup_iters=3,
            )

            def _sac_acc() -> torch.Tensor:
                a_t = sac_accel(prop_gpu)
                gpu_buf.add_batch(prop_gpu, a_t, rew_gpu, done_gpu)
                return a_t

            ms_b, out_b = _time_fn(_sac_base, device=device, warmup=warmup, iters=iters)
            ms_a, out_a = _time_fn(_sac_acc, device=device, warmup=warmup, iters=iters)
            assert torch.isfinite(out_b).all() and torch.isfinite(out_a).all()
            model_rows.append(
                {
                    "family": "FastTD3_SAC",
                    "B": B,
                    "baseline_label": "FP32 Actor + D2H + CPU ReplayBuf",
                    "accel_label": f"VRAM ReplayBuf + {amp_dtype_str.upper()}" + (" + CUDA Graph" if sac_accel.stats["cuda_graph_captured"] else ""),
                    "baseline_ms": ms_b,
                    "accel_ms": ms_a,
                    "baseline_env_steps_per_s": float(B) / (ms_b * 1e-3),
                    "accel_env_steps_per_s": float(B) / (ms_a * 1e-3),
                    "speedup": ms_b / max(1e-9, ms_a),
                    "cuda_graph_captured": bool(sac_accel.stats["cuda_graph_captured"]),
                }
            )
            print(f"[5. FAST-SAC  ] B={B:3d} | base={ms_b:7.3f}ms -> accel={ms_a:6.3f}ms | {ms_b/ms_a:6.2f}x | graph={sac_accel.stats['cuda_graph_captured']}")

            # ---------------------------------------------------------------
            # Model 6: Decision Transformer (Causal Context Window K=16)
            # ---------------------------------------------------------------
            dt_ctx = 16
            dt_net = DecisionTransformerNet(
                obs_dim=obs_dim,
                action_dim=act_dim,
                d_model=128,
                n_heads=4,
                num_layers=3,
                context_len=dt_ctx,
            ).to(device).eval()
            rtg_np = np.ones((B, dt_ctx, 1), dtype=np.float32) * 50.0
            st_np = np.random.default_rng(4).standard_normal((B, dt_ctx, obs_dim)).astype(np.float32)
            ac_np = np.zeros((B, dt_ctx, act_dim), dtype=np.float32)
            ts_np = np.broadcast_to(np.arange(dt_ctx, dtype=np.int64)[None, :], (B, dt_ctx)).copy()

            rtg_gpu = torch.from_numpy(rtg_np).to(device)
            st_gpu = torch.from_numpy(st_np).to(device)
            ac_gpu = torch.from_numpy(ac_np).to(device)
            ts_gpu = torch.from_numpy(ts_np).to(device)

            def _dt_base() -> torch.Tensor:
                r = torch.from_numpy(rtg_np).to(device)
                s = torch.from_numpy(st_np).to(device)
                a = torch.from_numpy(ac_np).to(device)
                t = torch.from_numpy(ts_np).to(device)
                with torch.inference_mode():
                    return dt_net(r, s, a, t)[:, -1, :]

            dt_accel = CompiledPolicyAccelerator(
                lambda r, s, a, t: dt_net(r, s, a, t)[:, -1, :],
                amp=is_cuda,
                amp_dtype=amp_dtype_str,
                compile_model=args.compile,
                use_cuda_graph=use_graph,
                warmup_iters=3,
            )

            ms_b, out_b = _time_fn(_dt_base, device=device, warmup=warmup, iters=iters)
            ms_a, out_a = _time_fn(lambda: dt_accel(rtg_gpu, st_gpu, ac_gpu, ts_gpu), device=device, warmup=warmup, iters=iters)
            assert torch.isfinite(out_b).all() and torch.isfinite(out_a).all()
            model_rows.append(
                {
                    "family": "DecisionTransformer",
                    "B": B,
                    "context_len": dt_ctx,
                    "baseline_label": "FP32 Eager + CPU Context H2D",
                    "accel_label": f"GPU Context + {amp_dtype_str.upper()}" + (" + CUDA Graph" if dt_accel.stats["cuda_graph_captured"] else ""),
                    "baseline_ms": ms_b,
                    "accel_ms": ms_a,
                    "baseline_env_steps_per_s": float(B) / (ms_b * 1e-3),
                    "accel_env_steps_per_s": float(B) / (ms_a * 1e-3),
                    "speedup": ms_b / max(1e-9, ms_a),
                    "cuda_graph_captured": bool(dt_accel.stats["cuda_graph_captured"]),
                }
            )
            print(f"[6. DEC-TRANS ] B={B:3d} | base={ms_b:7.3f}ms -> accel={ms_a:6.3f}ms | {ms_b/ms_a:6.2f}x | graph={dt_accel.stats['cuda_graph_captured']}")
        finally:
            if ren is not None:
                ren.close()

    payload = {
        "benchmark": "chrono_v41_model_acceleration",
        "backend": args.backend,
        "device": str(device),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "amp_dtype": amp_dtype_str,
        "cuda_graph_enabled": use_graph,
        "compile_enabled": bool(args.compile),
        "batches": batches,
        "res_in": res_in,
        "res_out": res_out,
        "models": model_rows,
        "pipeline_microbenchmarks": {
            "rgbd_preprocess": preprocess_rows,
            "replay_buffer": replay_rows,
        },
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON -> {out_p}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Chrono V4.1 6-Family Non-PPO Model Acceleration Benchmark")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--batches", default="64,256", help="Comma-separated batch sizes")
    ap.add_argument("--res-in", type=int, default=128, help="Rendered camera resolution")
    ap.add_argument("--res-out", type=int, default=64, help="Policy input resolution")
    ap.add_argument("--iters", type=int, default=40, help="Timed iterations per benchmark")
    ap.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    ap.add_argument("--compile", action="store_true", help="Also wrap with torch.compile")
    ap.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture")
    ap.add_argument("--out", "--out-json", dest="out", default="", help="Output JSON path")
    args = ap.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
