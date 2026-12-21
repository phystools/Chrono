#!/usr/bin/env python3
"""Chrono V4 Batched GPU Render2Sim2Real & Non-PPO Embodied-AI Runtime Benchmark.

Colab-ready CLI benchmark sweeping:
  - Batch sizes `B` (default `64,256,512,1024`)
  - Multi-camera counts `n_cams` (default `1,2`)
  - Image resolutions (default `64x64` and `128x128`)
  - Rigid-only scene (16 articulated/primitive geoms) vs Rigid + 512-triangle soft mesh

Measures wall time, rendered frames/sec (`B * C * iters / dt`), megapixels/sec,
ms/batch-frame, plus Non-PPO runtime control overhead (`ActionChunkingWrapper`,
`DiffusionPolicyAdapter`, `VLAAdapter`, `ChronoReplayBuffer`), and writes structured JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chrono import (  # noqa: E402
    ActionChunkingWrapper,
    CameraSpec,
    ChronoRendererGPU,
    ChronoReplayBuffer,
    ClothMaterial,
    DiffusionPolicyAdapter,
    GeomVisualSpec,
    MeshMaterialSpec,
    VLAAdapter,
    VisualDRConfig,
    make_cloth_grid,
    pack_geoms_for_render,
)


def _build_scene_geoms(B: int) -> np.ndarray:
    """Build a realistic 16-geom manipulation/locomotion scene (spheres, boxes, capsules, cylinders)."""
    specs = [
        # Robot torso + limbs (capsules & boxes)
        GeomVisualSpec("box", (0.0, 0.0, 0.42), (1, 0, 0, 0), (0.18, 0.11, 0.06), (0.22, 0.56, 0.88), 0.35, 0.25, 1),
        GeomVisualSpec("capsule", (0.18, 0.12, 0.24), (1, 0, 0, 0), (0.03, 0.14, 0.0), (0.30, 0.62, 0.90), 0.40, 0.20, 2),
        GeomVisualSpec("capsule", (0.18, -0.12, 0.24), (1, 0, 0, 0), (0.03, 0.14, 0.0), (0.30, 0.62, 0.90), 0.40, 0.20, 3),
        GeomVisualSpec("capsule", (-0.18, 0.12, 0.24), (1, 0, 0, 0), (0.03, 0.14, 0.0), (0.30, 0.62, 0.90), 0.40, 0.20, 4),
        GeomVisualSpec("capsule", (-0.18, -0.12, 0.24), (1, 0, 0, 0), (0.03, 0.14, 0.0), (0.30, 0.62, 0.90), 0.40, 0.20, 5),
        # Colored manipulation targets & obstacles
        GeomVisualSpec("sphere", (0.55, 0.25, 0.12), (1, 0, 0, 0), (0.12, 0.0, 0.0), (0.15, 0.85, 0.85), 0.25, 0.10, 6),
        GeomVisualSpec("box", (0.50, -0.30, 0.10), (0.9239, 0.0, 0.0, 0.3827), (0.10, 0.10, 0.10), (0.92, 0.72, 0.16), 0.35, 0.15, 7),
        GeomVisualSpec("cylinder", (0.85, 0.05, 0.16), (1, 0, 0, 0), (0.09, 0.16, 0.0), (0.86, 0.28, 0.34), 0.45, 0.10, 8),
        GeomVisualSpec("sphere", (-0.55, 0.35, 0.14), (1, 0, 0, 0), (0.14, 0.0, 0.0), (0.34, 0.82, 0.40), 0.30, 0.05, 9),
        GeomVisualSpec("box", (-0.60, -0.35, 0.15), (1, 0, 0, 0), (0.14, 0.12, 0.15), (0.65, 0.44, 0.88), 0.50, 0.05, 10),
        GeomVisualSpec("cylinder", (0.25, 0.65, 0.12), (1, 0, 0, 0), (0.08, 0.12, 0.0), (0.90, 0.48, 0.20), 0.40, 0.20, 11),
        GeomVisualSpec("sphere", (-0.15, -0.65, 0.11), (1, 0, 0, 0), (0.11, 0.0, 0.0), (0.80, 0.80, 0.24), 0.30, 0.15, 12),
        GeomVisualSpec("box", (0.95, -0.55, 0.20), (1, 0, 0, 0), (0.12, 0.12, 0.20), (0.55, 0.60, 0.68), 0.65, 0.05, 13),
        GeomVisualSpec("capsule", (-0.80, 0.05, 0.22), (0.866, 0.5, 0.0, 0.0), (0.06, 0.15, 0.0), (0.24, 0.66, 0.72), 0.40, 0.10, 14),
        GeomVisualSpec("sphere", (0.35, -0.75, 0.09), (1, 0, 0, 0), (0.09, 0.0, 0.0), (0.92, 0.36, 0.68), 0.25, 0.20, 15),
        GeomVisualSpec("box", (0.0, 0.90, 0.18), (1, 0, 0, 0), (0.35, 0.06, 0.18), (0.62, 0.58, 0.54), 0.75, 0.0, 16),
    ]
    geoms = pack_geoms_for_render(specs, B=B)
    # Perturb positions slightly across environments for realistic divergence
    rng = np.random.default_rng(123)
    geoms[:, 5:12, 1:3] += rng.uniform(-0.08, 0.08, size=(B, 7, 2)).astype(np.float32)
    return np.ascontiguousarray(geoms, dtype=np.float32)


def _build_512_tri_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Return `(verts[289, 3], tris[512, 3])` from a 16x16 deformable cloth/gel patch."""
    mat = ClothMaterial(area_density=0.25, stretch_stiffness=1.0e4, bend_stiffness=5.0e-3)
    cloth = make_cloth_grid(width=0.55, height=0.55, nx=16, ny=16, origin=(0.05, -0.25, 0.32), plane="xy", material=mat)
    assert cloth.n_tris == 512, f"Expected 512 tris, got {cloth.n_tris}"
    # Add gentle wave deformation
    v = cloth.rest_pos.copy()
    v[:, 2] += 0.05 * np.sin(6.0 * v[:, 0]) * np.cos(6.0 * v[:, 1])
    return v.astype(np.float32), cloth.tris.astype(np.int32)


def bench_gpu_render(
    batches: list[int],
    cams_list: list[int],
    resolutions: list[int],
    *,
    backend: str,
    iters: int,
    warmup: int,
    include_readback: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    mesh_v_single, mesh_tris = _build_512_tri_mesh()
    mesh_mat = MeshMaterialSpec(albedo=(0.88, 0.24, 0.66), roughness=0.35, metallic=0.05, seg_id=50, double_sided=True)
    dr_cfg = VisualDRConfig.sim2real_default()

    for res in resolutions:
        W = H = int(res)
        cam_main = CameraSpec.look_at((1.65, -1.35, 1.15), (0.10, 0.0, 0.22), fov_y_deg=58.0, width=W, height=H)
        cam_wrist = CameraSpec.look_at((-1.20, 1.25, 0.95), (0.20, 0.0, 0.20), fov_y_deg=62.0, width=W, height=H)
        for n_cams in cams_list:
            cams = [cam_main] if n_cams == 1 else [cam_main, cam_wrist]
            for B in batches:
                geoms = _build_scene_geoms(B)
                dr_batch = dr_cfg.sample_batch(B, rng=42)
                for enable_mesh in (False, True):
                    mode_tag = "rigid+mesh512" if enable_mesh else "rigid_only"
                    max_v = int(mesh_v_single.shape[0]) if enable_mesh else 0
                    max_t = int(mesh_tris.shape[0]) if enable_mesh else 0
                    with ChronoRendererGPU(
                        B=B,
                        n_cams=n_cams,
                        width=W,
                        height=H,
                        max_geoms=int(geoms.shape[1]),
                        max_verts=max_v,
                        max_tris=max_t,
                        backend=backend,
                    ) as ren:
                        ren.set_cameras(cams)
                        ren.set_visual_dr(dr_batch)
                        ren.set_geoms(geoms)
                        if enable_mesh:
                            ren.set_mesh(mesh_v_single, mesh_tris, mesh_mat)

                        # Warmup
                        for i in range(warmup):
                            ren.render(frame_seed=i, enable_mesh=enable_mesh, enable_post=True)
                        # Sync via small readback before timing
                        _ = ren.read_rgb_u8()

                        t0 = time.perf_counter()
                        for i in range(iters):
                            ren.render(frame_seed=1000 + i, enable_mesh=enable_mesh, enable_post=True)
                            if include_readback:
                                _ = ren.read_rgb_u8()
                        # Final readback guarantees GPU stream completion
                        rgb = ren.read_rgb_u8()
                        dt_s = max(1e-9, time.perf_counter() - t0)
                        depth = ren.read_depth_f32()
                        ptrs = ren.get_device_ptrs()

                        total_frames = B * n_cams * iters
                        fps = total_frames / dt_s
                        mpix_s = (total_frames * W * H) / (dt_s * 1e6)
                        ms_per_batch = (dt_s * 1e3) / iters
                        finite_depth = bool(np.all(np.isfinite(depth)))
                        nonempty_rgb = bool(int(np.max(rgb)) > 0)

                        row = {
                            "mode": mode_tag,
                            "backend": ren.backend_name,
                            "B": B,
                            "n_cams": n_cams,
                            "width": W,
                            "height": H,
                            "n_geoms": int(geoms.shape[1]),
                            "n_tris": int(mesh_tris.shape[0]) if enable_mesh else 0,
                            "iters": iters,
                            "include_readback": include_readback,
                            "wall_time_s": dt_s,
                            "ms_per_batch": ms_per_batch,
                            "frames_per_s": fps,
                            "megapixels_per_s": mpix_s,
                            "finite_depth": finite_depth,
                            "nonempty_rgb": nonempty_rgb,
                            "device_ptrs_valid": all(v != 0 for v in ptrs.values()),
                        }
                        rows.append(row)
                        print(
                            f"[RENDER {mode_tag:13s}] B={B:4d} C={n_cams} {W:3d}x{H:<3d} | "
                            f"{ms_per_batch:7.3f} ms/batch | {fps:10.1f} FPS | {mpix_s:8.2f} MPix/s | "
                            f"finite={finite_depth}"
                        )
    return rows


def bench_non_ppo_runtime(B: int = 64, steps: int = 50) -> dict[str, Any]:
    """Measure CPU/Python control overhead of Non-PPO adapters (`ActionChunking`, `Diffusion`, `VLA`, `ReplayBuffer`)."""
    H_chunk, A_dim, D_prop = 8, 6, 14
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 255, size=(B, 1, 64, 64, 3), dtype=np.uint8)
    proprio = rng.standard_normal((B, D_prop)).astype(np.float32)
    obs = {"rgb": rgb, "proprio": proprio, "instruction": ["pick red cube"] * B}

    # 1. DiffusionPolicyAdapter (Rectified Flow, 10-step Euler + convex temporal ensemble)
    w_proj = rng.standard_normal((D_prop, H_chunk * A_dim)).astype(np.float32) * 0.05

    def _rf_vel(x: np.ndarray, t: np.ndarray, cond: dict[str, Any]) -> np.ndarray:
        tgt = np.tanh(cond["proprio"] @ w_proj).reshape((B, H_chunk, A_dim))
        return tgt - x

    rf_pol = DiffusionPolicyAdapter(
        _rf_vel,
        chunk_horizon=H_chunk,
        action_dim=A_dim,
        mode="rectified_flow",
        n_steps=10,
        solver="euler",
        exec_steps=1,
        temporal_ensemble=True,
        exp_weight_k=0.05,
    )
    rf_pol.reset(B)
    t0 = time.perf_counter()
    for _ in range(steps):
        a = rf_pol.act(obs)
    rf_s = max(1e-9, time.perf_counter() - t0)

    # 2. VLAAdapter (resize 64->64 + normalize + tokenize + quantile unnorm + chunking)
    vla_pol = VLAAdapter(
        lambda p: np.tanh(p["proprio"] @ w_proj).reshape((B, H_chunk, A_dim)),
        action_dim=A_dim,
        image_size=(64, 64),
        tokenizer="simple",
        chunk_horizon=H_chunk,
        exec_steps=2,
        temporal_ensemble=True,
    )
    vla_pol.reset(B)
    t0 = time.perf_counter()
    for _ in range(steps):
        _ = vla_pol.act(obs)
    vla_s = max(1e-9, time.perf_counter() - t0)

    # 3. ChronoReplayBuffer insert + sequence sample
    buf = ChronoReplayBuffer(capacity=B * 64, proprio_dim=D_prop, action_dim=A_dim, num_envs=B)
    rew = np.ones((B,), dtype=np.float32)
    done = np.zeros((B,), dtype=bool)
    t0 = time.perf_counter()
    for _ in range(32):
        buf.add_batch(proprio, a, rew, done, instructions="pick red cube")
    seq = buf.sample_sequences(batch_size=32, seq_len=8, rng=0)
    buf_s = max(1e-9, time.perf_counter() - t0)

    res = {
        "B": B,
        "steps": steps,
        "rectified_flow_10step_env_steps_per_s": float(B * steps) / rf_s,
        "vla_adapter_env_steps_per_s": float(B * steps) / vla_s,
        "replay_buffer_insert_and_sample_ms": buf_s * 1e3,
        "replay_seq_shape": list(seq["action"].shape),
    }
    print(
        f"[NON-PPO] B={B} | RF-10step={res['rectified_flow_10step_env_steps_per_s']:.1f} env-steps/s | "
        f"VLA-adapter={res['vla_adapter_env_steps_per_s']:.1f} env-steps/s | "
        f"ReplayBuf={res['replay_buffer_insert_and_sample_ms']:.2f} ms"
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Chrono V4 Render2Sim2Real & Non-PPO Runtime Benchmark")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    ap.add_argument("--batches", default="64,256,512,1024", help="Comma-separated batch sizes")
    ap.add_argument("--cams", default="1,2", help="Comma-separated camera counts")
    ap.add_argument("--resolutions", default="64,128", help="Comma-separated square image sizes")
    ap.add_argument("--iters", type=int, default=30, help="Timed render iterations per config")
    ap.add_argument("--warmup", type=int, default=5, help="Warmup iterations per config")
    ap.add_argument("--include-readback", action="store_true", help="Include host RGB readback in inner loop")
    ap.add_argument("--out", "--out-json", dest="out", default="", help="Output JSON path")
    args = ap.parse_args()

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    cams_list = [int(x) for x in args.cams.split(",") if x.strip()]
    resolutions = [int(x) for x in args.resolutions.split(",") if x.strip()]

    print(
        f"=== Chrono V4 Render2Sim2Real Benchmark "
        f"(backend={args.backend}, B={batches}, cams={cams_list}, res={resolutions}) ==="
    )
    render_rows = bench_gpu_render(
        batches,
        cams_list,
        resolutions,
        backend=args.backend,
        iters=args.iters,
        warmup=args.warmup,
        include_readback=args.include_readback,
    )
    non_ppo = bench_non_ppo_runtime(B=min(64, max(batches)), steps=40)

    payload = {
        "benchmark": "chrono_v4_render_and_vla",
        "backend": args.backend,
        "render": render_rows,
        "non_ppo_runtime": non_ppo,
    }
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON -> {p}")


if __name__ == "__main__":
    main()
