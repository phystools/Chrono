#!/usr/bin/env python3
"""Chrono V3 Batched GPU Soft-Body & Cloth Roofline Benchmark (CUDA / ROCm / Metal).

Benchmarks batched multi-environment throughput for:
  1. Coupled 2x2 Stable Neo-Hookean XPBD Tetrahedral Soft Bodies (`ChronoSoftBodyGPU`)
  2. ISA-Aerodynamic XPBD Dihedral Cloth (`ChronoClothGPU`)

Outputs structured JSON + human-readable Markdown table (env-steps/s, vertex-steps/s,
element-steps/s, and ms/step) with CUDA/HIP Graph capture enabled.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chrono import (  # noqa: E402
    AtmosphereConfig,
    ChronoClothGPU,
    ChronoSoftBodyGPU,
    ClothMaterial,
    RigidPrimitive,
    SoftBodyMaterial,
    make_cloth_grid,
    make_tet_box,
)


def bench_soft_body(
    batches: list[int],
    *,
    backend: str,
    divs: tuple[int, int, int],
    steps: int,
    warmup: int,
    substeps: int,
    iters: int,
) -> list[dict]:
    mat = SoftBodyMaterial(
        youngs_modulus=3.0e4,
        poissons_ratio=0.35,
        density=1050.0,
        rayleigh_damping=0.005,
    )
    model = make_tet_box(size=(0.20, 0.20, 0.20), divs=divs, center=(0.0, 0.0, 0.16), material=mat)
    rows: list[dict] = []
    for B in batches:
        sim = ChronoSoftBodyGPU(model, B=B, backend=backend, gravity=(0.0, 0.0, -9.81), floor_z=0.0)
        try:
            sim.step(warmup, dt=0.01, substeps=substeps, iters=iters, sync=True)
            t0 = time.perf_counter()
            sim.step(steps, dt=0.01, substeps=substeps, iters=iters, sync=True)
            dt_s = time.perf_counter() - t0
            st = sim.get_state()
            finite = bool(np.all(np.isfinite(st["pos"])))
            env_sps = (B * steps) / dt_s
            vert_sps = env_sps * model.n_verts
            tet_sps = env_sps * model.n_tets
            row = {
                "kind": "soft_body",
                "backend": sim.backend_name,
                "device": sim.device_name,
                "B": B,
                "n_verts": model.n_verts,
                "n_tets": model.n_tets,
                "n_colors": model.n_colors,
                "substeps": substeps,
                "iters": iters,
                "steps": steps,
                "ms_per_step": 1e3 * dt_s / steps,
                "env_steps_per_s": env_sps,
                "vert_steps_per_s": vert_sps,
                "tet_steps_per_s": tet_sps,
                "finite": finite,
            }
            rows.append(row)
            print(
                f"[SOFT ] B={B:5d} | V={model.n_verts:3d} T={model.n_tets:3d} ({model.n_colors:2d}c) | "
                f"{row['ms_per_step']:6.3f} ms/step | {env_sps/1e6:6.3f}M env-steps/s | "
                f"{vert_sps/1e6:7.2f}M vert-steps/s | {tet_sps/1e6:7.2f}M tet-steps/s | finite={finite}"
            )
        finally:
            sim.close()
    return rows


def bench_cloth(
    batches: list[int],
    *,
    backend: str,
    nx: int,
    ny: int,
    steps: int,
    warmup: int,
    substeps: int,
    iters: int,
) -> list[dict]:
    mat = ClothMaterial(area_density=0.25, stretch_stiffness=2.0e4, bend_stiffness=5.0e-3, thickness=0.008)
    model = make_cloth_grid(width=0.6, height=0.6, nx=nx, ny=ny, origin=(-0.3, -0.3, 0.50), plane="xy", material=mat)
    sphere = RigidPrimitive(kind="sphere", pos=np.array([0.0, 0.0, 0.25]), size=np.array([0.16, 0.0, 0.0]), mass=0.0)
    atmo = AtmosphereConfig(enabled=True, elevation_m=0.0, wind_vel=(2.0, 0.0, 0.0))
    rows: list[dict] = []
    for B in batches:
        sim = ChronoClothGPU(
            model,
            B=B,
            backend=backend,
            gravity=(0.0, 0.0, -9.81),
            floor_z=0.0,
            atmosphere=atmo,
            enable_self_collision=False,
            max_rigids=1,
        )
        try:
            sim.set_rigids([sphere])
            sim.step(warmup, dt=0.01, substeps=substeps, iters=iters, update_dynamic_primitives=False, sync=True)
            t0 = time.perf_counter()
            sim.step(steps, dt=0.01, substeps=substeps, iters=iters, update_dynamic_primitives=False, sync=True)
            dt_s = time.perf_counter() - t0
            st = sim.get_state()
            finite = bool(np.all(np.isfinite(st["pos"])))
            env_sps = (B * steps) / dt_s
            vert_sps = env_sps * model.n_verts
            tri_sps = env_sps * model.n_tris
            row = {
                "kind": "cloth",
                "backend": sim.backend_name,
                "device": sim.device_name,
                "B": B,
                "n_verts": model.n_verts,
                "n_tris": model.n_tris,
                "n_edges": model.n_edges,
                "n_bends": model.n_bends,
                "substeps": substeps,
                "iters": iters,
                "steps": steps,
                "ms_per_step": 1e3 * dt_s / steps,
                "env_steps_per_s": env_sps,
                "vert_steps_per_s": vert_sps,
                "tri_steps_per_s": tri_sps,
                "finite": finite,
            }
            rows.append(row)
            print(
                f"[CLOTH] B={B:5d} | V={model.n_verts:3d} Tr={model.n_tris:3d} E={model.n_edges:3d} | "
                f"{row['ms_per_step']:6.3f} ms/step | {env_sps/1e6:6.3f}M env-steps/s | "
                f"{vert_sps/1e6:7.2f}M vert-steps/s | {tri_sps/1e6:7.2f}M tri-steps/s | finite={finite}"
            )
        finally:
            sim.close()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Chrono V3 Batched GPU Soft-Body & Cloth Benchmark")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    ap.add_argument("--batches", default="64,512,2048,4096", help="Comma-separated batch sizes")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--soft-divs", default="3,3,3", help="Hex divisions nx,ny,nz (3,3,3 = 64 verts / 135 tets)")
    ap.add_argument("--cloth-grid", default="10,10", help="Cloth grid nx,ny (10,10 = 121 verts / 200 tris)")
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--out-json", default="", help="Optional output JSON path")
    args = ap.parse_args()

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    divs = tuple(int(x) for x in args.soft_divs.split(","))
    nx, ny = (int(x) for x in args.cloth_grid.split(","))

    print(f"=== Chrono V3 GPU Soft-Body & Cloth Benchmark (backend={args.backend}, batches={batches}) ===")
    soft_rows = bench_soft_body(
        batches,
        backend=args.backend,
        divs=(divs[0], divs[1], divs[2]),
        steps=args.steps,
        warmup=args.warmup,
        substeps=args.substeps,
        iters=args.iters,
    )
    cloth_rows = bench_cloth(
        batches,
        backend=args.backend,
        nx=nx,
        ny=ny,
        steps=args.steps,
        warmup=args.warmup,
        substeps=args.substeps,
        iters=args.iters,
    )
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"soft_body": soft_rows, "cloth": cloth_rows}, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON -> {p}")


if __name__ == "__main__":
    main()
