#!/usr/bin/env python3
"""Reproducible Chrono v1.0 Hardware Roofline Physics Benchmark Suite.

Usage:
  python benchmarks/run_roofline_suite.py --backend auto --out benchmarks/roofline_out.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


QUADRUPED_XML = """<mujoco model="chrono_quadruped">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="1.0 0.005 0.0001"/>
    <body name="trunk" pos="0 0 0.42">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="6.0" diaginertia="0.08 0.12 0.14"/>
      <geom name="trunk_box" type="box" size="0.18 0.10 0.06"/>
      <body name="fl_hip" pos="0.18 0.10 0"><inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="fl_hip_j" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="0.5" armature="0.01"/>
        <body name="fl_thigh" pos="0 0.05 0"><inertial pos="0 0 -0.1" mass="0.8" diaginertia="0.005 0.005 0.002"/>
          <joint name="fl_thigh_j" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.5" armature="0.01"/>
          <geom name="fl_t_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.025"/>
          <body name="fl_calf" pos="0 0 -0.20"><inertial pos="0 0 -0.1" mass="0.4" diaginertia="0.003 0.003 0.001"/>
            <joint name="fl_calf_j" type="hinge" axis="0 1 0" range="-2.5 -0.3" damping="0.3" armature="0.01"/>
            <geom name="fl_c_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.02"/>
            <geom name="fl_foot" type="sphere" pos="0 0 -0.20" size="0.025"/>
          </body></body></body>
      <body name="fr_hip" pos="0.18 -0.10 0"><inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="fr_hip_j" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="0.5" armature="0.01"/>
        <body name="fr_thigh" pos="0 -0.05 0"><inertial pos="0 0 -0.1" mass="0.8" diaginertia="0.005 0.005 0.002"/>
          <joint name="fr_thigh_j" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.5" armature="0.01"/>
          <geom name="fr_t_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.025"/>
          <body name="fr_calf" pos="0 0 -0.20"><inertial pos="0 0 -0.1" mass="0.4" diaginertia="0.003 0.003 0.001"/>
            <joint name="fr_calf_j" type="hinge" axis="0 1 0" range="-2.5 -0.3" damping="0.3" armature="0.01"/>
            <geom name="fr_c_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.02"/>
            <geom name="fr_foot" type="sphere" pos="0 0 -0.20" size="0.025"/>
          </body></body></body>
      <body name="rl_hip" pos="-0.18 0.10 0"><inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="rl_hip_j" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="0.5" armature="0.01"/>
        <body name="rl_thigh" pos="0 0.05 0"><inertial pos="0 0 -0.1" mass="0.8" diaginertia="0.005 0.005 0.002"/>
          <joint name="rl_thigh_j" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.5" armature="0.01"/>
          <geom name="rl_t_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.025"/>
          <body name="rl_calf" pos="0 0 -0.20"><inertial pos="0 0 -0.1" mass="0.4" diaginertia="0.003 0.003 0.001"/>
            <joint name="rl_calf_j" type="hinge" axis="0 1 0" range="-2.5 -0.3" damping="0.3" armature="0.01"/>
            <geom name="rl_c_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.02"/>
            <geom name="rl_foot" type="sphere" pos="0 0 -0.20" size="0.025"/>
          </body></body></body>
      <body name="rr_hip" pos="-0.18 -0.10 0"><inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="rr_hip_j" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="0.5" armature="0.01"/>
        <body name="rr_thigh" pos="0 -0.05 0"><inertial pos="0 0 -0.1" mass="0.8" diaginertia="0.005 0.005 0.002"/>
          <joint name="rr_thigh_j" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.5" armature="0.01"/>
          <geom name="rr_t_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.025"/>
          <body name="rr_calf" pos="0 0 -0.20"><inertial pos="0 0 -0.1" mass="0.4" diaginertia="0.003 0.003 0.001"/>
            <joint name="rr_calf_j" type="hinge" axis="0 1 0" range="-2.5 -0.3" damping="0.3" armature="0.01"/>
            <geom name="rr_c_g" type="capsule" fromto="0 0 0 0 0 -0.20" size="0.02"/>
            <geom name="rr_foot" type="sphere" pos="0 0 -0.20" size="0.025"/>
          </body></body></body>
    </body>
  </worldbody>
  <actuator>
    <position name="a0" joint="fl_hip_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a1" joint="fl_thigh_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a2" joint="fl_calf_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a3" joint="fr_hip_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a4" joint="fr_thigh_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a5" joint="fr_calf_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a6" joint="rl_hip_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a7" joint="rl_thigh_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a8" joint="rl_calf_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a9" joint="rr_hip_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a10" joint="rr_thigh_j" kp="40" kv="2" forcerange="-30 30"/>
    <position name="a11" joint="rr_calf_j" kp="40" kv="2" forcerange="-30 30"/>
  </actuator>
</mujoco>
"""


def bench_chrono_raw(mj_model, backend: str, batch_sizes: list[int], steps: int = 100, decim: int = 5, pg_iters: int = 16, physics_config=None) -> list[dict[str, Any]]:
    from chrono import ChronoPhysics, extract_mujoco_model

    hm = extract_mujoco_model(mj_model)
    q0 = mj_model.qpos0.astype(np.float32).copy()
    v0 = np.zeros((hm.nv,), dtype=np.float32)
    u0 = np.zeros((max(hm.nu, 1),), dtype=np.float32)
    out = []
    for B in batch_sizes:
        sim = ChronoPhysics(hm, B=B, backend=backend, physics_config=physics_config)
        try:
            sim.set_state(np.broadcast_to(q0, (B, hm.nq)).copy(), np.broadcast_to(v0, (B, hm.nv)).copy(), np.broadcast_to(u0, (B, max(hm.nu, 1))).copy())
            sim.step(10, decimation=decim, pg_iters=pg_iters, sync=True)
            t0 = time.perf_counter()
            sim.step(steps, decimation=decim, pg_iters=pg_iters, sync=True)
            dt = time.perf_counter() - t0
            st = sim.get_state()
            out.append({
                "B": B,
                "env_sps": round((B * steps) / dt, 1),
                "substep_sps": round((B * steps * decim) / dt, 1),
                "wall_ms": round(dt * 1000.0, 2),
                "mean_ncon": round(float(np.mean(st["ncon"])), 2),
                "device": sim.device_name,
            })
        finally:
            sim.close()
    return out


def main() -> None:
    from chrono.physics_config import add_physics_mode_args, physics_config_from_args
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    ap.add_argument("--batch-sizes", default="128,512,1024,2048,4096,8192")
    ap.add_argument("--out", default="benchmarks/roofline_out.json")
    add_physics_mode_args(ap)
    args = ap.parse_args()
    pcfg = physics_config_from_args(args)

    import mujoco
    bs = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    mj_quad = mujoco.MjModel.from_xml_string(QUADRUPED_XML)
    res = {
        "physics_mode": pcfg.mode,
        "air_density": pcfg.atmosphere.air_density,
        "elevation_m": pcfg.atmosphere.elevation_m,
        "wind_vel": list(pcfg.atmosphere.wind_vel),
        "quadruped_13b_18dof": bench_chrono_raw(mj_quad, args.backend, bs, physics_config=pcfg),
    }
    for r in res["quadruped_13b_18dof"]:
        print(f"Quadruped B={r['B']:5d}: {r['env_sps']:10,.0f} env-steps/s | {r['substep_sps']:11,.0f} substeps/s | {r['device']}")
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
