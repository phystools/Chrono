#!/usr/bin/env python3
"""Chrono v2.0.0 Many-Contact Stress Test (Accuracy vs. MuJoCo 4.1 + Roofline Scaling).

Tests all 4 Delassus SPG tiers + HS_MAX_CON=32 overflow on GPU:
  1. Controlled Fixed-NB (13-body Quadruped) Contact Sweep:
       nc = 4 (reg5), 8 (reg10), 16 (reg21), 24 (reg32), 32 (reg32 ceiling), 44 (>HS_MAX_CON overflow)
     Keeps NB=13 constant so ABA cost is invariant and isolates narrowphase + Delassus SPG scaling & accuracy.
  2. Large Articulated Multi-Limb Robots (many distinct articulated bodies in simultaneous contact):
       - 25-body / 30-DoF 8-leg (16 contacts, reg21)
       - 33-body / 38-DoF 12-leg (24 contacts, reg32)
       - 41-body / 46-DoF 16-leg (32 contacts, reg32 ceiling)
       - 49-body / 54-DoF 20-leg (40 contacts -> overflow > 32)
  3. Dynamic Impact + Active Sliding Parity vs CPU MuJoCo 4.1 (`pg_iters=16` and `pg_iters=32`):
       Measures root_pos_err (mm), z_err (mm), max_qpos_err (rad), max_pen (mm), chrono_ncon vs mj_ncon, stability.
  4. Per-Kernel Roofline Profiling (`CHRONO_PROFILE=1`) & Batched Throughput (Graph ON, --light & --accurate).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import mujoco

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chrono import ChronoPhysics, PhysicsConfig, extract_mujoco_model


def make_fixed_nb_contact_quadruped_xml(pads_per_foot: int) -> str:
    """13-body / 18-DoF quadruped with `pads_per_foot` distinct contact spheres per foot (total 4 * pads_per_foot contacts)."""
    legs = [
        ("fl",  0.18,  0.10,  0.05),
        ("fr",  0.18, -0.10, -0.05),
        ("rl", -0.18,  0.10,  0.05),
        ("rr", -0.18, -0.10, -0.05),
    ]
    bodies_xml = []
    acts_xml = []
    ai = 0
    for name, hx, hy, ty in legs:
        pad_geoms = []
        if pads_per_foot == 1:
            pad_geoms.append(f'<geom name="{name}_p0" type="sphere" pos="0 0 -0.20" size="0.025"/>')
        else:
            r_ring = 0.045 if pads_per_foot <= 4 else 0.065
            for k in range(pads_per_foot):
                ang = 2.0 * np.pi * k / pads_per_foot
                px = r_ring * np.cos(ang)
                py = r_ring * np.sin(ang)
                pad_geoms.append(f'<geom name="{name}_p{k}" type="sphere" pos="{px:.4f} {py:.4f} -0.20" size="0.025"/>')
        pad_str = "\n            ".join(pad_geoms)
        bodies_xml.append(f"""      <body name="{name}_hip" pos="{hx:.3f} {hy:.3f} 0">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="{name}_hip_j" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="0.5" armature="0.01"/>
        <body name="{name}_thigh" pos="0 {ty:.3f} 0">
          <inertial pos="0 0 -0.1" mass="0.8" diaginertia="0.005 0.005 0.002"/>
          <joint name="{name}_thigh_j" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.5" armature="0.01"/>
          <geom name="{name}_t_g" type="capsule" fromto="0 0 0 0 0 -0.16" size="0.022"/>
          <body name="{name}_calf" pos="0 0 -0.20">
            <inertial pos="0 0 -0.1" mass="0.4" diaginertia="0.003 0.003 0.001"/>
            <joint name="{name}_calf_j" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.3" armature="0.01"/>
            <geom name="{name}_c_g" type="capsule" fromto="0 0 0 0 0 -0.16" size="0.018"/>
            {pad_str}
          </body>
        </body>
      </body>""")
        acts_xml.append(f'    <position name="a{ai}" joint="{name}_hip_j" kp="40" kv="2" forcerange="-30 30"/>'); ai += 1
        acts_xml.append(f'    <position name="a{ai}" joint="{name}_thigh_j" kp="40" kv="2" forcerange="-30 30"/>'); ai += 1
        acts_xml.append(f'    <position name="a{ai}" joint="{name}_calf_j" kp="40" kv="2" forcerange="-30 30"/>'); ai += 1

    return f"""<mujoco model="quad_pads_{pads_per_foot * 4}">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="10 10 0.1" friction="1.0 0.005 0.0001"/>
    <body name="trunk" pos="0 0 0.44">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="6.0" diaginertia="0.08 0.12 0.14"/>
      <geom name="trunk_box" type="box" size="0.18 0.10 0.06"/>
{chr(10).join(bodies_xml)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(acts_xml)}
  </actuator>
</mujoco>"""


def make_articulated_multileg_xml(n_legs: int, pads_per_leg: int = 2) -> str:
    """Articulated multi-leg robot with `n_legs` independent 2-DoF legs (total NB = 1 + 2*n_legs, ncon = n_legs*pads_per_leg)."""
    n_pairs = n_legs // 2
    half_len = max(0.25, 0.10 * n_pairs)
    bodies_xml = []
    acts_xml = []
    ai = 0
    for i in range(n_pairs):
        lx = -half_len + (2.0 * half_len) * (i / max(n_pairs - 1, 1)) if n_pairs > 1 else 0.0
        for sname, sgn in (("l", 1.0), ("r", -1.0)):
            lname = f"leg{i}_{sname}"
            pads = []
            if pads_per_leg == 1:
                pads.append(f'<geom name="{lname}_p0" type="sphere" pos="0 0 -0.18" size="0.022"/>')
            else:
                for k in range(pads_per_leg):
                    dx = -0.025 + 0.05 * (k / max(pads_per_leg - 1, 1))
                    pads.append(f'<geom name="{lname}_p{k}" type="sphere" pos="{dx:.4f} 0 -0.18" size="0.022"/>')
            pad_str = "\n          ".join(pads)
            bodies_xml.append(f"""      <body name="{lname}_u" pos="{lx:.3f} {sgn * 0.12:.3f} 0">
        <inertial pos="0 {sgn * 0.05:.3f} -0.06" mass="0.35" diaginertia="0.002 0.002 0.001"/>
        <joint name="{lname}_j0" type="hinge" axis="0 1 0" range="-1.2 1.2" damping="0.4" armature="0.01"/>
        <geom name="{lname}_ug" type="capsule" fromto="0 0 0 0 {sgn * 0.08:.3f} -0.12" size="0.016"/>
        <body name="{lname}_d" pos="0 {sgn * 0.08:.3f} -0.12">
          <inertial pos="0 0 -0.09" mass="0.25" diaginertia="0.0015 0.0015 0.0008"/>
          <joint name="{lname}_j1" type="hinge" axis="1 0 0" range="-1.2 1.2" damping="0.3" armature="0.01"/>
          <geom name="{lname}_dg" type="capsule" fromto="0 0 0 0 0 -0.15" size="0.014"/>
          {pad_str}
        </body>
      </body>""")
            acts_xml.append(f'    <position name="a{ai}" joint="{lname}_j0" kp="30" kv="1.5" forcerange="-20 20"/>'); ai += 1
            acts_xml.append(f'    <position name="a{ai}" joint="{lname}_j1" kp="30" kv="1.5" forcerange="-20 20"/>'); ai += 1

    return f"""<mujoco model="multileg_{n_legs}x{pads_per_leg}">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="12 12 0.1" friction="1.0 0.005 0.0001"/>
    <body name="trunk" pos="0 0 0.34">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{4.0 + 0.3 * n_legs:.2f}" diaginertia="0.12 0.25 0.30"/>
      <geom name="trunk_box" type="box" size="{half_len + 0.06:.3f} 0.10 0.05"/>
{chr(10).join(bodies_xml)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(acts_xml)}
  </actuator>
</mujoco>"""


def check_accuracy(xml: str, label: str, backend: str = "auto", pg_iters_list=(16, 32), steps: int = 40, dynamic_ctrl: bool = True) -> dict:
    mj = mujoco.MjModel.from_xml_string(xml)
    md = extract_mujoco_model(mj)
    jlo = md.jnt_lo[: md.nu]
    jhi = md.jnt_hi[: md.nu]
    out = {"label": label, "nb": md.nb, "nv": md.nv, "nu": md.nu, "n_rob_geom": md.n_rob_geom, "pg_runs": {}}

    for pg in pg_iters_list:
        d = mujoco.MjData(mj)
        sim = ChronoPhysics(md, B=1, backend=backend, mode="light")
        try:
            q0 = mj.qpos0.astype(np.float32).copy()
            v0 = np.zeros((md.nv,), np.float32)
            u_base = np.clip(np.zeros((md.nu,), np.float32), jlo + 0.05, jhi - 0.05)
            q0[7:] = u_base
            d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, u_base
            sim.set_state(q0[None], v0[None], u_base[None])

            snaps = {}
            max_pen_mm = 0.0
            all_finite = True
            for st_i in range(steps):
                if dynamic_ctrl:
                    u_t = u_base + 0.12 * np.sin(0.25 * st_i + np.arange(md.nu, dtype=np.float32) * 0.7)
                    u_t = np.clip(u_t, jlo + 0.02, jhi - 0.02).astype(np.float32)
                else:
                    u_t = u_base
                d.ctrl[:] = u_t
                sim.set_state(None, None, u_t[None])
                for _ in range(5):
                    mujoco.mj_step(mj, d)
                sim.step(1, decimation=5, pg_iters=pg, sync=True)
                st = sim.get_state()
                if not (np.all(np.isfinite(st["qpos"])) and np.all(np.isfinite(st["qvel"]))):
                    all_finite = False
                max_pen_mm = max(max_pen_mm, float(st["max_pen"][0]) * 1000.0)
                if st_i in (0, 9, 24, steps - 1):
                    root_mm = float(np.linalg.norm(st["qpos"][0, :3] - d.qpos[:3]) * 1000.0)
                    dz_mm = abs(float(st["qpos"][0, 2] - d.qpos[2])) * 1000.0
                    dq_rad = float(np.max(np.abs(st["qpos"][0, 7:] - d.qpos[7:]))) if md.nu > 0 else 0.0
                    snaps[f"step_{st_i+1}"] = {
                        "root_err_mm": round(root_mm, 3),
                        "dz_mm": round(dz_mm, 3),
                        "max_dq_rad": round(dq_rad, 5),
                        "chr_ncon": int(st["ncon"][0]),
                        "mj_ncon": int(d.ncon),
                        "chr_z_m": round(float(st["qpos"][0, 2]), 4),
                        "mj_z_m": round(float(d.qpos[2]), 4),
                    }
            out["pg_runs"][str(pg)] = {
                "all_finite": all_finite,
                "max_pen_mm": round(max_pen_mm, 3),
                "snaps": snaps,
            }
        finally:
            sim.close()

    sim_a = ChronoPhysics(md, B=4, backend=backend, mode="accurate")
    try:
        q0 = mj.qpos0.astype(np.float32).copy()
        u_base = np.clip(np.zeros((md.nu,), np.float32), jlo + 0.05, jhi - 0.05)
        q0[7:] = u_base
        sim_a.set_state(np.tile(q0, (4, 1)), np.zeros((4, md.nv), np.float32), np.tile(u_base, (4, 1)))
        sim_a.step(steps, decimation=5, pg_iters=16, sync=True)
        st_a = sim_a.get_state()
        out["accurate_check"] = {
            "all_finite": bool(np.all(np.isfinite(st_a["qpos"])) and np.all(np.isfinite(st_a["qvel"]))),
            "mean_ncon": round(float(np.mean(st_a["ncon"])), 2),
            "max_pen_mm": round(float(np.max(st_a["max_pen"])) * 1000.0, 3),
            "end_z_m": round(float(np.mean(st_a["qpos"][:, 2])), 4),
        }
    finally:
        sim_a.close()
    return out


def bench_throughput_and_profile(
    xml: str, label: str, backend: str = "auto", batches=(8192, 32768), pg_iters: int = 16
) -> dict:
    mj = mujoco.MjModel.from_xml_string(xml)
    md = extract_mujoco_model(mj)
    jlo = md.jnt_lo[: md.nu]
    jhi = md.jnt_hi[: md.nu]
    q0 = mj.qpos0.astype(np.float32).copy()
    u_base = np.clip(np.zeros((md.nu,), np.float32), jlo + 0.05, jhi - 0.05)
    q0[7:] = u_base
    q0[2] -= 0.03

    res = {"label": label, "nb": md.nb, "nv": md.nv, "n_rob_geom": md.n_rob_geom, "runs": {}}
    os.environ["CHRONO_USE_GRAPH"] = "1"
    for mode in ("light", "accurate"):
        res["runs"][mode] = []
        for B in batches:
            cfg = PhysicsConfig.accurate() if mode == "accurate" else PhysicsConfig.light()
            sim = ChronoPhysics(md, B=B, backend=backend, physics_config=cfg)
            try:
                sim.set_state(
                    np.broadcast_to(q0, (B, md.nq)).copy(),
                    np.zeros((B, md.nv), np.float32),
                    np.broadcast_to(u_base, (B, md.nu)).copy(),
                )
                sim.step(10, decimation=5, pg_iters=pg_iters, sync=True)
                n_steps = 40
                t0 = time.perf_counter()
                sim.step(n_steps, decimation=5, pg_iters=pg_iters, sync=True)
                dt = time.perf_counter() - t0
                st = sim.get_state()
                sps = (B * n_steps) / dt
                res["runs"][mode].append({
                    "B": B,
                    "device": sim.device_name,
                    "env_sps": round(sps, 1),
                    "substep_sps": round(sps * 5.0, 1),
                    "wall_ms": round(dt * 1000.0, 2),
                    "mean_ncon": round(float(np.mean(st["ncon"])), 2),
                    "max_pen_mm": round(float(np.max(st["max_pen"])) * 1000.0, 3),
                    "finite": bool(np.all(np.isfinite(st["qpos"]))),
                })
            finally:
                sim.close()

    prof_b = min(8192, max(batches)) if batches else 8192
    prof_code = f"""
import os, sys, numpy as np, mujoco
os.environ['CHRONO_PROFILE'] = '1'
sys.path.insert(0, {str(REPO_ROOT)!r})
from chrono import ChronoPhysics, extract_mujoco_model
xml = {xml!r}
mj = mujoco.MjModel.from_xml_string(xml)
md = extract_mujoco_model(mj)
B = {prof_b}
q0 = mj.qpos0.astype(np.float32).copy()
u_base = np.clip(np.zeros((md.nu,), np.float32), md.jnt_lo[:md.nu] + 0.05, md.jnt_hi[:md.nu] - 0.05)
q0[7:] = u_base; q0[2] -= 0.03
sim = ChronoPhysics(md, B=B, backend={backend!r}, mode='light')
sim.set_state(np.broadcast_to(q0,(B,md.nq)).copy(), np.zeros((B,md.nv),np.float32), np.broadcast_to(u_base,(B,md.nu)).copy())
sim.step(5, decimation=5, pg_iters={pg_iters}, sync=True)
sim.step(20, decimation=5, pg_iters={pg_iters}, sync=True)
sim.close()
"""
    p = subprocess.run([sys.executable, "-c", prof_code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    prof_lines = [ln for ln in p.stdout.splitlines() if "[CHRONO_PROFILE]" in ln]
    res[f"profile_b{prof_b}"] = prof_lines[-1] if prof_lines else p.stdout[-300:]
    res["profile_b8192"] = res[f"profile_b{prof_b}"]
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Chrono v2.0.0 Many-Contact Stress Test Suite")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    ap.add_argument("--batches", default="8192,32768", help="Comma-separated batch sizes")
    ap.add_argument("--out", default="many_contact_stress.json", help="Output JSON path")
    ap.add_argument("--quick", action="store_true", help="Smoke-test 1 case only")
    args = ap.parse_args()

    batches = tuple(int(x.strip()) for x in args.batches.split(",") if x.strip())
    print("=== Chrono v2.0.0 Many-Contact Stress Test Suite ===", flush=True)
    gpu_line = "unknown"
    try:
        gpu_line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,power.limit", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        pass
    print("GPU:", gpu_line, flush=True)

    fixed_nb_cases = [
        ("quad13_nc4_reg5",    make_fixed_nb_contact_quadruped_xml(1)),
        ("quad13_nc8_reg10",   make_fixed_nb_contact_quadruped_xml(2)),
        ("quad13_nc16_reg21",  make_fixed_nb_contact_quadruped_xml(4)),
        ("quad13_nc24_reg32",  make_fixed_nb_contact_quadruped_xml(6)),
        ("quad13_nc32_ceil",   make_fixed_nb_contact_quadruped_xml(8)),
        ("quad13_nc44_ovflw",  make_fixed_nb_contact_quadruped_xml(11)),
    ]
    articulated_cases = [
        ("art25b_nc16_reg21",  make_articulated_multileg_xml(8,  pads_per_leg=2)),
        ("art33b_nc24_reg32",  make_articulated_multileg_xml(12, pads_per_leg=2)),
        ("art41b_nc32_ceil",   make_articulated_multileg_xml(16, pads_per_leg=2)),
        ("art49b_nc40_ovflw",  make_articulated_multileg_xml(20, pads_per_leg=2)),
    ]
    if args.quick:
        fixed_nb_cases = fixed_nb_cases[:1]
        articulated_cases = []

    all_out = {"gpu": gpu_line, "batches": list(batches), "fixed_nb": [], "articulated": []}

    print("\n--- PART A: FIXED-NB (13-Body) CONTACT TIER SWEEP (nc = 4 -> 8 -> 16 -> 24 -> 32 -> 44 overflow) ---", flush=True)
    for label, xml in fixed_nb_cases:
        acc = check_accuracy(xml, label, backend=args.backend, pg_iters_list=(16, 32), steps=40, dynamic_ctrl=True)
        perf = bench_throughput_and_profile(xml, label, backend=args.backend, batches=batches, pg_iters=16)
        all_out["fixed_nb"].append({"accuracy": acc, "performance": perf})
        s16 = acc["pg_runs"]["16"]["snaps"]["step_40"]
        s32 = acc["pg_runs"]["32"]["snaps"]["step_40"]
        l0 = perf["runs"]["light"][0]
        l_last = perf["runs"]["light"][-1]
        a_last = perf["runs"]["accurate"][-1]
        ret = 100.0 * a_last["env_sps"] / max(l_last["env_sps"], 1e-6)
        print(
            f"[{label:18s}] ncon={s16['chr_ncon']:2d}/{s16['mj_ncon']:2d} | "
            f"err@40(pg16/32)={s16['root_err_mm']:5.2f}/{s32['root_err_mm']:5.2f}mm "
            f"(dz={s16['dz_mm']:4.2f}mm, pen={acc['pg_runs']['16']['max_pen_mm']:4.2f}mm) | "
            f"B={l0['B']}={l0['env_sps']/1e6:5.2f}M B={l_last['B']} light={l_last['env_sps']/1e6:5.2f}M acc={a_last['env_sps']/1e6:5.2f}M ({ret:4.1f}%) | "
            f"acc_ok={acc['accurate_check']['all_finite']}",
            flush=True,
        )
        print(f"    {perf['profile_b8192']}", flush=True)

    if articulated_cases:
        print("\n--- PART B: LARGE ARTICULATED MULTI-LIMB ROBOTS (25b/16c -> 33b/24c -> 41b/32c -> 49b/40c overflow) ---", flush=True)
        for label, xml in articulated_cases:
            acc = check_accuracy(xml, label, backend=args.backend, pg_iters_list=(16, 32), steps=40, dynamic_ctrl=True)
            perf = bench_throughput_and_profile(xml, label, backend=args.backend, batches=batches, pg_iters=16)
            all_out["articulated"].append({"accuracy": acc, "performance": perf})
            s16 = acc["pg_runs"]["16"]["snaps"]["step_40"]
            s32 = acc["pg_runs"]["32"]["snaps"]["step_40"]
            l0 = perf["runs"]["light"][0]
            l_last = perf["runs"]["light"][-1]
            a_last = perf["runs"]["accurate"][-1]
            ret = 100.0 * a_last["env_sps"] / max(l_last["env_sps"], 1e-6)
            print(
                f"[{label:18s}] NB={acc['nb']:2d} ncon={s16['chr_ncon']:2d}/{s16['mj_ncon']:2d} | "
                f"err@40(pg16/32)={s16['root_err_mm']:5.2f}/{s32['root_err_mm']:5.2f}mm "
                f"(dz={s16['dz_mm']:4.2f}mm, pen={acc['pg_runs']['16']['max_pen_mm']:4.2f}mm) | "
                f"B={l0['B']}={l0['env_sps']/1e6:5.2f}M B={l_last['B']} light={l_last['env_sps']/1e6:5.2f}M acc={a_last['env_sps']/1e6:5.2f}M ({ret:4.1f}%) | "
                f"acc_ok={acc['accurate_check']['all_finite']}",
                flush=True,
            )
            print(f"    {perf['profile_b8192']}", flush=True)

    out_p = Path(args.out)
    out_p.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print("\nSaved JSON:", out_p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
