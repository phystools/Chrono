#!/usr/bin/env python3
"""Example 01: Drop-in MuJoCo MJCF -> Chrono GPU Physics Parity Check.

Verifies sub-millimeter kinematics and contact parity between Chrono (`ChronoPhysics`)
and standard CPU MuJoCo (`mujoco.mj_step`) on a 13-body, 18-DoF quadruped robot.

Usage:
  python examples/01_quadruped_parity.py --backend auto
"""

from __future__ import annotations

import argparse
import numpy as np
import mujoco

from chrono import ChronoPhysics, extract_mujoco_model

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--decimation", type=int, default=5)
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_string(QUADRUPED_XML)
    d = mujoco.MjData(m)
    cm = extract_mujoco_model(m)
    sim = ChronoPhysics(cm, B=1, backend=args.backend)
    try:
        print(f"Chrono Physics Parity | backend={sim.backend_name} | device={sim.device_name}")
        q0 = m.qpos0.astype(np.float32).copy()
        v0 = np.zeros((m.nv,), dtype=np.float32)
        u0 = np.zeros((m.nu,), dtype=np.float32)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, u0
        sim.set_state(q0[None], v0[None], u0[None])

        for st in range(args.steps):
            for _ in range(args.decimation):
                mujoco.mj_step(m, d)
            sim.step(1, decimation=args.decimation, pg_iters=16, sync=True)
            out = sim.get_state()
            if st in (0, 4, 9, 24, args.steps - 1):
                root_mm = float(np.linalg.norm(out["qpos"][0, :3] - d.qpos[:3]) * 1000.0)
                max_q = float(np.max(np.abs(out["qpos"][0] - d.qpos)))
                print(
                    f"  step={st+1:3d} | root_pos_err={root_mm:6.3f} mm | "
                    f"max_qpos_err={max_q:.5f} | chrono_ncon={int(out['ncon'][0])} mj_ncon={int(d.ncon)}"
                )
    finally:
        sim.close()


if __name__ == "__main__":
    main()
