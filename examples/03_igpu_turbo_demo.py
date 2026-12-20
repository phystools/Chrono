#!/usr/bin/env python3
"""Example 03: Low-Memory CPU Integrated GPU (iGPU Turbo Mode) Demo.

Enables `CHRONO_IGPU_MODE=1` before initializing Chrono so physics state tiling,
branch-slot compression, and micro-batched PPO stay completely inside L2 cache
and under ~260 MiB of shared UMA memory.

Usage:
  python examples/03_igpu_turbo_demo.py --backend auto --num-envs 512
"""

from __future__ import annotations

import argparse
import os
import time

# Enable iGPU Turbo Mode BEFORE importing/initializing native libraries
os.environ.setdefault("CHRONO_IGPU_MODE", "1")
os.environ.setdefault("CHRONO_PPO_ACTIVATION", "relu")

import mujoco
import numpy as np

from chrono import ChronoPhysics, ChronoPPO, extract_mujoco_model


XML = """<mujoco model="chrono_igpu_quadruped">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="1.0 0.005 0.0001"/>
    <body name="trunk" pos="0 0 0.42">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="6.0" diaginertia="0.08 0.12 0.14"/>
      <geom name="trunk_box" type="box" size="0.18 0.10 0.06"/>
      <body name="leg" pos="0 0 -0.10"><inertial pos="0 0 -0.1" mass="1.0" diaginertia="0.005 0.005 0.002"/>
        <joint name="hip" type="hinge" axis="0 1 0" range="-1.2 1.2" damping="0.5" armature="0.01"/>
        <geom name="shin" type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03"/>
        <geom name="foot" type="sphere" pos="0 0 -0.25" size="0.03"/>
      </body>
    </body>
  </worldbody>
  <actuator><position name="a0" joint="hip" kp="40" kv="2" forcerange="-30 30"/></actuator>
</mujoco>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    ap.add_argument("--num-envs", type=int, default=512)
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_string(XML)
    cm = extract_mujoco_model(m)
    B, T = args.num_envs, 16
    obs_dim = m.nq + m.nv

    sim = ChronoPhysics(cm, B=B, backend=args.backend)
    ppo = ChronoPPO(
        obs_dim=obs_dim, act_dim=m.nu, hidden_dims=(128, 64, 32),
        num_envs=B, steps_per_env=T, backend=args.backend,
    )
    try:
        print(f"iGPU Turbo Mode | backend={sim.backend_name} | device={sim.device_name} | B={B}")
        q0 = np.broadcast_to(m.qpos0.astype(np.float32), (B, m.nq)).copy()
        v0 = np.zeros((B, m.nv), dtype=np.float32)
        u0 = np.zeros((B, m.nu), dtype=np.float32)
        sim.set_state(q0, v0, u0)

        t0 = time.perf_counter()
        obs_b = np.empty((T, B, obs_dim), dtype=np.float32)
        act_b = np.empty((T, B, m.nu), dtype=np.float32)
        lp_b = np.empty((T, B), dtype=np.float32)
        mn_b = np.empty((T, B, m.nu), dtype=np.float32)
        st_b = np.empty((T, B, m.nu), dtype=np.float32)
        vl_b = np.empty((T, B), dtype=np.float32)
        rw_b = np.empty((T, B), dtype=np.float32)
        dn_b = np.zeros((T, B), dtype=np.float32)

        for it in range(5):
            st = sim.get_state()
            obs = np.concatenate([st["qpos"], st["qvel"]], axis=1)
            for t in range(T):
                out = ppo.act(obs)
                obs_b[t], act_b[t], lp_b[t], mn_b[t], st_b[t], vl_b[t] = (
                    obs, out["actions"], out["log_prob"], out["mean"], out["std"], out["values"]
                )
                sim.set_state(None, None, np.clip(out["actions"], -1.2, 1.2))
                sim.step(1, decimation=5, pg_iters=8, sync=True)
                st = sim.get_state()
                obs = np.concatenate([st["qpos"], st["qvel"]], axis=1)
                rw_b[t] = np.exp(-2.0 * (st["qpos"][:, 2] - 0.38) ** 2)
            met = ppo.update(obs_b, act_b, lp_b, mn_b, st_b, vl_b, rw_b, dn_b, obs)
            assert np.isfinite(met["val_loss"]) and np.isfinite(met["surr_loss"]), f"Non-finite PPO metrics: {met}"
        dt = time.perf_counter() - t0
        print(f"5 iGPU iterations ({5*B*T:,} env-steps) in {dt*1000:.1f} ms | vloss={met['val_loss']:.4f} | kl={met['kl']:.4f}")
    finally:
        ppo.close()
        sim.close()


if __name__ == "__main__":
    main()
