#!/usr/bin/env python3
"""Example 04: Chrono v2.0 `--light` vs `--accurate`, GPU-Native ChronoDR & Motor Sys-ID.

Demonstrates:
  1. Loading a URDF robot directly via `load_robot_model(...)`.
  2. Fitting electromechanical motor parameters from real bench CSV logs (`fit_motor_characterization_from_csv`).
  3. Switching seamlessly between `--light` (roofline throughput) and `--accurate`
     (Stribeck stick-slip, Hunt-Crossley viscoelastic compliance, 3D torsional/rolling contact,
     back-EMF/thermal/backlash motor envelope, and ground-level ISA aerodynamics).
  4. Applying zero-copy vectorized GPU domain randomization (`ChronoDR`) with curriculum scaling.

Usage:
  python examples/04_v2_accurate_dr_and_characterization.py --accurate --backend auto
  python examples/04_v2_accurate_dr_and_characterization.py --light --backend auto
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chrono import (
    CONTACT_MATERIAL_PRESETS,
    ChronoDR,
    ChronoPhysics,
    DRConfig,
    RobotCharacterization,
    add_physics_mode_args,
    fit_motor_characterization_from_csv,
    load_robot_model,
    physics_config_from_args,
)


DEMO_URDF = """<?xml version="1.0"?>
<robot name="chrono_v2_demo_hopper">
  <link name="torso">
    <inertial><origin xyz="0 0 0"/><mass value="4.0"/><inertia ixx="0.04" iyy="0.04" izz="0.03"/></inertial>
    <collision><geometry><box size="0.20 0.16 0.12"/></geometry></collision>
  </link>
  <link name="leg">
    <inertial><origin xyz="0 0 -0.15"/><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.004"/></inertial>
    <collision><origin xyz="0 0 -0.15"/><geometry><cylinder radius="0.035" length="0.30"/></geometry></collision>
  </link>
  <joint name="hip" type="revolute">
    <parent link="torso"/><child link="leg"/>
    <origin xyz="0 0 -0.08" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.4" upper="1.4" effort="40.0" velocity="18.0"/>
    <dynamics damping="0.25"/>
  </joint>
</robot>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Chrono v2.0 Accurate Physics, ChronoDR & Motor Sys-ID Demo")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    ap.add_argument("--num-envs", type=int, default=256)
    add_physics_mode_args(ap)
    args = ap.parse_args()
    cli_cfg = physics_config_from_args(args)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        urdf_p = td_p / "hopper.urdf"
        urdf_p.write_text(DEMO_URDF, encoding="utf-8")

        # 1. Generate a synthetic motor bench sweep CSV and fit real motor parameters
        csv_p = td_p / "bench_sweep.csv"
        rng = np.random.default_rng(0)
        with csv_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "q", "qd", "q_des", "tau"])
            for k in range(250):
                t = k * 0.002
                q = 0.4 * math.sin(5.0 * t)
                qd = 2.0 * math.cos(5.0 * t)
                q_des = q + float(rng.normal(0.0, 0.25))
                tau = 38.0 * (q_des - q) - 1.2 * qd - 0.30 * math.tanh(qd / 0.05) + float(rng.normal(0.0, 0.02))
                w.writerow([f"{t:.4f}", f"{q:.6f}", f"{qd:.6f}", f"{q_des:.6f}", f"{tau:.6f}"])

        act, diag = fit_motor_characterization_from_csv(csv_p)
        print(
            f"[Sys-ID] Fitted motor: kp={act.kp:.2f}, kd+damp={act.kd + act.viscous_damping:.2f}, "
            f"coulomb={act.coulomb_friction:.3f} Nm (R^2={diag['r2']:.4f}, RMSE={diag['rmse_nm']:.4f} Nm)"
        )

        # 2. Load URDF + characterization into ChronoModelData
        char = RobotCharacterization(
            robot_name="chrono_v2_demo_hopper",
            actuators=[act],
            default_contact=CONTACT_MATERIAL_PRESETS["rubber_on_granite"],
        )
        md, char_cfg = load_robot_model(urdf_p, characterization=char)
        pcfg = cli_cfg if args.physics_mode == "light" else char_cfg
        if args.physics_mode == "accurate":
            pcfg.atmosphere = cli_cfg.atmosphere

        B = int(args.num_envs)
        sim = ChronoPhysics(md, B=B, backend=args.backend, physics_config=pcfg)
        try:
            print(
                f"[Chrono v2.0] {sim.backend_name} ({sim.device_name}) | mode={pcfg.mode} | "
                f"elev={pcfg.atmosphere.elevation_m:.1f}m | rho={pcfg.atmosphere.air_density:.3f} kg/m^3 | "
                f"wind={pcfg.atmosphere.wind_vel}"
            )
            # 3. Apply vectorized GPU Domain Randomization with curriculum strength = 0.75
            dr = ChronoDR(DRConfig.sim2real_default(), B=B, nu=md.nu, seed=42)
            samp = sim.apply_domain_randomization(dr, strength=0.75)

            q0 = np.zeros((B, md.nq), dtype=np.float32)
            q0[:, 2] = 0.60
            q0[:, 3] = 1.0
            v0 = np.zeros((B, md.nv), dtype=np.float32)
            ctrl = np.full((B, md.nu), 0.35, dtype=np.float32)
            sim.set_state(q0, v0, ctrl)

            for step in range(25):
                # Evolve OU wind gusts on the fly
                samp.wind_vel = dr.step_wind_gusts(dt=0.01, strength=0.75)
                sim.apply_domain_randomization(samp)
                sim.step(num_steps=1, decimation=5, pg_iters=8, sync=True)

            st = sim.get_state()
            assert np.all(np.isfinite(st["qpos"])) and np.all(np.isfinite(st["qvel"]))
            print(
                f"[OK] 25 steps across B={B} DR envs complete | mean_z={float(np.mean(st['qpos'][:, 2])):.3f} m | "
                f"std_z={float(np.std(st['qpos'][:, 2])):.4f} m | mean_act={float(np.mean(st['act_force'][:, 0])):.2f} Nm"
            )
        finally:
            sim.close()


if __name__ == "__main__":
    main()
