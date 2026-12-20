#!/usr/bin/env python3
"""Chrono v2.0 Feature & Formal-Verification Test Suite.

Verifies:
  1. `--light` vs `--accurate` CLI flags, ISA ground-level atmosphere (`0 m`, `1.225 kg/m^3`, zero wind),
     altitude monotonicity, Stribeck bounds, and motor/contact configs.
  2. `ChronoDR` vectorized domain randomization, curriculum scaling, partial env masks,
     Ornstein-Uhlenbeck wind gusts, action latency ring buffers, and observation noise/dropouts.
  3. Multi-format robot importers: URDF (`.urdf`), Gazebo SDF (`.sdf`), OpenUSD ASCII (`.usda`) -> MJCF/ChronoModelData.
  4. Real-world bench CSV motor characterization Sys-ID fitter (`fit_motor_characterization_from_csv`)
     and `RobotCharacterization` JSON round-trip + `--accurate` config generation.
  5. Lean 4 formal proofs (`proofs/lean4/`) zero-sorry verification (when `lake` is installed).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chrono import (
    ACTUATOR_PRESETS,
    CONTACT_MATERIAL_PRESETS,
    ChronoDR,
    DRConfig,
    PhysicsConfig,
    RobotCharacterization,
    add_physics_mode_args,
    compute_isa_air_density,
    fit_motor_characterization_from_csv,
    load_robot_model,
    physics_config_from_args,
    sdf_to_mjcf_xml,
    urdf_to_mjcf_xml,
    usda_to_mjcf_xml,
)


def test_physics_modes_and_atmosphere() -> None:
    # Exact sea-level ground default: elevation=0 m, zero wind, rho=1.225 kg/m^3
    rho0 = compute_isa_air_density(0.0)
    assert abs(rho0 - 1.225) < 1e-6, f"Expected 1.225 kg/m^3 at sea level, got {rho0}"
    rho_2000 = compute_isa_air_density(2000.0)
    rho_5000 = compute_isa_air_density(5000.0)
    assert 0.0 < rho_5000 < rho_2000 < rho0, "ISA density must decrease strictly with elevation"

    ap = argparse.ArgumentParser()
    add_physics_mode_args(ap)

    c_light = physics_config_from_args(ap.parse_args(["--light"]))
    assert c_light.mode == "light" and c_light.mode_id == 0
    assert c_light.atmosphere.enabled is False and c_light.atmosphere.air_density == 0.0

    c_acc = physics_config_from_args(ap.parse_args(["--accurate"]))
    assert c_acc.mode == "accurate" and c_acc.mode_id == 1
    assert c_acc.atmosphere.enabled is True
    assert c_acc.atmosphere.elevation_m == 0.0
    assert c_acc.atmosphere.wind_vel == (0.0, 0.0, 0.0)
    assert abs(c_acc.atmosphere.air_density - 1.225) < 1e-6
    assert c_acc.contact.stribeck_ratio > 1.0
    assert c_acc.contact.restitution_damping > 0.0

    c_wind = physics_config_from_args(ap.parse_args(["--accurate", "--elevation", "1500", "--wind", "3.0", "-1.5", "0.0"]))
    assert abs(c_wind.atmosphere.elevation_m - 1500.0) < 1e-6
    assert c_wind.atmosphere.wind_vel == (3.0, -1.5, 0.0)
    assert c_wind.atmosphere.air_density < 1.225
    print("[PASS] --light / --accurate flags & ISA ground-level atmosphere verified.")


def test_domain_randomization() -> None:
    cfg = DRConfig.sim2real_default()
    dr = ChronoDR(cfg, B=64, nu=12, nominal_gravity_z=-9.81, seed=123)

    # Curriculum strength = 0.0 -> exact nominal values everywhere
    s0 = dr.sample(strength=0.0)
    assert np.allclose(s0.friction_scale, 1.0)
    assert np.allclose(s0.mass_scale, 1.0)
    assert np.allclose(s0.motor_scale, 1.0)
    assert np.allclose(s0.gravity_z, -9.81)
    assert np.allclose(s0.air_density, 1.225, atol=1e-5)
    assert np.allclose(s0.wind_vel, 0.0)
    assert np.allclose(s0.joint_offset, 0.0)

    # Curriculum strength = 1.0 -> full configured ranges
    s1 = dr.sample(strength=1.0)
    assert s1.friction_scale.min() >= cfg.friction_scale_range[0] - 1e-5
    assert s1.friction_scale.max() <= cfg.friction_scale_range[1] + 1e-5
    assert s1.mass_scale.min() >= cfg.mass_scale_range[0] - 1e-5
    assert s1.mass_scale.max() <= cfg.mass_scale_range[1] + 1e-5
    assert np.std(s1.wind_vel) > 0.05

    # Partial reset mask leaves unmasked envs unchanged
    mask = np.zeros((64,), dtype=bool)
    mask[:8] = True
    s2 = dr.sample(strength=1.0, env_mask=mask)
    assert np.allclose(s2.friction_scale[8:], s1.friction_scale[8:])
    assert not np.allclose(s2.friction_scale[:8], s1.friction_scale[:8])

    # OU wind gusts & latency ring buffer
    w_next = dr.step_wind_gusts(dt=0.02, strength=1.0)
    assert w_next.shape == (64, 3) and np.all(np.isfinite(w_next))

    u_in = np.ones((64, 12), dtype=np.float32) * 2.0
    u_out0 = dr.apply_action_latency_and_noise(u_in, strength=1.0)
    u_out1 = dr.apply_action_latency_and_noise(u_in, strength=1.0)
    assert u_out0.shape == (64, 12) and u_out1.shape == (64, 12)
    assert np.mean(u_out1) > 1.5

    obs_noisy = dr.apply_obs_noise(np.zeros((64, 24), dtype=np.float32), strength=1.0)
    assert np.std(obs_noisy) > 0.005
    print("[PASS] ChronoDR vectorized sampling, curriculum, masks, wind gusts & latency verified.")


def test_multiformat_importers_and_characterization() -> None:
    sample_urdf = """<?xml version="1.0"?>
<robot name="demo_biped">
  <link name="pelvis">
    <inertial><origin xyz="0 0 0"/><mass value="5.0"/><inertia ixx="0.05" iyy="0.05" izz="0.04"/></inertial>
    <collision><geometry><box size="0.2 0.16 0.12"/></geometry></collision>
  </link>
  <link name="left_leg">
    <inertial><origin xyz="0 0 -0.15"/><mass value="1.2"/><inertia ixx="0.01" iyy="0.01" izz="0.004"/></inertial>
    <collision><origin xyz="0 0 -0.15"/><geometry><cylinder radius="0.035" length="0.30"/></geometry></collision>
  </link>
  <joint name="left_hip" type="revolute">
    <parent link="pelvis"/><child link="left_leg"/>
    <origin xyz="0 0.08 -0.06" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="45.0" velocity="20.0"/>
    <dynamics damping="0.2"/>
  </joint>
</robot>
"""
    sample_sdf = """<?xml version="1.0"?>
<sdf version="1.7">
  <model name="demo_sdf_bot">
    <link name="base">
      <inertial><mass>3.5</mass><inertia><ixx>0.03</ixx><iyy>0.03</iyy><izz>0.03</izz></inertia></inertial>
      <collision name="c0"><geometry><box><size>0.2 0.2 0.1</size></box></geometry></collision>
    </link>
    <link name="arm">
      <inertial><mass>0.8</mass><inertia><ixx>0.005</ixx><iyy>0.005</iyy><izz>0.002</izz></inertia></inertial>
      <collision name="c1"><geometry><cylinder><radius>0.03</radius><length>0.25</length></cylinder></geometry></collision>
    </link>
    <joint name="shoulder" type="revolute">
      <parent>base</parent><child>arm</child>
      <pose>0 0 0.08 0 0 0</pose>
      <axis><xyz>0 1 0</xyz><limit><lower>-1.2</lower><upper>1.2</upper><effort>25.0</effort></limit></axis>
    </joint>
  </model>
</sdf>
"""
    sample_usda = """#usda 1.0
def Xform "torso" {
    float physics:mass = 4.2
}
def Xform "upper_arm" {
    float physics:mass = 0.9
}
"""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_urdf = td_p / "demo.urdf"
        p_sdf = td_p / "demo.sdf"
        p_usda = td_p / "demo.usda"
        p_urdf.write_text(sample_urdf, encoding="utf-8")
        p_sdf.write_text(sample_sdf, encoding="utf-8")
        p_usda.write_text(sample_usda, encoding="utf-8")

        # Test XML conversion outputs
        assert "<mujoco" in urdf_to_mjcf_xml(p_urdf)
        assert "<mujoco" in sdf_to_mjcf_xml(p_sdf)
        assert "<mujoco" in usda_to_mjcf_xml(p_usda)

        # Synthetic real-world hardware bench test CSV with known motor law:
        # tau = 35*(q_des - q) - 1.4*qd - 0.25*tanh(qd/0.05)
        p_csv = td_p / "motor_bench.csv"
        rng = np.random.default_rng(7)
        with p_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "q", "qd", "q_des", "tau"])
            for k in range(300):
                t = k * 0.002
                q = 0.5 * math.sin(4.0 * t)
                qd = 2.0 * math.cos(4.0 * t)
                q_des = q + float(rng.normal(0.0, 0.25))
                tau = 35.0 * (q_des - q) - 1.4 * qd - 0.25 * math.tanh(qd / 0.05) + float(rng.normal(0.0, 0.03))
                w.writerow([f"{t:.4f}", f"{q:.6f}", f"{qd:.6f}", f"{q_des:.6f}", f"{tau:.6f}"])

        act, diag = fit_motor_characterization_from_csv(p_csv)
        assert abs(act.kp - 35.0) < 0.5, f"Expected kp~35, got {act.kp}"
        assert abs((act.kd + act.viscous_damping) - 1.4) < 0.15
        assert abs(act.coulomb_friction - 0.25) < 0.10
        assert diag["r2"] > 0.995 and diag["rmse_nm"] < 0.10

        rc = RobotCharacterization(
            robot_name="demo_biped",
            actuators=[act],
            default_contact=CONTACT_MATERIAL_PRESETS["rubber_on_granite"],
        )
        rc_path = td_p / "char.json"
        rc.save_json(rc_path)
        rc2 = RobotCharacterization.load_json(rc_path)
        assert rc2.robot_name == "demo_biped" and len(rc2.actuators) == 1
        assert "unitree_go2_m8010" in ACTUATOR_PRESETS

        # Load all 3 non-MJCF formats directly into ChronoModelData if mujoco is installed
        try:
            import mujoco  # noqa: F401
            md_u, pcfg_u = load_robot_model(p_urdf, characterization=rc_path)
            assert md_u.nb == 2 and md_u.nu == 1 and pcfg_u is not None and pcfg_u.mode == "accurate"
            assert abs(md_u.kp[0] - act.kp) < 1e-3
            md_s, _ = load_robot_model(p_sdf)
            assert md_s.nb == 2 and md_s.nu == 1
            md_a, _ = load_robot_model(p_usda)
            assert md_a.nb == 2 and md_a.nu == 1
            print("[PASS] URDF/SDF/USDA -> ChronoModelData + bench CSV motor Sys-ID verified.")
        except ImportError:
            print("[PASS] URDF/SDF/USDA XML conversion + bench CSV motor Sys-ID verified (mujoco optional).")


def test_lean4_proofs() -> None:
    lake = shutil.which("lake")
    if not lake:
        cand = Path.home() / ".elan" / "bin" / ("lake.exe" if sys.platform == "win32" else "lake")
        if cand.exists():
            lake = str(cand)
    if not lake:
        print("[SKIP] Lean 4 `lake` not installed on PATH.")
        return
    proof_dir = REPO_ROOT / "proofs" / "lean4"
    res = subprocess.run([lake, "build"], cwd=str(proof_dir), capture_output=True, text=True)
    assert res.returncode == 0, f"Lean 4 build failed:\n{res.stdout}\n{res.stderr}"
    # Ensure zero `sorry` or `admit` anywhere in proofs/lean4
    for lf in proof_dir.rglob("*.lean"):
        if ".lake" in lf.parts:
            continue
        txt = lf.read_text(encoding="utf-8")
        assert "sorry" not in txt and "admit" not in txt, f"Found incomplete proof in {lf}"
    print("[PASS] Lean 4 formal proofs (`lake build`, 0 sorry, 0 admit) verified.")


def test_gpu_light_vs_accurate_and_dr(backend: str = "auto") -> None:
    """Live GPU verification of `--light` vs `--accurate` physics, ISA drag, Stribeck,
    rotational spin/rolling contact couple, electromechanical motor limits, and ChronoDR."""
    from chrono import AtmosphereConfig, ChronoPhysics, ContactConfig, MotorConfig, extract_mujoco_model

    xml = """<mujoco model="chrono_v2_gpu_test">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="20 20 0.1" friction="0.6 0.005 0.0001"/>
    <body name="base" pos="0 0 0.30">
      <freejoint/>
      <inertial pos="0 0 0" mass="4.0" diaginertia="0.04 0.04 0.04"/>
      <geom name="base_box" type="box" size="0.18 0.18 0.18" friction="0.6 0.005 0.0001"/>
      <body name="arm" pos="0 0 0.22">
        <joint name="arm_j" type="hinge" axis="0 1 0" range="-1.57 1.57" damping="0.1" armature="0.01"/>
        <inertial pos="0 0 0.12" mass="0.8" diaginertia="0.01 0.01 0.005"/>
        <geom name="arm_cap" type="capsule" fromto="0 0 0 0 0 0.22" size="0.035"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="arm_act" joint="arm_j" kp="40.0" kv="1.0" forcerange="-30 30"/>
  </actuator>
</mujoco>"""

    with tempfile.TemporaryDirectory() as td:
        xml_p = Path(td) / "v2_test.xml"
        xml_p.write_text(xml, encoding="utf-8")
        md = extract_mujoco_model(xml_p)

    B = 64
    qpos0 = np.zeros((B, md.nq), dtype=np.float32)
    qpos0[:, 2] = 2.0
    qpos0[:, 3] = 1.0  # unit quaternion w=1
    qvel0 = np.zeros((B, md.nv), dtype=np.float32)
    qvel0[:, 0] = 12.0  # horizontal flight speed 12 m/s
    ctrl0 = np.zeros((B, md.nu), dtype=np.float32)

    # 1. Aerodynamic drag test: --light vs --accurate (sea-level ground, zero wind) vs headwind
    sim_l = ChronoPhysics(md, B=B, backend=backend, mode="light")
    sim_a = ChronoPhysics(md, B=B, backend=backend, mode="accurate")
    try:
        sim_l.set_state(qpos0, qvel0, ctrl0)
        sim_a.set_state(qpos0, qvel0, ctrl0)
        sim_l.step(num_steps=20, decimation=5, pg_iters=8)
        sim_a.step(num_steps=20, decimation=5, pg_iters=8)
        st_l = sim_l.get_state()
        st_a = sim_a.get_state()
        assert np.all(np.isfinite(st_l["qpos"])) and np.all(np.isfinite(st_a["qpos"]))
        vx_l = float(np.mean(st_l["qvel"][:, 0]))
        vx_a = float(np.mean(st_a["qvel"][:, 0]))
        assert vx_a < vx_l - 0.05, f"Expected ISA sea-level drag to slow body: vx_acc={vx_a:.4f}, vx_light={vx_l:.4f}"

        # Headwind (-10 m/s in x) slows further
        sim_a.set_physics_config(PhysicsConfig.accurate(wind_vel=(-10.0, 0.0, 0.0)))
        sim_a.set_state(qpos0, qvel0, ctrl0)
        sim_a.step(num_steps=20, decimation=5, pg_iters=8)
        vx_hw = float(np.mean(sim_a.get_state()["qvel"][:, 0]))
        assert vx_hw < vx_a - 0.05, f"Expected headwind to slow further: vx_hw={vx_hw:.4f}, vx_acc={vx_a:.4f}"

        # 2a. Single-point sphere contact: isolates pure 3D torsional spin resistance (--light cannot damp vertical spin!)
        sphere_xml = """<mujoco model="spin_sphere">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="20 20 0.1" friction="0.6 0.005 0.0001"/>
    <body name="ball" pos="0 0 0.15">
      <freejoint/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.018 0.018 0.018"/>
      <geom name="ball_g" type="sphere" size="0.15" friction="0.6 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"""
        with tempfile.TemporaryDirectory() as td_sp:
            sp_p = Path(td_sp) / "ball.xml"
            sp_p.write_text(sphere_xml, encoding="utf-8")
            md_sp = extract_mujoco_model(sp_p)
        sp_l = ChronoPhysics(md_sp, B=B, backend=backend, mode="light")
        sp_a = ChronoPhysics(
            md_sp,
            B=B,
            backend=backend,
            physics_config=PhysicsConfig.accurate(
                contact=ContactConfig(stribeck_ratio=1.3, stribeck_vs=0.08, restitution_damping=0.2, rolling_mu=0.03),
            ),
        )
        try:
            q_sp = np.zeros((B, md_sp.nq), dtype=np.float32); q_sp[:, 2] = 0.148; q_sp[:, 3] = 1.0
            v_sp = np.zeros((B, md_sp.nv), dtype=np.float32); v_sp[:, 5] = 8.0
            sp_l.set_state(q_sp, v_sp, None)
            sp_a.set_state(q_sp, v_sp, None)
            sp_l.step(num_steps=20, decimation=5, pg_iters=8)
            sp_a.step(num_steps=20, decimation=5, pg_iters=8)
            wz_l = float(np.mean(np.abs(sp_l.get_state()["qvel"][:, 5])))
            wz_a = float(np.mean(np.abs(sp_a.get_state()["qvel"][:, 5])))
            assert wz_l > 7.5 and wz_a < wz_l - 1.0, (
                f"Expected pure 3D spin couple to damp single-point sphere spin: wz_acc={wz_a:.4f}, wz_light={wz_l:.4f}"
            )
        finally:
            sp_l.close()
            sp_a.close()

        # 2b. Multi-point 4-corner box contact: verify discrete-time contractivity (zero oscillation/overshoot!)
        q_gnd = np.zeros((B, md.nq), dtype=np.float32)
        q_gnd[:, 2] = 0.175
        q_gnd[:, 3] = 1.0
        v_gnd = np.zeros((B, md.nv), dtype=np.float32)
        v_gnd[:, 5] = 8.0
        sim_a.set_physics_config(PhysicsConfig.accurate(
            contact=ContactConfig(stribeck_ratio=1.3, stribeck_vs=0.08, restitution_damping=0.35, rolling_mu=0.02),
        ))
        sim_a.set_state(q_gnd, v_gnd, ctrl0)
        sim_a.step(num_steps=15, decimation=5, pg_iters=8)
        wz_box = float(np.mean(np.abs(sim_a.get_state()["qvel"][:, 5])))
        assert wz_box < 0.05, f"Expected multi-contact box spin to damp smoothly without overshoot, got {wz_box:.4f}"

        # 3. Electromechanical motor: thermal derating, backlash deadzone & back-EMF forward cap
        cfg_mot = PhysicsConfig.accurate(
            motor=MotorConfig(
                omega_max=np.array([10.0], dtype=np.float32),
                thermal_scale=np.array([0.5], dtype=np.float32),
                coulomb_fric=np.array([0.2], dtype=np.float32),
                backlash=np.array([0.05], dtype=np.float32),
            )
        )
        sim_a.set_physics_config(cfg_mot)
        # Inside backlash deadzone (err=0.03 < 0.05, qd=0) -> actuator force == 0
        q_m = np.zeros((B, md.nq), dtype=np.float32); q_m[:, 2] = 2.0; q_m[:, 3] = 1.0
        v_m = np.zeros((B, md.nv), dtype=np.float32)
        c_dead = np.full((B, md.nu), 0.03, dtype=np.float32)
        sim_a.set_state(q_m, v_m, c_dead)
        sim_a.step(num_steps=1, decimation=1, pg_iters=4)
        af_dead = float(np.max(np.abs(sim_a.get_state()["act_force"][:, 0])))
        assert af_dead < 1e-4, f"Expected 0 torque inside backlash deadzone, got {af_dead}"

        # Thermal derating (0.5 * 30 Nm = 15 Nm ceiling)
        c_full = np.full((B, md.nu), 1.5, dtype=np.float32)
        sim_a.set_state(q_m, v_m, c_full)
        sim_a.step(num_steps=1, decimation=1, pg_iters=4)
        af_th = float(np.mean(sim_a.get_state()["act_force"][:, 0]))
        assert 14.5 <= af_th <= 15.05, f"Expected thermally derated ~15 Nm, got {af_th}"

        # Back-EMF cap: when qd >= omega_max (12 >= 10 rad/s), forward torque <= 0
        v_over = np.zeros((B, md.nv), dtype=np.float32)
        v_over[:, 6] = 12.0
        sim_a.set_state(q_m, v_over, c_full)
        sim_a.step(num_steps=1, decimation=1, pg_iters=4)
        af_emf = float(np.max(sim_a.get_state()["act_force"][:, 0]))
        assert af_emf <= 1e-5, f"Expected back-EMF cap <= 0 at qd>=omega_max, got {af_emf}"

        # 4. Vectorized GPU Domain Randomization (ChronoDR: gravity + wind per env)
        sim_a.set_physics_config(PhysicsConfig.accurate())
        dr = ChronoDR(DRConfig.sim2real_default(), B=B, nu=md.nu, seed=99)
        samp = dr.sample(strength=1.0)
        # Split halves deterministically: env 0..31 heavy gravity -12, env 32..63 light gravity -7
        samp.gravity_z[:32] = -12.0
        samp.gravity_z[32:] = -7.0
        samp.wind_vel[:32, 0] = 15.0
        samp.wind_vel[32:, 0] = -15.0
        sim_a.apply_domain_randomization(samp)
        sim_a.set_state(q_m, v_m, ctrl0)
        sim_a.step(num_steps=15, decimation=5, pg_iters=4)
        st_dr = sim_a.get_state()
        vz_heavy = float(np.mean(st_dr["qvel"][:32, 2]))
        vz_light = float(np.mean(st_dr["qvel"][32:, 2]))
        vx_pos_w = float(np.mean(st_dr["qvel"][:32, 0]))
        vx_neg_w = float(np.mean(st_dr["qvel"][32:, 0]))
        assert vz_heavy < vz_light - 0.5, f"Expected heavier DR gravity to fall faster: {vz_heavy:.3f} vs {vz_light:.3f}"
        assert vx_pos_w > 0.05 and vx_neg_w < -0.05, f"Expected per-env DR wind divergence: {vx_pos_w:.3f} vs {vx_neg_w:.3f}"

        print(
            f"[PASS] Live GPU ({sim_a.backend_name} / {sim_a.device_name}) --light vs --accurate & ChronoDR verified "
            f"(vx_light={vx_l:.2f}, vx_acc={vx_a:.2f}, vx_hw={vx_hw:.2f}; spin_l={wz_l:.2f}, spin_a={wz_a:.2f}; "
            f"thermal_tau={af_th:.2f}Nm, backemf_tau={af_emf:.3f}Nm)."
        )
    finally:
        sim_l.close()
        sim_a.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Chrono v2.0 feature, Lean 4 & live GPU test suite")
    ap.add_argument("--gpu", action="store_true", help="Run live GPU --light vs --accurate & ChronoDR physics tests")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    cli_args = ap.parse_args()

    test_physics_modes_and_atmosphere()
    test_domain_randomization()
    test_multiformat_importers_and_characterization()
    test_lean4_proofs()
    if cli_args.gpu:
        test_gpu_light_vs_accurate_and_dr(backend=cli_args.backend)
    print("[ALL PASS] Chrono v2.0 verification suite passed.")
