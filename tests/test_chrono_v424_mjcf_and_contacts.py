"""Chrono v4.2.4 — Comprehensive Verification Suite for Multi-Free-Body, Full MuJoCo Contacts,
Mesh Handling (`on_mesh`), and General-Purpose SDK Upgrades.
"""

from __future__ import annotations

import warnings
import numpy as np
import pytest

import chrono
from chrono import (
    ChronoPhysics,
    ManifoldGateConfig,
    ValidManifoldReachabilityGate,
    convert_from,
    extract_mujoco_model,
    ref_eval_linear_scan_sequence,
    unit_orthogonal_hinge_project,
)

mujoco = pytest.importorskip("mujoco")


def _run_mj_vs_chrono(
    xml: str,
    n_steps: int,
    *,
    qpos0: np.ndarray | None = None,
    qvel0: np.ndarray | None = None,
    ctrl_fn=None,
    pg_iters: int = 30,
    on_mesh: str = "warn",
):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    if qpos0 is not None:
        d.qpos[:] = qpos0
    if qvel0 is not None:
        d.qvel[:] = qvel0
    mujoco.mj_forward(m, d)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = extract_mujoco_model(m, on_mesh=on_mesh)

    sim = ChronoPhysics(md, B=1, backend="auto", device_id=0)
    try:
        qp_init = d.qpos.astype(np.float32).reshape(1, -1).copy()
        qv_init = d.qvel.astype(np.float32).reshape(1, -1).copy()
        ctrl_init = np.zeros((1, max(1, m.nu)), dtype=np.float32) if m.nu > 0 else None
        sim.set_state(qp_init, qv_init, ctrl_init)

        mj_qpos = np.zeros((n_steps, m.nq), dtype=np.float64)
        ch_qpos = np.zeros((n_steps, m.nq), dtype=np.float64)
        mj_fmax = 0.0
        ch_fmax = 0.0
        dt = float(m.opt.timestep)

        for t in range(n_steps):
            if ctrl_fn is not None and m.nu > 0:
                u = np.asarray(ctrl_fn(t, dt), dtype=np.float32).reshape(m.nu)
                d.ctrl[:] = u
                sim.set_state(None, None, u.reshape(1, m.nu), clear_ws=False)

            mujoco.mj_step(m, d)
            sim.step(num_steps=1, decimation=1, pg_iters=pg_iters)

            mj_qpos[t] = d.qpos
            cq = sim.get_state()["qpos"]
            ch_qpos[t] = cq[0]

            # Record peak contact normal force from both engines
            cf6 = np.zeros(6, dtype=np.float64)
            for ci in range(d.ncon):
                mujoco.mj_contactForce(m, d, ci, cf6)
                mj_fmax = max(mj_fmax, float(cf6[0]))

            cons = sim.get_contacts(env_idx=0)
            if cons["ncon"] > 0:
                f_n = np.sum(cons["force"] * cons["normal"], axis=1)
                ch_fmax = max(ch_fmax, float(np.max(f_n)))

        return m, md, mj_qpos, ch_qpos, mj_fmax, ch_fmax
    finally:
        sim.close()


# ---------------------------------------------------------------------------
# 1. Multi-Free-Body (`G1`-like humanoid + free ball + free crate)
# ---------------------------------------------------------------------------

G1_AND_BALL_XML = """
<mujoco model="g1_plus_ball">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler" cone="elliptic"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1"
          friction="0.8 0.005 0.0001" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>
    <body name="g1_pelvis" pos="0 0 0.72">
      <freejoint name="pelvis_free"/>
      <geom name="torso" type="box" size="0.12 0.10 0.16" mass="12.0"
            friction="0.8 0.005 0.0001" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>
      <body name="r_thigh" pos="0 -0.10 -0.18">
        <joint name="r_hip" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="1.0" armature="0.02"/>
        <geom name="r_thigh_g" type="capsule" fromto="0 0 0 0 0 -0.26" size="0.05" mass="3.0"
              solref="0.02 1.0" solimp="0.9 0.95 0.001"/>
        <body name="r_shin" pos="0 0 -0.26">
          <joint name="r_knee" type="hinge" axis="0 1 0" range="-1.5 2.0" damping="1.0" armature="0.02"/>
          <geom name="r_foot_g" type="sphere" pos="0 0 -0.22" size="0.055" mass="1.5"
                solref="0.02 0.25" solimp="0.9 0.95 0.001"/>
        </body>
      </body>
      <body name="l_thigh" pos="0 0.10 -0.18">
        <joint name="l_hip" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="1.0" armature="0.02"/>
        <geom name="l_thigh_g" type="capsule" fromto="0 0 0 0 0 -0.26" size="0.05" mass="3.0"
              solref="0.02 1.0" solimp="0.9 0.95 0.001"/>
        <body name="l_shin" pos="0 0 -0.26">
          <joint name="l_knee" type="hinge" axis="0 1 0" range="-1.5 2.0" damping="1.0" armature="0.02"/>
          <geom name="l_foot_g" type="sphere" pos="0 0 -0.22" size="0.055" mass="1.5"
                solref="0.02 1.0" solimp="0.9 0.95 0.001"/>
        </body>
      </body>
    </body>
    <body name="soccer_ball" pos="0.22 -0.10 0.12">
      <freejoint name="ball_free"/>
      <geom name="ball_geom" type="sphere" size="0.11" mass="0.45"
            friction="0.6 0.005 0.0001" solref="0.02 0.15" solimp="0.9 0.95 0.001"/>
    </body>
    <body name="target_crate" pos="0.90 0.30 0.20">
      <freejoint name="crate_free"/>
      <geom name="crate_geom" type="box" size="0.10 0.10 0.10" mass="1.0"
            friction="0.7 0.005 0.0001" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a_r_hip"  joint="r_hip"  kp="80" kv="4" ctrlrange="-1.5 1.5"/>
    <position name="a_r_knee" joint="r_knee" kp="80" kv="4" ctrlrange="-1.5 2.0"/>
    <position name="a_l_hip"  joint="l_hip"  kp="80" kv="4" ctrlrange="-1.5 1.5"/>
    <position name="a_l_knee" joint="l_knee" kp="80" kv="4" ctrlrange="-1.5 2.0"/>
  </actuator>
</mujoco>
"""


def test_multi_free_body_g1_plus_ball_and_crate():
    m = mujoco.MjModel.from_xml_string(G1_AND_BALL_XML)
    md = extract_mujoco_model(m)
    assert md.n_free_roots == 3
    assert md.nq == m.nq
    assert md.nv == m.nv
    assert md.nu == m.nu == 4
    assert md.n_dyn_pairs > 0

    # Swing the right leg forward to kick the free soccer ball!
    def kick_ctrl(t, dt):
        return np.array([-0.8 if t < 90 else 0.0, 0.1, 0.0, 0.0], dtype=np.float32)

    _, _, mj_q, ch_q, _, _ = _run_mj_vs_chrono(G1_AND_BALL_XML, 150, ctrl_fn=kick_ctrl, pg_iters=35)
    # Ball qpos starts at body_qpos_adr[ball_body] = 7 + 4 = 11
    ball_qa = int(md.body_qpos_adr[md.free_root_body[1]])
    crate_qa = int(md.body_qpos_adr[md.free_root_body[2]])

    # Confirm the ball was genuinely kicked forward (+x) in BOTH MuJoCo and Chrono!
    assert ch_q[-1, ball_qa] > 0.30, f"Expected kicked ball to move forward, got x={ch_q[-1, ball_qa]:.4f}"
    assert mj_q[-1, ball_qa] > 0.30

    # Confirm crate settled cleanly onto the floor (z ~ 0.10) in both engines
    crate_err_mm = float(np.linalg.norm(ch_q[-1, crate_qa : crate_qa + 3] - mj_q[-1, crate_qa : crate_qa + 3]) * 1000.0)
    assert crate_err_mm < 5.0, f"Crate multi-free-body drift too high: {crate_err_mm:.2f} mm"

    # Confirm humanoid + ball trajectories stay close
    pelvis_rmse_mm = float(np.sqrt(np.mean(np.sum((ch_q[:, 0:3] - mj_q[:, 0:3]) ** 2, axis=1))) * 1000.0)
    ball_rmse_mm = float(
        np.sqrt(np.mean(np.sum((ch_q[:, ball_qa : ball_qa + 3] - mj_q[:, ball_qa : ball_qa + 3]) ** 2, axis=1)))
        * 1000.0
    )
    assert pelvis_rmse_mm < 15.0, f"Pelvis RMSE {pelvis_rmse_mm:.2f} mm too high"
    assert ball_rmse_mm < 35.0, f"Kicked ball RMSE {ball_rmse_mm:.2f} mm too high"


# ---------------------------------------------------------------------------
# 2. `on_mesh` Handling (`warn`, `error`, `bbox`, `ignore`, visual-only clean)
# ---------------------------------------------------------------------------

MESH_SCENE_XML = """
<mujoco model="mesh_test">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler"/>
  <asset>
    <mesh name="wedge_mesh" vertex="-0.1 -0.1 -0.1  0.1 -0.1 -0.1  0.1 0.1 -0.1  -0.1 0.1 -0.1  0 0 0.1"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1"/>
    <body name="mesh_body" pos="0 0 0.30">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="mesh_col" type="mesh" mesh="wedge_mesh" contype="1" conaffinity="1"/>
      <geom name="mesh_vis" type="mesh" mesh="wedge_mesh" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_on_mesh_warn_error_bbox_ignore():
    m = mujoco.MjModel.from_xml_string(MESH_SCENE_XML)

    # Default on_mesh="warn": emits UserWarning naming ONLY collidable mesh_col (not visual-only mesh_vis!)
    with pytest.warns(UserWarning, match="mesh_col") as rec:
        md_warn = extract_mujoco_model(m)
    assert len(md_warn.skipped_geoms) == 1
    assert "mesh_col" in md_warn.skipped_geoms[0]
    assert all("mesh_vis" not in str(w.message) for w in rec)

    # on_mesh="error": raises ValueError
    with pytest.raises(ValueError, match="mesh_col"):
        extract_mujoco_model(m, on_mesh="error")

    # on_mesh="ignore": silent
    with warnings.catch_warnings(record=True) as rec_ign:
        warnings.simplefilter("always")
        md_ign = extract_mujoco_model(m, on_mesh="ignore")
    assert len(rec_ign) == 0
    assert len(md_ign.skipped_geoms) == 1

    # on_mesh="bbox": synthesizes OBB proxy from mesh vertices and lands on floor cleanly!
    with warnings.catch_warnings(record=True) as rec_bb:
        warnings.simplefilter("always")
        md_bb = extract_mujoco_model(m, on_mesh="bbox")
    assert len(md_bb.skipped_geoms) == 0
    assert len(md_bb.proxy_geoms) == 1
    assert "mesh_col" in md_bb.proxy_geoms[0]
    assert md_bb.n_rob_geom == 1
    np.testing.assert_allclose(md_bb.rg_size[0], [0.1, 0.1, 0.1], atol=1e-5)

    sim = ChronoPhysics(md_bb, B=1, backend="auto", device_id=0)
    try:
        sim.set_state(md_bb.qpos0.reshape(1, -1), np.zeros((1, md_bb.nv), dtype=np.float32), None)
        sim.step(num_steps=250, decimation=1, pg_iters=25)
        qp = sim.get_state()["qpos"]
        assert 0.08 < float(qp[0, 2]) < 0.12, f"BBox proxy failed to rest on floor: z={qp[0, 2]:.4f}"
    finally:
        sim.close()

    # Check importer forwarding
    with pytest.warns(UserWarning, match="mesh_col"):
        md_imp, _, rep = convert_from(MESH_SCENE_XML, fmt="mjcf", on_mesh="warn")
    assert any("mesh_col" in w for w in rep.warnings)
    assert len(md_imp.skipped_geoms) == 1


# ---------------------------------------------------------------------------
# 3. `contype` / `conaffinity`, `<contact><exclude>`, `<contact><pair>`
# ---------------------------------------------------------------------------

def test_contype_conaffinity_and_exclude_and_pair():
    # (a) Disjoint contype/conaffinity: ball passes straight through floor & through second ball!
    xml_disjoint = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler"/>
      <worldbody>
        <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" contype="1" conaffinity="1"/>
        <body name="b1" pos="0 0 0.20">
          <freejoint/>
          <geom name="g1" type="sphere" size="0.1" mass="1.0" contype="2" conaffinity="2"/>
        </body>
        <body name="b2" pos="0 0 0.45">
          <freejoint/>
          <geom name="g2" type="sphere" size="0.1" mass="1.0" contype="4" conaffinity="4"/>
        </body>
      </worldbody>
    </mujoco>
    """
    _, _, mj_q, ch_q, _, _ = _run_mj_vs_chrono(xml_disjoint, 150)
    assert ch_q[-1, 2] < -0.15, "Disjoint bitmask ball should fall through floor!"
    assert np.allclose(ch_q[-1, :3], mj_q[-1, :3], atol=1e-3)

    # (b) <contact><exclude> disables collision between two overlapping-bitmask free balls
    xml_excl = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 0" integrator="Euler"/>
      <worldbody>
        <body name="b1" pos="-0.15 0 0.5">
          <freejoint/>
          <geom name="g1" type="sphere" size="0.1" mass="1.0" contype="1" conaffinity="1"/>
        </body>
        <body name="b2" pos="0.15 0 0.5">
          <freejoint/>
          <geom name="g2" type="sphere" size="0.1" mass="1.0" contype="1" conaffinity="1"/>
        </body>
      </worldbody>
      <contact>
        <exclude body1="b1" body2="b2"/>
      </contact>
    </mujoco>
    """
    qvel0 = np.zeros(12, dtype=np.float64)
    qvel0[0] = 2.0
    qvel0[6] = -2.0
    _, md_ex, mj_q, ch_q, _, _ = _run_mj_vs_chrono(xml_excl, 120, qvel0=qvel0)
    assert md_ex.n_dyn_pairs == 0
    assert ch_q[-1, 0] > 0.25 and ch_q[-1, 7] < -0.25
    assert np.allclose(ch_q[-1], mj_q[-1], atol=1e-3)

    # (c) <contact><pair> overrides contype="0" conaffinity="0" and sets custom bouncy solref!
    xml_pair = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler" cone="elliptic"/>
      <worldbody>
        <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" contype="0" conaffinity="0"/>
        <body name="ball" pos="0 0 1.0">
          <freejoint/>
          <geom name="ball_g" type="sphere" size="0.1" mass="0.5" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
      <contact>
        <pair geom1="ball_g" geom2="floor" friction="0.5 0.5 0.005" solref="0.02 0.1" solimp="0.9 0.95 0.001"/>
      </contact>
    </mujoco>
    """
    _, _, mj_q, ch_q, mj_f, ch_f = _run_mj_vs_chrono(xml_pair, 400)
    mj_peak = float(np.max(mj_q[200:, 2]))
    ch_peak = float(np.max(ch_q[200:, 2]))
    assert ch_peak > 0.54, f"Expected <contact><pair> bouncy rebound > 0.54 m, got {ch_peak:.4f}"
    assert abs(ch_peak - mj_peak) < 0.002, f"Bounce height mismatch: Chrono={ch_peak:.4f} vs MuJoCo={mj_peak:.4f}"
    assert abs(ch_f - mj_f) / max(mj_f, 1e-6) < 0.01, f"Peak force mismatch: Chrono={ch_f:.2f} vs MuJoCo={mj_f:.2f}"


# ---------------------------------------------------------------------------
# 4. Per-Geom Friction & All 4 MuJoCo `solref`/`solimp` Bounce Regimes
# ---------------------------------------------------------------------------

def test_per_geom_friction_ice_vs_rubber():
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler"/>
      <worldbody>
        <geom name="floor" type="plane" pos="0 0 0" size="20 20 0.1"
              friction="0.01 0.005 0.0001" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>
        <body name="ice_box" pos="0 -0.5 0.10">
          <freejoint/>
          <geom name="ice" type="box" size="0.1 0.1 0.1" mass="1.0"
                friction="0.05 0.005 0.0001" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>
        </body>
        <body name="rubber_box" pos="0 0.5 0.10">
          <freejoint/>
          <geom name="rubber" type="box" size="0.1 0.1 0.1" mass="1.0"
                friction="0.95 0.005 0.0001" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    qv0 = np.zeros(12, dtype=np.float64)
    qv0[0] = 2.0  # ice vx
    qv0[6] = 2.0  # rubber vx
    _, _, mj_q, ch_q, _, _ = _run_mj_vs_chrono(xml, 350, qvel0=qv0)
    ice_x_ch, rub_x_ch = float(ch_q[-1, 0]), float(ch_q[-1, 7])
    ice_x_mj, rub_x_mj = float(mj_q[-1, 0]), float(mj_q[-1, 7])
    assert ice_x_ch > rub_x_ch + 0.8, f"Expected ice ({ice_x_ch:.3f}) >> rubber ({rub_x_ch:.3f})"
    assert abs(ice_x_ch - ice_x_mj) < 0.02, f"Ice slide mismatch: {ice_x_ch:.4f} vs {ice_x_mj:.4f}"
    assert abs(rub_x_ch - rub_x_mj) < 0.02, f"Rubber slide mismatch: {rub_x_ch:.4f} vs {rub_x_mj:.4f}"


@pytest.mark.parametrize(
    "name,solref,solimp",
    [
        ("damped", "0.02 1.0", "0.9 0.95 0.001"),
        ("bouncy_01", "0.02 0.1", "0.9 0.95 0.001"),
        ("bouncy_025", "0.015 0.25", "0.9 0.95 0.001"),
        ("direct_neg", "-5000 -10", "0.9 0.95 0.001"),
    ],
)
def test_ball_bounce_solref_solimp_exact_parity(name, solref, solimp):
    xml = f"""
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler" cone="elliptic"/>
      <worldbody>
        <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1"
              solref="{solref}" solimp="{solimp}" friction="0.5 0.005 0.0001"/>
        <body name="ball" pos="0 0 1.0">
          <freejoint/>
          <geom name="ball_g" type="sphere" size="0.1" mass="0.5"
                solref="{solref}" solimp="{solimp}" friction="0.5 0.005 0.0001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    _, _, mj_q, ch_q, mj_f, ch_f = _run_mj_vs_chrono(xml, 450)
    rmse_mm = float(np.sqrt(np.mean((ch_q[:, 2] - mj_q[:, 2]) ** 2)) * 1000.0)
    mj_peak = float(np.max(mj_q[200:, 2]))
    ch_peak = float(np.max(ch_q[200:, 2]))
    peak_err_mm = abs(ch_peak - mj_peak) * 1000.0
    force_err_pct = abs(ch_f - mj_f) / max(mj_f, 1e-6) * 100.0

    assert rmse_mm < 2.0, f"[{name}] Trajectory RMSE {rmse_mm:.3f} mm > 2.0 mm"
    assert peak_err_mm < 2.0, f"[{name}] Bounce height error {peak_err_mm:.3f} mm > 2.0 mm"
    assert force_err_pct < 2.0, f"[{name}] Peak force error {force_err_pct:.2f}% > 2.0%"


# ---------------------------------------------------------------------------
# 5. General-Purpose SDK Upgrades (Linear Scan Sequence + Kinematics Gate + EMA)
# ---------------------------------------------------------------------------

def test_eval_linear_scan_sequence_streaming_parity():
    rng = np.random.default_rng(42)
    B, T, D = 3, 64, 16
    a = rng.uniform(0.7, 0.98, size=(B, T, D)).astype(np.float32)
    b = rng.normal(0.0, 0.5, size=(B, T, D)).astype(np.float32)
    h0 = rng.normal(0.0, 0.3, size=(B, D)).astype(np.float32)

    # Frame-by-frame streaming ground truth
    h = h0.copy()
    stream_out = np.empty((B, T, D), dtype=np.float32)
    for t in range(T):
        h = a[:, t, :] * h + b[:, t, :]
        stream_out[:, t, :] = h

    ref_seq, ref_hf = ref_eval_linear_scan_sequence(a, b, h_init=h0, return_final=True, channel_first=False)
    np.testing.assert_allclose(ref_seq, stream_out, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(ref_hf, h, atol=1e-6, rtol=1e-6)

    ops = chrono.ChronoMLOps(backend="auto", device_id=0)
    try:
        gpu_full, gpu_hf = ops.eval_linear_scan_sequence(a, b, h_init=h0, return_final=True, channel_first=False)
        gpu_chunked, gpu_hf_c = ops.eval_linear_scan_sequence(
            a, b, h_init=h0, chunk_size=17, return_final=True, channel_first=False
        )
        np.testing.assert_allclose(gpu_full, stream_out, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(gpu_hf, h, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(gpu_chunked, stream_out, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(gpu_hf_c, h, atol=1e-4, rtol=1e-4)
    finally:
        ops.close()


def test_valid_manifold_reachability_gate():
    cfg = ManifoldGateConfig(
        max_speed=2.0,
        relock_frames=2,
        hysteresis_frames=2,
        slew_rate=0.5,
        manifold_radius=1.0,
        taper_margin=0.1,
        joint_lo=np.array([-0.6, -0.6, -0.6], dtype=np.float32),
        joint_hi=np.array([0.6, 0.6, 0.6], dtype=np.float32),
    )
    gate = ValidManifoldReachabilityGate(cfg)
    gate.reset([0.0, 0.0, 0.0], support_mode=0)

    # Normal small move: untouched
    y0, d0 = gate.step([0.01, 0.01, 0.0], dt=0.02, support_mode=1)
    assert not d0["velocity_clamped"]
    assert d0["support_mode"] == 0  # hysteresis requires 2 frames

    # Single-frame teleport spike: clamped by velocity bound
    y1, d1 = gate.step([5.0, 0.0, 0.0], dt=0.02, support_mode=1)
    assert d1["velocity_clamped"]
    assert d1["support_mode"] == 1  # hysteresis satisfied on frame 2
    assert 0.0 < d1["support_alpha_c1"] <= 1.0
    assert float(np.linalg.norm(y1 - y0)) <= 2.0 * 0.02 + 1e-4

    # 2-frame self-consistent fast transition -> re-locks, then manifold-projects, then joint-limit clamps to 0.6!
    y2, d2 = gate.step([5.0, 0.0, 0.0], dt=0.02, support_mode=1)
    assert d2["relocked"]
    assert d2["manifold_projected"]
    assert d2["joint_clamped"]
    assert float(y2[0]) == pytest.approx(0.6, abs=1e-5)

    # Exact unit-orthogonal direction preservation
    p, proj = unit_orthogonal_hinge_project(np.array([3.0, 4.0, 0.0]), np.zeros(3), max_radius=1.0, taper_margin=0.0)
    assert proj
    np.testing.assert_allclose(p, [0.6, 0.8, 0.0], atol=1e-5)
