#!/usr/bin/env python3
"""Chrono SDK Verification Suite (CPU-only CI mode + Live GPU Parity/PPO/DDP mode).

Usage:
  python tests/test_chrono_sdk.py --cpu-only
  python tests/test_chrono_sdk.py --backend cuda
  python tests/test_chrono_sdk.py --backend rocm
  python tests/test_chrono_sdk.py --backend metal
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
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

FIXED_ARM_XML = """<mujoco model="chrono_fixed_arm">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
      <body name="link1" pos="0 0 0.1">
        <joint name="j1" type="hinge" axis="0 1 0" range="-2.5 2.5" damping="0.4" armature="0.02"/>
        <inertial pos="0 0 0.15" mass="1.2" diaginertia="0.008 0.008 0.002"/>
        <geom name="g1" type="capsule" fromto="0 0 0 0 0 0.30" size="0.03"/>
        <body name="link2" pos="0 0 0.30">
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.5 2.5" damping="0.3" armature="0.02"/>
          <inertial pos="0 0 0.12" mass="0.8" diaginertia="0.005 0.005 0.001"/>
          <geom name="g2" type="capsule" fromto="0 0 0 0 0 0.24" size="0.025"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="m1" joint="j1" kp="30" kv="1.5" forcerange="-20 20"/>
    <position name="m2" joint="j2" kp="20" kv="1.0" forcerange="-15 15"/>
  </actuator>
</mujoco>
"""


def test_cpu_only() -> None:
    import chrono
    from chrono.ddp import chan_merge_normalizers, fedavg_state_dicts
    from chrono.studio import generate_translated_pipeline, inspect_mjcf

    # 1. Exact Chan parallel variance merge (including incremental multi-iter DDP)
    rng = np.random.default_rng(123)
    x0 = rng.normal(1.5, 2.0, size=(500, 12))
    x1 = rng.normal(-0.5, 0.7, size=(300, 12))
    x2 = rng.normal(3.0, 1.3, size=(400, 12))
    w1 = np.vstack([x0, x1])
    w2 = np.vstack([x0, x2])
    full = np.vstack([x0, x1, x2])
    m, v, s, n = chan_merge_normalizers(
        [
            (w1.mean(0).astype(np.float32), w1.var(0).astype(np.float32), len(w1)),
            (w2.mean(0).astype(np.float32), w2.var(0).astype(np.float32), len(w2)),
        ],
        prev=(x0.mean(0).astype(np.float32), x0.var(0).astype(np.float32), len(x0)),
    )
    assert n == len(full), f"Expected exact count {len(full)}, got {n}"
    assert float(np.max(np.abs(m - full.mean(0)))) < 1e-5
    assert float(np.max(np.abs(v - full.var(0)))) < 1e-4

    # 2. FedAvg state dict merge
    s1 = {"actor": [(np.ones((4, 3), np.float32), np.zeros((4,), np.float32))], "critic": [(np.ones((1, 3), np.float32), np.zeros((1,), np.float32))]}
    s2 = {"actor": [(3 * np.ones((4, 3), np.float32), 2 * np.ones((4,), np.float32))], "critic": [(3 * np.ones((1, 3), np.float32), 2 * np.ones((1,), np.float32))]}
    mg = fedavg_state_dicts([s1, s2])
    assert np.allclose(mg["actor"][0][0], 2.0) and np.allclose(mg["actor"][0][1], 1.0)

    # 3. Chrono Studio MJCF inspector + pipeline translator
    with tempfile.TemporaryDirectory() as td:
        xml_p = pathlib.Path(td) / "quad.xml"
        xml_p.write_text(QUADRUPED_XML, encoding="utf-8")
        info = inspect_mjcf(str(xml_p))
        assert info["nb"] == 13 and info["nq"] == 19 and info["nv"] == 18 and info["nu"] == 12, info
        tr = generate_translated_pipeline({"source_framework": "rsl_rl", "target_hardware": "nvidia_h100", "xml_path": str(xml_p)})
        assert "from chrono import ChronoPhysics, ChronoPPO, extract_mujoco_model" in tr["script"]
        assert "train_chrono.py" in tr["bash_cmd"]
        tr_px = generate_translated_pipeline({"framework": "physx_isaac", "gpu": "l4", "xml_path": "unitree_go2.usda"})
        tr_nw = generate_translated_pipeline({"framework": "newton", "gpu": "l4", "xml_path": "scene.json"})
        assert "from_physx_usd" in tr_px["script"] and "from_newton" in tr_nw["script"]

    # 4. Built-in starter robots, chrono-build backend detection & Colab notebook JSON + AST validity
    import ast, json
    from chrono import BUILTIN_ROBOTS, detect_build_backend
    assert "quadruped" in BUILTIN_ROBOTS and "fixed_arm" in BUILTIN_ROBOTS
    assert detect_build_backend() in ("cuda", "rocm", "metal")
    nb_path = REPO_ROOT / "examples" / "chrono_v2_quickstart.ipynb"
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb_data.get("cells", []) if c.get("cell_type") == "code"]
    assert nb_data.get("nbformat") == 4 and len(code_cells) >= 1
    for cell in code_cells:
        ast.parse("".join(cell["source"]))

    print(f"[PASS] CPU-only SDK checks passed (chrono v{chrono.__version__}, DDP Chan merge, Studio inspector/translator, Gym starters & Colab nb).")


def test_gpu_live(backend: str) -> None:
    import mujoco
    from chrono import ChronoPhysics, ChronoPPO, extract_mujoco_model

    # 1. Quadruped free-fall + floor contact parity vs MuJoCo
    m_q = mujoco.MjModel.from_xml_string(QUADRUPED_XML)
    d_q = mujoco.MjData(m_q)
    cm_q = extract_mujoco_model(m_q)
    sim_q = ChronoPhysics(cm_q, B=4, backend=backend)
    try:
        q0 = m_q.qpos0.astype(np.float32).copy()
        v0 = np.zeros((m_q.nv,), dtype=np.float32)
        u0 = np.zeros((m_q.nu,), dtype=np.float32)
        d_q.qpos[:], d_q.qvel[:], d_q.ctrl[:] = q0, v0, u0
        sim_q.set_state(np.broadcast_to(q0, (4, m_q.nq)).copy(), np.broadcast_to(v0, (4, m_q.nv)).copy(), np.broadcast_to(u0, (4, m_q.nu)).copy())
        for _ in range(25):
            for _ in range(5):
                mujoco.mj_step(m_q, d_q)
            sim_q.step(1, decimation=5, pg_iters=16, sync=True)
        out_q = sim_q.get_state()
        dz_mm = abs(float(out_q["qpos"][0, 2] - d_q.qpos[2])) * 1000.0
        print(f"[GPU] Quadruped 25-step parity ({sim_q.backend_name} / {sim_q.device_name}): |dz|={dz_mm:.3f} mm, ncon={int(out_q['ncon'][0])}")
        assert dz_mm < 5.0, f"Quadruped parity exceeded 5mm: {dz_mm:.3f}mm"
    finally:
        sim_q.close()

    # 1b. Gymnasium-compatible make_env smoke test (--accurate + ChronoDR)
    from chrono import make_env
    genv = make_env("quadruped", num_envs=4, backend=backend, mode="accurate", dr=True, dr_strength=0.5)
    try:
        gobs, ginfo = genv.reset(seed=7)
        assert gobs.shape == (4, genv.obs_dim) and ginfo["mode"] == "accurate"
        gobs2, grew, gterm, gtrunc, _ = genv.step(np.zeros((4, genv.act_dim), dtype=np.float32))
        assert gobs2.shape == gobs.shape and grew.shape == (4,) and gterm.shape == (4,) and gtrunc.shape == (4,)
        print(f"[GPU] ChronoVecEnv make_env('quadruped', --accurate, DR) verified: obs={gobs2.shape}, rew={float(grew.mean()):+.3f}")
    finally:
        genv.close()

    # 2. Fixed-base 2-DoF arm parity vs MuJoCo
    m_a = mujoco.MjModel.from_xml_string(FIXED_ARM_XML)
    d_a = mujoco.MjData(m_a)
    cm_a = extract_mujoco_model(m_a)
    sim_a = ChronoPhysics(cm_a, B=2, backend=backend)
    try:
        q0 = np.array([0.4, -0.6], dtype=np.float32)
        v0 = np.zeros((2,), dtype=np.float32)
        u0 = np.array([-0.3, 0.5], dtype=np.float32)
        d_a.qpos[:], d_a.qvel[:], d_a.ctrl[:] = q0, v0, u0
        sim_a.set_state(np.broadcast_to(q0, (2, 2)).copy(), np.broadcast_to(v0, (2, 2)).copy(), np.broadcast_to(u0, (2, 2)).copy())
        for _ in range(25):
            for _ in range(5):
                mujoco.mj_step(m_a, d_a)
            sim_a.step(1, decimation=5, pg_iters=8, sync=True)
        out_a = sim_a.get_state()
        max_dq = float(np.max(np.abs(out_a["qpos"][0] - d_a.qpos)))
        print(f"[GPU] Fixed-base Arm 25-step parity: max|dq|={max_dq:.6f} rad")
        assert max_dq < 1e-2, f"Fixed-arm parity exceeded 1e-2 rad: {max_dq}"
    finally:
        sim_a.close()

    # 3. Standalone GPU PPO learning + checkpoint round-trip
    B, T, obs_d, act_d = 128, 16, 12, 4
    rng = np.random.default_rng(7)
    ppo = ChronoPPO(obs_dim=obs_d, act_dim=act_d, hidden_dims=(64, 64, 32), num_envs=B, steps_per_env=T, backend=backend)
    try:
        tgt = rng.uniform(-0.5, 0.5, size=(B, act_d)).astype(np.float32)
        st = np.zeros((B, obs_d), dtype=np.float32)
        st[:, :act_d] = tgt
        ob, ac, lp, mn, sd, vl, rw, dn = (
            np.empty((T, B, obs_d), np.float32), np.empty((T, B, act_d), np.float32),
            np.empty((T, B), np.float32), np.empty((T, B, act_d), np.float32),
            np.empty((T, B, act_d), np.float32), np.empty((T, B), np.float32),
            np.empty((T, B), np.float32), np.zeros((T, B), np.float32),
        )
        r_first, r_last = 0.0, 0.0
        for it in range(25):
            for t in range(T):
                o = ppo.act(st)
                ob[t], ac[t], lp[t], mn[t], sd[t], vl[t] = st, o["actions"], o["log_prob"], o["mean"], o["std"], o["values"]
                rw[t] = np.exp(-2.0 * np.sum((o["actions"] - tgt) ** 2, axis=1))
            ppo.update(ob, ac, lp, mn, sd, vl, rw, dn, st)
            if it == 0:
                r_first = float(rw.mean())
            if it == 24:
                r_last = float(rw.mean())
        print(f"[GPU] Standalone ChronoPPO 25-iter reward: {r_first:.4f} -> {r_last:.4f}")
        assert r_last > r_first + 0.05, f"PPO failed to improve: {r_first:.4f} -> {r_last:.4f}"
        sd0 = ppo.get_state_dict()
        ppo.set_state_dict(sd0, reset_optimizer=True)
        sd1 = ppo.get_state_dict()
        diff = max(float(np.max(np.abs(a[0] - b[0]))) for a, b in zip(sd0["actor"], sd1["actor"]))
        assert diff == 0.0, f"State round-trip diff={diff}"
    finally:
        ppo.close()
    print("[PASS] ALL LIVE GPU SDK CHECKS PASSED!")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    args = ap.parse_args()

    test_cpu_only()
    if not args.cpu_only:
        test_gpu_live(args.backend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
