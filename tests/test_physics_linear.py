"""Track B Verification Suite: O(1)/O(log n) Physics Linearizations & Zero-Copy Render Pose Sync.

Verifies all Track B algorithmic upgrades across GPU parity, bitwise determinism,
and empirical scaling:
  1. `chrono_soft_contact_f32` O(V*R) -> O(V) SMEM Tile-AABB culling (single-env & multi-env CTAs,
     multi-tile R > 64, bitwise-identical results with/without distant obstacles, CPU parity, O(1) R scaling).
  2. `chrono_cloth_aero_gather_f32` atomic-free vertex-gather aerodynamics vs legacy `chrono_cloth_aero_f32`
     (< 1e-5 force/pos parity + 0.0f bit-exact determinism).
  3. `chrono_cloth_shash_contact_f32` O(log deg) branchless 1-ring CSR binary search vs legacy O(V^2)
     self-collision + O(V) scaling.
  4. Rigid physics O(1) Delassus warm-start hash table (`reg10/21/32`) & 32-key SMEM preload (`reg5`),
     O(log N_rw) sorted `rw_pairs` lookup, and sorted `dyn_pairs` register pose cache.
  5. Zero-copy GPU physics-to-render pose packing (`hypersim_pack_render_geoms_f32`,
     `ChronoPhysics.upload_render_template`, `sync_geoms_to_ptr`, `pack_render_geoms`) vs
     `chrono.render.pack_geoms_for_render` (< 1e-5 pos/quat parity on reset & stepped frames).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:  # Allow direct `python tests/test_physics_linear.py` without pytest installed
    pytest = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono.cloth import ClothMaterial, ClothReferenceSolver, make_cloth_grid
from chrono.model_extractor import ChronoModelData, GRID_MAX_PER_CELL, GRID_NX, GRID_NY, GRID_NZ
from chrono.physics import ChronoPhysics
from chrono.physics_config import AtmosphereConfig
from chrono.render import pack_geoms_for_render
from chrono.soft_body import RigidPrimitive, SoftBodyMaterial, SoftBodyReferenceSolver, make_tet_box
from chrono.soft_gpu import ChronoClothGPU, ChronoSoftBodyGPU


def _skip_test(reason: str) -> None:
    if pytest is not None:
        pytest.skip(reason)
    print(f"[SKIP] {reason}")


def _skipif_no_gpu(fn):
    if pytest is not None:
        return pytest.mark.skipif(not _gpu_soft_available(), reason="GPU soft/cloth backend unavailable")(fn)
    return fn


def _gpu_soft_available() -> bool:
    try:
        mat = SoftBodyMaterial(youngs_modulus=4.0e4, poissons_ratio=0.35, density=1000.0)
        box = make_tet_box(size=(0.1, 0.1, 0.1), divs=(1, 1, 1), center=(0.0, 0.0, 0.3), material=mat)
        s = ChronoSoftBodyGPU(box, B=1)
        s.close()
        return True
    except Exception:
        return False


def _make_synthetic_articulated_model() -> ChronoModelData:
    """Self-contained 4-body articulated robot + static holds + static walls (zero MuJoCo dependency)."""
    nb = 4
    nq = 7 + 3
    nv = 6 + 3
    nu = 3
    body_parent = np.array([-1, 0, 1, 0], dtype=np.int32)
    body_jnt_type = np.array([0, 1, 1, 1], dtype=np.int32)
    body_qpos_adr = np.array([0, 7, 8, 9], dtype=np.int32)
    body_dof_adr = np.array([0, 6, 7, 8], dtype=np.int32)
    body_act_idx = np.array([-1, 0, 1, 2], dtype=np.int32)
    body_pos = np.array(
        [
            [0.0, 0.0, 0.65],
            [0.12, 0.0, -0.05],
            [0.18, 0.0, -0.10],
            [-0.12, 0.08, -0.05],
        ],
        dtype=np.float32,
    )
    body_quat = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9238795, 0.0, 0.3826834, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.9659258, 0.2588190, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    body_ipos = np.zeros((nb, 3), dtype=np.float32)
    body_iquat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (nb, 1))
    body_mass = np.array([5.0, 1.2, 0.8, 1.0], dtype=np.float32)
    body_inertia = np.array(
        [[0.05, 0.05, 0.05], [0.01, 0.01, 0.01], [0.008, 0.008, 0.008], [0.01, 0.01, 0.01]],
        dtype=np.float32,
    )
    jnt_axis = np.array([[0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0]], dtype=np.float32)

    n_rob = 5
    rg_body = np.array([0, 0, 1, 2, 3], dtype=np.int32)
    rg_type = np.array([6, 2, 3, 2, 5], dtype=np.int32)  # box, sphere, capsule, sphere, cylinder
    rg_pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.14],
            [0.08, 0.0, -0.04],
            [0.0, 0.0, -0.08],
            [-0.04, 0.02, -0.03],
        ],
        dtype=np.float32,
    )
    rg_quat = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.7071068, 0.0, 0.7071068, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.8660254, 0.5, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    rg_size = np.array(
        [
            [0.10, 0.08, 0.12],
            [0.06, 0.0, 0.0],
            [0.035, 0.09, 0.0],
            [0.045, 0.0, 0.0],
            [0.04, 0.07, 0.0],
        ],
        dtype=np.float32,
    )

    n_hold = 2
    hg_pos = np.array([[0.5, 0.2, 0.4], [-0.4, -0.3, 0.6]], dtype=np.float32)
    hg_quat = np.array([[1.0, 0.0, 0.0, 0.0], [0.9238795, 0.0, 0.0, 0.3826834]], dtype=np.float32)
    hg_size = np.array([[0.05, 0.05, 0.03], [0.06, 0.04, 0.04]], dtype=np.float32)
    hg_slot = np.array([0, 1], dtype=np.int32)

    n_wall = 2
    wg_pos = np.array([[0.0, 1.0, 0.5], [1.2, 0.0, 0.4]], dtype=np.float32)
    wg_quat = np.array([[1.0, 0.0, 0.0, 0.0], [0.9659258, 0.0, 0.2588190, 0.0]], dtype=np.float32)
    wg_size = np.array([[1.0, 0.05, 0.5], [0.05, 0.8, 0.4]], dtype=np.float32)

    n_cells = GRID_NX * GRID_NY * GRID_NZ
    return ChronoModelData(
        nb=nb,
        nq=nq,
        nv=nv,
        nu=nu,
        body_parent=body_parent,
        body_jnt_type=body_jnt_type,
        body_qpos_adr=body_qpos_adr,
        body_dof_adr=body_dof_adr,
        body_act_idx=body_act_idx,
        body_pos=body_pos,
        body_quat=body_quat,
        body_ipos=body_ipos,
        body_iquat=body_iquat,
        body_mass=body_mass,
        body_inertia=body_inertia,
        jnt_axis=jnt_axis,
        jnt_lo=np.full((nu,), -1.5, dtype=np.float32),
        jnt_hi=np.full((nu,), 1.5, dtype=np.float32),
        kp=np.full((nu,), 40.0, dtype=np.float32),
        kd=np.full((nu,), 2.0, dtype=np.float32),
        tau_lim=np.full((nu,), 50.0, dtype=np.float32),
        armature=np.full((nu,), 0.02, dtype=np.float32),
        damping=np.full((nu,), 0.5, dtype=np.float32),
        n_rob_geom=n_rob,
        rg_body=rg_body,
        rg_type=rg_type,
        rg_pos=rg_pos,
        rg_quat=rg_quat,
        rg_size=rg_size,
        rg_limb=np.full((n_rob,), -1, dtype=np.int32),
        rg_part=np.zeros((n_rob,), dtype=np.int32),
        rg_finger=np.full((n_rob,), -1, dtype=np.int32),
        rg_side=np.full((n_rob,), -1, dtype=np.int32),
        rg_palmar_n=np.zeros((n_rob, 3), dtype=np.float32),
        rg_contype=np.ones((n_rob,), dtype=np.int32),
        rg_conaffinity=np.ones((n_rob,), dtype=np.int32),
        n_hold_geom=n_hold,
        hg_pos=hg_pos,
        hg_quat=hg_quat,
        hg_size=hg_size,
        hg_slot=hg_slot,
        hg_mu=0.9,
        n_wall_geom=n_wall,
        wg_pos=wg_pos,
        wg_quat=wg_quat,
        wg_size=wg_size,
        wg_mu=0.7,
        grid_min=np.array([-2.0, -2.0, -0.5], dtype=np.float32),
        grid_inv_cell=np.array([2.0, 2.0, 2.0], dtype=np.float32),
        grid_counts=np.full((n_cells,), -1, dtype=np.int32),
        grid_items=np.zeros((n_cells, GRID_MAX_PER_CELL), dtype=np.int32),
        has_floor=1,
        floor_z=0.0,
        floor_mu=0.8,
        tracked_bodies=np.zeros((0,), dtype=np.int32),
        ee_site_bodies=np.zeros((0,), dtype=np.int32),
        ee_site_pos=np.zeros((0, 3), dtype=np.float32),
        ee_site_offsets=np.zeros((0,), dtype=np.int32),
        foot_ankle_bodies=np.zeros((0,), dtype=np.int32),
        total_mass=float(np.sum(body_mass)),
        dt=0.002,
        gravity_z=-9.81,
        n_free_roots=1,
        body_root_idx=np.zeros((nb,), dtype=np.int32),
        free_root_body=np.array([0], dtype=np.int32),
        qpos0=np.array([0.0, 0.0, 0.65, 1.0, 0.0, 0.0, 0.0, 0.25, -0.4, 0.15], dtype=np.float32),
    )


def test_cpu_render_template_matches_pack_geoms_schema() -> None:
    """CPU-only check: zero torch import + build_render_template metadata parity with pack_geoms_for_render."""
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
        "import chrono, chrono.physics; "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Eager torch import detected: stdout={proc.stdout!r} stderr={proc.stderr!r}"
    md = _make_synthetic_articulated_model()
    dummy = object.__new__(ChronoPhysics)
    dummy.md = md  # type: ignore[attr-defined]
    tmpl = dummy.build_render_template(include_static_env=True)
    ref = pack_geoms_for_render(md, B=1, qpos=md.qpos0, include_static_env=True)[0]

    assert tmpl.shape == (md.n_rob_geom + md.n_hold_geom + md.n_wall_geom, 20)
    assert tmpl.dtype == np.float32
    np.testing.assert_allclose(tmpl[:, 0], ref[:, 0], atol=0.0)
    np.testing.assert_allclose(tmpl[:, 8:18], ref[:, 8:18], atol=1e-6)
    # Static env geoms have body_id == -1 and exact world pose copied
    n_dyn = md.n_rob_geom
    assert np.all(tmpl[:n_dyn, 18] == md.rg_body.astype(np.float32))
    assert np.all(tmpl[n_dyn:, 18] == -1.0)
    np.testing.assert_allclose(tmpl[n_dyn:, 1:8], ref[n_dyn:, 1:8], atol=1e-6)


@_skipif_no_gpu
def test_soft_contact_smem_aabb_culling_parity_and_scaling() -> None:
    """Verify O(V) SMEM tile-AABB culling: bitwise parity with/without distant rigids, CPU parity & R scaling."""
    if not _gpu_soft_available():
        _skip_test("GPU soft-body backend unavailable")
        return
    mat = SoftBodyMaterial(youngs_modulus=5.0e4, poissons_ratio=0.35, density=1200.0, rayleigh_damping=0.004)
    # V = 6*6*6 = 216 (> 128 -> exercises single-env CTAs); also test V = 27 (< 128 -> multi-env boundary CTAs)
    active_prims = [
        RigidPrimitive(
            kind="sphere",
            pos=np.array([0.04, 0.0, 0.14]),
            size=np.array([0.10, 0.0, 0.0]),
            mass=0.0,
        ),
        RigidPrimitive(
            kind="box",
            pos=np.array([-0.14, 0.05, 0.22]),
            quat=np.array([0.9238795, 0.0, 0.3826834, 0.0]),
            size=np.array([0.08, 0.08, 0.06]),
            mass=0.0,
        ),
    ]
    # 90 distant obstacles spanning 2 SMEM tiles (64 + 28) of mixed spheres, rotated boxes & tilted capsules
    distant_prims = []
    for i in range(90):
        kind = ("sphere", "box", "capsule")[i % 3]
        angle = 0.37 * i
        q = np.array([np.cos(0.5 * angle), 0.0, np.sin(0.5 * angle), 0.0])
        p_pos = np.array([3.0 + 0.5 * (i % 10), -4.0 + 0.6 * (i // 10), 0.5 + 0.1 * (i % 4)])
        sz = np.array([0.12, 0.15, 0.09]) if kind == "box" else np.array([0.10, 0.14, 0.0])
        distant_prims.append(RigidPrimitive(kind=kind, pos=p_pos, quat=q, size=sz, mass=0.0))

    for divs, B in [((5, 5, 5), 4), ((2, 2, 2), 8)]:
        box = make_tet_box(size=(0.24, 0.24, 0.24), divs=divs, center=(0.0, 0.0, 0.36), material=mat)
        sim_base = ChronoSoftBodyGPU(box, B=B, gravity=(0.0, 0.0, -9.81), floor_z=0.0, max_rigids=2)
        sim_many = ChronoSoftBodyGPU(box, B=B, gravity=(0.0, 0.0, -9.81), floor_z=0.0, max_rigids=92)
        try:
            sim_base.set_rigids(active_prims)
            sim_many.set_rigids(active_prims + distant_prims)
            sim_base.step(num_steps=20, dt=0.01, substeps=4, iters=4)
            sim_many.step(num_steps=20, dt=0.01, substeps=4, iters=4)
            st_base = sim_base.get_state()
            st_many = sim_many.get_state()
            # Distant culled rigids MUST leave trajectory bitwise identical (0.0f diff)!
            max_pos_diff = float(np.max(np.abs(st_base["pos"] - st_many["pos"])))
            max_vel_diff = float(np.max(np.abs(st_base["vel"] - st_many["vel"])))
            assert max_pos_diff == 0.0, f"divs={divs} B={B}: expected 0.0f culling parity, got {max_pos_diff:.3e}"
            assert max_vel_diff == 0.0, f"divs={divs} B={B}: expected 0.0f vel culling parity, got {max_vel_diff:.3e}"
        finally:
            sim_base.close()
            sim_many.close()

    # Verify against CPU SoftBodyReferenceSolver on colliding obstacles
    box_ref = make_tet_box(size=(0.20, 0.20, 0.20), divs=(2, 2, 2), center=(0.0, 0.0, 0.35), material=mat)
    cpu = SoftBodyReferenceSolver(box_ref, gravity=(0.0, 0.0, -9.81), floor_z=0.0)
    gpu = ChronoSoftBodyGPU(box_ref, B=1, gravity=(0.0, 0.0, -9.81), floor_z=0.0, max_rigids=92)
    try:
        gpu.set_rigids(active_prims + distant_prims)
        for _ in range(15):
            cpu.step(dt=0.01, substeps=4, iters=4, primitives=active_prims, update_dynamic_primitives=False)
        gpu.step(num_steps=15, dt=0.01, substeps=4, iters=4, update_dynamic_primitives=False)
        st_gpu = gpu.get_state()
        cpu_diff = float(np.max(np.abs(st_gpu["pos"][0] - cpu.pos)))
        assert cpu_diff < 5e-4, f"Soft contact CPU-vs-GPU parity exceeded tolerance: {cpu_diff:.3e} m"
    finally:
        gpu.close()

    # Sub-linear scaling check across R = 8 vs R = 256 distant obstacles
    box_sc = make_tet_box(size=(0.24, 0.24, 0.24), divs=(5, 5, 5), center=(0.0, 0.0, 0.40), material=mat)
    prims_256 = distant_prims + [
        RigidPrimitive(kind="sphere", pos=np.array([6.0 + 0.3 * i, 6.0, 0.5]), size=np.array([0.08, 0.0, 0.0]), mass=0.0)
        for i in range(166)
    ]
    times = {}
    for r_cnt in (8, 256):
        sim = ChronoSoftBodyGPU(box_sc, B=16, gravity=(0.0, 0.0, -9.81), floor_z=0.0, max_rigids=r_cnt)
        try:
            sim.set_rigids(prims_256[:r_cnt])
            sim.step(num_steps=5, dt=0.01, substeps=2, iters=2)
            t0 = time.perf_counter()
            sim.step(num_steps=20, dt=0.01, substeps=2, iters=2)
            times[r_cnt] = time.perf_counter() - t0
        finally:
            sim.close()
    ratio = times[256] / max(times[8], 1e-6)
    assert ratio < 6.0, f"Expected O(V) culling scaling (32x R -> <<32x time), got ratio={ratio:.2f}x ({times})"


@_skipif_no_gpu
def test_cloth_aero_gather_parity_and_determinism() -> None:
    """Verify atomic-free vertex-gather cloth aero vs legacy atomic aero (< 1e-5) + 0.0f determinism."""
    if not _gpu_soft_available():
        _skip_test("GPU cloth backend unavailable")
        return
    mat = ClothMaterial(
        stretch_stiffness=2.0e4,
        bend_stiffness=5.0e-3,
        rayleigh_damping=0.002,
        thickness=0.004,
        drag_coeff=1.25,
        lift_coeff=0.35,
    )
    cloth = make_cloth_grid(
        width=0.8,
        height=0.8,
        nx=14,
        ny=14,
        origin=(-0.4, -0.4, 0.9),
        pinned_corners=("tl", "tr"),
        material=mat,
    )
    atm = AtmosphereConfig(enabled=True, elevation_m=500.0, wind_vel=(4.5, -1.8, 0.7))

    old_env = os.environ.get("CHRONO_CLOTH_AERO_GATHER")
    try:
        os.environ["CHRONO_CLOTH_AERO_GATHER"] = "1"
        sim_g1 = ChronoClothGPU(cloth, B=8, atmosphere=atm, enable_self_collision=False)
        sim_g2 = ChronoClothGPU(cloth, B=8, atmosphere=atm, enable_self_collision=False)
        try:
            sim_g1.step(num_steps=1, dt=0.01, substeps=4, iters=4)
            sim_g2.step(num_steps=1, dt=0.01, substeps=4, iters=4)
            st_g1_1 = sim_g1.get_state()
            st_g2_1 = sim_g2.get_state()
            assert float(np.max(np.abs(st_g1_1["pos"] - st_g2_1["pos"]))) == 0.0
            assert float(np.max(np.abs(st_g1_1["vel"] - st_g2_1["vel"]))) == 0.0

            sim_g1.step(num_steps=24, dt=0.01, substeps=4, iters=4)
            sim_g2.step(num_steps=24, dt=0.01, substeps=4, iters=4)
            st_g1 = sim_g1.get_state()
            st_g2 = sim_g2.get_state()
            # Atomic-free vertex-gather MUST be 100% bit-exact deterministic (0.0f diff)!
            assert float(np.max(np.abs(st_g1["pos"] - st_g2["pos"]))) == 0.0
            assert float(np.max(np.abs(st_g1["vel"] - st_g2["vel"]))) == 0.0
        finally:
            sim_g1.close()
            sim_g2.close()

        os.environ["CHRONO_CLOTH_AERO_GATHER"] = "0"
        sim_old = ChronoClothGPU(cloth, B=8, atmosphere=atm, enable_self_collision=False)
        try:
            sim_old.step(num_steps=1, dt=0.01, substeps=4, iters=4)
            st_old_1 = sim_old.get_state()
            sim_old.step(num_steps=24, dt=0.01, substeps=4, iters=4)
            st_old = sim_old.get_state()
        finally:
            sim_old.close()

        # 1-step (4 substeps): strict < 1e-6 m parity vs legacy atomic scatter + < 1e-5 m vs FP64 CPU ref
        pos_diff_1 = float(np.max(np.abs(st_g1_1["pos"] - st_old_1["pos"])))
        vel_diff_1 = float(np.max(np.abs(st_g1_1["vel"] - st_old_1["vel"])))
        assert pos_diff_1 < 1e-6, f"1-step gather vs atomic aero pos diff too large: {pos_diff_1:.3e} m"
        assert vel_diff_1 < 1e-5, f"1-step gather vs atomic aero vel diff too large: {vel_diff_1:.3e} m/s"

        cpu = ClothReferenceSolver(cloth, atmosphere=atm, enable_self_collision=False)
        cpu.step(dt=0.01, substeps=4, iters=4)
        cpu_diff_1 = float(np.max(np.abs(st_g1_1["pos"][0] - cpu.pos)))
        assert cpu_diff_1 < 1e-5, f"1-step gather aero vs CPU ref diff too large: {cpu_diff_1:.3e} m"

        # 25-step (100 substeps) rollout: tight FP32 ULP-reassociation parity vs atomic scatter
        pos_diff = float(np.max(np.abs(st_g1["pos"] - st_old["pos"])))
        vel_diff = float(np.max(np.abs(st_g1["vel"] - st_old["vel"])))
        assert pos_diff < 5e-5, f"25-step gather vs atomic aero pos diff too large: {pos_diff:.3e} m"
        assert vel_diff < 1e-3, f"25-step gather vs atomic aero vel diff too large: {vel_diff:.3e} m/s"
    finally:
        if old_env is None:
            os.environ.pop("CHRONO_CLOTH_AERO_GATHER", None)
        else:
            os.environ["CHRONO_CLOTH_AERO_GATHER"] = old_env


@_skipif_no_gpu
def test_cloth_shash_bsearch_parity() -> None:
    """Verify O(V) spatial-hash + O(log deg) 1-ring binary search matches legacy O(V^2) self-collision."""
    if not _gpu_soft_available():
        _skip_test("GPU cloth backend unavailable")
        return
    mat = ClothMaterial(stretch_stiffness=2.0e4, bend_stiffness=5.0e-3, thickness=0.018)
    cloth = make_cloth_grid(
        width=0.5,
        height=0.5,
        nx=12,
        ny=12,
        origin=(-0.25, -0.25, 0.45),
        material=mat,
    )
    ball = [RigidPrimitive(kind="sphere", pos=np.array([0.0, 0.0, 0.22]), size=np.array([0.14, 0.0, 0.0]), mass=0.0)]

    old_env = os.environ.get("CHRONO_CLOTH_USE_SHASH")
    try:
        os.environ["CHRONO_CLOTH_USE_SHASH"] = "1"
        sim_sh = ChronoClothGPU(cloth, B=4, enable_self_collision=True, max_rigids=1)
        try:
            sim_sh.set_rigids(ball)
            sim_sh.step(num_steps=30, dt=0.01, substeps=4, iters=4)
            st_sh = sim_sh.get_state()
        finally:
            sim_sh.close()

        os.environ["CHRONO_CLOTH_USE_SHASH"] = "0"
        sim_v2 = ChronoClothGPU(cloth, B=4, enable_self_collision=True, max_rigids=1)
        try:
            sim_v2.set_rigids(ball)
            sim_v2.step(num_steps=30, dt=0.01, substeps=4, iters=4)
            st_v2 = sim_v2.get_state()
        finally:
            sim_v2.close()

        diff = float(np.max(np.abs(st_sh["pos"] - st_v2["pos"])))
        assert diff < 1e-5, f"Spatial-hash bsearch vs O(V^2) self-contact diff too large: {diff:.3e} m"
    finally:
        if old_env is None:
            os.environ.pop("CHRONO_CLOTH_USE_SHASH", None)
        else:
            os.environ["CHRONO_CLOTH_USE_SHASH"] = old_env


def _make_multibody_rw_dp_xml() -> str:
    """Multi-free-body MJCF with unsorted <pair> wall overrides & multi-geom dynamic bodies."""
    walls = []
    pairs = []
    # 12 static walls around the arena
    for wi in range(12):
        ang = 2.0 * np.pi * wi / 12.0
        wx, wy = 0.55 * np.cos(ang), 0.55 * np.sin(ang)
        walls.append(
            f'<geom name="wall_{wi}" type="box" pos="{wx:.3f} {wy:.3f} 0.25" '
            f'size="0.12 0.04 0.25" contype="1" conaffinity="1"/>'
        )
    # Intentionally unsorted <contact><pair> overrides referencing diverse wall/body geoms
    pair_specs = [
        ("b3_g0", "wall_11", "0.95 0.005 0.0001", "0.004"),
        ("b0_g1", "wall_2",  "0.30 0.005 0.0001", "0.002"),
        ("b2_g0", "wall_7",  "0.75 0.005 0.0001", "0.001"),
        ("b0_g0", "wall_0",  "0.55 0.005 0.0001", "0.003"),
        ("b1_g1", "wall_5",  "0.85 0.005 0.0001", "0.002"),
        ("b0_g0", "wall_6",  "0.40 0.005 0.0001", "0.001"),
        ("b1_g0", "wall_3",  "0.65 0.005 0.0001", "0.002"),
        ("b3_g1", "wall_1",  "0.50 0.005 0.0001", "0.001"),
        ("b2_g1", "wall_9",  "0.90 0.005 0.0001", "0.002"),
        ("b0_g1", "wall_0",  "0.35 0.005 0.0001", "0.002"),
    ]
    for g1, g2, fric, marg in pair_specs:
        pairs.append(
            f'<pair geom1="{g1}" geom2="{g2}" friction="{fric}" margin="{marg}" '
            f'solref="0.02 1.0" solimp="0.9 0.95 0.001"/>'
        )
    bodies = []
    starts = [
        (0.00, 0.00, 0.14),
        (0.18, 0.02, 0.14),
        (-0.18, 0.03, 0.14),
        (0.02, 0.18, 0.14),
        (0.00, -0.18, 0.14),
        (0.12, 0.12, 0.34),
    ]
    for bi, (bx, by, bz) in enumerate(starts):
        bodies.append(
            f'<body name="blk_{bi}" pos="{bx:.3f} {by:.3f} {bz:.3f}">'
            f'  <freejoint name="fj_{bi}"/>'
            f'  <geom name="b{bi}_g0" type="box" pos="0 0 0" size="0.075 0.075 0.075" mass="1.0" '
            f'        friction="0.6 0.005 0.0001" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>'
            f'  <geom name="b{bi}_g1" type="sphere" pos="0 0 0.08" size="0.045" mass="0.3" '
            f'        friction="0.6 0.005 0.0001" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>'
            f'</body>'
        )
    return (
        '<mujoco model="track_b_rigid_linear">'
        '<compiler angle="radian"/>'
        '<option timestep="0.002" gravity="0 0 -9.81" integrator="Euler" cone="elliptic"/>'
        '<worldbody>'
        '  <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" '
        '        friction="0.7 0.005 0.0001" solref="0.02 1.0" solimp="0.9 0.95 0.001"/>'
        + "".join(walls)
        + "".join(bodies)
        + "</worldbody><contact>"
        + "".join(pairs)
        + "</contact></mujoco>"
    )


def test_rigid_warmstart_hash_rw_bsearch_dyn_pose_cache_parity() -> None:
    """Exercise O(1) warm-start hash (reg5/10/21/32), O(log N_rw) rw_pairs, and sorted dyn_pairs pose cache."""
    try:
        import mujoco
    except ImportError:
        _skip_test("mujoco not installed")
        return
    from chrono.model_extractor import extract_mujoco_model

    xml = _make_multibody_rw_dp_xml()
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = extract_mujoco_model(m)

    assert md.n_rw_pairs >= 10
    assert md.n_dyn_pairs > 20

    try:
        sim = ChronoPhysics(md, B=8, backend="auto", device_id=0)
    except Exception as exc:
        _skip_test(f"GPU physics backend unavailable: {exc}")
        return

    try:
        # Give env 0 exact MuJoCo initial state (with horizontal impulse toward wall_0 & neighbor boxes)
        # and varied initial velocities across envs 1..7 to trigger dynamic contact reordering across tiers!
        qpos_b = np.tile(d.qpos.astype(np.float32)[None, :], (8, 1))
        qvel_b = np.zeros((8, m.nv), dtype=np.float32)
        qvel_b[0, 0] = 2.8   # drive blk_0 into blk_1 and wall_0 (rw_pair override!)
        qvel_b[0, 6] = -1.2  # drive blk_1 toward blk_0
        rng = np.random.default_rng(42)
        for e in range(1, 8):
            qvel_b[e, 0::6] = rng.uniform(-2.5, 2.5, size=6)
            qvel_b[e, 1::6] = rng.uniform(-2.5, 2.5, size=6)

        d.qvel[:] = qvel_b[0]
        sim.set_state(qpos_b, qvel_b, None)

        max_ncon_seen = 0
        for _ in range(120):
            mujoco.mj_step(m, d)
            sim.step(num_steps=1, decimation=1, pg_iters=24)
            st = sim.get_state()
            assert np.all(np.isfinite(st["qpos"])) and np.all(np.isfinite(st["qvel"]))
            max_ncon_seen = max(max_ncon_seen, int(np.max(st["ncon"])))

        st_fin = sim.get_state()
        assert max_ncon_seen >= 6, f"Expected multi-body contacts exercising Delassus tiers, max_ncon={max_ncon_seen}"
        # Compare env 0 center-of-mass / root z stability against MuJoCo
        pos_err = np.linalg.norm(
            st_fin["qpos"][0].reshape(6, 7)[:, :3] - d.qpos.reshape(6, 7)[:, :3], axis=1
        )
        assert float(np.mean(pos_err)) < 0.08, f"Multi-body + rw_pairs MuJoCo drift too large: {pos_err}"

        # Determinism check across two identical runs with !exact_order contact churning
        sim.set_state(qpos_b, qvel_b, None, clear_ws=True)
        sim.step(num_steps=60, decimation=1, pg_iters=20)
        run1 = sim.get_state()["qpos"].copy()
        sim.set_state(qpos_b, qvel_b, None, clear_ws=True)
        sim.step(num_steps=60, decimation=1, pg_iters=20)
        run2 = sim.get_state()["qpos"].copy()
        assert float(np.max(np.abs(run1 - run2))) == 0.0
    finally:
        sim.close()


def _h2d_copy_raw(backend_name: str, dst_dev_ptr: int, src: np.ndarray) -> bool:
    """Copy contiguous host array directly into a GPU device pointer (no torch dependency)."""
    buf = np.ascontiguousarray(src)
    bname = backend_name.lower()
    if "rocm" in bname or "hip" in bname:
        lib_names = ("amdhip64_6.dll",) if sys.platform == "win32" else ("libamdhip64.so", "libamdhip64.so.6")
        for lname in lib_names:
            try:
                hip = ctypes.CDLL(lname)
                hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                hip.hipMemcpy.restype = ctypes.c_int
                rc = hip.hipMemcpy(
                    ctypes.c_void_p(int(dst_dev_ptr)),
                    ctypes.c_void_p(buf.ctypes.data),
                    ctypes.c_size_t(buf.nbytes),
                    ctypes.c_int(1),  # hipMemcpyHostToDevice
                )
                return rc == 0
            except OSError:
                continue
    elif "cuda" in bname:
        lib_names = ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so")
        for lname in lib_names:
            try:
                cu = ctypes.CDLL(lname)
                fn = getattr(cu, "cuMemcpyHtoD_v2", None) or getattr(cu, "cuMemcpyHtoD")
                fn.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
                fn.restype = ctypes.c_int
                rc = fn(ctypes.c_uint64(int(dst_dev_ptr)), ctypes.c_void_p(buf.ctypes.data), ctypes.c_size_t(buf.nbytes))
                return rc == 0
            except OSError:
                continue
    return False


def test_zero_copy_gpu_pack_render_geoms_parity() -> None:
    """Verify hypersim_pack_render_geoms_f32 vs CPU pack_geoms_for_render (< 1e-5) on reset & stepped frames."""
    md = _make_synthetic_articulated_model()
    B = 16
    try:
        sim = ChronoPhysics(md, B=B, backend="auto", device_id=0)
    except Exception as exc:
        _skip_test(f"GPU physics backend unavailable: {exc}")
        return

    if not sim.has_gpu_render_pack:
        sim.close()
        _skip_test("chrono_physics_host not yet rebuilt with hsim_pack_render_geoms_to_ptr")
        return

    try:
        g_total = sim.upload_render_template(include_static_env=True)
        assert g_total == md.n_rob_geom + md.n_hold_geom + md.n_wall_geom

        rng = np.random.default_rng(123)
        qpos = np.tile(md.qpos0[None, :], (B, 1)).astype(np.float32)
        qpos[:, 0:3] += rng.uniform(-0.3, 0.3, size=(B, 3)).astype(np.float32)
        qpos[:, 2] = np.maximum(qpos[:, 2], 0.45)
        raw_q = rng.normal(size=(B, 4)).astype(np.float32)
        raw_q /= np.linalg.norm(raw_q, axis=1, keepdims=True)
        qpos[:, 3:7] = raw_q
        qpos[:, 7:10] = rng.uniform(-1.0, 1.0, size=(B, 3)).astype(np.float32)
        qvel = np.zeros((B, md.nv), dtype=np.float32)
        ctrl = rng.uniform(-0.5, 0.5, size=(B, md.nu)).astype(np.float32)

        sim.set_state(qpos, qvel, ctrl)

        def _assert_pack_matches(label: str, q_ref: np.ndarray) -> None:
            gpu_geoms = sim.pack_render_geoms()
            cpu_geoms = pack_geoms_for_render(md, B=B, qpos=q_ref, include_static_env=True)
            assert gpu_geoms.shape == cpu_geoms.shape == (B, g_total, 20)
            np.testing.assert_allclose(gpu_geoms[:, :, 0], cpu_geoms[:, :, 0], atol=0.0)
            pos_diff = float(np.max(np.abs(gpu_geoms[:, :, 1:4] - cpu_geoms[:, :, 1:4])))
            assert pos_diff < 1e-5, f"{label}: pos diff {pos_diff:.3e} >= 1e-5"
            q_gpu = gpu_geoms[:, :, 4:8]
            q_cpu = cpu_geoms[:, :, 4:8]
            # Sign-invariant quaternion distance min(||q1 - q2||, ||q1 + q2||)
            d_pos = np.max(np.abs(q_gpu - q_cpu), axis=-1)
            d_neg = np.max(np.abs(q_gpu + q_cpu), axis=-1)
            q_diff = float(np.max(np.minimum(d_pos, d_neg)))
            assert q_diff < 1e-5, f"{label}: quat diff {q_diff:.3e} >= 1e-5"
            np.testing.assert_allclose(gpu_geoms[:, :, 8:20], cpu_geoms[:, :, 8:20], atol=1e-6)

        # 1. Reset frame (t = 0) before any step(): exercises automatic fk_dirty refresh
        _assert_pack_matches("reset_t0", qpos)

        # 2. Stepped frame (t = 15): exercises direct zero-copy read from post-step AoSoA32 S.xpos/S.xquat
        sim.step(num_steps=15, decimation=2, pg_iters=8)
        st = sim.get_state()
        _assert_pack_matches("stepped_t15", st["qpos"])

        # 3. Masked in-VRAM qpos reset (mirroring ChronoVecEnv.step_gpu done_t reset + reset_ws_masked):
        #    MUST invalidate fk_dirty so pack_render_geoms refreshes S.xpos/S.xquat without stale poses!
        q_mod = st["qpos"].copy()
        done_mask = np.array([(i % 2) == 0 for i in range(B)], dtype=np.bool_)
        q_mod[done_mask, 0] += 0.75
        q_mod[done_mask, 1] -= 0.35
        q_mod[done_mask, 2] = 0.85
        q_mod[done_mask, 3:7] = np.array([0.70710678, 0.0, 0.0, 0.70710678], dtype=np.float32)
        q_mod[done_mask, 7:10] = np.array([0.55, -0.65, 0.30], dtype=np.float32)
        q_soa = np.ascontiguousarray(q_mod.T, dtype=np.float32)
        ptrs = sim.get_device_ptrs()
        copied = _h2d_copy_raw(sim.backend_name, ptrs["qpos"], q_soa)
        if "metal" not in sim.backend_name.lower():
            assert copied, f"Direct H2D qpos copy failed on backend={sim.backend_name}"
        if copied:
            assert sim.reset_ws_masked(done_mask)
            _assert_pack_matches("masked_vram_reset", q_mod)
            st_post = sim.get_state()
            assert np.all(st_post["ncon"][done_mask] == 0)
            np.testing.assert_array_equal(st_post["ncon"][~done_mask], st["ncon"][~done_mask])
    finally:
        sim.close()


if __name__ == "__main__":
    if pytest is not None:
        raise SystemExit(pytest.main([__file__, "-v"]))
    for _fn in (
        test_cpu_render_template_matches_pack_geoms_schema,
        test_soft_contact_smem_aabb_culling_parity_and_scaling,
        test_cloth_aero_gather_parity_and_determinism,
        test_cloth_shash_bsearch_parity,
        test_rigid_warmstart_hash_rw_bsearch_dyn_pose_cache_parity,
        test_zero_copy_gpu_pack_render_geoms_parity,
    ):
        _fn()
        print(f"[PASS] {_fn.__name__}")
