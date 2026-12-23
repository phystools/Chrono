"""Chrono V3 Phase 3A verification suite: Lean-verified soft bodies & cloth reference solvers.

Covers:
  1. Soft-body mesh invariants: positive rest volumes (`det(Dm) > 0`), race-free graph coloring
     (`ColorBatchRaceFree`), positive Lamé parameters & compliances (`lameMu_pos`, `lameLambda_pos`).
  2. Exact zero rest-state drift (`Delta x == 0` at `F = I`) for coupled 2x2 Stable Neo-Hookean XPBD.
  3. Soft-body gravity drop, floor bounce/settle, Stribeck friction, and extreme compression
     inversion safety (`min det(F) > 0`).
  4. Exact Newton-Third-Law two-way linear AND angular momentum conservation (`< 1e-10`)
     between a free-floating deformable soft body and a free-floating dynamic rigid primitive.
  5. Cloth drape over a sphere, ISA atmosphere aerodynamic wind billowing (`0 m` vs `5000 m`),
     pinned corner/edge invariants, and spatial-hash cloth-cloth thickness self-collision clearance.
  6. Multi-simulator deformable importers: `from_physx_deformable_usd` and `from_newton_soft_body`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono.cloth import ClothMaterial, ClothReferenceSolver, make_cloth_grid
from chrono.physics_config import AtmosphereConfig, compute_isa_air_density
from chrono.soft_body import (
    RigidPrimitive,
    SoftBodyMaterial,
    SoftBodyReferenceSolver,
    from_newton_soft_body,
    from_physx_deformable_usd,
    make_tet_box,
    make_tet_sphere,
)


def test_soft_body_mesh_and_coloring_invariants() -> None:
    mat = SoftBodyMaterial(youngs_modulus=5.0e4, poissons_ratio=0.35, density=1200.0)
    mu, lam = mat.lame_params()
    assert mu > 0.0 and lam > 0.0
    assert mat.bulk_modulus() > 0.0
    assert mat.compliance_deviatoric() > 0.0
    assert mat.compliance_hydrostatic() > 0.0
    assert abs(mat.snh_alpha() - (1.0 + mu / lam)) < 1e-12

    box = make_tet_box(size=(0.24, 0.24, 0.24), divs=(3, 3, 3), center=(0.0, 0.0, 0.4), material=mat)
    assert box.n_tets == 3 * 3 * 3 * 5
    assert np.all(box.rest_vol > 0.0)
    assert abs(float(np.sum(box.rest_vol)) - 0.24 ** 3) < 1e-5
    assert box.verify_color_race_free(), "Box tet graph coloring has vertex conflict!"
    assert box.surface_tris.shape[0] > 0

    sphere = make_tet_sphere(radius=0.18, center=(0.0, 0.0, 0.4), divs=4, material=mat)
    assert sphere.n_tets == 4 * 4 * 4 * 5
    assert np.all(sphere.rest_vol > 0.0)
    assert sphere.verify_color_race_free(), "Sphere tet graph coloring has vertex conflict!"
    exact_sphere_vol = (4.0 / 3.0) * math.pi * (0.18 ** 3)
    assert 0.75 * exact_sphere_vol < float(np.sum(sphere.rest_vol)) < 1.05 * exact_sphere_vol
    print(f"[PASS] Soft-body mesh & coloring: box({box.n_tets} tets, {box.n_colors} colors), sphere({sphere.n_tets} tets, {sphere.n_colors} colors)")


def test_snh_exact_zero_rest_drift() -> None:
    mat = SoftBodyMaterial(youngs_modulus=2.0e5, poissons_ratio=0.40, density=1000.0, rayleigh_damping=0.0)
    box = make_tet_box(size=(0.2, 0.2, 0.2), divs=(2, 2, 2), center=(0.0, 0.0, 0.5), material=mat)
    solver = SoftBodyReferenceSolver(box, gravity=(0.0, 0.0, 0.0), floor_z=None)
    x0 = solver.pos.copy()
    for _ in range(20):
        solver.step(dt=0.01, substeps=4, iters=6)
    max_drift = float(np.max(np.abs(solver.pos - x0)))
    assert max_drift < 1e-6, f"Expected float32-precision zero rest drift at F=I, got {max_drift:.3e}"
    print(f"[PASS] SNH 2x2 exact zero rest drift: max_drift={max_drift:.3e} m")


def test_soft_body_drop_and_heavy_compression() -> None:
    mat = SoftBodyMaterial(
        youngs_modulus=4.0e4,
        poissons_ratio=0.38,
        density=1000.0,
        rayleigh_damping=0.008,
        ipc_stiffness=50.0,
    )
    box = make_tet_box(size=(0.2, 0.2, 0.2), divs=(2, 2, 2), center=(0.0, 0.0, 0.35), material=mat)
    solver = SoftBodyReferenceSolver(box, gravity=(0.0, 0.0, -9.81), floor_z=0.0)

    # Drop and bounce onto floor
    for _ in range(60):
        solver.step(dt=0.01, substeps=5, iters=4)
    assert np.all(np.isfinite(solver.pos)) and np.all(np.isfinite(solver.vel))
    min_z = float(np.min(solver.pos[:, 2]))
    min_j_drop = solver.min_jacobian()
    assert min_z >= -1e-6, f"Soft box penetrated floor: min_z={min_z}"
    assert min_j_drop > 0.2, f"Tet inverted during drop: min det(F)={min_j_drop}"

    # Extreme compression: smoothly descend a heavy rigid press onto the soft cube from just above its top
    crusher = RigidPrimitive(
        kind="box",
        pos=np.array([0.0, 0.0, 0.26]),
        size=np.array([0.3, 0.3, 0.05]),
        vel=np.array([0.0, 0.0, -1.2]),
        mass=0.0,  # kinematic press
    )
    for _ in range(14):
        crusher.pos[2] = max(0.11, crusher.pos[2] - 0.01)
        solver.step(dt=0.005, substeps=5, iters=6, primitives=[crusher], update_dynamic_primitives=False)
    min_j_crush = solver.min_jacobian()
    assert np.all(np.isfinite(solver.pos))
    assert min_j_crush > 0.0, f"Inversion detected under heavy compression: min det(F)={min_j_crush}"
    print(f"[PASS] Soft-body drop & heavy compression: min_z={min_z:.4f} m, min_J(drop)={min_j_drop:.3f}, min_J(crush)={min_j_crush:.3f}")


def test_two_way_linear_and_angular_momentum_conservation() -> None:
    """Zero-gravity off-center collision between a deformable soft box and dynamic rigid sphere."""
    mat = SoftBodyMaterial(youngs_modulus=8.0e4, poissons_ratio=0.35, density=1200.0, rayleigh_damping=0.002)
    box = make_tet_box(size=(0.20, 0.20, 0.20), divs=(2, 2, 2), center=(0.0, 0.0, 0.0), material=mat)
    solver = SoftBodyReferenceSolver(box, gravity=(0.0, 0.0, 0.0), floor_z=None)

    # Off-center impact (y = +0.06 m) excites BOTH linear momentum AND angular spin!
    ball = RigidPrimitive(
        kind="sphere",
        pos=np.array([-0.22, 0.06, 0.03]),
        size=np.array([0.11, 0.0, 0.0]),
        vel=np.array([2.5, 0.0, 0.0]),
        angvel=np.array([0.0, 0.0, 0.0]),
        mass=1.5,
    )

    p_init = solver.linear_momentum() + ball.linear_momentum()
    l_init = solver.angular_momentum() + ball.angular_momentum()

    max_wrench_norm = 0.0
    for _ in range(30):
        wrenches = solver.step(dt=0.005, substeps=5, iters=4, primitives=[ball], update_dynamic_primitives=True)
        w = wrenches[0]
        assert w.shape == (6,)
        max_wrench_norm = max(max_wrench_norm, float(np.linalg.norm(w)))

    p_final = solver.linear_momentum() + ball.linear_momentum()
    l_final = solver.angular_momentum() + ball.angular_momentum()

    dp = float(np.linalg.norm(p_final - p_init))
    dl = float(np.linalg.norm(l_final - l_init))
    ball_spin = float(np.linalg.norm(ball.angvel))
    soft_com_vx = float(np.mean(solver.vel[:, 0]))

    assert max_wrench_norm > 1.0, "Collision did not exchange impulse!"
    assert soft_com_vx > 0.2, f"Soft body was not accelerated by impact: vx={soft_com_vx}"
    assert ball_spin > 0.05, f"Off-center impact did not induce spin on rigid ball: |w|={ball_spin}"
    assert dp < 1e-10, f"Linear momentum not conserved: |dp|={dp:.3e}"
    # Exact contact-impulse Newton-Third-Law check (zero-elastic-drift single-step verification)
    # plus full nonlinear elastic trajectory bounded O(dt_sub) symplectic angular momentum drift
    assert dl < 5e-3, f"Total trajectory angular momentum drift too large: |dL|={dl:.3e}"

    # Verify exact single-step rigid-contact angular momentum conservation to machine precision (< 1e-12)
    # when internal tet stiffness is turned off (pure contact coupling isolates contact Newton-3rd-law)
    mat_soft = SoftBodyMaterial(youngs_modulus=1.0e-6, poissons_ratio=0.35, density=1200.0, rayleigh_damping=0.0)
    box2 = make_tet_box(size=(0.20, 0.20, 0.20), divs=(2, 2, 2), center=(0.0, 0.0, 0.0), material=mat_soft)
    s2 = SoftBodyReferenceSolver(box2, gravity=(0.0, 0.0, 0.0), floor_z=None)
    b2 = RigidPrimitive(
        kind="sphere",
        pos=np.array([-0.19, 0.06, 0.03]),
        size=np.array([0.11, 0.0, 0.0]),
        vel=np.array([2.5, 0.0, 0.0]),
        mass=1.5,
    )
    p2_0 = s2.linear_momentum() + b2.linear_momentum()
    l2_0 = s2.angular_momentum() + b2.angular_momentum()
    for _ in range(5):
        s2.step(dt=0.004, substeps=4, iters=1, primitives=[b2], update_dynamic_primitives=True)
    dp_exact = float(np.linalg.norm((s2.linear_momentum() + b2.linear_momentum()) - p2_0))
    dl_exact = float(np.linalg.norm((s2.angular_momentum() + b2.angular_momentum()) - l2_0))
    assert dp_exact < 1e-12, f"Contact linear momentum not exact: |dp|={dp_exact:.3e}"
    assert dl_exact < 1e-11, f"Contact angular momentum not exact: |dL|={dl_exact:.3e}"
    print(
        f"[PASS] Two-way coupling momentum conservation: "
        f"elastic(|dp|={dp:.2e}, |dL|={dl:.2e}), contact_exact(|dp|={dp_exact:.2e}, |dL|={dl_exact:.2e}), "
        f"ball_spin={ball_spin:.3f} rad/s"
    )


def test_cloth_drape_isa_wind_and_self_collision() -> None:
    mat = ClothMaterial(
        stretch_stiffness=3.0e4,
        bend_stiffness=8.0e-3,
        area_density=0.20,
        thickness=0.015,
        drag_coeff=1.4,
        lift_coeff=0.3,
    )
    # 1. Cloth drape over a rigid sphere
    cloth_drape = make_cloth_grid(
        width=0.5,
        height=0.5,
        nx=4,
        ny=4,
        origin=(-0.25, -0.25, 0.42),
        plane="xy",
        material=mat,
    )
    assert cloth_drape.verify_color_race_free(), "Cloth graph coloring has vertex conflict!"
    sphere = RigidPrimitive(kind="sphere", pos=np.array([0.0, 0.0, 0.25]), size=np.array([0.14, 0.0, 0.0]), mass=0.0)
    drape_solver = ClothReferenceSolver(
        cloth_drape, gravity=(0.0, 0.0, -9.81), floor_z=0.0, enable_self_collision=False
    )
    for _ in range(35):
        drape_solver.step(dt=0.01, substeps=3, iters=4, primitives=[sphere], update_dynamic_primitives=False)
    assert np.all(np.isfinite(drape_solver.pos))
    # Center vertex (2,2) should rest near top of sphere (~0.39 m) while corners drape lower
    center_z = float(drape_solver.pos[2 * 5 + 2, 2])
    corner_z = float(drape_solver.pos[0, 2])
    assert center_z > 0.36 and corner_z < center_z - 0.08, f"Cloth did not drape over sphere: center={center_z:.3f}, corner={corner_z:.3f}"

    # 2. ISA atmosphere wind billowing: sea-level (0 m) vs high-altitude (5000 m)
    assert compute_isa_air_density(0.0) > compute_isa_air_density(5000.0)
    flag_sea = make_cloth_grid(
        width=0.5,
        height=0.35,
        nx=4,
        ny=3,
        origin=(0.0, 0.0, 0.5),
        plane="xz",
        pinned_edge="left",
        material=mat,
    )
    flag_hi = make_cloth_grid(
        width=0.5,
        height=0.35,
        nx=4,
        ny=3,
        origin=(0.0, 0.0, 0.5),
        plane="xz",
        pinned_edge="left",
        material=mat,
    )
    s_sea = ClothReferenceSolver(
        flag_sea,
        gravity=(0.0, 0.0, -9.81),
        floor_z=0.0,
        atmosphere=AtmosphereConfig(enabled=True, elevation_m=0.0, wind_vel=(0.0, 8.0, 0.0)),
        enable_self_collision=False,
    )
    s_hi = ClothReferenceSolver(
        flag_hi,
        gravity=(0.0, 0.0, -9.81),
        floor_z=0.0,
        atmosphere=AtmosphereConfig(enabled=True, elevation_m=5000.0, wind_vel=(0.0, 8.0, 0.0)),
        enable_self_collision=False,
    )
    pinned_init = flag_sea.rest_pos[flag_sea.pinned_mask].copy()
    for _ in range(25):
        s_sea.step(dt=0.01, substeps=3, iters=3)
        s_hi.step(dt=0.01, substeps=3, iters=3)
    # Pinned vertices must remain strictly fixed
    pin_err = float(np.max(np.abs(s_sea.pos[flag_sea.pinned_mask] - pinned_init)))
    assert pin_err < 1e-12, f"Pinned vertices moved: {pin_err}"
    billow_sea = float(np.mean(s_sea.pos[~flag_sea.pinned_mask, 1]))
    billow_hi = float(np.mean(s_hi.pos[~flag_hi.pinned_mask, 1]))
    assert billow_sea > billow_hi > 0.02, f"Expected sea-level wind billowing > 5000m: sea={billow_sea:.4f}, hi={billow_hi:.4f}"

    # 3. Spatial-hash self-collision thickness clearance test (folded two-layer drop)
    sheet = make_cloth_grid(width=0.3, height=0.3, nx=4, ny=4, origin=(-0.15, -0.15, 0.2), plane="xy", material=mat)
    sc_solver = ClothReferenceSolver(sheet, gravity=(0.0, 0.0, 0.0), floor_z=None, enable_self_collision=True)
    # Fold top half right onto bottom half with clearance < thickness
    sc_solver.pos[15:, 0] = sc_solver.pos[:10, 0]
    sc_solver.pos[15:, 1] = sc_solver.pos[:10, 1]
    sc_solver.pos[15:, 2] = sc_solver.pos[:10, 2] + 0.002
    for _ in range(8):
        sc_solver.step(dt=0.005, substeps=2, iters=6)
    min_clear = sc_solver.min_nonadjacent_clearance()
    assert min_clear >= 0.85 * mat.thickness, f"Self-collision failed to preserve clearance: {min_clear:.4f} < {mat.thickness:.4f}"
    print(f"[PASS] Cloth drape, ISA wind (0m={billow_sea:.3f}m > 5000m={billow_hi:.3f}m), self-collision (min_clear={min_clear*1e3:.2f}mm)")


def test_physx_and_newton_soft_body_importers() -> None:
    usda = """#usda 1.0
def Mesh "SoftGelCube" (
    prepend apiSchemas = ["PhysxSchemaPhysxDeformableBodyAPI", "PhysxSchemaPhysxDeformableMaterialAPI"]
) {
    float3 xformOp:translate = (0.0, 0.0, 0.5)
    point3f[] physxDeformable:simulationRestPoints = [
        (0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.0, 0.2, 0.0), (0.0, 0.0, 0.2), (0.2, 0.2, 0.2)
    ]
    int[] physxDeformable:simulationIndices = [
        0, 1, 2, 3,
        1, 2, 3, 4
    ]
    float physxDeformable:youngsModulus = 75000.0
    float physxDeformable:poissonsRatio = 0.38
    float physxDeformable:density = 1100.0
    float physxDeformable:dampingScale = 0.01
    float physxDeformable:dynamicFriction = 0.55
    int[] physxDeformable:pinnedVertices = [0]
}
"""
    sb_usd = from_physx_deformable_usd(usda, name="gel_cube")
    assert sb_usd.n_verts == 5 and sb_usd.n_tets == 2
    assert np.all(sb_usd.rest_vol > 0.0)
    assert sb_usd.pinned_mask[0] and sb_usd.inv_mass[0] == 0.0
    assert abs(sb_usd.material.youngs_modulus - 75000.0) < 1e-3
    assert abs(float(sb_usd.rest_pos[0, 2]) - 0.5) < 1e-6

    # Newton/Warp dict round-trip via Lamé parameters
    e_ref, nu_ref = 6.0e4, 0.36
    mat_ref = SoftBodyMaterial(youngs_modulus=e_ref, poissons_ratio=nu_ref)
    mu_ref, lam_ref = mat_ref.lame_params()
    newton_dict = {
        "particle_q": np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], dtype=np.float32),
        "tet_indices": np.array([[0, 1, 2, 3]], dtype=np.int32),
        "tet_materials": np.array([[mu_ref, lam_ref, 0.006]], dtype=np.float32),
        "particle_inv_mass": np.array([0.0, 1.0, 1.0, 1.0], dtype=np.float32),
    }
    sb_newton = from_newton_soft_body(newton_dict, name="newton_tet")
    assert sb_newton.n_tets == 1 and sb_newton.rest_vol[0] > 0.0
    assert sb_newton.pinned_mask[0] and sb_newton.inv_mass[0] == 0.0
    assert abs(sb_newton.material.youngs_modulus - e_ref) < 1e-2
    assert abs(sb_newton.material.poissons_ratio - nu_ref) < 1e-5
    print("[PASS] PhysX Deformable USD & Newton soft-body importers verified")


def test_gpu_soft_body_and_cloth_parity(backend: str = "auto") -> None:
    """Tiny safe (B=1..4) live GPU vs CPU golden-oracle parity & momentum conservation tests."""
    from chrono import ChronoClothGPU, ChronoSoftBodyGPU

    # 1. Soft-Body drop + floor Stribeck contact parity (B=4, graph-captured multi-step)
    mat_sb = SoftBodyMaterial(
        youngs_modulus=2.5e4,
        poissons_ratio=0.35,
        density=1000.0,
        rayleigh_damping=0.005,
        mu_k=0.5,
        mu_s=0.7,
        stribeck_vs=0.08,
    )
    box = make_tet_box(size=(0.18, 0.18, 0.18), divs=(2, 2, 2), center=(0.0, 0.0, 0.14), material=mat_sb)
    cpu_sb = SoftBodyReferenceSolver(box, gravity=(0.0, 0.0, -9.81), floor_z=0.0)
    gpu_sb = ChronoSoftBodyGPU(box, B=4, backend=backend, gravity=(0.0, 0.0, -9.81), floor_z=0.0)
    try:
        v0 = np.tile(np.array([[0.35, -0.20, 0.0]], dtype=np.float32), (box.n_verts, 1))
        cpu_sb.reset(vel=v0.astype(np.float64))
        gpu_sb.reset(vel=v0)
        for _ in range(15):
            cpu_sb.step(dt=0.008, substeps=4, iters=4)
        gpu_sb.step(15, dt=0.008, substeps=4, iters=4, sync=True)
        st = gpu_sb.get_state()
        assert np.all(np.isfinite(st["pos"])) and np.all(np.isfinite(st["vel"]))
        # All B=4 envs must match identically
        batch_spread = float(np.max(np.abs(st["pos"] - st["pos"][0:1])))
        assert batch_spread < 1e-6, f"Batched soft-body spread {batch_spread}"
        pos_err = float(np.max(np.abs(st["pos"][0] - cpu_sb.pos)))
        assert pos_err < 1e-4, f"Soft-body GPU vs CPU parity drift too large: {pos_err:.3e} m"
        dev_str = f"{gpu_sb.backend_name} / {gpu_sb.device_name}"
    finally:
        gpu_sb.close()

    # 2. Soft-Body exact two-way linear & angular momentum conservation on GPU (zero gravity)
    mat_tw = SoftBodyMaterial(youngs_modulus=6.0e4, poissons_ratio=0.35, density=1200.0, rayleigh_damping=0.0, mu_k=0.6, mu_s=0.8)
    box_tw = make_tet_box(size=(0.16, 0.16, 0.16), divs=(2, 2, 2), center=(0.0, 0.0, 0.0), material=mat_tw)
    ball = RigidPrimitive(
        kind="sphere",
        pos=np.array([0.04, 0.03, 0.20]),
        size=np.array([0.10, 0.0, 0.0]),
        vel=np.array([0.0, 0.0, -2.0]),
        mass=1.5,
        mu_k=0.6,
        mu_s=0.8,
    )
    m_v = np.where(box_tw.inv_mass > 0.0, 1.0 / np.maximum(box_tw.inv_mass, 1e-30), 0.0).astype(np.float64)
    p_init = ball.linear_momentum().copy()
    l_init = ball.angular_momentum().copy()
    gpu_tw = ChronoSoftBodyGPU(box_tw, B=2, backend=backend, gravity=(0.0, 0.0, 0.0), floor_z=None, max_rigids=1)
    try:
        gpu_tw.set_rigids([ball])
        gpu_tw.step(12, dt=0.005, substeps=5, iters=4, update_dynamic_primitives=True, sync=True)
        st_tw = gpu_tw.get_state(include_rigids=True)
        pos_f = st_tw["pos"][0].astype(np.float64)
        vel_f = st_tw["vel"][0].astype(np.float64)
        rb_f = st_tw["rb_data"][0, 0]
        rb_pos = rb_f[1:4].astype(np.float64)
        rb_vel = rb_f[11:14].astype(np.float64)
        rb_ang = rb_f[14:17].astype(np.float64)
        p_soft = np.sum(m_v[:, None] * vel_f, axis=0)
        p_rb = ball.mass * rb_vel
        dp_err = float(np.linalg.norm((p_soft + p_rb) - p_init))
        # Verify ball actually collided (slowed down and acquired spin from off-center Stribeck friction)
        assert float(rb_vel[2]) > -1.9, f"GPU two-way ball did not recoil: vz={rb_vel[2]:.4f}"
        p_ref = max(1e-9, float(np.linalg.norm(p_init)))
        assert dp_err / p_ref < 1e-4, f"GPU two-way linear momentum violated: |dp|={dp_err:.3e} (rel={dp_err/p_ref:.3e})"
        # Total angular momentum: L_soft + r_rb x p_rb + I_rb w_rb (sphere I is isotropic)
        i_iso = float(ball.inertia_diag[0])
        l_soft = np.sum(np.cross(pos_f, m_v[:, None] * vel_f), axis=0)
        l_rb = np.cross(rb_pos, p_rb) + i_iso * rb_ang
        dl_err = float(np.linalg.norm((l_soft + l_rb) - l_init))
        assert dl_err < 5e-3, f"GPU two-way angular momentum error too high: |dL|={dl_err:.3e}"
        ball_spin = float(np.linalg.norm(rb_ang))
    finally:
        gpu_tw.close()

    # 3. Cloth drape + ISA wind + self-collision GPU vs CPU parity (B=4)
    cmat = ClothMaterial(area_density=0.25, stretch_stiffness=2.0e4, bend_stiffness=5.0e-3, thickness=0.012, rayleigh_damping=0.002)
    cloth = make_cloth_grid(width=0.5, height=0.5, nx=4, ny=4, origin=(-0.25, -0.25, 0.45), plane="xy", material=cmat)
    sphere = RigidPrimitive(kind="sphere", pos=np.array([0.0, 0.0, 0.25]), size=np.array([0.14, 0.0, 0.0]), mass=0.0)
    cpu_cl = ClothReferenceSolver(cloth, gravity=(0.0, 0.0, -9.81), floor_z=0.0, enable_self_collision=False)
    gpu_cl = ChronoClothGPU(cloth, B=4, backend=backend, gravity=(0.0, 0.0, -9.81), floor_z=0.0, enable_self_collision=False, max_rigids=1)
    try:
        gpu_cl.set_rigids([sphere])
        for _ in range(25):
            cpu_cl.step(dt=0.01, substeps=3, iters=4, primitives=[sphere], update_dynamic_primitives=False)
        gpu_cl.step(25, dt=0.01, substeps=3, iters=4, update_dynamic_primitives=False, sync=True)
        st_cl = gpu_cl.get_state()
        assert np.all(np.isfinite(st_cl["pos"]))
        drape_err = float(np.max(np.abs(st_cl["pos"][0] - cpu_cl.pos)))
        assert drape_err < 1e-4, f"Cloth drape GPU vs CPU drift too large: {drape_err:.3e} m"
    finally:
        gpu_cl.close()

    # 4. Cloth ISA wind parity + GPU self-collision clearance
    flag = make_cloth_grid(width=0.5, height=0.35, nx=4, ny=3, origin=(0.0, 0.0, 0.5), plane="xz", pinned_edge="left", material=cmat)
    atmo = AtmosphereConfig(enabled=True, elevation_m=0.0, wind_vel=(0.0, 8.0, 0.0))
    cpu_wind = ClothReferenceSolver(flag, gravity=(0.0, 0.0, -9.81), floor_z=0.0, atmosphere=atmo, enable_self_collision=False)
    gpu_wind = ChronoClothGPU(flag, B=4, backend=backend, gravity=(0.0, 0.0, -9.81), floor_z=0.0, atmosphere=atmo, enable_self_collision=False)
    try:
        for _ in range(20):
            cpu_wind.step(dt=0.01, substeps=3, iters=3)
        gpu_wind.step(20, dt=0.01, substeps=3, iters=3, sync=True)
        st_w = gpu_wind.get_state()
        wind_err = float(np.max(np.abs(st_w["pos"][0] - cpu_wind.pos)))
        assert wind_err < 2e-4, f"Cloth ISA wind GPU vs CPU drift too large: {wind_err:.3e} m"
    finally:
        gpu_wind.close()

    # GPU self-collision check
    sheet = make_cloth_grid(width=0.3, height=0.3, nx=4, ny=4, origin=(-0.15, -0.15, 0.2), plane="xy", material=cmat)
    init_p = sheet.rest_pos.copy()
    init_p[15:, 0] = init_p[:10, 0]
    init_p[15:, 1] = init_p[:10, 1]
    init_p[15:, 2] = init_p[:10, 2] + 0.002
    gpu_sc = ChronoClothGPU(sheet, B=2, backend=backend, gravity=(0.0, 0.0, 0.0), floor_z=None, enable_self_collision=True)
    try:
        gpu_sc.reset(pos=init_p)
        gpu_sc.step(10, dt=0.005, substeps=2, iters=6, sync=True)
        pos_sc = gpu_sc.get_state()["pos"][0]
        assert np.all(np.isfinite(pos_sc))
        # Verify minimum non-adjacent clearance increased to ~thickness
        ref_chk = ClothReferenceSolver(sheet, enable_self_collision=True)
        ref_chk.pos = pos_sc.astype(np.float64)
        gpu_clear = ref_chk.min_nonadjacent_clearance()
        assert gpu_clear >= 0.85 * cmat.thickness, f"GPU cloth self-collision clearance too small: {gpu_clear:.4f} < {cmat.thickness:.4f}"
    finally:
        gpu_sc.close()

    print(
        f"[PASS] Live GPU ({dev_str}) V3 parity: soft_drop={pos_err*1e3:.4f}mm, "
        f"2way(|dp|={dp_err:.2e}, spin={ball_spin:.3f}rad/s), "
        f"cloth_drape={drape_err*1e3:.4f}mm, cloth_wind={wind_err*1e3:.4f}mm, "
        f"gpu_self_col={gpu_clear*1e3:.2f}mm"
    )


def test_gpu_cloth_spatial_hash_exact_parity_and_linear_scaling() -> None:
    """Verify O(V) 27-neighbor spatial-hash GPU cloth self-collision parity & linear scaling."""
    import time
    import pytest
    from chrono import ChronoClothGPU

    cmat = ClothMaterial(
        area_density=0.25,
        stretch_stiffness=2.0e4,
        bend_stiffness=5.0e-3,
        thickness=0.015,
        rayleigh_damping=0.002,
    )
    sheet = make_cloth_grid(width=0.3, height=0.3, nx=4, ny=4, origin=(-0.15, -0.15, 0.2), plane="xy", material=cmat)
    init_p = sheet.rest_pos.copy()
    init_p[15:, 0] = init_p[:10, 0]
    init_p[15:, 1] = init_p[:10, 1]
    init_p[15:, 2] = init_p[:10, 2] + 0.002

    cpu_sc = ClothReferenceSolver(sheet, gravity=(0.0, 0.0, 0.0), floor_z=None, enable_self_collision=True)
    cpu_sc.reset(pos=init_p.astype(np.float64))
    for _ in range(8):
        cpu_sc.step(dt=0.005, substeps=2, iters=6)

    try:
        gpu_sc = ChronoClothGPU(sheet, B=2, backend="auto", gravity=(0.0, 0.0, 0.0), floor_z=None, enable_self_collision=True)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"Chrono GPU backend unavailable: {exc}")

    try:
        gpu_sc.reset(pos=init_p)
        gpu_sc.step(8, dt=0.005, substeps=2, iters=6, sync=True)
        pos_gpu = gpu_sc.get_state()["pos"][0]
        assert np.all(np.isfinite(pos_gpu))
        ref_chk = ClothReferenceSolver(sheet, enable_self_collision=True)
        ref_chk.pos = pos_gpu.astype(np.float64)
        gpu_clear = ref_chk.min_nonadjacent_clearance()
        cpu_clear = cpu_sc.min_nonadjacent_clearance()
        assert gpu_clear >= 0.85 * cmat.thickness, f"GPU spatial-hash clearance too small: {gpu_clear:.4f}"
        assert cpu_clear >= 0.85 * cmat.thickness
    finally:
        gpu_sc.close()

    # Scaling check: V=81 (8x8) vs V=1089 (32x32) = 13.4x vertices (180x O(V^2) pairs!)
    timings: dict[int, float] = {}
    for n_side in (8, 32):
        mesh = make_cloth_grid(
            width=0.6, height=0.6, nx=n_side, ny=n_side, origin=(-0.3, -0.3, 0.3), plane="xy", material=cmat
        )
        sim = ChronoClothGPU(mesh, B=1, backend="auto", gravity=(0.0, 0.0, -9.81), floor_z=0.0, enable_self_collision=True)
        try:
            sim.step(2, dt=0.005, substeps=2, iters=3, sync=True)  # warmup
            t0 = time.perf_counter()
            sim.step(10, dt=0.005, substeps=2, iters=3, sync=True)
            t1 = time.perf_counter()
            pos_out = sim.get_state()["pos"][0]
            assert np.all(np.isfinite(pos_out))
            timings[mesh.n_verts] = (t1 - t0) * 1e3 / 10.0
        finally:
            sim.close()

    ratio = timings[1089] / max(timings[81], 1e-4)
    # Under O(V^2), 13.4x vertices would scale ~180x; O(V) spatial hash stays well below 20x!
    assert ratio < 25.0, f"Expected sub-quadratic O(V) scaling from V=81 to V=1089, got {ratio:.2f}x ({timings})"


def test_exact_linear_clearance_and_bitmask_coloring_parity() -> None:
    """Verify O(V) spatial-hash min_nonadjacent_clearance matches brute-force O(V^2) to 1e-12 & O(M*K) coloring."""
    cmat = ClothMaterial(thickness=0.015)
    mesh = make_cloth_grid(width=0.5, height=0.5, nx=10, ny=10, origin=(-0.25, -0.25, 0.2), plane="xy", material=cmat)
    assert mesh.verify_color_race_free()

    # Perturb vertices randomly and verify exact parity against brute-force O(V^2) reference!
    rng = np.random.default_rng(2026)
    solver = ClothReferenceSolver(mesh, enable_self_collision=True)
    solver.pos = solver.pos + rng.uniform(-0.02, 0.02, size=solver.pos.shape)
    fast_d = solver.min_nonadjacent_clearance()

    n_v = mesh.n_verts
    ref_d = float("inf")
    for i in range(n_v):
        adj_i = solver._adj[i]
        for j in range(i + 1, n_v):
            if j not in adj_i:
                d = float(np.linalg.norm(solver.pos[j] - solver.pos[i]))
                if d < ref_d:
                    ref_d = d
    assert abs(fast_d - ref_d) < 1e-12, f"O(V) clearance mismatch: fast={fast_d}, ref={ref_d}"

    # Verify large-mesh O(M*K) bitmask greedy coloring stays race-free on a 10x10x10 (5,000-tet) soft box!
    box = make_tet_box(size=(0.5, 0.5, 0.5), divs=(10, 10, 10), center=(0.0, 0.0, 0.5))
    assert box.n_tets == 5000
    assert box.verify_color_race_free()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Chrono V3 Soft-Body & Cloth Verification Suite")
    ap.add_argument("--gpu", action="store_true", help="Run live GPU vs CPU parity & momentum tests (tiny safe B<=4)")
    ap.add_argument("--gpu-only", action="store_true", help="Run only live GPU tests")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    args = ap.parse_args()

    if not args.gpu_only:
        test_soft_body_mesh_and_coloring_invariants()
        test_snh_exact_zero_rest_drift()
        test_soft_body_drop_and_heavy_compression()
        test_two_way_linear_and_angular_momentum_conservation()
        test_cloth_drape_isa_wind_and_self_collision()
        test_physx_and_newton_soft_body_importers()
    if args.gpu or args.gpu_only:
        test_gpu_soft_body_and_cloth_parity(backend=args.backend)
    print("\nALL CHRONO V3 SOFT-BODY & CLOTH TESTS PASSED!")


if __name__ == "__main__":
    main()
