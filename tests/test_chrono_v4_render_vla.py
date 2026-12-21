"""Chrono V4 Verification Suite: Render2Sim2Real GPU/CPU Parity & Non-PPO Embodied-AI Runtime.

CPU tests (always run on CI with zero GPU required):
  1. `CameraSpec.look_at` optics, pinhole focal length, right-handed basis, degenerate fallback
  2. `VisualDRConfig` nominal determinism, Sim2Real batch sampling, strength interpolation
  3. `pack_geoms_for_render` across `GeomVisualSpec`, `RigidPrimitive`, dict arrays, `ChronoModelData`
  4. `render_cpu_reference` multi-primitive raycasting (sphere, box, capsule, cylinder, floor, mesh, tone-map)
  5. `extract_semantic_bboxes_2d` & `build_scene_graph_json` normalized boxes, depths & spatial relations
  6. `ChronoRenderVecEnv` end-to-end multimodal observation dict (`rgb`, `depth`, `seg`, `proprio`, `instruction`)
  7. `ActionChunkingWrapper` Lean-4 convex temporal ensemble bound preservation (`[lo, hi]`) & resets
  8. `VLAAdapter` image resize/normalization, tokenization, `mean_std` & `q01/q99` unnorm, chunking
  9. `VLMPlannerAdapter` replan cadence, scene graph injection, robust JSON parsing + fallback
 10. `DiffusionPolicyAdapter` closed-form recovery for BOTH `rectified_flow` (Euler/Heun) & `ddim` (cosine)
 11. `ChronoReplayBuffer` circular storage, episode-clean sequence sampling, multimodal buffers
 12. `LeRobotEpisodeWriter` directory layout (`data/*.npz`, `meta/info.json`, `episodes.jsonl`, `stats.json`)
 13. `eval_policy_batched` closed-loop evaluation metrics & partial reset handling

GPU parity tests (run automatically when native GPU renderer is available; STRICTLY `B <= 4`, `64x64`):
 14. GPU vs CPU reference parity (`depth MAE < 2e-3 m`, `seg match > 99%`, `RGB MAE < 3.0/255` with noise=0)
 15. VisualDR reproducibility with fixed `frame_seed` & noise sensitivity across seeds
 16. V3 soft-body mesh rendering parity (`ChronoSoftBodyGPU` + `sync_mesh_from_soft`)
 17. `crender_get_device_ptrs()` non-null pointer check across all 4 device buffers
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chrono import (  # noqa: E402
    ActionChunkingWrapper,
    ActionNormalizer,
    CameraSpec,
    ChronoPolicy,
    ChronoRendererGPU,
    ChronoRenderVecEnv,
    ChronoReplayBuffer,
    ChronoSoftBodyGPU,
    DiffusionPolicyAdapter,
    GeomVisualSpec,
    LeRobotEpisodeWriter,
    MeshMaterialSpec,
    RigidPrimitive,
    SoftBodyMaterial,
    SoftBodyReferenceSolver,
    VLAAdapter,
    VLMPlannerAdapter,
    VisualDRConfig,
    build_scene_graph_json,
    cosine_alpha_bar_schedule,
    eval_policy_batched,
    extract_semantic_bboxes_2d,
    is_gpu_render_available,
    make_tet_box,
    pack_cameras,
    pack_geoms_for_render,
    parse_vlm_subgoal,
    render_cpu_reference,
)


# ---------------------------------------------------------------------------
# 1–6: Render2Sim2Real CPU Reference & Perception Tests
# ---------------------------------------------------------------------------

def test_camera_spec_look_at_and_pack() -> None:
    cam = CameraSpec.look_at((0.0, -2.0, 1.0), (0.0, 0.0, 1.0), up=(0.0, 0.0, 1.0), fov_y_deg=60.0, width=128, height=96)
    arr = cam.to_array()
    assert arr.shape == (16,) and arr.dtype == np.float32
    # Looking strictly along +Y with +Z up -> right=+X, up=+Z, fwd=+Y
    np.testing.assert_allclose(cam.fwd, [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(cam.right, [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(cam.up, [0.0, 0.0, 1.0], atol=1e-6)
    # Lean 4 pinholeFocal: fy = (height / 2) / tan(fov_y / 2)
    expected_fy = 48.0 / math.tan(math.radians(30.0))
    assert abs(cam.fy - expected_fy) < 1e-4
    assert abs(cam.fx - expected_fy) < 1e-4
    assert cam.cx == 64.0 and cam.cy == 48.0

    # Degenerate straight-down view along -Z still yields orthonormal basis
    cam_top = CameraSpec.look_at((0.0, 0.0, 3.0), (0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), width=64, height=64)
    assert abs(float(np.dot(cam_top.fwd, cam_top.right))) < 1e-6
    assert abs(float(np.dot(cam_top.fwd, cam_top.up))) < 1e-6
    assert abs(float(np.dot(cam_top.right, cam_top.up))) < 1e-6
    assert abs(float(np.linalg.norm(cam_top.right)) - 1.0) < 1e-6

    packed = pack_cameras([cam, cam_top], B=3)
    assert packed.shape == (3, 2, 16) and packed.dtype == np.float32


def test_visual_dr_config_nominal_and_sample() -> None:
    cfg = VisualDRConfig.sim2real_default()
    nom = cfg.nominal_batch(4)
    assert nom.shape == (4, 24) and nom.dtype == np.float32
    # Nominal has zero sensor noise and unit sun_dir
    assert np.all(nom[:, 13] == 0.0) and np.all(nom[:, 14] == 0.0)
    np.testing.assert_allclose(np.linalg.norm(nom[:, 0:3], axis=-1), 1.0, atol=1e-5)

    # strength=0 equals nominal
    s0 = cfg.sample_batch(4, rng=0, strength=0.0)
    np.testing.assert_allclose(s0, nom, atol=1e-6)

    # strength=1 produces valid randomized per-env visual parameters
    s1 = cfg.sample_batch(8, rng=42, strength=1.0)
    assert s1.shape == (8, 24) and np.all(np.isfinite(s1))
    np.testing.assert_allclose(np.linalg.norm(s1[:, 0:3], axis=-1), 1.0, atol=1e-5)
    assert np.all(s1[:, 12] >= cfg.exposure_range[0] - 1e-5)
    assert np.all(s1[:, 12] <= cfg.exposure_range[1] + 1e-5)
    assert np.all(s1[:, 13] >= 0.0) and np.all(s1[:, 14] >= 0.0)
    # Different envs get different lighting
    assert float(np.std(s1[:, 12])) > 1e-3


def test_pack_geoms_all_sources() -> None:
    # 1. GeomVisualSpec list
    g1 = pack_geoms_for_render(
        [
            GeomVisualSpec("sphere", (0.0, 0.0, 0.3), size=(0.15, 0.0, 0.0), seg_id=1),
            GeomVisualSpec("box", (0.5, 0.0, 0.2), size=(0.1, 0.1, 0.1), seg_id=2),
        ],
        B=2,
    )
    assert g1.shape == (2, 2, 20) and g1[0, 0, 0] == 0.0 and g1[0, 1, 0] == 1.0

    # 2. RigidPrimitive list
    prims = [
        RigidPrimitive(kind="sphere", pos=np.array([0.0, 0.0, 0.3]), size=np.array([0.12, 0.0, 0.0])),
        RigidPrimitive(kind="capsule", pos=np.array([0.2, 0.0, 0.3]), size=np.array([0.05, 0.15, 0.0])),
    ]
    g2 = pack_geoms_for_render(prims, B=3)
    assert g2.shape == (3, 2, 20) and g2[0, 0, 0] == 0.0 and g2[0, 1, 0] == 2.0

    # 3. Generic dict pose arrays
    g3 = pack_geoms_for_render(
        {
            "kinds": ["cylinder", "box"],
            "pos": np.array([[0.0, 0.0, 0.2], [0.4, 0.1, 0.2]], dtype=np.float32),
            "size": np.array([[0.08, 0.15, 0.0], [0.1, 0.1, 0.1]], dtype=np.float32),
            "seg_id": [10, 20],
        },
        B=2,
    )
    assert g3.shape == (2, 2, 20) and g3[0, 0, 0] == 3.0 and g3[0, 1, 16] == 20.0

    # 4. ChronoModelData (if mujoco installed)
    mujoco = pytest.importorskip("mujoco")
    from chrono.gym_env import QUADRUPED_STARTER_XML
    from chrono.model_extractor import extract_mujoco_model

    mj = mujoco.MjModel.from_xml_string(QUADRUPED_STARTER_XML)
    md = extract_mujoco_model(mj)
    g4 = pack_geoms_for_render(md, B=2, qpos=mj.qpos0)
    assert g4.shape == (2, md.n_rob_geom, 20)
    assert np.all(np.isfinite(g4))


def _make_standard_scene(B: int = 2, W: int = 64, H: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cam0 = CameraSpec.look_at((1.35, -1.15, 0.90), (0.0, 0.0, 0.20), fov_y_deg=55.0, width=W, height=H)
    cam1 = CameraSpec.look_at((-1.20, -1.05, 0.85), (0.0, 0.0, 0.20), fov_y_deg=55.0, width=W, height=H)
    cams = pack_cameras([cam0, cam1], B=B)
    dr = VisualDRConfig.clean_nominal().nominal_batch(B)
    specs = [
        GeomVisualSpec("sphere", (-0.30, 0.05, 0.20), (1, 0, 0, 0), (0.18, 0.0, 0.0), (0.15, 0.78, 0.88), 0.30, 0.10, 1),
        GeomVisualSpec("box", (0.32, 0.00, 0.16), (0.9239, 0.0, 0.0, 0.3827), (0.14, 0.14, 0.16), (0.92, 0.68, 0.18), 0.40, 0.10, 2),
        GeomVisualSpec("capsule", (0.00, 0.38, 0.24), (1, 0, 0, 0), (0.08, 0.14, 0.0), (0.86, 0.28, 0.34), 0.35, 0.15, 3),
        GeomVisualSpec("cylinder", (0.02, -0.35, 0.15), (1, 0, 0, 0), (0.10, 0.15, 0.0), (0.32, 0.82, 0.44), 0.45, 0.05, 4),
    ]
    geoms = pack_geoms_for_render(specs, B=B)
    return cams, dr, geoms


def test_render_cpu_reference_rigid_mesh_and_tonemap() -> None:
    cams, dr, geoms = _make_standard_scene(B=2, W=48, H=48)
    # Build a small tetrahedral soft box placed in front
    soft_box = make_tet_box(size=(0.24, 0.24, 0.24), divs=(2, 2, 2), center=(0.0, 0.0, 0.42))
    mesh_mat = MeshMaterialSpec(albedo=(0.88, 0.22, 0.70), roughness=0.35, metallic=0.05, seg_id=50, double_sided=True)

    out = render_cpu_reference(
        cams,
        dr,
        48,
        48,
        geom_data=geoms,
        mesh_verts=soft_box.rest_pos,
        mesh_tris=soft_box.surface_tris,
        mesh_mat=mesh_mat,
        frame_seed=7,
        enable_mesh=True,
        enable_post=True,
    )
    assert out["rgb_u8"].shape == (2, 2, 48, 48, 3) and out["rgb_u8"].dtype == np.uint8
    assert out["depth_f32"].shape == (2, 2, 48, 48) and out["depth_f32"].dtype == np.float32
    assert out["seg_i32"].shape == (2, 2, 48, 48) and out["seg_i32"].dtype == np.int32
    assert np.all(np.isfinite(out["depth_f32"]))
    assert float(np.min(out["depth_f32"])) >= float(dr[0, 15]) - 1e-6
    assert float(np.max(out["depth_f32"])) <= float(dr[0, 16]) + 1e-6

    # All 4 rigid primitives, floor (0), and soft mesh (50) should be visible in cam 0
    seen_ids = set(int(x) for x in np.unique(out["seg_i32"][0, 0]))
    for expected_id in (0, 1, 2, 3, 4, 50):
        assert expected_id in seen_ids, f"seg_id {expected_id} not visible in reference render (seen={seen_ids})"

    # Noise reproducibility check with fixed frame_seed
    dr_noisy = dr.copy()
    dr_noisy[:, 13] = 0.04
    dr_noisy[:, 14] = 0.02
    r_a = render_cpu_reference(cams[:1, :1], dr_noisy[:1], 32, 32, geom_data=geoms[:1], frame_seed=99, enable_post=True)
    r_b = render_cpu_reference(cams[:1, :1], dr_noisy[:1], 32, 32, geom_data=geoms[:1], frame_seed=99, enable_post=True)
    r_c = render_cpu_reference(cams[:1, :1], dr_noisy[:1], 32, 32, geom_data=geoms[:1], frame_seed=100, enable_post=True)
    np.testing.assert_array_equal(r_a["rgb_u8"], r_b["rgb_u8"])
    np.testing.assert_array_equal(r_a["depth_f32"], r_b["depth_f32"])
    assert not np.array_equal(r_a["rgb_u8"], r_c["rgb_u8"])


def test_semantic_bboxes_and_scene_graph_json() -> None:
    cams, dr, geoms = _make_standard_scene(B=1, W=64, H=64)
    out = render_cpu_reference(cams[:, :1], dr, 64, 64, geom_data=geoms, enable_post=True)
    id_map = {1: "cyan_sphere", 2: "gold_box", 3: "red_capsule", 4: "green_cylinder"}

    boxes = extract_semantic_bboxes_2d(out["seg_i32"][0, 0], id_map)
    labels = {b["label"] for b in boxes}
    assert labels == {"cyan_sphere", "gold_box", "red_capsule", "green_cylinder"}
    for b in boxes:
        x0, y0, x1, y1 = b["bbox_xyxy"]
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0
        assert b["pixel_area"] > 10
        assert 0.0 < b["visible_fraction"] < 1.0

    sg = build_scene_graph_json(out["seg_i32"][0, 0], out["depth_f32"][0, 0], id_map)
    sg_str = build_scene_graph_json(out["seg_i32"][0, 0], out["depth_f32"][0, 0], id_map, as_json_str=True)
    parsed = json.loads(sg_str)
    assert parsed["image_size"] == [64, 64]
    assert len(sg["objects"]) == 4
    assert all(0.5 < o["median_depth_m"] < 5.0 for o in sg["objects"])
    assert len(sg["relations"]) > 0


def test_chrono_render_vec_env_cpu_reference() -> None:
    class _DummyVecEnv:
        num_envs = 2

        def __init__(self) -> None:
            self._pos = np.zeros((2, 2), dtype=np.float32)
            self._t = 0

        def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
            self._pos.fill(0.0)
            self._t = 0
            return self._pos.copy(), {}

        def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
            self._pos = self._pos + 0.05 * actions[:, :2]
            self._t += 1
            rew = -np.linalg.norm(self._pos, axis=-1).astype(np.float32)
            term = np.zeros((2,), dtype=bool)
            trunc = np.full((2,), self._t >= 4, dtype=bool)
            return self._pos.copy(), rew, term, trunc, {"success": np.array([True, False])}

        def get_render_geoms(self) -> list[GeomVisualSpec]:
            return [GeomVisualSpec("sphere", (float(self._pos[0, 0]), float(self._pos[0, 1]), 0.18), size=(0.15, 0.0, 0.0), seg_id=1)]

    soft_box = make_tet_box(size=(0.20, 0.20, 0.20), divs=(2, 2, 2), center=(0.35, 0.0, 0.20))
    soft_solver = SoftBodyReferenceSolver(soft_box)
    cam = CameraSpec.look_at((1.2, -1.0, 0.9), (0.1, 0.0, 0.15), width=32, height=32)

    venv = ChronoRenderVecEnv(
        _DummyVecEnv(),
        cam,
        width=32,
        height=32,
        visual_dr=VisualDRConfig.sim2real_default(),
        soft_sim=soft_solver,
        instructions=["push cyan ball", "touch gel cube"],
        use_cpu_reference=True,
        seed=5,
    )
    obs, _ = venv.reset(seed=5)
    assert obs["rgb"].shape == (2, 1, 32, 32, 3) and obs["rgb"].dtype == np.uint8
    assert obs["depth"].shape == (2, 1, 32, 32) and obs["depth"].dtype == np.float32
    assert obs["seg"].shape == (2, 1, 32, 32) and obs["seg"].dtype == np.int32
    assert obs["proprio"].shape == (2, 2)
    assert obs["instruction"] == ["push cyan ball", "touch gel cube"]
    obs2, rew, term, trunc, _ = venv.step(np.ones((2, 2), dtype=np.float32))
    assert obs2["rgb"].shape == (2, 1, 32, 32, 3)
    assert rew.shape == (2,)
    venv.close()


def test_chrono_render_vec_env_live_qpos_sync() -> None:
    """Verify D6 fix: ChronoRenderVecEnv tracks live sim.get_state()/read_state()/get_qpos(), not stale env._qpos."""
    from chrono.model_extractor import ChronoModelData

    z1 = np.zeros((1,), dtype=np.int32)
    z1f = np.zeros((1,), dtype=np.float32)
    z13 = np.zeros((1, 3), dtype=np.float32)
    q1 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    z73 = np.zeros((73,), dtype=np.float32)
    md = ChronoModelData(
        nb=1, nq=7, nv=6, nu=0,
        body_parent=np.array([-1], dtype=np.int32),
        body_jnt_type=np.array([0], dtype=np.int32),
        body_qpos_adr=np.array([0], dtype=np.int32),
        body_dof_adr=np.array([0], dtype=np.int32),
        body_act_idx=np.array([-1], dtype=np.int32),
        body_pos=np.array([[0.0, 0.0, 0.25]], dtype=np.float32),
        body_quat=q1.copy(),
        body_ipos=z13.copy(),
        body_iquat=q1.copy(),
        body_mass=np.array([1.0], dtype=np.float32),
        body_inertia=np.array([[0.01, 0.01, 0.01]], dtype=np.float32),
        jnt_axis=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        jnt_lo=z73.copy(), jnt_hi=z73.copy(), kp=z73.copy(), kd=z73.copy(),
        tau_lim=z73.copy(), armature=z73.copy(), damping=z73.copy(),
        n_rob_geom=1,
        rg_body=z1.copy(),
        rg_type=np.array([2], dtype=np.int32),  # MuJoCo sphere -> render kind 0
        rg_pos=z13.copy(),
        rg_quat=q1.copy(),
        rg_size=np.array([[0.18, 0.0, 0.0]], dtype=np.float32),
        rg_limb=z1.copy(), rg_part=z1.copy(), rg_finger=z1.copy(), rg_side=z1.copy(),
        rg_palmar_n=z13.copy(), rg_contype=z1.copy(), rg_conaffinity=z1.copy(),
        n_hold_geom=0, hg_pos=np.zeros((0, 3), np.float32), hg_quat=np.zeros((0, 4), np.float32),
        hg_size=np.zeros((0, 3), np.float32), hg_slot=np.zeros((0,), np.int32), hg_mu=1.0,
        n_wall_geom=0, wg_pos=np.zeros((0, 3), np.float32), wg_quat=np.zeros((0, 4), np.float32),
        wg_size=np.zeros((0, 3), np.float32), wg_mu=1.0,
        grid_min=np.zeros((3,), np.float32), grid_inv_cell=np.ones((3,), np.float32),
        grid_counts=z1.copy(), grid_items=np.zeros((1, 1), np.int32),
        has_floor=1, floor_z=0.0, floor_mu=1.0,
        tracked_bodies=np.zeros((14,), np.int32),
        ee_site_bodies=np.zeros((8,), np.int32),
        ee_site_pos=np.zeros((8, 3), np.float32),
        ee_site_offsets=np.zeros((5,), np.int32),
        foot_ankle_bodies=np.zeros((2,), np.int32),
        total_mass=1.0, dt=0.004, gravity_z=-9.81,
    )

    class _MockSim:
        def __init__(self, use_read_state: bool = False) -> None:
            self.qpos = np.array(
                [[-0.35, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0], [-0.35, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0]],
                dtype=np.float32,
            )
            self._use_read = use_read_state

        def get_state(self) -> dict[str, np.ndarray]:
            return {"qpos": self.qpos.copy()}

        def read_state(self) -> dict[str, np.ndarray]:
            if not self._use_read:
                raise AttributeError("simulated missing read_state")
            return {"qpos": self.qpos.copy()}

    class _StaleQposVecEnv:
        num_envs = 2

        def __init__(self) -> None:
            self.md = md
            self.sim = _MockSim(use_read_state=False)
            # Intentionally stale _qpos (mimics ChronoVecEnv.step() not updating self._qpos)
            self._qpos = self.sim.qpos.copy()

        def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
            self.sim.qpos[:, 0] = -0.35
            self._qpos = self.sim.qpos.copy()
            return np.concatenate([self.sim.qpos, np.zeros((2, 6), np.float32)], axis=1), {}

        def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
            # Move live physics state significantly to +X while leaving self._qpos stale!
            self.sim.qpos[:, 0] = 0.40
            obs = np.concatenate([self.sim.qpos, np.zeros((2, 6), np.float32)], axis=1)
            return obs, np.zeros((2,), np.float32), np.zeros((2,), bool), np.zeros((2,), bool), {}

    # Remove read_state on sim so get_state() path (real ChronoPhysics) is exercised first
    env_gs = _StaleQposVecEnv()
    delattr(_MockSim, "read_state")
    cam = CameraSpec.look_at((0.0, -1.6, 0.7), (0.0, 0.0, 0.25), width=32, height=32)
    venv = ChronoRenderVecEnv(
        env_gs, cam, width=32, height=32, visual_dr=VisualDRConfig.clean_nominal(), use_cpu_reference=True, seed=0
    )
    obs0, _ = venv.reset(seed=0)
    b0 = extract_semantic_bboxes_2d(obs0["seg"][0, 0])
    assert len(b0) == 1 and b0[0]["centroid_xy"][0] < 0.45

    obs1, _, _, _, _ = venv.step(np.zeros((2, 1), np.float32))
    b1 = extract_semantic_bboxes_2d(obs1["seg"][0, 0])
    assert len(b1) == 1 and b1[0]["centroid_xy"][0] > 0.55, (
        f"Sphere did not move from stale _qpos! cx0={b0[0]['centroid_xy'][0]:.3f}, cx1={b1[0]['centroid_xy'][0]:.3f}"
    )

    # Verify get_qpos() override takes highest priority over sim.get_state() and stale _qpos
    override_q = env_gs.sim.qpos.copy()
    override_q[:, 0] = -0.35
    env_gs.get_qpos = lambda: override_q  # type: ignore[attr-defined]
    obs2, _, _, _, _ = venv.step(np.zeros((2, 1), np.float32))
    b2 = extract_semantic_bboxes_2d(obs2["seg"][0, 0])
    assert len(b2) == 1 and b2[0]["centroid_xy"][0] < 0.45
    venv.close()


# ---------------------------------------------------------------------------
# 7–13: Non-PPO Embodied-AI Runtime Tests (`chrono/policies.py`)
# ---------------------------------------------------------------------------

def test_action_chunking_wrapper_convex_bounds_and_reset() -> None:
    lo = np.array([-0.5, -1.2, 0.1], dtype=np.float32)
    hi = np.array([0.8, 0.9, 2.0], dtype=np.float32)
    rng = np.random.default_rng(11)
    call_count = {"n": 0}

    # Intentionally emit wild out-of-range chunks [-50, +50] to test Lean 4 safeActionClip + temporalEnsemble
    def wild_chunk_policy(obs: dict[str, Any]) -> np.ndarray:
        call_count["n"] += 1
        B = obs["proprio"].shape[0]
        return rng.uniform(-50.0, 50.0, size=(B, 6, 3)).astype(np.float32)

    wrapper = ActionChunkingWrapper(
        wild_chunk_policy,
        chunk_horizon=6,
        action_dim=3,
        exec_steps=1,
        temporal_ensemble=True,
        exp_weight_k=0.2,
        action_low=lo,
        action_high=hi,
    )
    assert isinstance(wrapper, ChronoPolicy)
    wrapper.reset(batch_size=4)
    obs = {"proprio": np.zeros((4, 2), dtype=np.float32)}
    for step in range(15):
        a = wrapper.act(obs)
        assert a.shape == (4, 3) and a.dtype == np.float32
        assert np.all(a >= lo[None, :] - 1e-6), f"Lower bound violated at step {step}: {a}"
        assert np.all(a <= hi[None, :] + 1e-6), f"Upper bound violated at step {step}: {a}"
        if step == 5:
            wrapper.reset(4, env_mask=np.array([True, False, True, False]))
            assert wrapper._step_idx[0] == 0 and wrapper._step_idx[1] == 6

    # Receding-horizon open-loop mode (`temporal_ensemble=False`, `exec_steps=4`) queries once per 4 steps
    q_cnt = {"n": 0}

    def deterministic_chunk(obs: dict[str, Any]) -> np.ndarray:
        q_cnt["n"] += 1
        vals = np.arange(4, dtype=np.float32)[:, None] * 0.1
        return np.broadcast_to(vals[None, :, :], (2, 4, 2)).copy()

    w_ol = ActionChunkingWrapper(
        deterministic_chunk, chunk_horizon=4, action_dim=2, exec_steps=4, temporal_ensemble=False
    )
    w_ol.reset(2)
    outs = [w_ol.act({"proprio": np.zeros((2, 1), dtype=np.float32)}) for _ in range(8)]
    assert q_cnt["n"] == 2
    np.testing.assert_allclose(outs[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(outs[3], 0.3, atol=1e-6)
    np.testing.assert_allclose(outs[4], 0.0, atol=1e-6)


def test_vla_adapter_preprocess_unnorm_and_chunking() -> None:
    seen_payloads: list[dict[str, Any]] = []

    class _FakeTorchTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> _FakeTorchTensor:
            return self

        def cpu(self) -> _FakeTorchTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    def fake_vla_model(payload: dict[str, Any]) -> _FakeTorchTensor:
        seen_payloads.append(payload)
        B = payload["image"].shape[0]
        # Normalized output in [-1, 1] for chunk [B, 4, 2]
        out = np.zeros((B, 4, 2), dtype=np.float32)
        out[:, :, 0] = 1.0   # maps to q99[0]
        out[:, :, 1] = -1.0  # maps to q01[1]
        return _FakeTorchTensor(out)

    norm = ActionNormalizer.from_quantiles(q01=[-2.0, -0.5], q99=[3.0, 1.5])
    # Verify round-trip normalize -> unnormalize
    sample_a = np.array([[0.5, 0.25], [-1.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(norm.unnormalize(norm.normalize(sample_a)), sample_a, atol=1e-5)

    vla = VLAAdapter(
        fake_vla_model,
        action_dim=2,
        image_size=(32, 32),
        channel_first=True,
        include_depth=True,
        tokenizer="simple",
        action_normalizer=norm,
        action_low=[-5.0, -5.0],
        action_high=[5.0, 5.0],
        chunk_horizon=4,
        exec_steps=2,
        temporal_ensemble=True,
    )
    obs = {
        "rgb": np.full((2, 1, 16, 16, 3), 128, dtype=np.uint8),
        "depth": np.full((2, 1, 16, 16), 1.5, dtype=np.float32),
        "proprio": np.ones((2, 6), dtype=np.float32),
        "instruction": ["reach cyan sphere", "push gold box"],
    }
    vla.reset(2)
    a0 = vla.act(obs)
    assert a0.shape == (2, 2)
    np.testing.assert_allclose(a0[:, 0], 3.0, atol=1e-5)
    np.testing.assert_allclose(a0[:, 1], -0.5, atol=1e-5)
    p0 = seen_payloads[0]
    assert p0["image"].shape == (2, 3, 32, 32)
    assert p0["depth"].shape == (2, 1, 32, 32)
    assert p0["rgbd"].shape == (2, 4, 32, 32)
    assert p0["tokens"].shape[0] == 2 and int(np.sum(p0["tokens"] > 0)) >= 6


def test_vlm_planner_adapter_and_json_fallback() -> None:
    # Parser tests: fenced JSON, prose-wrapped JSON, and malformed fallback
    p1 = parse_vlm_subgoal('Sure! ```json\n{"subgoal": "grasp_box", "waypoint": [0.3, 0.1, 0.2]}\n```')
    assert p1["_parsed_ok"] is True and p1["subgoal"] == "grasp_box" and p1["waypoint"] == [0.3, 0.1, 0.2]
    p2 = parse_vlm_subgoal("not valid json at all", fallback={"subgoal": "keep_prev", "waypoint": [1, 2, 3]})
    assert p2["_parsed_ok"] is False and p2["subgoal"] == "keep_prev"

    cams, dr, geoms = _make_standard_scene(B=2, W=32, H=32)
    ren = render_cpu_reference(cams[:, :1], dr, 32, 32, geom_data=geoms, enable_post=True)
    obs = {
        "rgb": ren["rgb_u8"],
        "depth": ren["depth_f32"],
        "seg": ren["seg_i32"],
        "proprio": np.zeros((2, 3), dtype=np.float32),
        "instruction": ["approach gold box", "approach cyan sphere"],
    }

    calls: list[dict[str, Any]] = []

    def mock_vlm(rgb: np.ndarray, sg: dict[str, Any] | None, instr: str, proprio: np.ndarray | None) -> str:
        calls.append({"rgb_shape": rgb.shape, "n_objs": len(sg["objects"]) if sg else 0, "instr": instr})
        if len(calls) == 1:
            return '```json\n{"subgoal": "move_to_box", "waypoint": [0.32, 0.0, 0.2]}\n```'
        if len(calls) == 2:
            return '{"subgoal": "move_to_sphere", "waypoint": [-0.30, 0.05, 0.2]}'
        return "garbled non-json response"

    def low_level(aug_obs: dict[str, Any]) -> np.ndarray:
        wps = np.array([sg["waypoint"] for sg in aug_obs["subgoal"]], dtype=np.float32)
        return np.clip(wps[:, :2], -1.0, 1.0)

    planner = VLMPlannerAdapter(
        mock_vlm,
        low_level,
        id_to_label={1: "cyan_sphere", 2: "gold_box", 3: "red_capsule", 4: "green_cylinder"},
        replan_interval=3,
    )
    planner.reset(2)
    a0 = planner.act(obs)
    assert len(calls) == 2 and calls[0]["n_objs"] == 4
    np.testing.assert_allclose(a0[0], [0.32, 0.0], atol=1e-6)
    np.testing.assert_allclose(a0[1], [-0.30, 0.05], atol=1e-6)
    # Steps 1 and 2 reuse cached plan (no new VLM calls)
    _ = planner.act(obs)
    _ = planner.act(obs)
    assert len(calls) == 2
    # Step 3 replans -> garbled response safely falls back to previous valid waypoint!
    a3 = planner.act(obs)
    assert len(calls) == 4
    np.testing.assert_allclose(a3[0], [0.32, 0.0], atol=1e-6)
    np.testing.assert_allclose(a3[1], [-0.30, 0.05], atol=1e-6)


def test_diffusion_policy_rectified_flow_and_ddim_exact_recovery() -> None:
    B, H, A = 3, 5, 4
    rng = np.random.default_rng(2026)
    target = rng.uniform(-0.85, 0.85, size=(B, H, A)).astype(np.float32)
    obs = {"proprio": np.zeros((B, 2), dtype=np.float32)}

    # 1. Rectified Flow (Euler AND Heun): linear ODE dx/dt = (target - x) / (1 - t) or exact straight-line velocity
    # For straight-line path x(t) = (1-t)*x0 + t*target with known x0 -> constant velocity v = target - x0!
    x0 = rng.standard_normal((B, H, A)).astype(np.float32)
    for solver in ("euler", "heun"):
        rf = DiffusionPolicyAdapter(
            lambda x, t, cond: target - x0,
            chunk_horizon=H,
            action_dim=A,
            mode="rectified_flow",
            n_steps=10,
            solver=solver,  # type: ignore[arg-type]
            temporal_ensemble=True,
        )
        chunk = rf.denoise_chunk(obs, init_noise=x0)
        np.testing.assert_allclose(chunk, target, atol=1e-5)

    # Non-constant ODE dx/dt = 2*(1 - t)*(target - x0) -> exact integral over [0, 1] is target - x0;
    # Heun (2nd-order) integrates degree-1-in-t velocity EXACTLY in a single step!
    rf_heun = DiffusionPolicyAdapter(
        lambda x, t, cond: (2.0 * (1.0 - t)[:, None, None]) * (target - x0),
        chunk_horizon=H,
        action_dim=A,
        mode="rectified_flow",
        n_steps=4,
        solver="heun",
    )
    np.testing.assert_allclose(rf_heun.denoise_chunk(obs, init_noise=x0), target, atol=1e-5)

    # 2. DDIM (cosine schedule, deterministic eta=0): exact closed-form epsilon oracle
    T_train = 50
    ab = cosine_alpha_bar_schedule(T_train)

    def oracle_eps(x_t: np.ndarray, t_idx: np.ndarray, cond: Any) -> np.ndarray:
        a_b = ab[int(t_idx[0])]
        return ((x_t - math.sqrt(a_b) * target) / math.sqrt(1.0 - a_b)).astype(np.float32)

    ddim = DiffusionPolicyAdapter(
        oracle_eps,
        chunk_horizon=H,
        action_dim=A,
        mode="ddim",
        n_steps=10,
        num_train_timesteps=T_train,
        ddim_eta=0.0,
        prediction_type="epsilon",
        discrete_timestep_input=True,
        temporal_ensemble=True,
        action_low=-1.0,
        action_high=1.0,
    )
    chunk_ddim = ddim.denoise_chunk(obs, init_noise=x0)
    np.testing.assert_allclose(chunk_ddim, target, atol=1e-4)

    # Closed-loop .act() respects bounds and returns [B, A]
    ddim.reset(B)
    act0 = ddim.act(obs)
    assert act0.shape == (B, A)
    np.testing.assert_allclose(act0, target[:, 0, :], atol=1e-4)


def test_replay_buffer_sequences_and_lerobot_writer(tmp_path: Path) -> None:
    # 1. ChronoReplayBuffer with B=2 envs & episode boundaries
    buf = ChronoReplayBuffer(capacity=40, proprio_dim=3, action_dim=2, num_envs=2)
    for t in range(15):
        prop = np.full((2, 3), float(t), dtype=np.float32)
        act = np.full((2, 2), float(t) * 0.1, dtype=np.float32)
        rew = np.ones((2,), dtype=np.float32)
        done = np.array([t == 6, t == 9], dtype=bool)
        rgb = np.full((2, 1, 8, 8, 3), t, dtype=np.uint8)
        dep = np.full((2, 1, 8, 8), 1.0 + 0.1 * t, dtype=np.float32)
        buf.add_batch(prop, act, rew, done, rgb_u8=rgb, depth_f32=dep, instructions=["task A", "task B"])

    assert len(buf) == 30
    tr = buf.sample(batch_size=8, rng=0)
    assert tr["proprio"].shape == (8, 3) and tr["next_proprio"].shape == (8, 3)
    assert tr["rgb_u8"].shape == (8, 1, 8, 8, 3) and tr["depth_f32"].shape == (8, 1, 8, 8)
    np.testing.assert_allclose(tr["next_proprio"] - tr["proprio"], 1.0, atol=1e-5)

    seq = buf.sample_sequences(batch_size=16, seq_len=4, rng=1, respect_done=True)
    assert seq["action"].shape == (16, 4, 2)
    assert seq["rgb_u8"].shape == (16, 4, 1, 8, 8, 3)
    # None of steps [0..seq_len-2] inside any sequence may have done=True
    assert not np.any(seq["done"][:, :-1])

    # 2. LeRobotEpisodeWriter layout & stats.json
    ds_dir = tmp_path / "lerobot_chrono_v4"
    with LeRobotEpisodeWriter(ds_dir, fps=25.0, robot_type="chrono_pusher", camera_names=["overhead"]) as writer:
        for ep in range(2):
            for t in range(5):
                writer.add_step(
                    {
                        "rgb": np.full((1, 8, 8, 3), 20 * (ep + 1) + t, dtype=np.uint8),
                        "depth": np.full((1, 8, 8), 1.2, dtype=np.float32),
                        "proprio": np.array([float(t), float(ep), -0.5], dtype=np.float32),
                    },
                    action=np.array([0.1 * t - 0.2, 0.5 - 0.1 * ep], dtype=np.float32),
                    reward=1.0,
                    done=(t == 4),
                    task=f"push_target_{ep}",
                )
            writer.end_episode(task=f"push_target_{ep}", success=(ep == 1))

    assert (ds_dir / "data" / "episode_000000.npz").exists()
    assert (ds_dir / "data" / "episode_000001.npz").exists()
    info = json.loads((ds_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    stats = json.loads((ds_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    ep_lines = [json.loads(ln) for ln in (ds_dir / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert info["total_episodes"] == 2 and info["total_frames"] == 10
    assert len(ep_lines) == 2 and ep_lines[1]["success"] is True
    assert "action" in stats and len(stats["action"]["q01"]) == 2
    ep0 = np.load(ds_dir / "data" / "episode_000000.npz")
    assert ep0["observation.images.overhead"].shape == (5, 8, 8, 3)
    assert ep0["observation.depth.overhead"].shape == (5, 8, 8)


def test_eval_policy_batched() -> None:
    class _ToyEnv:
        num_envs = 4

        def __init__(self) -> None:
            self._t = np.zeros((4,), dtype=np.int32)

        def reset(self, seed: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
            self._t.fill(0)
            return {"proprio": np.zeros((4, 2), dtype=np.float32)}, {}

        def step(self, actions: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
            self._t += 1
            rew = np.sum(actions, axis=-1).astype(np.float32)
            done = self._t >= 5
            succ = np.array([True, True, False, True])
            self._t[done] = 0
            return {"proprio": np.zeros((4, 2), dtype=np.float32)}, rew, done, np.zeros((4,), dtype=bool), {"success": succ}

    class _ConstPolicy:
        def __init__(self) -> None:
            self.resets = 0

        def reset(self, batch_size: int, env_mask: np.ndarray | None = None) -> None:
            self.resets += 1

        def act(self, obs: dict[str, Any]) -> np.ndarray:
            B = obs["proprio"].shape[0]
            return np.full((B, 2), 0.5, dtype=np.float32)

    pol = _ConstPolicy()
    metrics = eval_policy_batched(_ToyEnv(), pol, n_steps=10, seed=0)
    assert metrics["episodes_completed"] == 8
    assert abs(metrics["mean_episode_return"] - 5.0) < 1e-5
    assert abs(metrics["mean_episode_length"] - 5.0) < 1e-5
    assert abs(metrics["success_rate"] - 0.75) < 1e-5
    assert pol.resets >= 3  # initial reset + 2 batch-done resets


# ---------------------------------------------------------------------------
# 14–17: Live GPU Parity & Reproducibility Tests (STRICTLY B <= 4, 64x64)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not is_gpu_render_available(), reason="Native GPU renderer (crender_*) not built/available")
def test_gpu_vs_cpu_render_parity_and_reproducibility() -> None:
    B, C, W, H = 2, 2, 64, 64
    cams, dr, geoms = _make_standard_scene(B=B, W=W, H=H)
    ref = render_cpu_reference(cams, dr, W, H, geom_data=geoms, frame_seed=0, enable_mesh=False, enable_post=True)

    with ChronoRendererGPU(B=B, n_cams=C, width=W, height=H, max_geoms=8, max_verts=64, max_tris=128) as ren:
        ren.set_cameras(cams)
        ren.set_visual_dr(dr)
        ren.set_geoms(geoms)
        ren.render(frame_seed=0, enable_mesh=False, enable_post=True)

        gpu_rgb = ren.read_rgb_u8()
        gpu_depth = ren.read_depth_f32()
        gpu_seg = ren.read_seg_i32()
        ptrs = ren.get_device_ptrs()

        # 1. Device pointers non-null check
        for name in ("rgb_u8", "depth_f32", "seg_i32", "rgb_f32"):
            assert ptrs[name] != 0, f"Null device pointer for {name}"

        # 2. Exact GPU vs CPU reference parity (zero sensor noise)
        depth_mae = float(np.mean(np.abs(gpu_depth - ref["depth_f32"])))
        seg_match = float(np.mean(gpu_seg == ref["seg_i32"]))
        rgb_mae = float(np.mean(np.abs(gpu_rgb.astype(np.float32) - ref["rgb_u8"].astype(np.float32)) / 255.0))
        assert depth_mae < 2e-3, f"GPU vs CPU depth MAE too high: {depth_mae:.5f} m"
        assert seg_match > 0.99, f"GPU vs CPU seg match too low: {seg_match*100:.2f}%"
        assert rgb_mae < 3.0 / 255.0, f"GPU vs CPU RGB MAE too high: {rgb_mae*255.0:.2f}/255"

        # 3. VisualDR reproducibility with fixed frame_seed & sensor noise
        dr_noisy = VisualDRConfig.sim2real_default().sample_batch(B, rng=17)
        dr_noisy[:, 13] = 0.03
        dr_noisy[:, 14] = 0.015
        ren.set_visual_dr(dr_noisy)
        ren.render(frame_seed=42, enable_mesh=False, enable_post=True)
        rgb_a = ren.read_rgb_u8()
        dep_a = ren.read_depth_f32()
        ren.render(frame_seed=42, enable_mesh=False, enable_post=True)
        rgb_b = ren.read_rgb_u8()
        dep_b = ren.read_depth_f32()
        ren.render(frame_seed=43, enable_mesh=False, enable_post=True)
        rgb_c = ren.read_rgb_u8()
        np.testing.assert_array_equal(rgb_a, rgb_b)
        np.testing.assert_array_equal(dep_a, dep_b)
        assert not np.array_equal(rgb_a, rgb_c)


@pytest.mark.skipif(not is_gpu_render_available(), reason="Native GPU renderer (crender_*) not built/available")
def test_gpu_soft_body_mesh_render_parity() -> None:
    B, C, W, H = 2, 1, 64, 64
    cam = CameraSpec.look_at((0.95, -0.85, 0.70), (0.0, 0.0, 0.22), fov_y_deg=55.0, width=W, height=H)
    cams = pack_cameras(cam, B=B)
    dr = VisualDRConfig.clean_nominal().nominal_batch(B)

    mat = SoftBodyMaterial(youngs_modulus=5.0e4, poissons_ratio=0.35, density=1000.0)
    box = make_tet_box(size=(0.24, 0.24, 0.24), divs=(2, 2, 2), center=(0.0, 0.0, 0.30), material=mat)
    mesh_mat = MeshMaterialSpec(albedo=(0.86, 0.24, 0.66), roughness=0.35, metallic=0.05, seg_id=50, double_sided=True)

    soft_gpu = ChronoSoftBodyGPU(box, B=B, gravity=(0.0, 0.0, -9.81), floor_z=0.0)
    try:
        soft_gpu.step(5, dt=0.01, substeps=3, iters=3, sync=True)
        st = soft_gpu.get_state()
        verts = st["pos"]  # [B, V, 3]
        tris = box.surface_tris.astype(np.int32)

        ref = render_cpu_reference(
            cams,
            dr,
            W,
            H,
            geom_data=None,
            mesh_verts=verts,
            mesh_tris=tris,
            mesh_mat=mesh_mat,
            frame_seed=0,
            enable_mesh=True,
            enable_post=True,
        )

        with ChronoRendererGPU(
            B=B, n_cams=C, width=W, height=H, max_geoms=4, max_verts=box.n_verts, max_tris=int(tris.shape[0])
        ) as ren:
            ren.set_cameras(cams)
            ren.set_visual_dr(dr)
            ren.set_geoms(np.zeros((B, 0, 20), dtype=np.float32))
            ren.set_mesh(verts, tris, mesh_mat)
            ren.render(frame_seed=0, enable_mesh=True, enable_post=True)

            gpu_rgb = ren.read_rgb_u8()
            gpu_depth = ren.read_depth_f32()
            gpu_seg = ren.read_seg_i32()

            assert np.any(gpu_seg == 50), "Soft-body mesh (seg_id=50) did not render on GPU"
            depth_mae = float(np.mean(np.abs(gpu_depth - ref["depth_f32"])))
            seg_match = float(np.mean(gpu_seg == ref["seg_i32"]))
            rgb_mae = float(np.mean(np.abs(gpu_rgb.astype(np.float32) - ref["rgb_u8"].astype(np.float32)) / 255.0))
            assert depth_mae < 2e-3, f"Soft-mesh depth MAE too high: {depth_mae:.5f} m"
            assert seg_match > 0.99, f"Soft-mesh seg match too low: {seg_match*100:.2f}%"
            assert rgb_mae < 3.0 / 255.0, f"Soft-mesh RGB MAE too high: {rgb_mae*255.0:.2f}/255"

            # Verify zero-CPU-copy device-to-device sync path (`crender_sync_mesh_from_soft`) succeeds
            ren.sync_mesh_from_soft(soft_gpu, mesh_mat=mesh_mat)
            ren.render(frame_seed=1, enable_mesh=True, enable_post=True)
            seg_synced = ren.read_seg_i32()
            assert np.any(seg_synced == 50), "Synced soft-body mesh did not render on GPU"
    finally:
        soft_gpu.close()
