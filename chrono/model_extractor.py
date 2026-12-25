"""Exact MuJoCo MJCF -> Chrono GPU Model & 3D Spatial-Grid Extractor.

Converts any MuJoCo MjModel (single or multi-free-body scenes like humanoid + ball,
fixed-base manipulators, or mixed articulated/rigid worlds up to 128 dynamic bodies)
into contiguous GPU-ready arrays with full MuJoCo contact semantics:
  - Arbitrary number of 6-DOF `mjJNT_FREE` roots (not restricted to body 0)
  - Explicit handling of collision `mjGEOM_MESH` / unsupported geoms (`on_mesh="warn"|"error"|"bbox"|"ignore"`)
  - Per-geom `contype`, `conaffinity`, `friction`, `solref`, `solimp`, `margin`, `gap`, `priority`
  - `<contact><pair>` overrides and `<contact><exclude>` body-pair filters
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
import warnings

import numpy as np

GRID_NX = 24
GRID_NY = 12
GRID_NZ = 32
GRID_MAX_PER_CELL = 16
HGRID_MAX_PER_CELL = 24


@dataclass
class ChronoModelData:
    nb: int
    nq: int
    nv: int
    nu: int
    # Body tables [nb] (0-based GPU body indices)
    body_parent: np.ndarray        # (nb,) int32 (-1 for world-attached roots)
    body_jnt_type: np.ndarray      # (nb,) int32 (0=free, 1=hinge, 2=weld)
    body_qpos_adr: np.ndarray      # (nb,) int32
    body_dof_adr: np.ndarray       # (nb,) int32
    body_act_idx: np.ndarray       # (nb,) int32 (-1 if not hinge)
    body_pos: np.ndarray           # (nb, 3) float32
    body_quat: np.ndarray          # (nb, 4) float32 wxyz
    body_ipos: np.ndarray          # (nb, 3) float32
    body_iquat: np.ndarray         # (nb, 4) float32 wxyz
    body_mass: np.ndarray          # (nb,) float32
    body_inertia: np.ndarray       # (nb, 3) float32
    jnt_axis: np.ndarray           # (nb, 3) float32
    # Joint/actuator tables [nu]
    jnt_lo: np.ndarray             # (nu,) float32
    jnt_hi: np.ndarray             # (nu,) float32
    kp: np.ndarray                 # (nu,) float32
    kd: np.ndarray                 # (nu,) float32
    tau_lim: np.ndarray            # (nu,) float32
    armature: np.ndarray           # (nu,) float32
    damping: np.ndarray            # (nu,) float32
    # Robot / dynamic collision geoms [n_rob_geom]
    n_rob_geom: int
    rg_body: np.ndarray            # (n_rob_geom,) int32 (0..nb-1)
    rg_type: np.ndarray            # (n_rob_geom,) int32 (2=sphere, 3=capsule, 5=cyl, 6=box)
    rg_pos: np.ndarray             # (n_rob_geom, 3) float32
    rg_quat: np.ndarray            # (n_rob_geom, 4) float32
    rg_size: np.ndarray            # (n_rob_geom, 3) float32
    rg_limb: np.ndarray            # (n_rob_geom,) int32
    rg_part: np.ndarray            # (n_rob_geom,) int32
    rg_finger: np.ndarray          # (n_rob_geom,) int32
    rg_side: np.ndarray            # (n_rob_geom,) int32
    rg_palmar_n: np.ndarray        # (n_rob_geom, 3) float32
    rg_contype: np.ndarray         # (n_rob_geom,) int32
    rg_conaffinity: np.ndarray     # (n_rob_geom,) int32
    # Hold collision boxes [n_hold_geom]
    n_hold_geom: int
    hg_pos: np.ndarray             # (n_hold_geom, 3) float32 (world)
    hg_quat: np.ndarray            # (n_hold_geom, 4) float32 (world)
    hg_size: np.ndarray            # (n_hold_geom, 3) float32 (half-sizes)
    hg_slot: np.ndarray            # (n_hold_geom,) int32
    hg_mu: float
    # Wall collision boxes [n_wall_geom] + 3D spatial grid
    n_wall_geom: int
    wg_pos: np.ndarray             # (n_wall_geom, 3) float32
    wg_quat: np.ndarray            # (n_wall_geom, 4) float32
    wg_size: np.ndarray            # (n_wall_geom, 3) float32
    wg_mu: float
    grid_min: np.ndarray           # (3,) float32
    grid_inv_cell: np.ndarray      # (3,) float32
    grid_counts: np.ndarray        # (NX*NY*NZ,) int32
    grid_items: np.ndarray         # (NX*NY*NZ, GRID_MAX_PER_CELL) int32
    # Floor
    has_floor: int
    floor_z: float
    floor_mu: float
    # Tracked bodies (0-based GPU body ids) & EE sites
    tracked_bodies: np.ndarray     # (14,) int32
    ee_site_bodies: np.ndarray     # (8,) int32 [LHx3, RHx3, LFx1, RFx1]
    ee_site_pos: np.ndarray        # (8, 3) float32
    ee_site_offsets: np.ndarray    # (5,) int32 [0, 3, 6, 7, 8]
    foot_ankle_bodies: np.ndarray  # (2,) int32 (0-based GPU body ids)
    total_mass: float
    dt: float
    gravity_z: float
    # Multi-clip K-route concatenation tables (K=1 for single-clip!)
    num_clips: int = 1
    clip_hold_off: np.ndarray | None = None      # (K,) int32
    clip_hold_cnt: np.ndarray | None = None      # (K,) int32
    clip_wall_cnt: np.ndarray | None = None      # (K,) int32
    clip_grid_min: np.ndarray | None = None      # (K, 3) float32
    clip_grid_inv_cell: np.ndarray | None = None # (K, 3) float32
    clip_floor_z: np.ndarray | None = None       # (K,) float32
    clip_has_floor: np.ndarray | None = None     # (K,) int32
    # O(1) 3D spatial hold-voxel grid (16x8x24, up to 24 holds/cell, -1 = lossless linear fallback)
    hgrid_min: np.ndarray | None = None           # (3,) float32
    hgrid_inv_cell: np.ndarray | None = None      # (3,) float32
    hgrid_counts: np.ndarray | None = None        # (K * NX*NY*NZ,) int32
    hgrid_items: np.ndarray | None = None         # (K * NX*NY*NZ, HGRID_MAX_PER_CELL) int32
    clip_hgrid_min: np.ndarray | None = None      # (K, 3) float32
    clip_hgrid_inv_cell: np.ndarray | None = None # (K, 3) float32
    # Exact MuJoCo 4.1.0 joint-level actuatorfrcrange clamp on qfrc_actuator (symmetric |range|)
    jnt_tau_lim: np.ndarray | None = None         # (nu,) float32
    # Chrono v4.2.4 Multi-Free-Body & Full MuJoCo Contact Parameters
    n_free_roots: int = 0
    body_root_idx: np.ndarray | None = None       # (nb,) int32 (-1 if fixed-base, 0..n_free_roots-1)
    free_root_body: np.ndarray | None = None      # (n_free_roots,) int32
    qpos0: np.ndarray | None = None               # (nq,) float32 initial MuJoCo qpos0
    # Per-dynamic-geom intrinsic contact properties
    rg_friction: np.ndarray | None = None         # (n_rob_geom, 3) float32
    rg_solref: np.ndarray | None = None           # (n_rob_geom, 2) float32
    rg_solimp: np.ndarray | None = None           # (n_rob_geom, 5) float32
    rg_margin: np.ndarray | None = None           # (n_rob_geom,) float32 (margin - gap)
    rg_priority: np.ndarray | None = None         # (n_rob_geom,) int32
    rg_solmix: np.ndarray | None = None           # (n_rob_geom,) float32
    # Per-dynamic-geom pre-resolved floor contact parameters
    rg_floor_active: np.ndarray | None = None     # (n_rob_geom,) int32
    rg_floor_mu: np.ndarray | None = None         # (n_rob_geom,) float32
    rg_floor_solref: np.ndarray | None = None     # (n_rob_geom, 2) float32
    rg_floor_solimp: np.ndarray | None = None     # (n_rob_geom, 5) float32
    rg_floor_margin: np.ndarray | None = None     # (n_rob_geom,) float32
    # Per-wall intrinsic contact properties
    wg_contype: np.ndarray | None = None          # (n_wall_geom,) int32
    wg_conaffinity: np.ndarray | None = None      # (n_wall_geom,) int32
    wg_mu_arr: np.ndarray | None = None           # (n_wall_geom,) float32
    wg_solref: np.ndarray | None = None           # (n_wall_geom, 2) float32
    wg_solimp: np.ndarray | None = None           # (n_wall_geom, 5) float32
    wg_margin: np.ndarray | None = None           # (n_wall_geom,) float32
    wg_priority: np.ndarray | None = None         # (n_wall_geom,) int32
    wg_solmix: np.ndarray | None = None           # (n_wall_geom,) float32
    # Pre-filtered dynamic-vs-dynamic collision pairs (respecting contype/conaffinity, <pair>, <exclude>)
    n_dyn_pairs: int = 0
    dp_g1: np.ndarray | None = None               # (n_dyn_pairs,) int32
    dp_g2: np.ndarray | None = None               # (n_dyn_pairs,) int32
    dp_mu: np.ndarray | None = None               # (n_dyn_pairs,) float32
    dp_solref: np.ndarray | None = None           # (n_dyn_pairs, 2) float32
    dp_solimp: np.ndarray | None = None           # (n_dyn_pairs, 5) float32
    dp_margin: np.ndarray | None = None           # (n_dyn_pairs,) float32
    # Explicit <contact><pair> overrides between dynamic geoms and static wall boxes
    n_rw_pairs: int = 0
    rw_rg: np.ndarray | None = None               # (n_rw_pairs,) int32
    rw_wg: np.ndarray | None = None               # (n_rw_pairs,) int32
    rw_mu: np.ndarray | None = None               # (n_rw_pairs,) float32
    rw_solref: np.ndarray | None = None           # (n_rw_pairs, 2) float32
    rw_solimp: np.ndarray | None = None           # (n_rw_pairs, 5) float32
    rw_margin: np.ndarray | None = None           # (n_rw_pairs,) float32
    # Transparent diagnostics on skipped or bbox-approximated collision geoms
    skipped_geoms: list[str] = field(default_factory=list)
    proxy_geoms: list[str] = field(default_factory=list)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = max((w * w + x * x + y * y + z * z) ** 0.5, 1e-8)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def _combine_geom_contact(
    m: Any,
    g1: int,
    g2: int,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Exact MuJoCo 4.1 contact parameter combination for two geoms `(g1, g2)`.

    Returns `(mu_slide, solref[2], solimp[5], margin_eff)` where `margin_eff = margin - gap`.
    """
    p1 = int(m.geom_priority[g1])
    p2 = int(m.geom_priority[g2])
    sm_arr = getattr(m, "geom_solmix", None)

    if p1 > p2:
        mu = float(m.geom_friction[g1, 0])
        sr = m.geom_solref[g1].astype(np.float32).copy()
        si = m.geom_solimp[g1].astype(np.float32).copy()
    elif p2 > p1:
        mu = float(m.geom_friction[g2, 0])
        sr = m.geom_solref[g2].astype(np.float32).copy()
        si = m.geom_solimp[g2].astype(np.float32).copy()
    else:
        mu = float(max(m.geom_friction[g1, 0], m.geom_friction[g2, 0]))
        w1 = float(sm_arr[g1]) if sm_arr is not None else 1.0
        w2 = float(sm_arr[g2]) if sm_arr is not None else 1.0
        s = w1 + w2
        mix = (w1 / s) if s > 1e-12 else 0.5
        sr1 = m.geom_solref[g1].astype(np.float64)
        sr2 = m.geom_solref[g2].astype(np.float64)
        if sr1[0] > 0.0 and sr2[0] > 0.0 and sr1[1] > 0.0 and sr2[1] > 0.0:
            sr = (mix * sr1 + (1.0 - mix) * sr2).astype(np.float32)
        else:
            sr = np.minimum(sr1, sr2).astype(np.float32)
        si = (mix * m.geom_solimp[g1].astype(np.float64) + (1.0 - mix) * m.geom_solimp[g2].astype(np.float64)).astype(np.float32)

    margin = max(float(m.geom_margin[g1]), float(m.geom_margin[g2]))
    gap = max(float(m.geom_gap[g1]), float(m.geom_gap[g2]))
    return mu, sr, si, float(margin - gap)


def _pair_contact_params(m: Any, pid: int) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Extract exact MuJoCo `<contact><pair>` parameters `(mu, solref[2], solimp[5], margin_eff)`."""
    pf = m.pair_friction[pid]
    mu = float(max(pf[0], pf[1]))
    sr = m.pair_solref[pid].astype(np.float32).copy()
    si = m.pair_solimp[pid].astype(np.float32).copy()
    margin_eff = float(m.pair_margin[pid] - m.pair_gap[pid])
    return mu, sr, si, margin_eff


def _mesh_local_bbox(m: Any, g: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute tight local-frame center and half-sizes `(center[3], half_size[3])` of a mesh geom."""
    mid = int(m.geom_dataid[g])
    if mid < 0 or mid >= int(m.nmesh):
        return None
    vadr = int(m.mesh_vertadr[mid])
    vnum = int(m.mesh_vertnum[mid])
    if vnum <= 0:
        return None
    verts = m.mesh_vert[vadr : vadr + vnum].astype(np.float64)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = 0.5 * (vmin + vmax)
    hsize = np.maximum(0.5 * (vmax - vmin), 1e-4)
    return center, hsize


def extract_mujoco_model(
    mj_model_or_xml: Any,
    *,
    default_kp: float = 0.0,
    default_kd: float = 0.0,
    default_tau_lim: float = 200.0,
    on_mesh: Literal["warn", "error", "bbox", "ignore"] = "warn",
) -> ChronoModelData:
    """Task-agnostic extractor: convert ANY MuJoCo MJCF XML or MjModel to ChronoModelData.

    Supports arbitrary articulated and multi-free-body scenes (e.g., G1 humanoid + free ball,
    multi-robot scenes, quadrupeds, fixed-base manipulators, up to 128 dynamic bodies):
      - Joint types: arbitrary number of 6-DOF `mjJNT_FREE` world-attached roots,
        1-DOF `mjJNT_HINGE`, and 0-DOF welds.
      - Collision primitives: sphere (2), capsule (3), cylinder (5), box (6), and floor plane (0).
      - Mesh / unsupported collision geoms: controlled via `on_mesh`:
          * `"warn"` (default): emit an explicit `UserWarning` listing every skipped collision geom.
          * `"error"`: raise `ValueError` listing every unsupported collision geom.
          * `"bbox"`: synthesize tight oriented bounding-box proxies from `mesh_vert` (or ellipsoid sizes).
          * `"ignore"`: skip silently (explicit opt-in).
      - Full MuJoCo contact semantics: per-geom `contype`, `conaffinity`, `friction`, `solref`,
        `solimp`, `margin`, `gap`, `priority`, `<contact><pair>`, and `<contact><exclude>`.
      - Actuators: MuJoCo `position` / `general` PD actuators (`gainprm[0]` = kp, `-biasprm[2]` = kd,
        `ctrlrange`/`forcerange` = tau_lim) or passive joints (`kp=0, kd=0`).
    """
    from pathlib import Path
    import mujoco

    if on_mesh not in ("warn", "error", "bbox", "ignore"):
        raise ValueError(f"Invalid on_mesh='{on_mesh}'; expected 'warn', 'error', 'bbox', or 'ignore'")

    if isinstance(mj_model_or_xml, mujoco.MjModel):
        m = mj_model_or_xml
    elif isinstance(mj_model_or_xml, Path):
        m = mujoco.MjModel.from_xml_path(str(mj_model_or_xml))
    elif isinstance(mj_model_or_xml, str):
        if "<mujoco" in mj_model_or_xml:
            m = mujoco.MjModel.from_xml_string(mj_model_or_xml)
        else:
            m = mujoco.MjModel.from_xml_path(mj_model_or_xml)
    else:
        raise TypeError(f"Expected mujoco.MjModel, XML path, or XML string, got {type(mj_model_or_xml)}")

    # Dynamic bodies: all bodies that have joints or descend from a dynamic body (body_weldid != 0)
    dyn_ids = [b for b in range(1, m.nbody) if m.body_jntnum[b] > 0 or m.body_weldid[b] != 0]
    if not dyn_ids:
        raise ValueError("MJCF contains no dynamic bodies")
    mb_to_gpu = {mb: i for i, mb in enumerate(dyn_ids)}
    nb = len(dyn_ids)

    body_parent = np.full(nb, -1, dtype=np.int32)
    body_jnt_type = np.full(nb, 2, dtype=np.int32)  # 0=free, 1=hinge, 2=weld
    body_qpos_adr = np.full(nb, -1, dtype=np.int32)
    body_dof_adr = np.full(nb, -1, dtype=np.int32)
    body_act_idx = np.full(nb, -1, dtype=np.int32)
    body_root_idx = np.full(nb, -1, dtype=np.int32)
    body_pos = np.zeros((nb, 3), dtype=np.float32)
    body_quat = np.zeros((nb, 4), dtype=np.float32)
    body_ipos = np.zeros((nb, 3), dtype=np.float32)
    body_iquat = np.zeros((nb, 4), dtype=np.float32)
    body_mass = np.zeros((nb,), dtype=np.float32)
    body_inertia = np.zeros((nb, 3), dtype=np.float32)
    jnt_axis = np.zeros((nb, 3), dtype=np.float32)

    d0 = mujoco.MjData(m)
    mujoco.mj_forward(m, d0)

    free_root_bodies: list[int] = []
    hinge_jids: list[int] = []
    for b, mb in enumerate(dyn_ids):
        p_mb = int(m.body_parentid[mb])
        p_gpu = mb_to_gpu.get(p_mb, -1)
        body_parent[b] = p_gpu
        if p_mb > 0 and p_mb not in mb_to_gpu:
            # Parent is a static welded mount body -> compose mount world pose into root body_pos/quat
            ppos = d0.xpos[p_mb].astype(np.float64)
            pquat = d0.xquat[p_mb].astype(np.float64)
            body_pos[b] = (ppos + _quat_to_mat(pquat) @ m.body_pos[mb].astype(np.float64)).astype(np.float32)
            bq = _quat_mul(pquat, m.body_quat[mb].astype(np.float64))
            bq /= max(np.linalg.norm(bq), 1e-12)
            body_quat[b] = bq.astype(np.float32)
        else:
            body_pos[b] = m.body_pos[mb].astype(np.float32)
            body_quat[b] = m.body_quat[mb].astype(np.float32)
        body_ipos[b] = m.body_ipos[mb].astype(np.float32)
        body_iquat[b] = m.body_iquat[mb].astype(np.float32)
        body_mass[b] = float(m.body_mass[mb])
        body_inertia[b] = m.body_inertia[mb].astype(np.float32)

        if m.body_jntnum[mb] == 1:
            jid = int(m.body_jntadr[mb])
            jt = int(m.jnt_type[jid])
            if jt == mujoco.mjtJoint.mjJNT_FREE:
                if p_gpu >= 0:
                    bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, mb) or f"body_{mb}"
                    raise ValueError(
                        f"Free joint on body '{bname}' must be attached to worldbody, not dynamic parent body {p_gpu}"
                    )
                r_idx = len(free_root_bodies)
                free_root_bodies.append(b)
                body_jnt_type[b] = 0
                body_qpos_adr[b] = int(m.jnt_qposadr[jid])
                body_dof_adr[b] = int(m.jnt_dofadr[jid])
                body_root_idx[b] = r_idx
            elif jt == mujoco.mjtJoint.mjJNT_HINGE:
                aidx = len(hinge_jids)
                body_jnt_type[b] = 1
                body_qpos_adr[b] = int(m.jnt_qposadr[jid])
                body_dof_adr[b] = int(m.jnt_dofadr[jid])
                body_act_idx[b] = aidx
                body_root_idx[b] = int(body_root_idx[p_gpu]) if p_gpu >= 0 else -1
                ax = m.jnt_axis[jid].astype(np.float64)
                ax /= max(np.linalg.norm(ax), 1e-12)
                jnt_axis[b] = ax.astype(np.float32)
                hinge_jids.append(jid)
            else:
                bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, mb) or f"body_{mb}"
                raise ValueError(f"Unsupported joint type {jt} on body '{bname}' (id={mb})")
        elif m.body_jntnum[mb] > 1:
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, mb) or f"body_{mb}"
            raise ValueError(f"Multi-joint body '{bname}' ({m.body_jntnum[mb]} joints) requires split dummy bodies")
        else:
            body_jnt_type[b] = 2
            body_root_idx[b] = int(body_root_idx[p_gpu]) if p_gpu >= 0 else -1

    n_free_roots = len(free_root_bodies)
    free_root_body_arr = np.asarray(free_root_bodies, dtype=np.int32)
    n_hinge = len(hinge_jids)
    jnt_lo = np.full((n_hinge,), -1e6, dtype=np.float32)
    jnt_hi = np.full((n_hinge,), 1e6, dtype=np.float32)
    kp = np.full((n_hinge,), float(default_kp), dtype=np.float32)
    kd = np.full((n_hinge,), float(default_kd), dtype=np.float32)
    tau_lim = np.full((n_hinge,), float(default_tau_lim), dtype=np.float32)
    jnt_tau_lim = np.full((n_hinge,), float(1e9), dtype=np.float32)
    armature = np.zeros((n_hinge,), dtype=np.float32)
    damping = np.zeros((n_hinge,), dtype=np.float32)

    jid_to_act: dict[int, int] = {}
    for aidx, jid in enumerate(hinge_jids):
        jid_to_act[jid] = aidx
        vadr = int(m.jnt_dofadr[jid])
        armature[aidx] = float(m.dof_armature[vadr])
        damping[aidx] = float(m.dof_damping[vadr])
        if bool(m.jnt_limited[jid]):
            jnt_lo[aidx] = float(m.jnt_range[jid, 0])
            jnt_hi[aidx] = float(m.jnt_range[jid, 1])
        if bool(m.jnt_actfrclimited[jid]):
            jnt_tau_lim[aidx] = float(max(abs(m.jnt_actfrcrange[jid, 0]), abs(m.jnt_actfrcrange[jid, 1])))

    # Extract PD actuator parameters from MuJoCo actuators (supports <position> and affine <general>)
    for aid in range(m.nu):
        if int(m.actuator_trntype[aid]) != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        jid = int(m.actuator_trnid[aid, 0])
        if jid not in jid_to_act:
            continue
        aidx = jid_to_act[jid]
        gain = float(m.actuator_gainprm[aid, 0])
        b1 = float(m.actuator_biasprm[aid, 1])
        b2 = float(m.actuator_biasprm[aid, 2])
        # MuJoCo position actuator: force = gain*ctrl + b1*q + b2*qd with b1 = -kp, b2 = -kd
        if b1 < 0.0:
            kp[aidx] = float(-b1)
            kd[aidx] = float(max(0.0, -b2))
        else:
            kp[aidx] = float(gain)
            kd[aidx] = float(max(0.0, -b2))
        if bool(m.actuator_forcelimited[aid]):
            tau_lim[aidx] = float(max(abs(m.actuator_forcerange[aid, 0]), abs(m.actuator_forcerange[aid, 1])))
    jnt_tau_lim = np.minimum(jnt_tau_lim, tau_lim).astype(np.float32)

    # Read <contact><pair> and <contact><exclude> BEFORE geom loop so pair-referenced geoms with
    # contype=0 & conaffinity=0 are NOT dropped!
    pair_map: dict[tuple[int, int], int] = {}
    pair_geom_ids: set[int] = set()
    for pid in range(int(m.npair)):
        g1 = int(m.pair_geom1[pid])
        g2 = int(m.pair_geom2[pid])
        pair_geom_ids.add(g1)
        pair_geom_ids.add(g2)
        pair_map[(min(g1, g2), max(g1, g2))] = pid

    exclude_body_pairs: set[tuple[int, int]] = set()
    for eid in range(int(m.nexclude)):
        sig = int(m.exclude_signature[eid])
        mb1 = sig >> 16
        mb2 = sig & 0xFFFF
        if mb1 in mb_to_gpu and mb2 in mb_to_gpu:
            gb1, gb2 = mb_to_gpu[mb1], mb_to_gpu[mb2]
            exclude_body_pairs.add((min(gb1, gb2), max(gb1, gb2)))

    sm_arr = getattr(m, "geom_solmix", None)

    # Extract dynamic collision primitives & static world boxes / floor plane
    rg_body: list[int] = []
    rg_type: list[int] = []
    rg_pos: list[np.ndarray] = []
    rg_quat: list[np.ndarray] = []
    rg_size: list[np.ndarray] = []
    rg_contype: list[int] = []
    rg_conaffinity: list[int] = []
    rg_friction: list[np.ndarray] = []
    rg_solref: list[np.ndarray] = []
    rg_solimp: list[np.ndarray] = []
    rg_margin: list[float] = []
    rg_priority: list[int] = []
    rg_solmix: list[float] = []
    rg_mj_gid: list[int] = []

    wg_pos: list[np.ndarray] = []
    wg_quat: list[np.ndarray] = []
    wg_size: list[np.ndarray] = []
    wg_contype: list[int] = []
    wg_conaffinity: list[int] = []
    wg_mu_list: list[float] = []
    wg_solref: list[np.ndarray] = []
    wg_solimp: list[np.ndarray] = []
    wg_margin: list[float] = []
    wg_priority: list[int] = []
    wg_solmix: list[float] = []
    wg_mj_gid: list[int] = []

    has_floor = 0
    floor_z = 0.0
    floor_mu = 1.0
    floor_mj_gid = -1
    wg_mu = 1.0

    skipped_geoms: list[str] = []
    proxy_geoms: list[str] = []
    geom_type_names = {
        int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
        int(mujoco.mjtGeom.mjGEOM_HFIELD): "hfield",
        int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
        int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
        int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
        int(mujoco.mjtGeom.mjGEOM_BOX): "box",
        int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
    }

    for g in range(m.ngeom):
        ct = int(m.geom_contype[g])
        ca = int(m.geom_conaffinity[g])
        if ct == 0 and ca == 0 and (g not in pair_geom_ids):
            continue
        mb = int(m.geom_bodyid[g])
        gt = int(m.geom_type[g])
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, mb) or f"body_{mb}"
        sm_val = float(sm_arr[g]) if sm_arr is not None else 1.0

        if mb in mb_to_gpu:
            g_pos_l = m.geom_pos[g].astype(np.float32)
            g_quat_l = m.geom_quat[g].astype(np.float32)
            g_size_l = m.geom_size[g].astype(np.float32)
            eff_gt = gt

            if gt not in (2, 3, 5, 6):
                tname = geom_type_names.get(gt, f"type_{gt}")
                if on_mesh == "bbox" and gt == int(mujoco.mjtGeom.mjGEOM_MESH):
                    bb = _mesh_local_bbox(m, g)
                    if bb is not None:
                        c_loc, h_sz = bb
                        g_pos_l = (m.geom_pos[g].astype(np.float64) + _quat_to_mat(m.geom_quat[g]) @ c_loc).astype(np.float32)
                        g_size_l = h_sz.astype(np.float32)
                        eff_gt = int(mujoco.mjtGeom.mjGEOM_BOX)
                        proxy_geoms.append(f"{gname} (body='{bname}', mesh->bbox)")
                    else:
                        skipped_geoms.append(f"{gname} (body='{bname}', type={tname})")
                        continue
                elif on_mesh == "bbox" and gt == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                    eff_gt = int(mujoco.mjtGeom.mjGEOM_BOX)
                    proxy_geoms.append(f"{gname} (body='{bname}', ellipsoid->bbox)")
                else:
                    skipped_geoms.append(f"{gname} (body='{bname}', type={tname})")
                    continue

            rg_body.append(mb_to_gpu[mb])
            rg_type.append(eff_gt)
            rg_pos.append(g_pos_l)
            rg_quat.append(g_quat_l)
            rg_size.append(g_size_l)
            rg_contype.append(ct)
            rg_conaffinity.append(ca)
            rg_friction.append(m.geom_friction[g].astype(np.float32))
            rg_solref.append(m.geom_solref[g].astype(np.float32))
            rg_solimp.append(m.geom_solimp[g].astype(np.float32))
            rg_margin.append(float(m.geom_margin[g] - m.geom_gap[g]))
            rg_priority.append(int(m.geom_priority[g]))
            rg_solmix.append(sm_val)
            rg_mj_gid.append(g)

        elif gt == int(mujoco.mjtGeom.mjGEOM_PLANE):
            has_floor = 1
            floor_z = float(d0.geom_xpos[g, 2])
            floor_mu = float(m.geom_friction[g, 0])
            floor_mj_gid = g
        elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
            wpos = d0.geom_xpos[g].astype(np.float64)
            wmat = d0.geom_xmat[g].reshape(3, 3)
            wquat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(wquat, wmat.ravel())
            wg_pos.append(wpos.astype(np.float32))
            wg_quat.append(wquat.astype(np.float32))
            wg_size.append(m.geom_size[g].astype(np.float32))
            wg_contype.append(ct)
            wg_conaffinity.append(ca)
            wg_mu_list.append(float(m.geom_friction[g, 0]))
            wg_solref.append(m.geom_solref[g].astype(np.float32))
            wg_solimp.append(m.geom_solimp[g].astype(np.float32))
            wg_margin.append(float(m.geom_margin[g] - m.geom_gap[g]))
            wg_priority.append(int(m.geom_priority[g]))
            wg_solmix.append(sm_val)
            wg_mj_gid.append(g)
            wg_mu = float(m.geom_friction[g, 0])
        elif gt == int(mujoco.mjtGeom.mjGEOM_MESH) and on_mesh == "bbox":
            bb = _mesh_local_bbox(m, g)
            if bb is not None:
                c_loc, h_sz = bb
                wmat = d0.geom_xmat[g].reshape(3, 3)
                wpos = d0.geom_xpos[g].astype(np.float64) + wmat @ c_loc
                wquat = np.zeros(4, dtype=np.float64)
                mujoco.mju_mat2Quat(wquat, wmat.ravel())
                wg_pos.append(wpos.astype(np.float32))
                wg_quat.append(wquat.astype(np.float32))
                wg_size.append(h_sz.astype(np.float32))
                wg_contype.append(ct)
                wg_conaffinity.append(ca)
                wg_mu_list.append(float(m.geom_friction[g, 0]))
                wg_solref.append(m.geom_solref[g].astype(np.float32))
                wg_solimp.append(m.geom_solimp[g].astype(np.float32))
                wg_margin.append(float(m.geom_margin[g] - m.geom_gap[g]))
                wg_priority.append(int(m.geom_priority[g]))
                wg_solmix.append(sm_val)
                wg_mj_gid.append(g)
                wg_mu = float(m.geom_friction[g, 0])
                proxy_geoms.append(f"{gname} (static body='{bname}', mesh->bbox)")
            else:
                skipped_geoms.append(f"{gname} (static body='{bname}', type=mesh)")
        else:
            tname = geom_type_names.get(gt, f"type_{gt}")
            skipped_geoms.append(f"{gname} (static body='{bname}', type={tname})")

    if skipped_geoms:
        preview = ", ".join(skipped_geoms[:8])
        if len(skipped_geoms) > 8:
            preview += f", ... (+{len(skipped_geoms) - 8} more)"
        msg = (
            f"Chrono MJCF importer skipped {len(skipped_geoms)} unsupported collision geom(s): [{preview}]. "
            "Pass on_mesh='bbox' to approximate collision meshes with tight oriented bounding boxes, "
            "on_mesh='error' to fail fast, or on_mesh='ignore' to silence this warning."
        )
        if on_mesh == "error":
            raise ValueError(msg)
        if on_mesh == "warn":
            warnings.warn(msg, UserWarning, stacklevel=2)

    n_rg = len(rg_body)
    n_wall = len(wg_pos)
    wg_pos_a = np.asarray(wg_pos, dtype=np.float32).reshape(n_wall, 3)
    wg_quat_a = np.asarray(wg_quat, dtype=np.float32).reshape(n_wall, 4)
    wg_size_a = np.asarray(wg_size, dtype=np.float32).reshape(n_wall, 3)
    wg_ct_a = np.asarray(wg_contype, dtype=np.int32).reshape(n_wall)
    wg_ca_a = np.asarray(wg_conaffinity, dtype=np.int32).reshape(n_wall)
    wg_mu_a = np.asarray(wg_mu_list, dtype=np.float32).reshape(n_wall)
    wg_sr_a = np.asarray(wg_solref, dtype=np.float32).reshape(n_wall, 2)
    wg_si_a = np.asarray(wg_solimp, dtype=np.float32).reshape(n_wall, 5)
    wg_mg_a = np.asarray(wg_margin, dtype=np.float32).reshape(n_wall)
    wg_pr_a = np.asarray(wg_priority, dtype=np.int32).reshape(n_wall)
    wg_sm_a = np.asarray(wg_solmix, dtype=np.float32).reshape(n_wall)

    rg_ct_a = np.asarray(rg_contype, dtype=np.int32).reshape(n_rg)
    rg_ca_a = np.asarray(rg_conaffinity, dtype=np.int32).reshape(n_rg)
    rg_fr_a = np.asarray(rg_friction, dtype=np.float32).reshape(n_rg, 3)
    rg_sr_a = np.asarray(rg_solref, dtype=np.float32).reshape(n_rg, 2)
    rg_si_a = np.asarray(rg_solimp, dtype=np.float32).reshape(n_rg, 5)
    rg_mg_a = np.asarray(rg_margin, dtype=np.float32).reshape(n_rg)
    rg_pr_a = np.asarray(rg_priority, dtype=np.int32).reshape(n_rg)
    rg_sm_a = np.asarray(rg_solmix, dtype=np.float32).reshape(n_rg)

    # Pre-resolve per-geom floor contact parameters (exact contype/conaffinity, priority, solmix, <pair>)
    rg_floor_active = np.zeros((n_rg,), dtype=np.int32)
    rg_floor_mu = np.full((n_rg,), float(floor_mu), dtype=np.float32)
    rg_floor_sr = np.tile(np.array([0.02, 1.0], dtype=np.float32), (n_rg, 1))
    rg_floor_si = np.tile(np.array([0.9, 0.95, 0.001, 0.5, 2.0], dtype=np.float32), (n_rg, 1))
    rg_floor_mg = np.zeros((n_rg,), dtype=np.float32)

    if has_floor and floor_mj_gid >= 0:
        fl_ct = int(m.geom_contype[floor_mj_gid])
        fl_ca = int(m.geom_conaffinity[floor_mj_gid])
        for i in range(n_rg):
            mg = rg_mj_gid[i]
            pk = (min(mg, floor_mj_gid), max(mg, floor_mj_gid))
            if pk in pair_map:
                mu_c, sr_c, si_c, mg_c = _pair_contact_params(m, pair_map[pk])
                rg_floor_active[i] = 1
                rg_floor_mu[i] = mu_c
                rg_floor_sr[i] = sr_c
                rg_floor_si[i] = si_c
                rg_floor_mg[i] = mg_c
            elif ((rg_ct_a[i] & fl_ca) != 0) or ((fl_ct & rg_ca_a[i]) != 0):
                mu_c, sr_c, si_c, mg_c = _combine_geom_contact(m, mg, floor_mj_gid)
                rg_floor_active[i] = 1
                rg_floor_mu[i] = mu_c
                rg_floor_sr[i] = sr_c
                rg_floor_si[i] = si_c
                rg_floor_mg[i] = mg_c

    # Pre-filter dynamic-vs-dynamic collision pairs (exact MuJoCo contype/conaffinity, parent/weld, <exclude>, <pair>)
    dp_g1_l: list[int] = []
    dp_g2_l: list[int] = []
    dp_mu_l: list[float] = []
    dp_sr_l: list[np.ndarray] = []
    dp_si_l: list[np.ndarray] = []
    dp_mg_l: list[float] = []
    for i in range(n_rg):
        b1 = rg_body[i]
        mb1 = dyn_ids[b1]
        mg1 = rg_mj_gid[i]
        ct1 = int(rg_ct_a[i])
        ca1 = int(rg_ca_a[i])
        for j in range(i + 1, n_rg):
            b2 = rg_body[j]
            if b1 == b2:
                continue
            mb2 = dyn_ids[b2]
            mg2 = rg_mj_gid[j]
            pk = (min(mg1, mg2), max(mg1, mg2))
            if pk in pair_map:
                mu_c, sr_c, si_c, mg_c = _pair_contact_params(m, pair_map[pk])
            else:
                if (min(b1, b2), max(b1, b2)) in exclude_body_pairs:
                    continue
                if body_parent[b1] == b2 or body_parent[b2] == b1:
                    continue
                if int(m.body_weldid[mb1]) == int(m.body_weldid[mb2]):
                    continue
                ct2 = int(rg_ct_a[j])
                ca2 = int(rg_ca_a[j])
                if ((ct1 & ca2) == 0) and ((ct2 & ca1) == 0):
                    continue
                mu_c, sr_c, si_c, mg_c = _combine_geom_contact(m, mg1, mg2)
            dp_g1_l.append(i)
            dp_g2_l.append(j)
            dp_mu_l.append(mu_c)
            dp_sr_l.append(sr_c)
            dp_si_l.append(si_c)
            dp_mg_l.append(mg_c)

    n_dp = len(dp_g1_l)
    dp_g1_a = np.asarray(dp_g1_l, dtype=np.int32).reshape(n_dp)
    dp_g2_a = np.asarray(dp_g2_l, dtype=np.int32).reshape(n_dp)
    dp_mu_a = np.asarray(dp_mu_l, dtype=np.float32).reshape(n_dp)
    dp_sr_a = np.asarray(dp_sr_l, dtype=np.float32).reshape(n_dp, 2)
    dp_si_a = np.asarray(dp_si_l, dtype=np.float32).reshape(n_dp, 5)
    dp_mg_a = np.asarray(dp_mg_l, dtype=np.float32).reshape(n_dp)

    # Explicit <contact><pair> overrides between dynamic geoms and static wall boxes
    rw_rg_l: list[int] = []
    rw_wg_l: list[int] = []
    rw_mu_l: list[float] = []
    rw_sr_l: list[np.ndarray] = []
    rw_si_l: list[np.ndarray] = []
    rw_mg_l: list[float] = []
    if pair_map and n_rg > 0 and n_wall > 0:
        for i in range(n_rg):
            mg1 = rg_mj_gid[i]
            for wi in range(n_wall):
                mg2 = wg_mj_gid[wi]
                pk = (min(mg1, mg2), max(mg1, mg2))
                if pk in pair_map:
                    mu_c, sr_c, si_c, mg_c = _pair_contact_params(m, pair_map[pk])
                    rw_rg_l.append(i)
                    rw_wg_l.append(wi)
                    rw_mu_l.append(mu_c)
                    rw_sr_l.append(sr_c)
                    rw_si_l.append(si_c)
                    rw_mg_l.append(mg_c)

    n_rw = len(rw_rg_l)
    rw_rg_a = np.asarray(rw_rg_l, dtype=np.int32).reshape(n_rw)
    rw_wg_a = np.asarray(rw_wg_l, dtype=np.int32).reshape(n_rw)
    rw_mu_a = np.asarray(rw_mu_l, dtype=np.float32).reshape(n_rw)
    rw_sr_a = np.asarray(rw_sr_l, dtype=np.float32).reshape(n_rw, 2)
    rw_si_a = np.asarray(rw_si_l, dtype=np.float32).reshape(n_rw, 5)
    rw_mg_a = np.asarray(rw_mg_l, dtype=np.float32).reshape(n_rw)

    r_rob_max = 0.15
    for gt_i, gs_i in zip(rg_type, rg_size):
        if gt_i == 2:
            rr = float(gs_i[0])
        elif gt_i == 6:
            rr = float(np.linalg.norm(gs_i))
        else:
            rr = float(gs_i[0] + gs_i[1])
        if rr > r_rob_max:
            r_rob_max = rr
    w_pad = r_rob_max + 0.005

    grid_counts = np.zeros((GRID_NX * GRID_NY * GRID_NZ,), dtype=np.int32)
    grid_items = np.full((GRID_NX * GRID_NY * GRID_NZ, GRID_MAX_PER_CELL), -1, dtype=np.int32)
    if n_wall > 0:
        w_lo = np.zeros((n_wall, 3), dtype=np.float32)
        w_hi = np.zeros((n_wall, 3), dtype=np.float32)
        for wi in range(n_wall):
            R = np.abs(_quat_to_mat(wg_quat_a[wi]))
            ext = R @ wg_size_a[wi].astype(np.float64) + w_pad + max(0.0, float(wg_mg_a[wi]))
            w_lo[wi] = (wg_pos_a[wi] - ext).astype(np.float32)
            w_hi[wi] = (wg_pos_a[wi] + ext).astype(np.float32)
        gmin = w_lo.min(axis=0) - 0.10
        gmax = w_hi.max(axis=0) + 0.10
        span = np.maximum(gmax - gmin, 0.25)
        inv_cell = (np.array([GRID_NX, GRID_NY, GRID_NZ], dtype=np.float32) / span).astype(np.float32)
        for wi in range(n_wall):
            c0 = np.clip(np.floor((w_lo[wi] - gmin) * inv_cell).astype(np.int32), 0, [GRID_NX - 1, GRID_NY - 1, GRID_NZ - 1])
            c1 = np.clip(np.floor((w_hi[wi] - gmin) * inv_cell).astype(np.int32), 0, [GRID_NX - 1, GRID_NY - 1, GRID_NZ - 1])
            for ix in range(int(c0[0]), int(c1[0]) + 1):
                for iy in range(int(c0[1]), int(c1[1]) + 1):
                    for iz in range(int(c0[2]), int(c1[2]) + 1):
                        cid = (ix * GRID_NY + iy) * GRID_NZ + iz
                        cnt = int(grid_counts[cid])
                        if cnt < 0:
                            continue
                        if cnt < GRID_MAX_PER_CELL:
                            grid_items[cid, cnt] = wi
                            grid_counts[cid] = cnt + 1
                        else:
                            grid_counts[cid] = -1
    else:
        gmin = np.zeros(3, dtype=np.float32)
        inv_cell = np.ones(3, dtype=np.float32)

    return ChronoModelData(
        nb=nb, nq=int(m.nq), nv=int(m.nv), nu=n_hinge,
        body_parent=body_parent, body_jnt_type=body_jnt_type,
        body_qpos_adr=body_qpos_adr, body_dof_adr=body_dof_adr, body_act_idx=body_act_idx,
        body_pos=body_pos, body_quat=body_quat, body_ipos=body_ipos, body_iquat=body_iquat,
        body_mass=body_mass, body_inertia=body_inertia, jnt_axis=jnt_axis,
        jnt_lo=jnt_lo, jnt_hi=jnt_hi, kp=kp, kd=kd, tau_lim=tau_lim,
        armature=armature, damping=damping,
        n_rob_geom=n_rg,
        rg_body=np.asarray(rg_body, dtype=np.int32),
        rg_type=np.asarray(rg_type, dtype=np.int32),
        rg_pos=np.asarray(rg_pos, dtype=np.float32).reshape(n_rg, 3),
        rg_quat=np.asarray(rg_quat, dtype=np.float32).reshape(n_rg, 4),
        rg_size=np.asarray(rg_size, dtype=np.float32).reshape(n_rg, 3),
        rg_limb=np.full((n_rg,), -1, dtype=np.int32),
        rg_part=np.zeros((n_rg,), dtype=np.int32),
        rg_finger=np.full((n_rg,), -1, dtype=np.int32),
        rg_side=np.full((n_rg,), -1, dtype=np.int32),
        rg_palmar_n=np.zeros((n_rg, 3), dtype=np.float32),
        rg_contype=rg_ct_a,
        rg_conaffinity=rg_ca_a,
        n_hold_geom=0,
        hg_pos=np.zeros((0, 3), dtype=np.float32),
        hg_quat=np.zeros((0, 4), dtype=np.float32),
        hg_size=np.zeros((0, 3), dtype=np.float32),
        hg_slot=np.zeros((0,), dtype=np.int32),
        hg_mu=1.0,
        n_wall_geom=n_wall,
        wg_pos=wg_pos_a, wg_quat=wg_quat_a, wg_size=wg_size_a, wg_mu=wg_mu,
        grid_min=gmin.astype(np.float32), grid_inv_cell=inv_cell.astype(np.float32),
        grid_counts=grid_counts, grid_items=grid_items,
        has_floor=has_floor, floor_z=floor_z, floor_mu=floor_mu,
        tracked_bodies=np.zeros((0,), dtype=np.int32),
        ee_site_bodies=np.zeros((0,), dtype=np.int32),
        ee_site_pos=np.zeros((0, 3), dtype=np.float32),
        ee_site_offsets=np.zeros((0,), dtype=np.int32),
        foot_ankle_bodies=np.zeros((0,), dtype=np.int32),
        total_mass=float(body_mass.sum()),
        dt=float(m.opt.timestep),
        gravity_z=float(m.opt.gravity[2]),
        num_clips=1,
        jnt_tau_lim=jnt_tau_lim,
        n_free_roots=n_free_roots,
        body_root_idx=body_root_idx,
        free_root_body=free_root_body_arr,
        qpos0=m.qpos0.astype(np.float32).copy(),
        rg_friction=rg_fr_a,
        rg_solref=rg_sr_a,
        rg_solimp=rg_si_a,
        rg_margin=rg_mg_a,
        rg_priority=rg_pr_a,
        rg_solmix=rg_sm_a,
        rg_floor_active=rg_floor_active,
        rg_floor_mu=rg_floor_mu,
        rg_floor_solref=rg_floor_sr,
        rg_floor_solimp=rg_floor_si,
        rg_floor_margin=rg_floor_mg,
        wg_contype=wg_ct_a,
        wg_conaffinity=wg_ca_a,
        wg_mu_arr=wg_mu_a,
        wg_solref=wg_sr_a,
        wg_solimp=wg_si_a,
        wg_margin=wg_mg_a,
        wg_priority=wg_pr_a,
        wg_solmix=wg_sm_a,
        n_dyn_pairs=n_dp,
        dp_g1=dp_g1_a,
        dp_g2=dp_g2_a,
        dp_mu=dp_mu_a,
        dp_solref=dp_sr_a,
        dp_solimp=dp_si_a,
        dp_margin=dp_mg_a,
        n_rw_pairs=n_rw,
        rw_rg=rw_rg_a,
        rw_wg=rw_wg_a,
        rw_mu=rw_mu_a,
        rw_solref=rw_sr_a,
        rw_solimp=rw_si_a,
        rw_margin=rw_mg_a,
        skipped_geoms=skipped_geoms,
        proxy_geoms=proxy_geoms,
    )
