"""Exact MuJoCo MJCF -> Chrono GPU Model & 3D Spatial-Grid Extractor.

Converts any MuJoCo MjModel (floating-base humanoids/quadrupeds or fixed-base
manipulators, up to 128 articulated bodies) into contiguous GPU-ready arrays.
Zero task-specific dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
    # Body tables [nb] (0-based: GPU body `b` == MuJoCo body `b + 1`)
    body_parent: np.ndarray        # (nb,) int32 (-1 for pelvis)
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
    # Joint/actuator tables [73]
    jnt_lo: np.ndarray             # (73,) float32
    jnt_hi: np.ndarray             # (73,) float32
    kp: np.ndarray                 # (73,) float32
    kd: np.ndarray                 # (73,) float32
    tau_lim: np.ndarray            # (73,) float32
    armature: np.ndarray           # (73,) float32
    damping: np.ndarray            # (73,) float32
    # Robot collision geoms [n_rob_geom]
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



def extract_mujoco_model(
    mj_model_or_xml: Any,
    *,
    default_kp: float = 0.0,
    default_kd: float = 0.0,
    default_tau_lim: float = 200.0,
) -> ChronoModelData:
    """Task-agnostic extractor: convert ANY MuJoCo MJCF XML or MjModel to ChronoModelData.

    Supports arbitrary articulated robots (free-base OR fixed-base, any `nb, nq, nv, nu`):
      - Joint types: 6-DOF `mjJNT_FREE` (at root body 1), 1-DOF `mjJNT_HINGE`, and 0-DOF welds.
      - Collision primitives: sphere (2), capsule (3), cylinder (5), box (6), and floor plane (0).
      - Actuators: MuJoCo `position` / `general` PD actuators (`gainprm[0]` = kp, `-biasprm[2]` = kd,
        `ctrlrange`/`forcerange` = tau_lim) or passive joints (`kp=0, kd=0`).
      - Static obstacle boxes attached to world/static bodies are hashed into the 3D wall voxel grid.
    """
    from pathlib import Path
    import mujoco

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
    body_pos = np.zeros((nb, 3), dtype=np.float32)
    body_quat = np.zeros((nb, 4), dtype=np.float32)
    body_ipos = np.zeros((nb, 3), dtype=np.float32)
    body_iquat = np.zeros((nb, 4), dtype=np.float32)
    body_mass = np.zeros((nb,), dtype=np.float32)
    body_inertia = np.zeros((nb, 3), dtype=np.float32)
    jnt_axis = np.zeros((nb, 3), dtype=np.float32)

    is_free = (m.body_jntnum[dyn_ids[0]] == 1 and int(m.jnt_type[int(m.body_jntadr[dyn_ids[0]])]) == mujoco.mjtJoint.mjJNT_FREE)
    v0_off = 6 if is_free else 0

    d0 = mujoco.MjData(m)
    mujoco.mj_forward(m, d0)

    hinge_jids: list[int] = []
    for b, mb in enumerate(dyn_ids):
        p = int(m.body_parentid[mb])
        body_parent[b] = mb_to_gpu.get(p, -1)
        if p > 0 and p not in mb_to_gpu:
            # Parent is a static welded mount body -> compose mount world pose into root body_pos/quat
            ppos = d0.xpos[p].astype(np.float64)
            pquat = d0.xquat[p].astype(np.float64)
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
                if b != 0:
                    raise ValueError("Free joint is only supported on root body 0")
                body_jnt_type[b] = 0
                body_qpos_adr[b] = int(m.jnt_qposadr[jid])
                body_dof_adr[b] = int(m.jnt_dofadr[jid])
            elif jt == mujoco.mjtJoint.mjJNT_HINGE:
                body_jnt_type[b] = 1
                body_qpos_adr[b] = int(m.jnt_qposadr[jid])
                body_dof_adr[b] = int(m.jnt_dofadr[jid])
                body_act_idx[b] = int(m.jnt_dofadr[jid]) - v0_off
                ax = m.jnt_axis[jid].astype(np.float64)
                ax /= max(np.linalg.norm(ax), 1e-12)
                jnt_axis[b] = ax.astype(np.float32)
                hinge_jids.append(jid)
            else:
                raise ValueError(f"Unsupported joint type {jt} on body {mb}")
        elif m.body_jntnum[mb] > 1:
            raise ValueError(f"Multi-joint body {mb} ({m.body_jntnum[mb]} joints) requires split dummy bodies")

    n_hinge = int(m.nv) - v0_off
    jnt_lo = np.full((n_hinge,), -1e6, dtype=np.float32)
    jnt_hi = np.full((n_hinge,), 1e6, dtype=np.float32)
    kp = np.full((n_hinge,), float(default_kp), dtype=np.float32)
    kd = np.full((n_hinge,), float(default_kd), dtype=np.float32)
    tau_lim = np.full((n_hinge,), float(default_tau_lim), dtype=np.float32)
    jnt_tau_lim = np.full((n_hinge,), float(1e9), dtype=np.float32)
    armature = m.dof_armature[v0_off:v0_off + n_hinge].astype(np.float32).copy()
    damping = m.dof_damping[v0_off:v0_off + n_hinge].astype(np.float32).copy()

    jid_to_act = {}
    for jid in hinge_jids:
        aidx = int(m.jnt_dofadr[jid]) - v0_off
        jid_to_act[jid] = aidx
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

    # Extract robot collision primitives & static world boxes / floor plane
    rg_body, rg_type, rg_pos, rg_quat, rg_size = [], [], [], [], []
    wg_pos, wg_quat, wg_size = [], [], []
    has_floor = 0
    floor_z = 0.0
    floor_mu = 1.0
    wg_mu = 1.0
    d0 = mujoco.MjData(m)
    mujoco.mj_forward(m, d0)

    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        mb = int(m.geom_bodyid[g])
        gt = int(m.geom_type[g])
        if mb in mb_to_gpu:
            if gt not in (2, 3, 5, 6):
                continue
            rg_body.append(mb_to_gpu[mb])
            rg_type.append(gt)
            rg_pos.append(m.geom_pos[g].astype(np.float32))
            rg_quat.append(m.geom_quat[g].astype(np.float32))
            rg_size.append(m.geom_size[g].astype(np.float32))
        elif gt == int(mujoco.mjtGeom.mjGEOM_PLANE):
            has_floor = 1
            floor_z = float(d0.geom_xpos[g, 2])
            floor_mu = float(m.geom_friction[g, 0])
        elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
            wpos = d0.geom_xpos[g].astype(np.float64)
            wmat = d0.geom_xmat[g].reshape(3, 3)
            wquat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(wquat, wmat.ravel())
            wg_pos.append(wpos.astype(np.float32))
            wg_quat.append(wquat.astype(np.float32))
            wg_size.append(m.geom_size[g].astype(np.float32))
            wg_mu = float(m.geom_friction[g, 0])

    n_rg = len(rg_body)
    n_wall = len(wg_pos)
    wg_pos_a = np.asarray(wg_pos, dtype=np.float32).reshape(n_wall, 3)
    wg_quat_a = np.asarray(wg_quat, dtype=np.float32).reshape(n_wall, 4)
    wg_size_a = np.asarray(wg_size, dtype=np.float32).reshape(n_wall, 3)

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
            ext = R @ wg_size_a[wi].astype(np.float64) + w_pad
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
        rg_contype=np.ones((n_rg,), dtype=np.int32),
        rg_conaffinity=np.ones((n_rg,), dtype=np.int32),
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
    )
