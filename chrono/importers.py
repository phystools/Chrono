"""Universal Multi-Simulator Importers for Chrono (PhysX / Isaac Sim USD, Newton / Warp,
MuJoCo-Warp / MJX, Brax, PyBullet URDF, Gazebo SDF, and MJCF).

Designed for zero-friction mass adoption: convert existing scenes, robot descriptions,
and live simulator models into Chrono (`ChronoModelData`, `--accurate` `PhysicsConfig`,
and clean `<compiler angle="radian"/>` MJCF XML) in one line — with zero hard dependency
on NVIDIA Omniverse, PhysX, Newton, Warp, or Brax.

Quick examples:
    from chrono import convert_from, from_physx_usd, from_newton

    # 1. NVIDIA PhysX / Isaac Sim / Isaac Lab USD (parses DriveAPI, PhysxJointAPI, PhysicsMaterialAPI)
    md, cfg, report = from_physx_usd("unitree_go2.usda")

    # 2. NVIDIA/DeepMind/Disney Newton (`newton.Model`, `newton.ModelBuilder`, `warp.sim.Model`, or dict)
    md, cfg, report = from_newton(builder)

    # 3. Auto-detect any file or in-memory simulator object
    md, cfg, report = convert_from("robot.urdf")
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from .characterization import (
    RobotCharacterization,
    sdf_to_mjcf_xml,
    urdf_to_mjcf_xml,
)
from .model_extractor import ChronoModelData, extract_mujoco_model
from .physics_config import ContactConfig, MotorConfig, PhysicsConfig


@dataclass
class ConversionReport:
    """Transparent summary of what was converted from the source simulator into Chrono."""

    source_format: str
    model_name: str
    nb: int
    nq: int
    nv: int
    nu: int
    n_geoms: int
    mapped_features: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    mjcf_xml: str | None = None

    def summary(self) -> str:
        feats = ", ".join(self.mapped_features) if self.mapped_features else "standard rigid-body"
        out = (
            f"[{self.source_format} -> Chrono] model={self.model_name} | "
            f"NB={self.nb} NQ={self.nq} NV={self.nv} NU={self.nu} geoms={self.n_geoms} | "
            f"mapped: {feats}"
        )
        if self.warnings:
            out += "\n  warnings: " + "; ".join(self.warnings)
        return out


def _as_np(val: Any, dtype: Any = np.float32) -> np.ndarray | None:
    if val is None:
        return None
    if hasattr(val, "numpy") and callable(val.numpy):
        val = val.numpy()
    elif hasattr(val, "detach") and callable(val.detach):
        val = val.detach().cpu().numpy()
    return np.asarray(val, dtype=dtype)


def _quat_to_wxyz(q: Any, *, xyzw: bool = True) -> tuple[float, float, float, float]:
    arr = [float(x) for x in q]
    if len(arr) != 4:
        return (1.0, 0.0, 0.0, 0.0)
    if xyzw:
        x, y, z, w = arr
    else:
        w, x, y, z = arr
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / n, x / n, y / n, z / n)


def _axis_token_to_vec(tok: str) -> tuple[float, float, float]:
    t = tok.strip().strip('"').strip("'").upper()
    if t == "X":
        return (1.0, 0.0, 0.0)
    if t == "Y":
        return (0.0, 1.0, 0.0)
    if t == "Z":
        return (0.0, 0.0, 1.0)
    nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", tok)]
    if len(nums) >= 3:
        return (nums[0], nums[1], nums[2])
    return (0.0, 1.0, 0.0)


def _fmt3(v: tuple[float, float, float] | list[float] | np.ndarray) -> str:
    return f"{float(v[0]):.6g} {float(v[1]):.6g} {float(v[2]):.6g}"


def _fmt4(v: tuple[float, float, float, float]) -> str:
    return f"{float(v[0]):.6g} {float(v[1]):.6g} {float(v[2]):.6g} {float(v[3]):.6g}"


# ---------------------------------------------------------------------------
# 1. NVIDIA PhysX / Isaac Sim / Isaac Lab USD PhysicsSchema Importer
# ---------------------------------------------------------------------------
def _extract_usd_blocks(usda_text: str) -> list[dict[str, Any]]:
    """Lightweight recursive-descent block extractor for OpenUSD ASCII (`.usda`) prims."""
    blocks: list[dict[str, Any]] = []
    pat = re.compile(r'\bdef\s+([A-Za-z0-9_]+)\s+"([^"]+)"\s*(?:\(([^)]*)\))?\s*\{', re.S)

    def parse_scope(text: str, parent_path: str) -> None:
        pos = 0
        n = len(text)
        while pos < n:
            m = pat.search(text, pos)
            if not m:
                break
            ptype, pname, meta = m.group(1), m.group(2), m.group(3) or ""
            body_start = m.end()
            depth = 1
            i = body_start
            while i < n and depth > 0:
                ch = text[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                i += 1
            body = text[body_start : i - 1]
            prim_path = f"{parent_path}/{pname}" if parent_path else f"/{pname}"
            # Strip nested child def blocks when extracting own attributes
            own_lines = []
            cdepth = 0
            for ln in body.splitlines():
                if re.match(r'^\s*def\s+[A-Za-z0-9_]+\s+"[^"]+"', ln):
                    cdepth += ln.count("{") - ln.count("}")
                    continue
                if cdepth > 0:
                    cdepth += ln.count("{") - ln.count("}")
                    continue
                own_lines.append(ln)
            blocks.append({
                "type": ptype,
                "name": pname,
                "path": prim_path,
                "parent": parent_path,
                "meta": meta,
                "own": "\n".join(own_lines),
            })
            parse_scope(body, prim_path)
            pos = i

    parse_scope(usda_text, "")
    return blocks


def _usd_float(text: str, attr_pat: str, default: float | None = None) -> float | None:
    m = re.search(rf'(?:{attr_pat})\s*=\s*([-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?)', text)
    return float(m.group(1)) if m else default


def _usd_vec3(text: str, attr_pat: str, default: tuple[float, float, float] | None = None) -> tuple[float, float, float] | None:
    m = re.search(
        rf'(?:{attr_pat})\s*=\s*\(\s*([-+0-9eE.]+)\s*,\s*([-+0-9eE.]+)\s*,\s*([-+0-9eE.]+)\s*\)',
        text,
    )
    if not m:
        return default
    return (float(m.group(1)), float(m.group(2)), float(m.group(3)))


def _usd_quat(text: str, attr_pat: str) -> tuple[float, float, float, float] | None:
    m = re.search(
        rf'(?:{attr_pat})\s*=\s*\(\s*([-+0-9eE.]+)\s*,\s*([-+0-9eE.]+)\s*,\s*([-+0-9eE.]+)\s*,\s*([-+0-9eE.]+)\s*\)',
        text,
    )
    if not m:
        return None
    # OpenUSD quatf/quatd stores (w, x, y, z)
    return _quat_to_wxyz([m.group(1), m.group(2), m.group(3), m.group(4)], xyzw=False)


def _usd_rel(text: str, attr_name: str) -> str | None:
    m = re.search(rf'rel\s+{attr_name}\s*=\s*<([^>]+)>', text)
    return m.group(1).strip() if m else None


def physx_usd_to_mjcf_xml(
    usd_path_or_text: str | Path,
    *,
    floating_base: bool = True,
    add_floor: bool = True,
    dt: float = 0.004,
) -> tuple[str, PhysicsConfig, dict[str, Any]]:
    """Convert an NVIDIA PhysX / Isaac Sim / Isaac Lab USD (`.usda` or `.usd`/`.usdc` via `pxr`)
    into `<compiler angle="radian"/>` MJCF XML plus a mapped Chrono `--accurate` `PhysicsConfig`.

    Automatically translates:
      - `PhysicsRigidBodyAPI` + `PhysicsMassAPI` (mass, diagonalInertia, centerOfMass)
      - `PhysicsRevoluteJoint` / `PhysicsFixedJoint` (body0/body1 tree, axis, localPos0/1,
        and PhysX **degrees -> Chrono radians** joint limits!)
      - `DriveAPI` (`stiffness` -> `kp`, `damping` -> `kv`, `maxForce` -> `tau_lim`)
      - `PhysxJointAPI` (`armature`, `jointFriction` -> `coulomb_fric`, `maxJointVelocity` -> `omega_max`)
      - `PhysicsMaterialAPI` (`staticFriction` / `dynamicFriction` -> Stribeck ratio + `floor_mu`,
        `restitution` -> Hunt-Crossley `restitution_damping`)
      - Primitive collision shapes (`Cube`, `Sphere`, `Capsule`, `Cylinder`)
    """
    is_inline = isinstance(usd_path_or_text, str) and ("\n" in usd_path_or_text or "#usda" in usd_path_or_text)
    if is_inline:
        usda_text = usd_path_or_text
        mname = "physx_usd_robot"
    else:
        p = Path(usd_path_or_text)
        mname = p.stem
        raw_bytes = p.read_bytes()
        if raw_bytes.startswith(b"PXR-USDC"):
            # Binary Crate USD: use OpenUSD pxr if installed
            try:
                from pxr import Usd  # type: ignore[import-not-found]

                stage = Usd.Stage.Open(str(p))
                usda_text = stage.GetRootLayer().ExportToString()
            except ImportError as exc:
                raise RuntimeError(
                    f"'{p.name}' is a binary OpenUSD (.usdc/.usd) file. Install `usd-core` "
                    f"(`pip install usd-core`) or export to ASCII `.usda` (`usdcat {p.name} -o {p.stem}.usda`)."
                ) from exc
        else:
            usda_text = raw_bytes.decode("utf-8", errors="replace")

    blocks = _extract_usd_blocks(usda_text)
    mapped_features: list[str] = ["PhysX USD PhysicsSchema"]
    warnings: list[str] = []

    # 1. Extract PhysicsMaterialAPI friction & restitution defaults
    mu_dyn = 0.85
    mu_stat = 1.05
    restitution = 0.15
    for blk in blocks:
        own = blk["own"]
        md_v = _usd_float(own, r"physics:dynamicFriction")
        ms_v = _usd_float(own, r"physics:staticFriction")
        rs_v = _usd_float(own, r"physics:restitution")
        if md_v is not None:
            mu_dyn = max(0.05, md_v)
            if "PhysicsMaterialAPI" not in mapped_features:
                mapped_features.append("PhysicsMaterialAPI")
        if ms_v is not None:
            mu_stat = max(mu_dyn, ms_v)
        if rs_v is not None:
            restitution = max(0.0, min(1.0, rs_v))

    # 2. Extract PhysicsRevoluteJoint & PhysicsFixedJoint records
    joints: list[dict[str, Any]] = []
    for blk in blocks:
        pt = blk["type"]
        if pt not in ("PhysicsRevoluteJoint", "PhysicsFixedJoint"):
            continue
        own = blk["own"]
        b0 = _usd_rel(own, "physics:body0")
        b1 = _usd_rel(own, "physics:body1")
        if not b0 or not b1:
            continue
        ax_m = re.search(r'physics:axis\s*=\s*"([^"]+)"', own)
        axis = _axis_token_to_vec(ax_m.group(1) if ax_m else "Y")
        p0 = _usd_vec3(own, r"physics:localPos0", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
        p1 = _usd_vec3(own, r"physics:localPos1", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
        lo_deg = _usd_float(own, r"physics:lowerLimit")
        hi_deg = _usd_float(own, r"physics:upperLimit")
        lo_rad = math.radians(lo_deg) if lo_deg is not None else -1.5708
        hi_rad = math.radians(hi_deg) if hi_deg is not None else 1.5708
        if lo_deg is not None or hi_deg is not None:
            if "PhysX deg->rad limits" not in mapped_features:
                mapped_features.append("PhysX deg->rad limits")
        kp = _usd_float(own, r"drive:angular:physics:stiffness", 40.0) or 40.0
        kd = _usd_float(own, r"drive:angular:physics:damping", 1.5) or 1.5
        max_f = _usd_float(own, r"drive:angular:physics:maxForce", 40.0) or 40.0
        armature = _usd_float(own, r"physxJoint:armature", 0.01) or 0.01
        j_fric = _usd_float(own, r"physxJoint:jointFriction", 0.0) or 0.0
        max_vel_deg = _usd_float(own, r"physxJoint:maxJointVelocity")
        omega_max = math.radians(max_vel_deg) if max_vel_deg is not None else 0.0
        if _usd_float(own, r"drive:angular:physics:stiffness") is not None and "DriveAPI (kp/kv/maxForce)" not in mapped_features:
            mapped_features.append("DriveAPI (kp/kv/maxForce)")
        if (_usd_float(own, r"physxJoint:armature") is not None or j_fric > 0.0) and "PhysxJointAPI" not in mapped_features:
            mapped_features.append("PhysxJointAPI")
        joints.append({
            "name": blk["name"],
            "type": "hinge" if pt == "PhysicsRevoluteJoint" else "fixed",
            "parent": b0,
            "child": b1,
            "axis": axis,
            "pos": (p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2]),
            "lo": lo_rad,
            "hi": hi_rad,
            "kp": kp,
            "kd": kd,
            "tau_lim": max_f,
            "armature": armature,
            "coulomb_fric": j_fric,
            "omega_max": omega_max,
        })

    # 3. Extract rigid bodies & attached primitive collision geoms
    bodies: dict[str, dict[str, Any]] = {}
    geoms_by_parent: dict[str, list[dict[str, Any]]] = {}
    joint_body_paths = {j["parent"] for j in joints} | {j["child"] for j in joints}

    for blk in blocks:
        pt, path, parent, meta, own = blk["type"], blk["path"], blk["parent"], blk["meta"], blk["own"]
        is_rb = (
            "PhysicsRigidBodyAPI" in meta
            or "PhysicsMassAPI" in meta
            or "physics:mass" in own
            or path in joint_body_paths
        )
        if pt in ("Cube", "Sphere", "Capsule", "Cylinder"):
            g_pos = _usd_vec3(own, r"xformOp:translate", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
            g_quat = _usd_quat(own, r"xformOp:orient") or (1.0, 0.0, 0.0, 0.0)
            g_scale = _usd_vec3(own, r"xformOp:scale", (1.0, 1.0, 1.0)) or (1.0, 1.0, 1.0)
            if pt == "Cube":
                sz = (_usd_float(own, r"double\s+size|float\s+size", 1.0) or 1.0) * 0.5
                geom_rec = {"type": "box", "size": (sz * g_scale[0], sz * g_scale[1], sz * g_scale[2]), "pos": g_pos, "quat": g_quat}
            elif pt == "Sphere":
                rad = (_usd_float(own, r"double\s+radius|float\s+radius", 0.05) or 0.05) * max(g_scale)
                geom_rec = {"type": "sphere", "size": (rad,), "pos": g_pos, "quat": g_quat}
            elif pt == "Capsule":
                rad = (_usd_float(own, r"double\s+radius|float\s+radius", 0.03) or 0.03) * max(g_scale[0], g_scale[1])
                h = (_usd_float(own, r"double\s+height|float\s+height", 0.16) or 0.16) * 0.5 * g_scale[2]
                geom_rec = {"type": "capsule", "size": (rad, max(h, 0.01)), "pos": g_pos, "quat": g_quat}
            else:
                rad = (_usd_float(own, r"double\s+radius|float\s+radius", 0.04) or 0.04) * max(g_scale[0], g_scale[1])
                h = (_usd_float(own, r"double\s+height|float\s+height", 0.16) or 0.16) * 0.5 * g_scale[2]
                geom_rec = {"type": "cylinder", "size": (rad, max(h, 0.01)), "pos": g_pos, "quat": g_quat}
            owner = path if is_rb else parent
            geoms_by_parent.setdefault(owner, []).append(geom_rec)
        elif pt == "Mesh":
            warnings.append(f"Mesh prim '{blk['name']}' approximated with primitive proxy (analytical primitives required)")
            geoms_by_parent.setdefault(parent, []).append(
                {"type": "box", "size": (0.05, 0.05, 0.05), "pos": (0.0, 0.0, 0.0), "quat": (1.0, 0.0, 0.0, 0.0)}
            )

        if is_rb:
            mass = max(_usd_float(own, r"physics:mass", 1.0) or 1.0, 1e-4)
            diag = _usd_vec3(own, r"physics:diagonalInertia", (0.01, 0.01, 0.01)) or (0.01, 0.01, 0.01)
            com = _usd_vec3(own, r"physics:centerOfMass", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
            pos = _usd_vec3(own, r"xformOp:translate", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
            quat = _usd_quat(own, r"xformOp:orient") or (1.0, 0.0, 0.0, 0.0)
            bodies[path] = {
                "name": blk["name"],
                "path": path,
                "mass": mass,
                "diaginertia": tuple(max(float(v), 1e-5) for v in diag),
                "com": com,
                "pos": pos,
                "quat": quat,
            }

    if not bodies:
        bodies[f"/{mname}"] = {
            "name": mname, "path": f"/{mname}", "mass": 1.0,
            "diaginertia": (0.02, 0.02, 0.02), "com": (0.0, 0.0, 0.0),
            "pos": (0.0, 0.0, 0.5), "quat": (1.0, 0.0, 0.0, 0.0),
        }

    # Ensure every joint endpoint exists in bodies
    for j in joints:
        for ep in (j["parent"], j["child"]):
            if ep not in bodies:
                nm = ep.rsplit("/", 1)[-1]
                bodies[ep] = {
                    "name": nm, "path": ep, "mass": 0.5,
                    "diaginertia": (0.01, 0.01, 0.01), "com": (0.0, 0.0, 0.0),
                    "pos": (0.0, 0.0, 0.0), "quat": (1.0, 0.0, 0.0, 0.0),
                }

    child_set = {j["child"] for j in joints}
    children_map: dict[str, list[dict[str, Any]]] = {}
    for j in joints:
        children_map.setdefault(j["parent"], []).append(j)
    roots = [p for p in bodies if p not in child_set]
    root_path = roots[0] if roots else next(iter(bodies))

    # If no explicit joints exist in a multi-body USD scene, chain bodies cleanly under root
    if not joints and len(bodies) > 1:
        extra_paths = [bp for bp in bodies if bp != root_path]
        for idx, ep in enumerate(extra_paths, start=1):
            children_map.setdefault(root_path, []).append({
                "name": f"j_{bodies[ep]['name']}",
                "type": "hinge",
                "parent": root_path,
                "child": ep,
                "axis": (0.0, 1.0, 0.0),
                "pos": (0.0, 0.0, -0.15 * idx),
                "lo": -1.5708,
                "hi": 1.5708,
                "kp": 40.0,
                "kd": 1.5,
                "tau_lim": 30.0,
                "armature": 0.01,
                "coulomb_fric": 0.0,
                "omega_max": 0.0,
            })
        warnings.append(
            f"No explicit PhysicsRevoluteJoint/PhysicsFixedJoint prims found; chained {len(extra_paths)} bodies under '{bodies[root_path]['name']}'"
        )

    visited: set[str] = set()
    act_lines: list[str] = []
    motor_coulomb: list[float] = []
    motor_omega: list[float] = []

    def emit_geoms(bpath: str, indent: str) -> str:
        gs = geoms_by_parent.get(bpath, [])
        if not gs:
            return f'{indent}<geom type="sphere" size="0.04"/>\n'
        lines = []
        for gi, g in enumerate(gs):
            sz_str = " ".join(f"{float(v):.6g}" for v in g["size"])
            lines.append(
                f'{indent}<geom name="{bodies[bpath]["name"]}_g{gi}" type="{g["type"]}" '
                f'pos="{_fmt3(g["pos"])}" quat="{_fmt4(g["quat"])}" size="{sz_str}"/>\n'
            )
        return "".join(lines)

    def emit_body(bpath: str, joint_in: dict[str, Any] | None, depth: int) -> str:
        visited.add(bpath)
        b = bodies[bpath]
        ind = "  " * depth
        if joint_in is None:
            pos = b["pos"]
            if pos == (0.0, 0.0, 0.0):
                pos = (0.0, 0.0, 0.5)
            head = f'{ind}<body name="{b["name"]}" pos="{_fmt3(pos)}" quat="{_fmt4(b["quat"])}">\n'
            jxml = f'{ind}  <freejoint name="{b["name"]}_root"/>\n' if floating_base else ""
        else:
            pos = joint_in["pos"] if joint_in["pos"] != (0.0, 0.0, 0.0) else b["pos"]
            head = f'{ind}<body name="{b["name"]}" pos="{_fmt3(pos)}" quat="{_fmt4(b["quat"])}">\n'
            if joint_in["type"] == "hinge":
                jnm = joint_in["name"]
                jxml = (
                    f'{ind}  <joint name="{jnm}" type="hinge" axis="{_fmt3(joint_in["axis"])}" '
                    f'limited="true" range="{joint_in["lo"]:.5f} {joint_in["hi"]:.5f}" '
                    f'damping="{max(joint_in["kd"] * 0.1, 0.05):.4g}" armature="{joint_in["armature"]:.4g}"/>\n'
                )
                tlim = max(joint_in["tau_lim"], 1.0)
                act_lines.append(
                    f'    <position name="act_{jnm}" joint="{jnm}" '
                    f'kp="{joint_in["kp"]:.6g}" kv="{joint_in["kd"]:.6g}" '
                    f'forcerange="{-tlim:.6g} {tlim:.6g}"/>\n'
                )
                motor_coulomb.append(float(joint_in["coulomb_fric"]))
                motor_omega.append(float(joint_in["omega_max"]))
            else:
                jxml = ""

        inert = (
            f'{ind}  <inertial pos="{_fmt3(b["com"])}" mass="{b["mass"]:.6g}" '
            f'diaginertia="{_fmt3(b["diaginertia"])}"/>\n'
        )
        gxml = emit_geoms(bpath, ind + "  ")
        cxml = "".join(
            emit_body(j["child"], j, depth + 1)
            for j in children_map.get(bpath, [])
            if j["child"] not in visited
        )
        return head + jxml + inert + gxml + cxml + f"{ind}</body>\n"

    body_xml = emit_body(root_path, None, 2)
    # Attach any disconnected bodies as fixed children if present
    for bp in bodies:
        if bp not in visited:
            warnings.append(f"Disconnected rigid body '{bodies[bp]['name']}' not linked by a joint; skipped from root articulation")

    floor_xml = f'    <geom name="floor" type="plane" size="25 25 0.1" friction="{mu_dyn:.4g} 0.005 0.0001"/>\n' if add_floor else ""
    acts = f"  <actuator>\n{''.join(act_lines)}  </actuator>\n" if act_lines else ""
    xml = (
        f'<mujoco model="{mname}">\n'
        f'  <compiler angle="radian"/>\n'
        f'  <option timestep="{dt:.6g}" integrator="implicitfast" gravity="0 0 -9.81"/>\n'
        f"  <worldbody>\n"
        f"{floor_xml}"
        f"{body_xml}"
        f"  </worldbody>\n"
        f"{acts}"
        f"</mujoco>\n"
    )

    nu = len(act_lines)
    motor_cfg = MotorConfig(
        omega_max=np.asarray(motor_omega, dtype=np.float32) if (nu > 0 and any(v > 0 for v in motor_omega)) else None,
        coulomb_fric=np.asarray(motor_coulomb, dtype=np.float32) if (nu > 0 and any(v > 0 for v in motor_coulomb)) else None,
    )
    sr = max(1.0, mu_stat / max(mu_dyn, 1e-4))
    pcfg = PhysicsConfig.accurate(
        stribeck_ratio=sr,
        restitution_damping=max(0.0, 0.35 * (1.0 - restitution)),
        motor=motor_cfg,
    )
    meta_out = {"model_name": mname, "mapped_features": mapped_features, "warnings": warnings}
    return xml, pcfg, meta_out


def from_physx_usd(
    usd_path_or_text: str | Path,
    *,
    floating_base: bool = True,
    add_floor: bool = True,
    dt: float = 0.004,
) -> tuple[ChronoModelData, PhysicsConfig, ConversionReport]:
    """Import an NVIDIA PhysX / Isaac Sim / Isaac Lab USD scene directly into Chrono."""
    xml, pcfg, meta = physx_usd_to_mjcf_xml(
        usd_path_or_text, floating_base=floating_base, add_floor=add_floor, dt=dt
    )
    md = extract_mujoco_model(xml)
    report = ConversionReport(
        source_format="physx_usd",
        model_name=meta["model_name"],
        nb=md.nb, nq=md.nq, nv=md.nv, nu=md.nu, n_geoms=md.n_rob_geom,
        mapped_features=meta["mapped_features"],
        warnings=meta["warnings"],
        mjcf_xml=xml,
    )
    return md, pcfg, report


# ---------------------------------------------------------------------------
# 2. NVIDIA / DeepMind / Disney Newton (`newton.Model` / `ModelBuilder` / `warp.sim`) Importer
# ---------------------------------------------------------------------------
_NEWTON_GEO_MAP = {
    0: "plane",
    1: "sphere",
    2: "capsule",
    3: "cylinder",
    4: "box",
    5: "mesh",
    "plane": "plane",
    "sphere": "sphere",
    "capsule": "capsule",
    "cylinder": "cylinder",
    "box": "box",
    "cube": "box",
    "mesh": "mesh",
}

_NEWTON_JOINT_MAP = {
    0: "prismatic",  # newton/warp JOINT_PRISMATIC
    1: "hinge",      # newton/warp JOINT_REVOLUTE
    2: "ball",       # newton/warp JOINT_BALL
    3: "fixed",      # newton/warp JOINT_FIXED
    4: "free",       # newton/warp JOINT_FREE
    5: "free",       # legacy warp.sim JOINT_FREE
    6: "fixed",      # legacy warp.sim JOINT_FIXED
    "free": "free",
    "revolute": "hinge",
    "hinge": "hinge",
    "fixed": "fixed",
    "weld": "fixed",
    "prismatic": "prismatic",
    "ball": "ball",
}


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if hasattr(obj, n):
            v = getattr(obj, n)
            if v is not None:
                return v
    return default


def newton_to_mjcf_xml(
    newton_obj: Any,
    *,
    model_name: str = "newton_robot",
    add_floor: bool = True,
    dt: float = 0.004,
) -> tuple[str, PhysicsConfig, dict[str, Any]]:
    """Convert a live `newton.Model`, `newton.ModelBuilder`, `warp.sim.Model`, or dict export
    into `<compiler angle="radian"/>` MJCF XML and a matched Chrono `PhysicsConfig`.
    """
    if isinstance(newton_obj, (str, Path)):
        p = Path(newton_obj)
        if p.suffix.lower() == ".json":
            newton_obj = json.loads(p.read_text(encoding="utf-8"))
            model_name = p.stem
        elif p.suffix.lower() in (".usda", ".usd", ".usdc"):
            return physx_usd_to_mjcf_xml(p, add_floor=add_floor, dt=dt)

    body_mass = _as_np(_get_field(newton_obj, "body_mass", "masses"), np.float32)
    body_inertia = _as_np(_get_field(newton_obj, "body_inertia", "inertias"), np.float32)
    body_com = _as_np(_get_field(newton_obj, "body_com", "coms"), np.float32)
    body_q = _as_np(_get_field(newton_obj, "body_q", "body_transforms"), np.float32)
    body_names = _get_field(newton_obj, "body_label", "body_names", "body_key")

    if body_mass is None or len(body_mass) == 0:
        raise ValueError("Newton model/builder has no `body_mass` entries to convert.")
    nb = int(len(body_mass))
    if body_names is None or len(body_names) < nb:
        body_names = [f"body_{i}" for i in range(nb)]

    joint_type = _get_field(newton_obj, "joint_type", default=[])
    joint_parent = _as_np(_get_field(newton_obj, "joint_parent", default=[]), np.int32)
    joint_child = _as_np(_get_field(newton_obj, "joint_child", default=[]), np.int32)
    joint_axis = _as_np(_get_field(newton_obj, "joint_axis", default=None), np.float32)
    joint_X_p = _as_np(_get_field(newton_obj, "joint_X_p", "joint_parent_xform", default=None), np.float32)
    joint_lo = _as_np(_get_field(newton_obj, "joint_limit_lower", default=None), np.float32)
    joint_hi = _as_np(_get_field(newton_obj, "joint_limit_upper", default=None), np.float32)
    joint_kp = _as_np(_get_field(newton_obj, "joint_target_ke", "joint_kp", default=None), np.float32)
    joint_kd = _as_np(_get_field(newton_obj, "joint_target_kd", "joint_kd", default=None), np.float32)
    joint_tlim = _as_np(_get_field(newton_obj, "joint_effort_limit", "joint_tau_lim", default=None), np.float32)
    joint_arm = _as_np(_get_field(newton_obj, "joint_armature", default=None), np.float32)
    joint_names = _get_field(newton_obj, "joint_label", "joint_names", "joint_key")

    shape_body = _as_np(_get_field(newton_obj, "shape_body", default=[]), np.int32)
    shape_type = _get_field(newton_obj, "shape_type", default=[])
    shape_scale = _as_np(_get_field(newton_obj, "shape_scale", "shape_size", default=None), np.float32)
    shape_xform = _as_np(_get_field(newton_obj, "shape_transform", "shape_pos", default=None), np.float32)
    shape_mu = _as_np(_get_field(newton_obj, "shape_material_mu", "shape_mu", default=None), np.float32)
    shape_rest = _as_np(_get_field(newton_obj, "shape_material_restitution", default=None), np.float32)

    mapped_features = ["Newton/Warp articulation"]
    warnings: list[str] = []

    mu_val = float(np.median(shape_mu)) if (shape_mu is not None and shape_mu.size > 0) else 0.85
    rest_val = float(np.median(shape_rest)) if (shape_rest is not None and shape_rest.size > 0) else 0.15

    # Organize collision shapes per body
    geoms_by_body: dict[int, list[dict[str, Any]]] = {}
    if shape_body is not None and len(shape_body) > 0:
        mapped_features.append("Newton collision shapes")
        for si, bi in enumerate(shape_body):
            bi_i = int(bi)
            if bi_i < 0 or bi_i >= nb:
                continue
            raw_t = shape_type[si] if si < len(shape_type) else "sphere"
            if isinstance(raw_t, (np.integer,)):
                raw_t = int(raw_t)
            gtype = _NEWTON_GEO_MAP.get(raw_t.lower() if isinstance(raw_t, str) else raw_t, "sphere")
            if gtype == "mesh":
                warnings.append(f"Shape {si} on body {bi_i} is a mesh; approximated with primitive box")
                gtype = "box"
            if gtype == "plane":
                continue
            sc = shape_scale[si] if (shape_scale is not None and si < len(shape_scale)) else np.array([0.05, 0.05, 0.05])
            sc_l = [max(abs(float(x)), 1e-3) for x in np.atleast_1d(sc)]
            while len(sc_l) < 3:
                sc_l.append(sc_l[-1])
            if gtype == "sphere":
                sz = (sc_l[0],)
            elif gtype in ("capsule", "cylinder"):
                sz = (sc_l[0], sc_l[1])
            else:
                sz = (sc_l[0], sc_l[1], sc_l[2])
            gpos = (0.0, 0.0, 0.0)
            gquat = (1.0, 0.0, 0.0, 0.0)
            if shape_xform is not None and si < len(shape_xform):
                xf = np.atleast_1d(shape_xform[si])
                if xf.size >= 3:
                    gpos = (float(xf[0]), float(xf[1]), float(xf[2]))
                if xf.size >= 7:
                    gquat = _quat_to_wxyz(xf[3:7], xyzw=True)
            geoms_by_body.setdefault(bi_i, []).append({"type": gtype, "size": sz, "pos": gpos, "quat": gquat})

    # Organize joints into parent -> children tree
    children_map: dict[int, list[dict[str, Any]]] = {}
    has_parent: set[int] = set()
    root_is_free = True
    root_xform_fallback: tuple[tuple[float, float, float], tuple[float, float, float, float]] | None = None
    nj = len(joint_child) if joint_child is not None else 0
    if nj > 0:
        mapped_features.append("Newton joint drives & limits")
    for ji in range(nj):
        p_id = int(joint_parent[ji]) if (joint_parent is not None and ji < len(joint_parent)) else -1
        c_id = int(joint_child[ji])
        raw_jt = joint_type[ji] if ji < len(joint_type) else "hinge"
        if isinstance(raw_jt, (np.integer,)):
            raw_jt = int(raw_jt)
        jkind = _NEWTON_JOINT_MAP.get(raw_jt.lower() if isinstance(raw_jt, str) else raw_jt, "hinge")
        if p_id < 0:
            root_is_free = (jkind == "free")
            if joint_X_p is not None and ji < len(joint_X_p):
                xp = np.atleast_1d(joint_X_p[ji])
                rpos = (float(xp[0]), float(xp[1]), float(xp[2])) if xp.size >= 3 else (0.0, 0.0, 0.5)
                rquat = _quat_to_wxyz(xp[3:7], xyzw=True) if xp.size >= 7 else (1.0, 0.0, 0.0, 0.0)
                root_xform_fallback = (rpos, rquat)
            continue
        if jkind in ("prismatic", "ball"):
            warnings.append(
                f"Joint {ji} has Newton type '{jkind}'; approximated as 1-DoF hinge (replace ball joints with 3 orthogonal hinges for exact kinematics)"
            )
            jkind = "hinge"
        has_parent.add(c_id)
        jpos = (0.0, 0.0, -0.15)
        if joint_X_p is not None and ji < len(joint_X_p):
            xp = np.atleast_1d(joint_X_p[ji])
            if xp.size >= 3:
                jpos = (float(xp[0]), float(xp[1]), float(xp[2]))
        jax = (0.0, 1.0, 0.0)
        if joint_axis is not None and ji < len(joint_axis):
            ax = np.atleast_1d(joint_axis[ji])
            if ax.size >= 3:
                jax = (float(ax[0]), float(ax[1]), float(ax[2]))
        jnm = str(joint_names[ji]) if (joint_names is not None and ji < len(joint_names)) else f"joint_{ji}"
        children_map.setdefault(p_id, []).append({
            "name": jnm,
            "kind": jkind,
            "child": c_id,
            "pos": jpos,
            "axis": jax,
            "lo": float(joint_lo[ji]) if (joint_lo is not None and ji < len(joint_lo)) else -1.5708,
            "hi": float(joint_hi[ji]) if (joint_hi is not None and ji < len(joint_hi)) else 1.5708,
            "kp": float(joint_kp[ji]) if (joint_kp is not None and ji < len(joint_kp)) else 40.0,
            "kd": float(joint_kd[ji]) if (joint_kd is not None and ji < len(joint_kd)) else 1.5,
            "tau_lim": float(joint_tlim[ji]) if (joint_tlim is not None and ji < len(joint_tlim)) else 40.0,
            "armature": float(joint_arm[ji]) if (joint_arm is not None and ji < len(joint_arm)) else 0.01,
        })

    roots = [i for i in range(nb) if i not in has_parent]
    root_id = roots[0] if roots else 0
    act_lines: list[str] = []
    visited: set[int] = set()

    def body_diag_inertia(bi: int) -> tuple[float, float, float]:
        if body_inertia is None or bi >= len(body_inertia):
            return (0.01, 0.01, 0.01)
        arr = np.asarray(body_inertia[bi], dtype=np.float64)
        if arr.shape == (3, 3):
            return (max(float(arr[0, 0]), 1e-5), max(float(arr[1, 1]), 1e-5), max(float(arr[2, 2]), 1e-5))
        flat = arr.ravel()
        if flat.size >= 3:
            return (max(float(flat[0]), 1e-5), max(float(flat[1]), 1e-5), max(float(flat[2]), 1e-5))
        return (0.01, 0.01, 0.01)

    def emit_b(bi: int, j_in: dict[str, Any] | None, depth: int) -> str:
        visited.add(bi)
        ind = "  " * depth
        bn = re.sub(r"[^A-Za-z0-9_]", "_", str(body_names[bi]))
        mass = max(float(body_mass[bi]), 1e-4)
        diag = body_diag_inertia(bi)
        com = tuple(float(x) for x in body_com[bi][:3]) if (body_com is not None and bi < len(body_com)) else (0.0, 0.0, 0.0)
        if j_in is None:
            pos = root_xform_fallback[0] if root_xform_fallback is not None else (0.0, 0.0, 0.5)
            quat = root_xform_fallback[1] if root_xform_fallback is not None else (1.0, 0.0, 0.0, 0.0)
            if body_q is not None and bi < len(body_q):
                bq = np.atleast_1d(body_q[bi])
                if bq.size >= 3:
                    pos = (float(bq[0]), float(bq[1]), float(bq[2]))
                if bq.size >= 7:
                    quat = _quat_to_wxyz(bq[3:7], xyzw=True)
            head = f'{ind}<body name="{bn}" pos="{_fmt3(pos)}" quat="{_fmt4(quat)}">\n'
            jxml = f'{ind}  <freejoint name="{bn}_root"/>\n' if root_is_free else ""
        else:
            head = f'{ind}<body name="{bn}" pos="{_fmt3(j_in["pos"])}">\n'
            if j_in["kind"] == "hinge":
                jnm = re.sub(r"[^A-Za-z0-9_]", "_", j_in["name"])
                jxml = (
                    f'{ind}  <joint name="{jnm}" type="hinge" axis="{_fmt3(j_in["axis"])}" '
                    f'limited="true" range="{j_in["lo"]:.5f} {j_in["hi"]:.5f}" '
                    f'damping="{max(j_in["kd"] * 0.1, 0.05):.4g}" armature="{j_in["armature"]:.4g}"/>\n'
                )
                tl = max(j_in["tau_lim"], 1.0)
                act_lines.append(
                    f'    <position name="act_{jnm}" joint="{jnm}" kp="{j_in["kp"]:.6g}" '
                    f'kv="{j_in["kd"]:.6g}" forcerange="{-tl:.6g} {tl:.6g}"/>\n'
                )
            else:
                jxml = ""

        inert = f'{ind}  <inertial pos="{_fmt3(com)}" mass="{mass:.6g}" diaginertia="{_fmt3(diag)}"/>\n'
        gs = geoms_by_body.get(bi, [])
        if not gs:
            gxml = f'{ind}  <geom type="sphere" size="0.04"/>\n'
        else:
            gxml = "".join(
                f'{ind}  <geom name="{bn}_g{gi}" type="{g["type"]}" pos="{_fmt3(g["pos"])}" '
                f'quat="{_fmt4(g["quat"])}" size="{" ".join(f"{v:.6g}" for v in g["size"])}"/>\n'
                for gi, g in enumerate(gs)
            )
        cxml = "".join(
            emit_b(j["child"], j, depth + 1)
            for j in children_map.get(bi, [])
            if j["child"] not in visited
        )
        return head + jxml + inert + gxml + cxml + f"{ind}</body>\n"

    body_xml = emit_b(root_id, None, 2)
    floor_xml = f'    <geom name="floor" type="plane" size="25 25 0.1" friction="{mu_val:.4g} 0.005 0.0001"/>\n' if add_floor else ""
    acts = f"  <actuator>\n{''.join(act_lines)}  </actuator>\n" if act_lines else ""
    xml = (
        f'<mujoco model="{model_name}">\n'
        f'  <compiler angle="radian"/>\n'
        f'  <option timestep="{dt:.6g}" integrator="implicitfast" gravity="0 0 -9.81"/>\n'
        f"  <worldbody>\n"
        f"{floor_xml}"
        f"{body_xml}"
        f"  </worldbody>\n"
        f"{acts}"
        f"</mujoco>\n"
    )
    pcfg = PhysicsConfig.accurate(restitution_damping=max(0.0, 0.35 * (1.0 - rest_val)))
    return xml, pcfg, {"model_name": model_name, "mapped_features": mapped_features, "warnings": warnings}


def from_newton(
    newton_obj: Any,
    *,
    model_name: str = "newton_robot",
    add_floor: bool = True,
    dt: float = 0.004,
) -> tuple[ChronoModelData, PhysicsConfig, ConversionReport]:
    """Import a Newton (`newton.Model` / `newton.ModelBuilder` / `warp.sim.Model` / JSON) directly into Chrono."""
    xml, pcfg, meta = newton_to_mjcf_xml(newton_obj, model_name=model_name, add_floor=add_floor, dt=dt)
    md = extract_mujoco_model(xml)
    report = ConversionReport(
        source_format="newton",
        model_name=meta["model_name"],
        nb=md.nb, nq=md.nq, nv=md.nv, nu=md.nu, n_geoms=md.n_rob_geom,
        mapped_features=meta["mapped_features"],
        warnings=meta["warnings"],
        mjcf_xml=xml,
    )
    return md, pcfg, report


# ---------------------------------------------------------------------------
# 3. MuJoCo-Warp / MJX / Brax / Universal `convert_from` Router
# ---------------------------------------------------------------------------
def from_mujoco_warp(
    mjw_or_mj_model: Any,
    *,
    on_mesh: str = "warn",
) -> tuple[ChronoModelData, PhysicsConfig, ConversionReport]:
    """Import a `mujoco.MjModel`, `mujoco_warp.Model` (via `.mj_model` / source XML), or MJX model."""
    src = getattr(mjw_or_mj_model, "mj_model", None) or getattr(mjw_or_mj_model, "model", None) or mjw_or_mj_model
    md = extract_mujoco_model(src, on_mesh=on_mesh)  # type: ignore[arg-type]
    warns = [f"Skipped unsupported collision geom: {g}" for g in md.skipped_geoms]
    warns += [f"Approximated collision geom as bbox: {g}" for g in md.proxy_geoms]
    report = ConversionReport(
        source_format="mujoco_warp",
        model_name="mujoco_model",
        nb=md.nb, nq=md.nq, nv=md.nv, nu=md.nu, n_geoms=md.n_rob_geom,
        mapped_features=["Direct MuJoCo / MuJoCo-Warp / MJX extraction"],
        warnings=warns,
    )
    return md, PhysicsConfig.light(), report


def from_brax(
    brax_sys_or_xml: Any,
    *,
    on_mesh: str = "warn",
) -> tuple[ChronoModelData, PhysicsConfig, ConversionReport]:
    """Import a Brax `System` (via `.mj_model`) or Brax MJCF XML path/string directly into Chrono."""
    src = getattr(brax_sys_or_xml, "mj_model", brax_sys_or_xml)
    md = extract_mujoco_model(src, on_mesh=on_mesh)  # type: ignore[arg-type]
    warns = [f"Skipped unsupported collision geom: {g}" for g in md.skipped_geoms]
    warns += [f"Approximated collision geom as bbox: {g}" for g in md.proxy_geoms]
    report = ConversionReport(
        source_format="brax",
        model_name="brax_robot",
        nb=md.nb, nq=md.nq, nv=md.nv, nu=md.nu, n_geoms=md.n_rob_geom,
        mapped_features=["Brax MJCF / System.mj_model extraction"],
        warnings=warns,
    )
    return md, PhysicsConfig.light(), report


def convert_to_mjcf(
    source: Any,
    *,
    fmt: str = "auto",
    floating_base: bool = True,
    add_floor: bool = True,
    out_path: str | Path | None = None,
) -> tuple[str, PhysicsConfig, dict[str, Any]]:
    """Convert any supported simulator asset (PhysX USD, Newton, URDF, SDF, MJCF) to Chrono MJCF XML."""
    f = fmt.lower()
    if f == "auto":
        if isinstance(source, dict) or hasattr(source, "body_mass"):
            f = "newton"
        elif isinstance(source, (str, Path)):
            s = str(source)
            if "#usda" in s:
                f = "physx"
            elif "<mujoco" in s:
                f = "mjcf"
            else:
                ext = Path(s).suffix.lower()
                if ext in (".usda", ".usd", ".usdc"):
                    f = "physx"
                elif ext == ".urdf":
                    f = "urdf"
                elif ext == ".sdf":
                    f = "sdf"
                elif ext == ".json":
                    f = "newton"
                elif ext == ".xml":
                    f = "mjcf"
                else:
                    raise ValueError(f"Cannot infer simulator format for '{source}'; pass fmt=...")
        else:
            f = "mujoco"

    if f in ("physx", "physx_usd", "usd", "usda", "isaac", "isaac_sim", "isaac_lab"):
        xml, pcfg, meta = physx_usd_to_mjcf_xml(source, floating_base=floating_base, add_floor=add_floor)
    elif f in ("newton", "warp"):
        xml, pcfg, meta = newton_to_mjcf_xml(source, add_floor=add_floor)
    elif f in ("urdf", "pybullet"):
        xml = urdf_to_mjcf_xml(source, floating_base=floating_base, add_floor=add_floor)
        pcfg = PhysicsConfig.light()
        meta = {"model_name": Path(source).stem, "mapped_features": ["URDF / PyBullet kinematics & inertia"], "warnings": []}
    elif f in ("sdf", "gazebo"):
        xml = sdf_to_mjcf_xml(source, floating_base=floating_base, add_floor=add_floor)
        pcfg = PhysicsConfig.light()
        meta = {"model_name": Path(source).stem, "mapped_features": ["Gazebo SDF links, collisions & joints"], "warnings": []}
    elif f in ("mjcf", "mujoco", "brax", "genesis"):
        xml = source if (isinstance(source, str) and "<mujoco" in source) else Path(source).read_text(encoding="utf-8")
        pcfg = PhysicsConfig.light()
        meta = {"model_name": "mjcf_model" if isinstance(source, str) and "<mujoco" in source else Path(source).stem,
                "mapped_features": ["Native MJCF"], "warnings": []}
    else:
        raise ValueError(f"Unsupported format {fmt!r} (expected auto, physx, newton, urdf, sdf, mjcf, brax)")

    if out_path is not None:
        Path(out_path).write_text(xml, encoding="utf-8")
    return xml, pcfg, meta


def convert_from(
    source: Any,
    *,
    fmt: str = "auto",
    characterization: RobotCharacterization | str | Path | None = None,
    floating_base: bool = True,
    add_floor: bool = True,
    on_mesh: str = "warn",
) -> tuple[ChronoModelData, PhysicsConfig, ConversionReport]:
    """One-line universal importer from PhysX/Isaac USD, Newton/Warp, MuJoCo-Warp, Brax, URDF, SDF, or MJCF."""
    f = fmt.lower()
    if f in ("mujoco_warp", "mjw", "mjx"):
        md, pcfg, report = from_mujoco_warp(source, on_mesh=on_mesh)
    elif f == "brax":
        md, pcfg, report = from_brax(source, on_mesh=on_mesh)
    elif f in ("newton", "warp") or (f == "auto" and (isinstance(source, dict) or hasattr(source, "body_mass"))):
        md, pcfg, report = from_newton(source, add_floor=add_floor)
    elif f == "auto" and hasattr(source, "mj_model"):
        md, pcfg, report = from_mujoco_warp(source, on_mesh=on_mesh)
    else:
        xml, pcfg, meta = convert_to_mjcf(source, fmt=fmt, floating_base=floating_base, add_floor=add_floor)
        md = extract_mujoco_model(xml, on_mesh=on_mesh)  # type: ignore[arg-type]
        warns = list(meta["warnings"])
        warns += [f"Skipped unsupported collision geom: {g}" for g in md.skipped_geoms]
        warns += [f"Approximated collision geom as bbox: {g}" for g in md.proxy_geoms]
        report = ConversionReport(
            source_format=f if f != "auto" else meta["mapped_features"][0].split()[0].lower(),
            model_name=meta["model_name"],
            nb=md.nb, nq=md.nq, nv=md.nv, nu=md.nu, n_geoms=md.n_rob_geom,
            mapped_features=list(meta["mapped_features"]),
            warnings=warns,
            mjcf_xml=xml,
        )

    if characterization is not None:
        rc = (
            characterization
            if isinstance(characterization, RobotCharacterization)
            else RobotCharacterization.load_json(characterization)
        )
        rc.apply_to_model(md)
        pcfg = rc.to_physics_config(nu=md.nu, dt=md.dt)
        report.mapped_features.append(f"RobotCharacterization ({rc.robot_name})")

    return md, pcfg, report
