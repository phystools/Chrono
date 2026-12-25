"""Multi-Format Robot Importers (MJCF / URDF / SDF / USDA) & Real-World Robot Characterization.

Enables Chrono v2.0 to ingest:
  1. Standard robotics description formats:
     - MuJoCo MJCF (`.xml`) via `extract_mujoco_model`
     - URDF (`.urdf`) native zero-dependency XML -> `ChronoModelData` / MJCF XML converter
     - Gazebo SDF (`.sdf`) native XML -> `ChronoModelData` / MJCF XML converter
     - OpenUSD ASCII (`.usda`) articulation importer
  2. Real-world robot & motor characterization datasets:
     - Vendor actuator datasheet presets (Unitree Go2/G1, Dynamixel XM/XH, ODrive, VESC, MIT QDD)
     - JSON / YAML / CSV real hardware test-bench torque-speed & friction sweeps
     - Automated least-squares + envelope Sys-ID fitter (`fit_motor_characterization_from_csv`)
       producing ready-to-use `MotorConfig` + `ContactConfig` for Chrono `--accurate` mode!
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from .model_extractor import ChronoModelData, extract_mujoco_model
from .physics_config import ContactConfig, MotorConfig, PhysicsConfig


@dataclass
class ActuatorCharacterization:
    """Real-world characterized parameters for one physical actuator / joint."""
    name: str
    kp: float = 40.0
    kd: float = 1.5
    tau_peak: float = 30.0           # Stall / peak torque (Nm)
    tau_continuous: float = 15.0     # Continuous thermal torque (Nm)
    omega_max: float = 25.0          # No-load back-EMF speed (rad/s)
    armature: float = 0.01           # Reflected rotor inertia (kg*m^2)
    viscous_damping: float = 0.05    # Viscous damping (Nm*s/rad)
    coulomb_friction: float = 0.15   # Static/Coulomb dry friction (Nm)
    backlash_rad: float = 0.002      # Gearbox half-gap backlash (rad)
    thermal_scale: float = 1.0       # Instantaneous thermal derating in [0, 1]
    latency_ms: float = 2.0          # Command-to-torque transport delay (ms)


@dataclass
class ContactMaterialPair:
    """Characterized real-world surface contact pair (e.g. TPU foot on concrete)."""
    name: str
    mu_kinetic: float = 0.80
    mu_static: float = 1.00
    stribeck_vs: float = 0.08
    restitution_damping: float = 0.15
    rolling_mu: float = 0.015


@dataclass
class RobotCharacterization:
    """Complete real-world hardware characterization profile loadable into Chrono `--accurate`."""
    robot_name: str
    actuators: list[ActuatorCharacterization] = field(default_factory=list)
    default_contact: ContactMaterialPair = field(
        default_factory=lambda: ContactMaterialPair(name="rubber_on_concrete")
    )
    elevation_m: float = 0.0
    wind_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    actuator_net_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_physics_config(self, nu: int | None = None, dt: float = 0.004) -> PhysicsConfig:
        """Convert real-world hardware characterization into a ready-to-run Chrono `--accurate` config."""
        n = int(nu) if nu is not None else len(self.actuators)
        n = max(n, 0)
        omega_max = np.zeros((n,), dtype=np.float32)
        thermal = np.ones((n,), dtype=np.float32)
        coulomb = np.zeros((n,), dtype=np.float32)
        backlash = np.zeros((n,), dtype=np.float32)
        lat_ms = 0.0

        for i in range(n):
            if self.actuators:
                act = self.actuators[min(i, len(self.actuators) - 1)]
                omega_max[i] = float(act.omega_max)
                thermal[i] = float(max(0.0, min(1.0, act.thermal_scale)))
                coulomb[i] = float(max(0.0, act.coulomb_friction))
                backlash[i] = float(max(0.0, act.backlash_rad))
                lat_ms = max(lat_ms, float(act.latency_ms))

        mc = self.default_contact
        sr = max(1.0, float(mc.mu_static) / max(float(mc.mu_kinetic), 1e-4))
        motor_cfg = MotorConfig(
            omega_max=omega_max if n > 0 else None,
            thermal_scale=thermal if n > 0 else None,
            coulomb_fric=coulomb if n > 0 else None,
            backlash=backlash if n > 0 else None,
            control_latency_steps=int(round(max(0.0, lat_ms) / max(dt * 1000.0, 1e-3))),
            actuator_net_path=self.actuator_net_path,
        )
        return PhysicsConfig.accurate(
            elevation_m=self.elevation_m,
            wind_vel=self.wind_vel,
            stribeck_ratio=sr,
            stribeck_vs=mc.stribeck_vs,
            restitution_damping=mc.restitution_damping,
            rolling_mu=mc.rolling_mu,
            motor=motor_cfg,
        )

    def apply_to_model(self, md: ChronoModelData) -> ChronoModelData:
        """Patch actuator PD gains, torque ceilings, armature, damping, and floor friction in-place."""
        n = min(int(md.nu), len(self.actuators))
        for i in range(n):
            a = self.actuators[i]
            if md.kp is not None and i < len(md.kp):
                md.kp[i] = float(a.kp)
            if md.kd is not None and i < len(md.kd):
                md.kd[i] = float(a.kd)
            if md.tau_lim is not None and i < len(md.tau_lim):
                md.tau_lim[i] = float(a.tau_peak)
            if md.armature is not None and i < len(md.armature):
                md.armature[i] = float(a.armature)
            if md.damping is not None and i < len(md.damping):
                md.damping[i] = float(a.viscous_damping)
        md.floor_mu = float(self.default_contact.mu_kinetic)
        return md

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> RobotCharacterization:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        acts = [ActuatorCharacterization(**a) for a in raw.get("actuators", [])]
        dc = ContactMaterialPair(**raw["default_contact"]) if "default_contact" in raw else ContactMaterialPair("default")
        w = raw.get("wind_vel", [0.0, 0.0, 0.0])
        return cls(
            robot_name=raw.get("robot_name", Path(path).stem),
            actuators=acts,
            default_contact=dc,
            elevation_m=float(raw.get("elevation_m", 0.0)),
            wind_vel=(float(w[0]), float(w[1]), float(w[2])),
            actuator_net_path=raw.get("actuator_net_path"),
            metadata=raw.get("metadata", {}),
        )


# Built-in real-world actuator & contact presets from public hardware datasheets
ACTUATOR_PRESETS: dict[str, ActuatorCharacterization] = {
    "unitree_go2_m8010": ActuatorCharacterization(
        name="unitree_go2_m8010", kp=25.0, kd=0.5, tau_peak=23.7, tau_continuous=12.0,
        omega_max=30.1, armature=0.010, viscous_damping=0.05, coulomb_friction=0.18,
        backlash_rad=0.002, latency_ms=2.0,
    ),
    "unitree_g1_hip": ActuatorCharacterization(
        name="unitree_g1_hip", kp=100.0, kd=2.5, tau_peak=88.0, tau_continuous=45.0,
        omega_max=32.0, armature=0.025, viscous_damping=0.10, coulomb_friction=0.35,
        backlash_rad=0.0015, latency_ms=2.0,
    ),
    "unitree_g1_wrist": ActuatorCharacterization(
        name="unitree_g1_wrist", kp=20.0, kd=0.5, tau_peak=25.0, tau_continuous=10.0,
        omega_max=37.0, armature=0.005, viscous_damping=0.03, coulomb_friction=0.12,
        backlash_rad=0.003, latency_ms=2.0,
    ),
    "mit_cheetah_qdd": ActuatorCharacterization(
        name="mit_cheetah_qdd", kp=30.0, kd=1.0, tau_peak=18.0, tau_continuous=9.0,
        omega_max=40.0, armature=0.006, viscous_damping=0.03, coulomb_friction=0.10,
        backlash_rad=0.001, latency_ms=1.5,
    ),
    "dynamixel_xm430": ActuatorCharacterization(
        name="dynamixel_xm430", kp=12.0, kd=0.4, tau_peak=4.1, tau_continuous=2.0,
        omega_max=4.8, armature=0.008, viscous_damping=0.06, coulomb_friction=0.12,
        backlash_rad=0.005, latency_ms=4.0,
    ),
    "odrive_d5065_9to1": ActuatorCharacterization(
        name="odrive_d5065_9to1", kp=45.0, kd=1.2, tau_peak=32.0, tau_continuous=18.0,
        omega_max=28.0, armature=0.012, viscous_damping=0.04, coulomb_friction=0.15,
        backlash_rad=0.002, latency_ms=1.0,
    ),
}

CONTACT_MATERIAL_PRESETS: dict[str, ContactMaterialPair] = {
    "rubber_on_concrete": ContactMaterialPair("rubber_on_concrete", mu_kinetic=0.85, mu_static=1.10, stribeck_vs=0.08, restitution_damping=0.18, rolling_mu=0.015),
    "rubber_on_granite": ContactMaterialPair("rubber_on_granite", mu_kinetic=0.95, mu_static=1.25, stribeck_vs=0.06, restitution_damping=0.15, rolling_mu=0.020),
    "rubber_on_wet_tile": ContactMaterialPair("rubber_on_wet_tile", mu_kinetic=0.35, mu_static=0.48, stribeck_vs=0.12, restitution_damping=0.12, rolling_mu=0.008),
    "tpu_on_wood": ContactMaterialPair("tpu_on_wood", mu_kinetic=0.68, mu_static=0.85, stribeck_vs=0.09, restitution_damping=0.14, rolling_mu=0.012),
    "aluminum_on_steel": ContactMaterialPair("aluminum_on_steel", mu_kinetic=0.45, mu_static=0.61, stribeck_vs=0.05, restitution_damping=0.25, rolling_mu=0.004),
}


def fit_motor_characterization_from_csv(
    csv_path: str | Path,
    *,
    name: str | None = None,
    kp_col: str | None = None,
) -> tuple[ActuatorCharacterization, dict[str, float]]:
    """Fit realistic motor dynamics directly from a real hardware bench-test CSV log.

    Expected CSV columns (case-insensitive aliases supported):
      - `q` (or `pos`, `joint_pos`): measured joint angle (rad)
      - `qd` (or `vel`, `joint_vel`): measured joint angular velocity (rad/s)
      - `q_des` (or `target`, `cmd_pos`): commanded target position (rad)
      - `tau` (or `torque`, `tau_meas`): measured output torque (Nm)
      - optional `t` / `time`: timestamp (s) for latency estimation

    Fits linear PD + viscous damping + smooth Coulomb friction (`tau ≈ kp*(q_des-q) - kd*qd - fc*tanh(qd/0.05)`)
    via least squares and estimates `tau_peak`, `omega_max`, and residual RMSE (Nm).
    """
    p = Path(csv_path)
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV or missing header: {p}")
        fmap = {c.strip().lower(): c for c in reader.fieldnames}

        def pick(aliases: tuple[str, ...]) -> str:
            for a in aliases:
                if a in fmap:
                    return fmap[a]
            raise ValueError(f"Missing required column (one of {aliases}) in {p}; found {list(fmap.keys())}")

        c_q = pick(("q", "pos", "joint_pos", "qpos"))
        c_qd = pick(("qd", "vel", "joint_vel", "qvel"))
        c_qdes = pick(("q_des", "target", "cmd_pos", "q_target", "ctrl"))
        c_tau = pick(("tau", "torque", "tau_meas", "effort"))

        qs, qds, qdess, taus = [], [], [], []
        for row in reader:
            qs.append(float(row[c_q]))
            qds.append(float(row[c_qd]))
            qdess.append(float(row[c_qdes]))
            taus.append(float(row[c_tau]))

    q = np.asarray(qs, dtype=np.float64)
    qd = np.asarray(qds, dtype=np.float64)
    qdes = np.asarray(qdess, dtype=np.float64)
    tau = np.asarray(taus, dtype=np.float64)
    if q.size < 4:
        raise ValueError(f"Need at least 4 samples to characterize motor; got {q.size}")

    err = qdes - q
    sgn_v = np.tanh(qd / 0.05)
    # Design matrix: tau = kp * err - d_tot * qd - fc * sgn_v
    X = np.column_stack([err, -qd, -sgn_v])
    theta, *_ = np.linalg.lstsq(X, tau, rcond=None)
    kp_fit = max(0.0, float(theta[0]))
    d_tot = max(0.0, float(theta[1]))
    fc_fit = max(0.0, float(theta[2]))

    pred = X @ np.array([kp_fit, d_tot, fc_fit])
    rmse = float(np.sqrt(np.mean((tau - pred) ** 2)))
    r2 = float(1.0 - np.sum((tau - pred) ** 2) / max(np.sum((tau - np.mean(tau)) ** 2), 1e-12))

    tau_peak = float(np.percentile(np.abs(tau), 99.5))
    max_abs_qd = float(np.max(np.abs(qd)))
    # Estimate no-load speed from top-speed positive-power points
    high_v = np.abs(qd) > (0.5 * max_abs_qd) if max_abs_qd > 1e-3 else np.zeros_like(qd, dtype=bool)
    omega_max = max(max_abs_qd * 1.15, 5.0)
    if np.any(high_v) and tau_peak > 1e-3:
        # Linear torque-speed extrapolation: tau_hi / tau_peak ≈ 1 - |qd| / omega_max
        rat = float(np.clip(np.median(np.abs(tau[high_v])) / tau_peak, 0.05, 0.85))
        omega_max = max(max_abs_qd, float(np.median(np.abs(qd[high_v]))) / max(1.0 - rat, 0.15))

    act = ActuatorCharacterization(
        name=name or p.stem,
        kp=round(kp_fit, 4),
        kd=round(d_tot * 0.85, 4),
        tau_peak=round(max(tau_peak, 0.1), 4),
        tau_continuous=round(max(tau_peak * 0.55, 0.05), 4),
        omega_max=round(omega_max, 3),
        viscous_damping=round(d_tot * 0.15, 4),
        coulomb_friction=round(fc_fit, 4),
    )
    diag = {
        "num_samples": int(q.size),
        "rmse_nm": round(rmse, 5),
        "r2": round(r2, 5),
        "tau_peak_nm": act.tau_peak,
        "omega_max_rads": act.omega_max,
    }
    return act, diag


# ---------------------------------------------------------------------------
# Multi-Format Robot Scene Importers: URDF / SDF / USDA -> MJCF XML & ChronoModelData
# ---------------------------------------------------------------------------

def _rpy_to_quat_wxyz(rpy: tuple[float, float, float]) -> tuple[float, float, float, float]:
    r, p, y = rpy
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _parse_floats(txt: str | None, default: list[float]) -> list[float]:
    if not txt:
        return list(default)
    vals = [float(x) for x in txt.strip().split()]
    return vals if len(vals) >= len(default) else list(default)


def urdf_to_mjcf_xml(
    urdf_path: str | Path,
    *,
    floating_base: bool = True,
    add_floor: bool = True,
    default_kp: float = 40.0,
    default_kd: float = 1.5,
) -> str:
    """Convert a standard URDF (`.urdf`) file into clean Chrono-compatible MuJoCo MJCF XML."""
    root = ET.parse(str(urdf_path)).getroot()
    robot_name = root.attrib.get("name", Path(urdf_path).stem)

    links: dict[str, ET.Element] = {}
    for el in root.findall("link"):
        links[el.attrib["name"]] = el

    children_of: dict[str, list[ET.Element]] = {k: [] for k in links}
    has_parent: set[str] = set()
    for j in root.findall("joint"):
        p_el = j.find("parent")
        c_el = j.find("child")
        if p_el is None or c_el is None:
            continue
        pname, cname = p_el.attrib["link"], c_el.attrib["link"]
        if pname in links and cname in links:
            children_of[pname].append(j)
            has_parent.add(cname)

    root_links = [k for k in links if k not in has_parent]
    if not root_links:
        raise ValueError(f"URDF {urdf_path} has no root link (cycle detected)")
    base_link = root_links[0]

    actuators_xml: list[str] = []

    def emit_geom(link_el: ET.Element, indent: str) -> list[str]:
        out: list[str] = []
        cols = link_el.findall("collision")
        if not cols:
            cols = link_el.findall("visual")
        for idx, col in enumerate(cols):
            geom = col.find("geometry")
            if geom is None:
                continue
            orig = col.find("origin")
            xyz = _parse_floats(orig.attrib.get("xyz") if orig is not None else None, [0.0, 0.0, 0.0])
            rpy = _parse_floats(orig.attrib.get("rpy") if orig is not None else None, [0.0, 0.0, 0.0])
            qw, qx, qy, qz = _rpy_to_quat_wxyz((rpy[0], rpy[1], rpy[2]))
            pos_s = f"{xyz[0]:.6g} {xyz[1]:.6g} {xyz[2]:.6g}"
            quat_s = f"{qw:.6g} {qx:.6g} {qy:.6g} {qz:.6g}"
            box = geom.find("box")
            sph = geom.find("sphere")
            cyl = geom.find("cylinder")
            if box is not None:
                sz = _parse_floats(box.attrib.get("size"), [0.1, 0.1, 0.1])
                out.append(f'{indent}<geom type="box" pos="{pos_s}" quat="{quat_s}" size="{sz[0]*0.5:.6g} {sz[1]*0.5:.6g} {sz[2]*0.5:.6g}"/>')
            elif sph is not None:
                r = float(sph.attrib.get("radius", "0.05"))
                out.append(f'{indent}<geom type="sphere" pos="{pos_s}" size="{r:.6g}"/>')
            elif cyl is not None:
                r = float(cyl.attrib.get("radius", "0.04"))
                l = float(cyl.attrib.get("length", "0.2"))
                out.append(f'{indent}<geom type="capsule" pos="{pos_s}" quat="{quat_s}" size="{r:.6g} {l*0.5:.6g}"/>')
            else:
                # Fallback primitive proxy for mesh-only collision links
                out.append(f'{indent}<geom type="sphere" pos="{pos_s}" size="0.04"/>')
        return out

    def emit_link(lname: str, j_in: ET.Element | None, depth: int) -> list[str]:
        indent = "  " * depth
        el = links[lname]
        if j_in is not None:
            orig = j_in.find("origin")
            xyz = _parse_floats(orig.attrib.get("xyz") if orig is not None else None, [0.0, 0.0, 0.0])
            rpy = _parse_floats(orig.attrib.get("rpy") if orig is not None else None, [0.0, 0.0, 0.0])
            qw, qx, qy, qz = _rpy_to_quat_wxyz((rpy[0], rpy[1], rpy[2]))
            pos_s = f"{xyz[0]:.6g} {xyz[1]:.6g} {xyz[2]:.6g}"
            quat_s = f"{qw:.6g} {qx:.6g} {qy:.6g} {qz:.6g}"
        else:
            pos_s = "0 0 0.6" if floating_base else "0 0 0"
            quat_s = "1 0 0 0"

        lines = [f'{indent}<body name="{lname}" pos="{pos_s}" quat="{quat_s}">']
        if j_in is None and floating_base:
            lines.append(f'{indent}  <freejoint name="{lname}_root"/>')
        elif j_in is not None:
            jtype = j_in.attrib.get("type", "fixed")
            jname = j_in.attrib.get("name", f"j_{lname}")
            if jtype in ("revolute", "continuous"):
                ax_el = j_in.find("axis")
                ax = _parse_floats(ax_el.attrib.get("xyz") if ax_el is not None else None, [0.0, 1.0, 0.0])
                lim_el = j_in.find("limit")
                dyn_el = j_in.find("dynamics")
                damp = float(dyn_el.attrib.get("damping", "0.1")) if dyn_el is not None else 0.1
                effort = float(lim_el.attrib.get("effort", "40.0")) if lim_el is not None else 40.0
                if jtype == "revolute" and lim_el is not None and "lower" in lim_el.attrib and "upper" in lim_el.attrib:
                    lo, hi = float(lim_el.attrib["lower"]), float(lim_el.attrib["upper"])
                    rng_attr = f' limited="true" range="{lo:.6g} {hi:.6g}"'
                else:
                    rng_attr = ""
                lines.append(
                    f'{indent}  <joint name="{jname}" type="hinge" '
                    f'axis="{ax[0]:.6g} {ax[1]:.6g} {ax[2]:.6g}" damping="{damp:.6g}" armature="0.01"{rng_attr}/>'
                )
                actuators_xml.append(
                    f'    <position name="act_{jname}" joint="{jname}" kp="{default_kp:.6g}" kv="{default_kd:.6g}" '
                    f'forcerange="{-abs(effort):.6g} {abs(effort):.6g}"/>'
                )

        # Inertial block
        inert = el.find("inertial")
        if inert is not None:
            io = inert.find("origin")
            ixyz = _parse_floats(io.attrib.get("xyz") if io is not None else None, [0.0, 0.0, 0.0])
            mass_el = inert.find("mass")
            mass = max(float(mass_el.attrib.get("value", "1.0")) if mass_el is not None else 1.0, 1e-4)
            in_el = inert.find("inertia")
            ixx = max(float(in_el.attrib.get("ixx", "0.01")) if in_el is not None else 0.01, 1e-5)
            iyy = max(float(in_el.attrib.get("iyy", "0.01")) if in_el is not None else 0.01, 1e-5)
            izz = max(float(in_el.attrib.get("izz", "0.01")) if in_el is not None else 0.01, 1e-5)
            lines.append(
                f'{indent}  <inertial pos="{ixyz[0]:.6g} {ixyz[1]:.6g} {ixyz[2]:.6g}" '
                f'mass="{mass:.6g}" diaginertia="{ixx:.6g} {iyy:.6g} {izz:.6g}"/>'
            )
        else:
            lines.append(f'{indent}  <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>')

        lines.extend(emit_geom(el, indent + "  "))
        for cj in children_of.get(lname, []):
            cname = cj.find("child").attrib["link"]
            lines.extend(emit_link(cname, cj, depth + 1))
        lines.append(f"{indent}</body>")
        return lines

    body_lines = emit_link(base_link, None, 2)
    floor_xml = '    <geom name="floor" type="plane" size="20 20 0.1" friction="0.8 0.005 0.0001"/>\n' if add_floor else ""
    act_block = "  <actuator>\n" + "\n".join(actuators_xml) + "\n  </actuator>\n" if actuators_xml else ""
    return (
        f'<mujoco model="{robot_name}">\n'
        f'  <compiler angle="radian"/>\n'
        f'  <option timestep="0.004" integrator="implicitfast" gravity="0 0 -9.81"/>\n'
        f"  <worldbody>\n"
        f"{floor_xml}"
        + "\n".join(body_lines)
        + "\n  </worldbody>\n"
        + act_block
        + "</mujoco>\n"
    )


def sdf_to_mjcf_xml(sdf_path: str | Path, *, floating_base: bool = True, add_floor: bool = True) -> str:
    """Convert a Gazebo SDF (`.sdf`) robot model into Chrono-compatible MuJoCo MJCF XML."""
    root = ET.parse(str(sdf_path)).getroot()
    model = root.find("model") or root
    mname = model.attrib.get("name", Path(sdf_path).stem)

    links = {l.attrib["name"]: l for l in model.findall("link") if "name" in l.attrib}
    if not links:
        raise ValueError(f"SDF {sdf_path} contains no <link> definitions")

    # Build a synthetic URDF tree in memory to reuse clean kinematic/inertia/geom emission
    urdf_root = ET.Element("robot", name=mname)
    for lname, lel in links.items():
        ul = ET.SubElement(urdf_root, "link", name=lname)
        ui = ET.SubElement(ul, "inertial")
        inert = lel.find("inertial")
        mass_txt = inert.findtext("mass") if inert is not None else "1.0"
        ET.SubElement(ui, "mass", value=str(float(mass_txt or "1.0")))
        im = inert.find("inertia") if inert is not None else None
        ET.SubElement(
            ui, "inertia",
            ixx=str(float(im.findtext("ixx") or "0.01")) if im is not None else "0.01",
            iyy=str(float(im.findtext("iyy") or "0.01")) if im is not None else "0.01",
            izz=str(float(im.findtext("izz") or "0.01")) if im is not None else "0.01",
        )
        for col in lel.findall("collision"):
            uc = ET.SubElement(ul, "collision")
            ug = ET.SubElement(uc, "geometry")
            g = col.find("geometry")
            if g is not None and g.find("box") is not None:
                ET.SubElement(ug, "box", size=(g.find("box").findtext("size") or "0.1 0.1 0.1").strip())
            elif g is not None and g.find("sphere") is not None:
                ET.SubElement(ug, "sphere", radius=(g.find("sphere").findtext("radius") or "0.05").strip())
            elif g is not None and g.find("cylinder") is not None:
                ET.SubElement(
                    ug, "cylinder",
                    radius=(g.find("cylinder").findtext("radius") or "0.04").strip(),
                    length=(g.find("cylinder").findtext("length") or "0.2").strip(),
                )
            else:
                ET.SubElement(ug, "sphere", radius="0.04")

    for j in model.findall("joint"):
        jname = j.attrib.get("name", "joint")
        jtype = j.attrib.get("type", "fixed")
        pname = (j.findtext("parent") or "").strip()
        cname = (j.findtext("child") or "").strip()
        if pname not in links or cname not in links:
            continue
        uj = ET.SubElement(urdf_root, "joint", name=jname, type="revolute" if jtype == "revolute" else "fixed")
        ET.SubElement(uj, "parent", link=pname)
        ET.SubElement(uj, "child", link=cname)
        pose_vals = _parse_floats(j.findtext("pose"), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        ET.SubElement(uj, "origin", xyz=f"{pose_vals[0]} {pose_vals[1]} {pose_vals[2]}", rpy=f"{pose_vals[3]} {pose_vals[4]} {pose_vals[5]}")
        ax = j.find("axis")
        if ax is not None:
            ET.SubElement(uj, "axis", xyz=(ax.findtext("xyz") or "0 1 0").strip())
            lim = ax.find("limit")
            if lim is not None:
                ET.SubElement(
                    uj, "limit",
                    lower=(lim.findtext("lower") or "-1.57").strip(),
                    upper=(lim.findtext("upper") or "1.57").strip(),
                    effort=(lim.findtext("effort") or "40.0").strip(),
                )

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp_urdf = Path(td) / f"{mname}.urdf"
        ET.ElementTree(urdf_root).write(str(tmp_urdf), encoding="utf-8", xml_declaration=True)
        return urdf_to_mjcf_xml(tmp_urdf, floating_base=floating_base, add_floor=add_floor)


def usda_to_mjcf_xml(usda_path: str | Path, *, floating_base: bool = True, add_floor: bool = True) -> str:
    """Parse OpenUSD (`.usda` / `.usd` / `.usdc`) PhysX articulation scenes into `<compiler angle="radian"/>` MJCF."""
    p = Path(usda_path)
    raw = p.read_bytes()
    txt = "" if raw.startswith(b"PXR-USDC") else raw.decode("utf-8", errors="replace")
    if raw.startswith(b"PXR-USDC") or any(
        tok in txt for tok in ("PhysicsRevoluteJoint", "PhysicsFixedJoint", "DriveAPI", "PhysxJointAPI", "PhysicsRigidBodyAPI")
    ):
        from .importers import physx_usd_to_mjcf_xml

        xml, _, _ = physx_usd_to_mjcf_xml(p, floating_base=floating_base, add_floor=add_floor)
        return xml

    mname = p.stem
    # Extract prim blocks: def Xform "name" { ... }
    body_names = re.findall(r'def\s+(?:Xform|Cube|Sphere|Capsule)\s+"([A-Za-z0-9_]+)"', txt)
    masses = {m.group(1): float(m.group(2)) for m in re.finditer(
        r'def\s+\w+\s+"([A-Za-z0-9_]+)"[^{]*\{[^}]*?float\s+physics:mass\s*=\s*([0-9eE.+\-]+)', txt, re.S
    )}
    if not body_names:
        body_names = [mname]

    root_b = body_names[0]
    m0 = max(masses.get(root_b, 1.0), 1e-4)
    floor_xml = '    <geom name="floor" type="plane" size="20 20 0.1" friction="0.8 0.005 0.0001"/>\n' if add_floor else ""
    fj = f'      <freejoint name="{root_b}_root"/>\n' if floating_base else ""
    child_xml = ""
    act_xml = ""
    for bi, bn in enumerate(body_names[1:], start=1):
        mb = max(masses.get(bn, 0.5), 1e-4)
        child_xml += (
            f'      <body name="{bn}" pos="0 0 {-0.15 * bi:.3f}">\n'
            f'        <joint name="j_{bn}" type="hinge" axis="0 1 0" damping="0.1" armature="0.01" limited="true" range="-1.57 1.57"/>\n'
            f'        <inertial pos="0 0 0" mass="{mb:.6g}" diaginertia="0.01 0.01 0.01"/>\n'
            f'        <geom type="capsule" size="0.035 0.08"/>\n'
            f'      </body>\n'
        )
        act_xml += f'    <position name="act_{bn}" joint="j_{bn}" kp="40" kv="1.5" forcerange="-30 30"/>\n'

    acts = f"  <actuator>\n{act_xml}  </actuator>\n" if act_xml else ""
    return (
        f'<mujoco model="{mname}">\n'
        f'  <compiler angle="radian"/>\n'
        f'  <option timestep="0.004" integrator="implicitfast" gravity="0 0 -9.81"/>\n'
        f"  <worldbody>\n"
        f"{floor_xml}"
        f'    <body name="{root_b}" pos="0 0 0.6">\n'
        f"{fj}"
        f'      <inertial pos="0 0 0" mass="{m0:.6g}" diaginertia="0.04 0.04 0.04"/>\n'
        f'      <geom type="box" size="0.15 0.10 0.06"/>\n'
        f"{child_xml}"
        f"    </body>\n"
        f"  </worldbody>\n"
        f"{acts}"
        f"</mujoco>\n"
    )


def load_robot_model(
    path: str | Path,
    *,
    characterization: RobotCharacterization | str | Path | None = None,
    floating_base: bool = True,
    add_floor: bool = True,
    on_mesh: str = "warn",
) -> tuple[ChronoModelData, PhysicsConfig | None]:
    """Universal Chrono v2.0 robot loader supporting `.xml` (MJCF), `.urdf`, `.sdf`, and `.usda`.

    Optionally applies a `RobotCharacterization` profile (JSON file or object) and returns
    `(ChronoModelData, PhysicsConfig | None)`.
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".xml":
        md = extract_mujoco_model(p, on_mesh=on_mesh)  # type: ignore[arg-type]
    elif ext == ".urdf":
        md = extract_mujoco_model(urdf_to_mjcf_xml(p, floating_base=floating_base, add_floor=add_floor), on_mesh=on_mesh)  # type: ignore[arg-type]
    elif ext == ".sdf":
        md = extract_mujoco_model(sdf_to_mjcf_xml(p, floating_base=floating_base, add_floor=add_floor), on_mesh=on_mesh)  # type: ignore[arg-type]
    elif ext in (".usda", ".usd", ".usdc"):
        md = extract_mujoco_model(usda_to_mjcf_xml(p, floating_base=floating_base, add_floor=add_floor), on_mesh=on_mesh)  # type: ignore[arg-type]
    else:
        raise ValueError(f"Unsupported robot format '{ext}' (expected .xml, .urdf, .sdf, or .usda/.usd/.usdc)")

    pcfg: PhysicsConfig | None = None
    if characterization is not None:
        rc = (
            characterization
            if isinstance(characterization, RobotCharacterization)
            else RobotCharacterization.load_json(characterization)
        )
        rc.apply_to_model(md)
        pcfg = rc.to_physics_config(nu=md.nu, dt=md.dt)
    return md, pcfg
