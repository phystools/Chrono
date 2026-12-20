"""Chrono v2.0 Physics Mode (`--light` vs. `--accurate`), Atmosphere, Contact & Motor Configs.

Every mathematical law implemented here mirrors a machine-checked Lean 4 theorem in
`proofs/lean4/ChronoProofs/`:
  - ISA Troposphere Atmosphere (`isaDensity_ground`, `isaDensity_antitone`, `aeroDrag_dissipative`)
    Default: ground/sea level (`elevation_m = 0.0`, `temperature_c = 15.0`, `rho = 1.225 kg/m^3`)
    with zero wind (`wind_vel = (0.0, 0.0, 0.0)` m/s).
  - Smooth C1 Stribeck Contact Friction (`stribeckMu_at_rest`, `stribeckMu_bounds`, `stribeckMu_antitone`)
  - Hunt-Crossley Viscoelastic Compliance (`huntCrossley_nonneg`, `huntCrossley_dissipative`)
  - Electromechanical Motor Envelope (`motorTorque_bounded`, `motorTorque_backEmf_forward_cap`,
    `jointFriction_dissipative`, `backlashDeadzone_zero_inside`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
import os
from typing import Literal

import numpy as np

PhysicsMode = Literal["light", "accurate"]

# Standard ISA Sea-Level Constants (ground level default, zero wind)
ISA_T0_K = 288.15          # 15.0 deg C
ISA_P0_PA = 101325.0       # Pa
ISA_RHO0_KG_M3 = 1.225     # kg/m^3
ISA_LAPSE_K_M = 0.0065     # K/m (troposphere 0..11,000 m)
ISA_EXPONENT = 4.2561      # g / (R_specific * L) - 1


def compute_isa_air_density(
    elevation_m: float = 0.0,
    temperature_offset_c: float = 0.0,
    humidity_rel: float = 0.0,
) -> float:
    """Compute realistic ISA atmospheric air density (kg/m^3) from elevation & temperature.

    Exact ground-level standard default:
      elevation_m = 0.0, temperature_offset_c = 0.0, humidity_rel = 0.0 -> 1.225 kg/m^3.
    """
    h = max(0.0, min(float(elevation_m), 11000.0))
    t_std = ISA_T0_K - ISA_LAPSE_K_M * h
    t_ratio = max(t_std / ISA_T0_K, 1e-3)
    rho = ISA_RHO0_KG_M3 * (t_ratio ** ISA_EXPONENT)
    # Optional temperature offset correction (ideal gas rho ~ 1/T)
    if abs(temperature_offset_c) > 1e-6:
        t_actual = max(t_std + float(temperature_offset_c), 180.0)
        rho *= (t_std / t_actual)
    # Optional mild moist-air density reduction (water vapor is lighter than dry air, <= 2%)
    rh = max(0.0, min(float(humidity_rel), 1.0))
    if rh > 0.0:
        t_c = (t_std + float(temperature_offset_c)) - 273.15
        p_sat = 610.78 * math.exp((17.27 * t_c) / max(t_c + 237.3, 1.0))
        p_tot = ISA_P0_PA * (t_ratio ** (ISA_EXPONENT + 1.0))
        rho *= max(0.95, 1.0 - 0.378 * (rh * p_sat) / max(p_tot, 1.0))
    return float(max(rho, 1e-4))


@dataclass
class AtmosphereConfig:
    """Air, elevation, and wind characteristics (defaults to sea-level ground, no wind)."""
    enabled: bool = False
    elevation_m: float = 0.0
    temperature_offset_c: float = 0.0
    humidity_rel: float = 0.0
    wind_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    drag_cd: float = 0.47
    air_density_override: float | None = None

    @property
    def air_density(self) -> float:
        if not self.enabled:
            return 0.0
        if self.air_density_override is not None:
            return max(0.0, float(self.air_density_override))
        return compute_isa_air_density(
            elevation_m=self.elevation_m,
            temperature_offset_c=self.temperature_offset_c,
            humidity_rel=self.humidity_rel,
        )


@dataclass
class ContactConfig:
    """Contact friction & viscoelastic parameters for `--light` and `--accurate` modes."""
    stribeck_ratio: float = 1.0        # mu_static / mu_kinetic (>= 1.0; 1.0 = pure Coulomb)
    stribeck_vs: float = 0.08          # Stribeck transition slip velocity (m/s)
    restitution_damping: float = 0.0   # Hunt-Crossley viscoelastic normal damping c (>= 0)
    rolling_mu: float = 0.0            # Rolling / torsional resistance scale (condim=4/6)
    pg_iters_scale: int = 1            # Multiplier on SPG iterations in --accurate mode


@dataclass
class MotorConfig:
    """Electromechanical actuator parameters (optional per-joint arrays of length `nu`)."""
    omega_max: np.ndarray | None = None       # No-load back-EMF speed (rad/s); <=0 disables
    thermal_scale: np.ndarray | None = None   # Thermal derating factor in [0, 1]
    coulomb_fric: np.ndarray | None = None    # Joint Coulomb/Stribeck dry friction (Nm)
    backlash: np.ndarray | None = None        # Gearbox backlash half-gap (rad)
    control_latency_steps: int = 0            # Integer control transport delay (steps)
    actuator_net_path: str | None = None      # Optional external .pt / .onnx actuator net


@dataclass
class PhysicsConfig:
    """Unified Chrono v2.0 physics mode configuration (`--light` vs. `--accurate`)."""
    mode: PhysicsMode = "light"
    atmosphere: AtmosphereConfig = field(default_factory=AtmosphereConfig)
    contact: ContactConfig = field(default_factory=ContactConfig)
    motor: MotorConfig = field(default_factory=MotorConfig)

    @property
    def mode_id(self) -> int:
        return 1 if self.mode == "accurate" else 0

    @classmethod
    def light(cls) -> PhysicsConfig:
        """Maximum-throughput roofline mode (`--light`)."""
        return cls(
            mode="light",
            atmosphere=AtmosphereConfig(enabled=False, elevation_m=0.0, wind_vel=(0.0, 0.0, 0.0), drag_cd=0.0),
            contact=ContactConfig(stribeck_ratio=1.0, stribeck_vs=0.08, restitution_damping=0.0, rolling_mu=0.0, pg_iters_scale=1),
            motor=MotorConfig(),
        )

    @classmethod
    def accurate(
        cls,
        *,
        elevation_m: float = 0.0,
        wind_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
        drag_cd: float = 0.47,
        stribeck_ratio: float = 1.25,
        stribeck_vs: float = 0.08,
        restitution_damping: float = 0.15,
        rolling_mu: float = 0.015,
        atmosphere: AtmosphereConfig | None = None,
        contact: ContactConfig | None = None,
        motor: MotorConfig | None = None,
    ) -> PhysicsConfig:
        """Ultra-realistic real-world contact, friction, motor & ground-level air mode (`--accurate`)."""
        return cls(
            mode="accurate",
            atmosphere=atmosphere if atmosphere is not None else AtmosphereConfig(
                enabled=True,
                elevation_m=elevation_m,
                wind_vel=wind_vel,
                drag_cd=drag_cd,
            ),
            contact=contact if contact is not None else ContactConfig(
                stribeck_ratio=max(1.0, float(stribeck_ratio)),
                stribeck_vs=max(1e-4, float(stribeck_vs)),
                restitution_damping=max(0.0, float(restitution_damping)),
                rolling_mu=max(0.0, float(rolling_mu)),
                pg_iters_scale=2,
            ),
            motor=motor if motor is not None else MotorConfig(),
        )

    @classmethod
    def from_env(cls, default_mode: PhysicsMode = "light") -> PhysicsConfig:
        env_m = os.environ.get("CHRONO_PHYSICS_MODE", default_mode).strip().lower()
        mode: PhysicsMode = "accurate" if env_m == "accurate" else "light"
        if mode == "light":
            return cls.light()
        elev = float(os.environ.get("CHRONO_ELEVATION_M", "0.0"))
        wx = float(os.environ.get("CHRONO_WIND_X", "0.0"))
        wy = float(os.environ.get("CHRONO_WIND_Y", "0.0"))
        wz = float(os.environ.get("CHRONO_WIND_Z", "0.0"))
        return cls.accurate(elevation_m=elev, wind_vel=(wx, wy, wz))


def add_physics_mode_args(parser: argparse.ArgumentParser) -> None:
    """Register mutually exclusive `--light` / `--accurate` and atmosphere CLI flags."""
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument(
        "--light",
        dest="physics_mode",
        action="store_const",
        const="light",
        help="Chrono --light mode: maximum roofline throughput (branch-slot ABA + 4-tier level-sync SPG)",
    )
    grp.add_argument(
        "--accurate",
        dest="physics_mode",
        action="store_const",
        const="accurate",
        help="Chrono --accurate mode: Stribeck stick-slip, Hunt-Crossley compliance, motor curves & ground-level air",
    )
    parser.set_defaults(physics_mode=None)
    parser.add_argument("--elevation", type=float, default=0.0, help="Elevation in meters (default: 0.0 m ground level)")
    parser.add_argument("--wind", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("WX", "WY", "WZ"),
                        help="World wind velocity vector in m/s (default: 0 0 0)")


def physics_config_from_args(args: argparse.Namespace) -> PhysicsConfig:
    mode = getattr(args, "physics_mode", None)
    if mode is None:
        return PhysicsConfig.from_env("light")
    if mode == "accurate":
        w = getattr(args, "wind", [0.0, 0.0, 0.0])
        return PhysicsConfig.accurate(
            elevation_m=float(getattr(args, "elevation", 0.0)),
            wind_vel=(float(w[0]), float(w[1]), float(w[2])),
        )
    return PhysicsConfig.light()
