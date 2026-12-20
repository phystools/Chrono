"""Built-In GPU-Native Domain Randomization (`ChronoDR`) for Chrono v2.0.

Generates vectorized per-environment (`B`) physical parameter distributions with
optional curriculum strength scaling (`0.0 -> 1.0`), latency ring buffers, and
Ornstein-Uhlenbeck wind gusts for zero-copy sim2real robustness.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np

from .physics_config import ISA_EXPONENT, ISA_LAPSE_K_M, ISA_RHO0_KG_M3, ISA_T0_K, compute_isa_air_density


@dataclass
class DRConfig:
    """Declarative Domain Randomization ranges (applied per environment `e in 0..B-1`)."""
    # Contact & surface randomization
    friction_scale_range: tuple[float, float] = (0.65, 1.35)
    stiffness_scale_range: tuple[float, float] = (0.80, 1.25)
    # Body inertial randomization
    mass_scale_range: tuple[float, float] = (0.85, 1.15)
    gravity_z_jitter: float = 0.15            # +/- m/s^2 around nominal gravity_z
    # Actuator & calibration randomization
    pd_scale_range: tuple[float, float] = (0.85, 1.15)
    motor_strength_range: tuple[float, float] = (0.85, 1.15)
    joint_offset_rad: float = 0.02            # +/- rad encoder zero offset
    control_latency_max_steps: int = 0        # random per-env integer delay in [0, max]
    # Atmosphere & wind randomization (defaults centered at ground level, zero wind)
    elevation_m_range: tuple[float, float] = (0.0, 0.0)
    wind_vel_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wind_gust_theta: float = 0.15             # OU mean-reversion rate
    # Observation / action noise & dropouts
    obs_noise_std: float = 0.0
    action_noise_std: float = 0.0
    obs_dropout_prob: float = 0.0

    @classmethod
    def sim2real_default(cls) -> DRConfig:
        """Recommended balanced sim2real domain randomization preset."""
        return cls(
            friction_scale_range=(0.55, 1.45),
            stiffness_scale_range=(0.75, 1.30),
            mass_scale_range=(0.85, 1.18),
            gravity_z_jitter=0.10,
            pd_scale_range=(0.82, 1.18),
            motor_strength_range=(0.82, 1.15),
            joint_offset_rad=0.025,
            control_latency_max_steps=1,
            elevation_m_range=(0.0, 500.0),
            wind_vel_std=(0.5, 0.5, 0.1),
            obs_noise_std=0.015,
            action_noise_std=0.01,
        )

    @classmethod
    def disabled(cls) -> DRConfig:
        """Exact nominal parameters (no randomization)."""
        return cls(
            friction_scale_range=(1.0, 1.0),
            stiffness_scale_range=(1.0, 1.0),
            mass_scale_range=(1.0, 1.0),
            gravity_z_jitter=0.0,
            pd_scale_range=(1.0, 1.0),
            motor_strength_range=(1.0, 1.0),
            joint_offset_rad=0.0,
            control_latency_max_steps=0,
            elevation_m_range=(0.0, 0.0),
            wind_vel_std=(0.0, 0.0, 0.0),
            obs_noise_std=0.0,
            action_noise_std=0.0,
            obs_dropout_prob=0.0,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> DRConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        out = {}
        for k, v in raw.items():
            if isinstance(v, list):
                out[k] = tuple(v)
            else:
                out[k] = v
        return cls(**out)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


@dataclass
class DRSample:
    """Contiguous float32/int32 per-environment parameter arrays ready for GPU upload."""
    B: int
    nu: int
    friction_scale: np.ndarray     # (B,) float32
    stiffness_scale: np.ndarray    # (B,) float32
    pd_scale: np.ndarray           # (B,) float32
    mass_scale: np.ndarray         # (B,) float32
    motor_scale: np.ndarray        # (B,) float32
    gravity_z: np.ndarray          # (B,) float32
    air_density: np.ndarray        # (B,) float32
    wind_vel: np.ndarray           # (B, 3) float32
    joint_offset: np.ndarray       # (B, nu) float32
    latency_steps: np.ndarray      # (B,) int32


class ChronoDR:
    """Vectorized Domain Randomization sampler with curriculum scaling and latency ring buffer."""

    def __init__(
        self,
        config: DRConfig,
        B: int,
        nu: int,
        *,
        nominal_gravity_z: float = -9.81,
        seed: int = 42,
    ) -> None:
        self.cfg = config
        self.B = int(B)
        self.nu = max(int(nu), 1)
        self.nominal_gravity_z = float(nominal_gravity_z)
        self.rng = np.random.default_rng(seed)
        self._wind_state = np.zeros((self.B, 3), dtype=np.float32)
        self._max_delay = max(0, int(config.control_latency_max_steps))
        self._ctrl_ring = np.zeros((self._max_delay + 1, self.B, self.nu), dtype=np.float32)
        self._ring_head = 0
        self._latency = np.zeros((self.B,), dtype=np.int32)
        self.last_sample: DRSample | None = None

    def _lerp_range(self, lo: float, hi: float, center: float, strength: float) -> tuple[float, float]:
        s = max(0.0, min(float(strength), 1.0))
        return (center + (lo - center) * s, center + (hi - center) * s)

    def sample(self, strength: float = 1.0, env_mask: np.ndarray | None = None) -> DRSample:
        """Sample per-environment domain randomization arrays (supports curriculum `strength in [0, 1]`)."""
        s = max(0.0, min(float(strength), 1.0))
        B, nu = self.B, self.nu
        c = self.cfg

        def u(lo: float, hi: float, center: float = 1.0, shape: tuple[int, ...] = (B,)) -> np.ndarray:
            a, b = self._lerp_range(lo, hi, center, s)
            if abs(b - a) < 1e-9:
                return np.full(shape, a, dtype=np.float32)
            return self.rng.uniform(a, b, size=shape).astype(np.float32)

        fric = u(*c.friction_scale_range, center=1.0)
        stiff = u(*c.stiffness_scale_range, center=1.0)
        pd = u(*c.pd_scale_range, center=1.0)
        mass = u(*c.mass_scale_range, center=1.0)
        motor = u(*c.motor_strength_range, center=1.0)
        gz = u(self.nominal_gravity_z - c.gravity_z_jitter,
               self.nominal_gravity_z + c.gravity_z_jitter,
               center=self.nominal_gravity_z)

        elev = u(*c.elevation_m_range, center=0.0)
        t_ratio = np.maximum((ISA_T0_K - ISA_LAPSE_K_M * np.clip(elev, 0.0, 11000.0)) / ISA_T0_K, 1e-3)
        rho = (ISA_RHO0_KG_M3 * np.power(t_ratio, ISA_EXPONENT)).astype(np.float32)

        w_std = np.array(c.wind_vel_std, dtype=np.float32) * s
        wind = (self.rng.standard_normal((B, 3)).astype(np.float32) * w_std[None, :])
        self._wind_state = wind.copy()

        joff = u(-c.joint_offset_rad, c.joint_offset_rad, center=0.0, shape=(B, nu))
        max_lat = int(round(self._max_delay * s))
        lat = self.rng.integers(0, max_lat + 1, size=(B,), dtype=np.int32) if max_lat > 0 else np.zeros((B,), dtype=np.int32)

        if env_mask is not None and self.last_sample is not None:
            m = np.asarray(env_mask, dtype=bool)
            prev = self.last_sample
            fric = np.where(m, fric, prev.friction_scale)
            stiff = np.where(m, stiff, prev.stiffness_scale)
            pd = np.where(m, pd, prev.pd_scale)
            mass = np.where(m, mass, prev.mass_scale)
            motor = np.where(m, motor, prev.motor_scale)
            gz = np.where(m, gz, prev.gravity_z)
            rho = np.where(m, rho, prev.air_density)
            wind = np.where(m[:, None], wind, prev.wind_vel)
            joff = np.where(m[:, None], joff, prev.joint_offset)
            lat = np.where(m, lat, prev.latency_steps)
            self._wind_state = wind.copy()

        self._latency = lat
        self.last_sample = DRSample(
            B=B, nu=nu,
            friction_scale=fric, stiffness_scale=stiff, pd_scale=pd,
            mass_scale=mass, motor_scale=motor, gravity_z=gz,
            air_density=rho, wind_vel=wind, joint_offset=joff, latency_steps=lat,
        )
        return self.last_sample

    def step_wind_gusts(self, dt: float = 0.02, strength: float = 1.0) -> np.ndarray:
        """Advance Ornstein-Uhlenbeck wind gust field cleanly by `dt` seconds."""
        s = max(0.0, min(float(strength), 1.0))
        w_std = np.array(self.cfg.wind_vel_std, dtype=np.float32) * s
        theta = float(self.cfg.wind_gust_theta)
        noise = self.rng.standard_normal((self.B, 3)).astype(np.float32)
        self._wind_state = (
            self._wind_state * (1.0 - theta * dt)
            + noise * (w_std[None, :] * np.sqrt(max(2.0 * theta * dt, 0.0)))
        ).astype(np.float32)
        if self.last_sample is not None:
            self.last_sample.wind_vel = self._wind_state.copy()
        return self._wind_state

    def apply_action_latency_and_noise(self, ctrl: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """Apply per-environment control transport latency ring buffer + action noise."""
        s = max(0.0, min(float(strength), 1.0))
        u = np.asarray(ctrl, dtype=np.float32)
        if self.cfg.action_noise_std > 0.0 and s > 0.0:
            u = u + self.rng.standard_normal(u.shape).astype(np.float32) * (self.cfg.action_noise_std * s)
        if self._max_delay <= 0:
            return u
        cap = self._max_delay + 1
        self._ctrl_ring[self._ring_head] = u
        idx = (self._ring_head - self._latency) % cap
        out = self._ctrl_ring[idx, np.arange(self.B)]
        self._ring_head = (self._ring_head + 1) % cap
        return out

    def apply_obs_noise(self, obs: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """Apply zero-mean Gaussian sensor noise and optional sensor packet dropout."""
        s = max(0.0, min(float(strength), 1.0))
        x = np.asarray(obs, dtype=np.float32).copy()
        if self.cfg.obs_noise_std > 0.0 and s > 0.0:
            x += self.rng.standard_normal(x.shape).astype(np.float32) * (self.cfg.obs_noise_std * s)
        if self.cfg.obs_dropout_prob > 0.0 and s > 0.0:
            keep = self.rng.random(x.shape) >= (self.cfg.obs_dropout_prob * s)
            x *= keep.astype(np.float32)
        return x
