"""Chrono — Smooth Valid-Manifold Reachability & Joint-Limit Kinematics Gate.

General-purpose, zero-dependency NumPy kinematic post-filter for real-time robot /
humanoid / motion-tracking targets with strict runtime invariants:

  1. **Slew-limited support-mode hysteresis** (`hysteresis_frames`, smooth C1 taper):
     prevents rapid support-contact mode flapping and mid-trajectory step discontinuities.
  2. **Elapsed-time reachability with 2-frame self-consistent re-lock** (`relock_frames`):
     rejects physically unreachable single-frame sensor/tracker teleport spikes while
     smoothly re-locking after `relock_frames` consistent observations so legitimate fast
     transitions never deadlock.
  3. **Exact unit-orthogonal hinge projection** (`u = e_fp / ||e_fp||`):
     projects candidate vectors onto the valid kinematic reachability shell without
     angular distortion or axis bias.
  4. **Strict ordering invariant**:
     `velocity_bound -> C1_manifold_project -> joint_limit_hinge`, recording explicit
     per-step saturation/clamp diagnostics so telemetry never hides active clamps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class ManifoldGateConfig:
    """Configuration for `ValidManifoldReachabilityGate`."""

    max_speed: float = 4.0
    relock_frames: int = 2
    hysteresis_frames: int = 3
    slew_rate: float = 0.35
    manifold_radius: float | None = None
    manifold_min_radius: float = 0.0
    manifold_center: tuple[float, ...] | None = None
    joint_lo: np.ndarray | None = None
    joint_hi: np.ndarray | None = None
    taper_margin: float = 0.05
    eps: float = 1e-8


@dataclass
class ManifoldGateState:
    """Persistent state and live clamp diagnostics for `ValidManifoldReachabilityGate`."""

    initialized: bool = False
    last_valid: np.ndarray | None = None
    support_mode: int = 0
    support_alpha: float = 0.0
    pending_mode: int = 0
    pending_mode_count: int = 0
    candidate_relock: np.ndarray | None = None
    relock_count: int = 0
    # Observable diagnostics for the most recent `step()` call
    velocity_clamped: bool = False
    manifold_projected: bool = False
    joint_clamped: bool = False
    relocked: bool = False
    active_clamps: list[str] = field(default_factory=list)


def _smoothstep_c1(u: float) -> float:
    """Standard C1 smoothstep on `[0, 1]`: `3u^2 - 2u^3` (zero derivative at boundaries)."""
    t = float(np.clip(u, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def unit_orthogonal_hinge_project(
    vec: np.ndarray,
    center: np.ndarray,
    *,
    max_radius: float | None = None,
    min_radius: float = 0.0,
    taper_margin: float = 0.0,
    eps: float = 1e-8,
) -> tuple[np.ndarray, bool]:
    """Project `vec` onto the valid radial shell `[min_radius, max_radius]` around `center`.

    Uses exact unit-orthogonal radial projection `u = e_fp / ||e_fp||` (preserving
    direction uniformly across all coupled axes) with an optional C1 boundary taper
    over `taper_margin` so trajectories remain smooth without hard step discontinuities.
    Returns `(projected_vec, was_projected)`.
    """
    v = np.asarray(vec, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)
    e_fp = v - c
    norm = float(np.linalg.norm(e_fp))
    projected = False

    if norm <= eps:
        if min_radius > 0.0:
            u = np.zeros_like(e_fp)
            u[0] = 1.0
            return (c + u * float(min_radius)).astype(np.float32), True
        return v.astype(np.float32), False

    u = e_fp / norm
    r = norm

    if max_radius is not None and max_radius > 0.0:
        rmax = float(max_radius)
        margin = max(0.0, min(float(taper_margin), 0.5 * rmax))
        if margin > eps and r > (rmax - margin):
            # Smooth C1 asymptotic compression into [rmax - margin, rmax]
            excess = r - (rmax - margin)
            r_new = (rmax - margin) + margin * float(np.tanh(excess / margin))
            r = min(r_new, rmax)
            projected = True
        elif r > rmax:
            r = rmax
            projected = True

    if min_radius > 0.0 and r < float(min_radius):
        r = float(min_radius)
        projected = True

    return (c + u * r).astype(np.float32), projected


class ValidManifoldReachabilityGate:
    """Stateful kinematic reachability, C1 manifold projection, and joint-limit hinge gate.

    Strict per-step ordering invariant:
      1. **Support-mode hysteresis** (slew-limited C1 transition)
      2. **Elapsed-time reachability & velocity bound** (with `relock_frames`-frame
         self-consistent re-lock on genuine fast discontinuities)
      3. **Exact unit-orthogonal C1 manifold projection** (`u = e_fp / ||e_fp||`)
      4. **Joint-limit hinge clamp** (`[joint_lo, joint_hi]`)
    """

    def __init__(self, config: ManifoldGateConfig | None = None) -> None:
        self.cfg = config or ManifoldGateConfig()
        self.state = ManifoldGateState()

    def reset(self, initial: np.ndarray | Sequence[float] | None = None, support_mode: int = 0) -> None:
        self.state = ManifoldGateState(support_mode=int(support_mode), support_alpha=float(support_mode != 0))
        if initial is not None:
            arr = np.asarray(initial, dtype=np.float32).copy()
            self.state.initialized = True
            self.state.last_valid = arr

    def _update_support_mode(self, raw_support_mode: int | None) -> tuple[int, float]:
        if raw_support_mode is None:
            return self.state.support_mode, self.state.support_alpha
        req = int(raw_support_mode)
        if req == self.state.support_mode:
            self.state.pending_mode = req
            self.state.pending_mode_count = 0
        else:
            if req == self.state.pending_mode:
                self.state.pending_mode_count += 1
            else:
                self.state.pending_mode = req
                self.state.pending_mode_count = 1
            if self.state.pending_mode_count >= max(1, int(self.cfg.hysteresis_frames)):
                self.state.support_mode = req
                self.state.pending_mode_count = 0

        target_alpha = 1.0 if self.state.support_mode != 0 else 0.0
        slew = float(np.clip(self.cfg.slew_rate, 1e-4, 1.0))
        delta = np.clip(target_alpha - self.state.support_alpha, -slew, slew)
        self.state.support_alpha = float(np.clip(self.state.support_alpha + delta, 0.0, 1.0))
        return self.state.support_mode, _smoothstep_c1(self.state.support_alpha)

    def step(
        self,
        raw_target: np.ndarray | Sequence[float],
        dt: float,
        *,
        support_mode: int | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Filter `raw_target` with elapsed step `dt` and return `(filtered_target, diagnostics)`."""
        x_raw = np.asarray(raw_target, dtype=np.float64).ravel()
        dt_eff = max(float(dt), 1e-6)
        mode, smooth_alpha = self._update_support_mode(support_mode)

        clamps: list[str] = []
        vel_clamped = False
        man_proj = False
        jnt_clamped = False
        relocked = False

        # Step 1: Elapsed-time reachability + 2-frame self-consistent re-lock
        if not self.state.initialized or self.state.last_valid is None:
            x_vel = x_raw.copy()
            self.state.initialized = True
            self.state.candidate_relock = None
            self.state.relock_count = 0
        else:
            prev = self.state.last_valid.astype(np.float64)
            delta = x_raw - prev
            dist = float(np.linalg.norm(delta))
            max_step = float(self.cfg.max_speed) * dt_eff

            if dist <= max_step + self.cfg.eps:
                x_vel = x_raw.copy()
                self.state.candidate_relock = None
                self.state.relock_count = 0
            else:
                # Check self-consistency against prior outlier candidate for re-lock
                if self.state.candidate_relock is not None:
                    cand_dist = float(np.linalg.norm(x_raw - self.state.candidate_relock))
                    if cand_dist <= max_step + self.cfg.eps:
                        self.state.relock_count += 1
                    else:
                        self.state.relock_count = 1
                else:
                    self.state.relock_count = 1
                self.state.candidate_relock = x_raw.copy()

                if self.state.relock_count >= max(1, int(self.cfg.relock_frames)):
                    # Self-consistent fast transition confirmed: re-lock cleanly
                    x_vel = x_raw.copy()
                    self.state.candidate_relock = None
                    self.state.relock_count = 0
                    relocked = True
                    clamps.append("relock")
                else:
                    # Velocity-bound along exact unit direction (uniform multi-axis scaling)
                    x_vel = prev + delta * (max_step / max(dist, self.cfg.eps))
                    vel_clamped = True
                    clamps.append("velocity_bound")

        # Step 2: Exact unit-orthogonal C1 manifold projection
        if self.cfg.manifold_radius is not None or self.cfg.manifold_min_radius > 0.0:
            center = (
                np.asarray(self.cfg.manifold_center, dtype=np.float64).ravel()
                if self.cfg.manifold_center is not None
                else np.zeros_like(x_vel)
            )
            x_man_f32, man_proj = unit_orthogonal_hinge_project(
                x_vel,
                center,
                max_radius=self.cfg.manifold_radius,
                min_radius=self.cfg.manifold_min_radius,
                taper_margin=self.cfg.taper_margin,
                eps=self.cfg.eps,
            )
            x_man = x_man_f32.astype(np.float64)
            if man_proj:
                clamps.append("manifold_project")
        else:
            x_man = x_vel

        # Step 3: Joint-limit hinge (strictly AFTER manifold projection!)
        x_out = x_man.copy()
        if self.cfg.joint_lo is not None:
            lo = np.asarray(self.cfg.joint_lo, dtype=np.float64).ravel()
            below = x_out < lo
            if np.any(below):
                x_out = np.maximum(x_out, lo)
                jnt_clamped = True
        if self.cfg.joint_hi is not None:
            hi = np.asarray(self.cfg.joint_hi, dtype=np.float64).ravel()
            above = x_out > hi
            if np.any(above):
                x_out = np.minimum(x_out, hi)
                jnt_clamped = True
        if jnt_clamped:
            clamps.append("joint_limit")

        out_f32 = x_out.astype(np.float32)
        self.state.last_valid = out_f32.copy()
        self.state.velocity_clamped = vel_clamped
        self.state.manifold_projected = man_proj
        self.state.joint_clamped = jnt_clamped
        self.state.relocked = relocked
        self.state.active_clamps = list(clamps)

        diag: dict[str, object] = {
            "support_mode": mode,
            "support_alpha_c1": smooth_alpha,
            "velocity_clamped": vel_clamped,
            "manifold_projected": man_proj,
            "joint_clamped": jnt_clamped,
            "relocked": relocked,
            "active_clamps": list(clamps),
        }
        return out_f32, diag


__all__ = [
    "ManifoldGateConfig",
    "ManifoldGateState",
    "ValidManifoldReachabilityGate",
    "unit_orthogonal_hinge_project",
]
