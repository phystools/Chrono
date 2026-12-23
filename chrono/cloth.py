"""Chrono V3 — Lean-Verified Cloth Physics SDK & Reference XPBD Solver.

Mirrors the machine-checked Lean 4 theorems in `proofs/lean4/ChronoProofs/`:
  - `DeformableContact.lean`: Cloth edge-stretch & isometric dihedral bending
    potentials (`clothStretchEnergy_nonneg`, `clothStretchEnergy_zero_at_rest`,
    `clothBendEnergy_nonneg`, `clothBendEnergy_zero_at_rest`), Stribeck contact
    cone feasibility (`deformable_stribeck_contact_feasible`), and exact two-way
    linear/angular momentum conservation (`twoWay_multiContact_momentum_conserved`).
  - `XPBDConvergence.lean`: Race-free parallel graph coloring (`ColorBatchRaceFree`),
    contraction & singular-Jacobian boundedness (`xpbd_residual_contraction`,
    `xpbd_deltaLambda_bounded`).
  - `AtmosphereAndMotor.lean`: ISA troposphere air density (`compute_isa_air_density`)
    and dissipative aerodynamic drag coupling (`aeroDrag_dissipative`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal

import numpy as np

from .physics_config import AtmosphereConfig, compute_isa_air_density
from .soft_body import RigidPrimitive, _integrate_quat, _quat_to_rotmat, _stribeck_mu, color_constraints_greedy


@dataclass
class ClothMaterial:
    """Isotropic thin-shell cloth material & aerodynamic parameters."""

    stretch_stiffness: float = 2.0e4    # k_stretch (N/m) -> compliance 1/k
    bend_stiffness: float = 5.0e-3      # k_bend (N*m/rad) -> compliance 1/k
    area_density: float = 0.25          # kg/m^2
    thickness: float = 0.006            # Self-collision clearance thickness (m)
    drag_coeff: float = 1.20            # Aerodynamic normal drag C_D (>= 0)
    lift_coeff: float = 0.25            # Aerodynamic tangential drag/lift C_L (>= 0)
    rayleigh_damping: float = 0.002     # XPBD edge damping beta (s)
    mu_k: float = 0.50                  # Kinetic friction
    mu_s: float = 0.65                  # Static Stribeck friction
    stribeck_vs: float = 0.08           # Stribeck transition speed (m/s)

    def __post_init__(self) -> None:
        if self.stretch_stiffness <= 0.0:
            raise ValueError(f"stretch_stiffness must be > 0, got {self.stretch_stiffness}")
        if self.bend_stiffness <= 0.0:
            raise ValueError(f"bend_stiffness must be > 0, got {self.bend_stiffness}")
        if self.area_density <= 0.0:
            raise ValueError(f"area_density must be > 0, got {self.area_density}")
        if self.thickness < 0.0:
            raise ValueError(f"thickness must be >= 0, got {self.thickness}")
        if self.mu_k <= 0.0 or self.mu_s < self.mu_k:
            raise ValueError(f"Require 0 < mu_k <= mu_s, got mu_k={self.mu_k}, mu_s={self.mu_s}")

    @property
    def compliance_stretch(self) -> float:
        return 1.0 / float(self.stretch_stiffness)

    @property
    def compliance_bend(self) -> float:
        return 1.0 / float(self.bend_stiffness)


@dataclass
class ClothModelData:
    """Contiguous GPU-ready cloth mesh with graph-colored stretch edges & dihedral bending quads."""

    n_verts: int
    n_tris: int
    n_edges: int
    n_bends: int
    n_edge_colors: int
    n_bend_colors: int
    rest_pos: np.ndarray              # (N, 3) float32
    inv_mass: np.ndarray              # (N,) float32 (0.0 for pinned)
    tris: np.ndarray                  # (F, 3) int32
    edges: np.ndarray                 # (E, 2) int32
    edge_rest_len: np.ndarray         # (E,) float32
    edge_colors: np.ndarray           # (E,) int32
    edge_color_offsets: np.ndarray    # (n_edge_colors + 1,) int32
    edge_color_ids: np.ndarray        # (E,) int32
    bends: np.ndarray                 # (Q, 4) int32: (i0, i1, i2, i3) hinge=(i0,i1), wings=i2,i3
    bend_rest_angle: np.ndarray       # (Q,) float32
    bend_colors: np.ndarray           # (Q,) int32
    bend_color_offsets: np.ndarray    # (n_bend_colors + 1,) int32
    bend_color_ids: np.ndarray        # (Q,) int32
    pinned_mask: np.ndarray           # (N,) bool
    material: ClothMaterial = field(default_factory=ClothMaterial)
    name: str = "cloth"
    rigid_attachments: list[tuple[int, int, tuple[float, float, float]]] = field(default_factory=list)

    def verify_color_race_free(self) -> bool:
        """Verify both stretch-edge and dihedral-bend color batches are 100% vertex-disjoint."""
        for c in range(self.n_edge_colors):
            s, e = int(self.edge_color_offsets[c]), int(self.edge_color_offsets[c + 1])
            seen: set[int] = set()
            for idx in self.edge_color_ids[s:e]:
                for v in self.edges[int(idx)]:
                    vi = int(v)
                    if vi in seen:
                        return False
                    seen.add(vi)
        for c in range(self.n_bend_colors):
            s, e = int(self.bend_color_offsets[c]), int(self.bend_color_offsets[c + 1])
            seen_b: set[int] = set()
            for idx in self.bend_color_ids[s:e]:
                for v in self.bends[int(idx)]:
                    vi = int(v)
                    if vi in seen_b:
                        return False
                    seen_b.add(vi)
        return True


def _dihedral_angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    e = p1 - p0
    n1 = np.cross(p2 - p0, e)
    n2 = np.cross(e, p3 - p0)
    l1 = float(np.linalg.norm(n1))
    l2 = float(np.linalg.norm(n2))
    if l1 < 1e-12 or l2 < 1e-12:
        return 0.0
    d = max(-1.0, min(1.0, float(np.dot(n1 / l1, n2 / l2))))
    return math.acos(d)


def build_cloth_model(
    verts: np.ndarray,
    tris: np.ndarray,
    *,
    material: ClothMaterial | None = None,
    pinned_mask: np.ndarray | None = None,
    name: str = "cloth",
    rigid_attachments: list[tuple[int, int, tuple[float, float, float]]] | None = None,
) -> ClothModelData:
    """Build GPU-ready `ClothModelData` from a triangle mesh with graph-colored stretch & bend constraints."""
    mat = material if material is not None else ClothMaterial()
    pos64 = np.ascontiguousarray(np.asarray(verts, dtype=np.float64))
    tri_arr = np.ascontiguousarray(np.asarray(tris, dtype=np.int32))
    if pos64.ndim != 2 or pos64.shape[1] != 3:
        raise ValueError(f"verts must have shape (N, 3), got {pos64.shape}")
    if tri_arr.ndim != 2 or tri_arr.shape[1] != 3:
        raise ValueError(f"tris must have shape (F, 3), got {tri_arr.shape}")

    n_verts = int(pos64.shape[0])
    n_tris = int(tri_arr.shape[0])

    # Area-lumped vertex masses and edge -> adjacent opposite vertices map
    mass = np.zeros((n_verts,), dtype=np.float64)
    edge_wings: dict[tuple[int, int], list[int]] = {}

    for fi in range(n_tris):
        a, b, c = int(tri_arr[fi, 0]), int(tri_arr[fi, 1]), int(tri_arr[fi, 2])
        area = 0.5 * float(np.linalg.norm(np.cross(pos64[b] - pos64[a], pos64[c] - pos64[a])))
        m_v = (mat.area_density * area) / 3.0
        mass[a] += m_v
        mass[b] += m_v
        mass[c] += m_v

        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_wings.setdefault(key, []).append(opp)

    edges_list = sorted(edge_wings.keys())
    edges = np.ascontiguousarray(np.asarray(edges_list, dtype=np.int32).reshape(-1, 2))
    edge_rest_len = np.empty((len(edges_list),), dtype=np.float32)
    for ei, (u, v) in enumerate(edges_list):
        edge_rest_len[ei] = np.float32(np.linalg.norm(pos64[v] - pos64[u]))

    bends_list: list[tuple[int, int, int, int]] = []
    bend_angles: list[float] = []
    for (u, v), wings in sorted(edge_wings.items()):
        if len(wings) == 2 and wings[0] != wings[1]:
            w0, w1 = wings[0], wings[1]
            bends_list.append((u, v, w0, w1))
            bend_angles.append(_dihedral_angle(pos64[u], pos64[v], pos64[w0], pos64[w1]))

    bends = (
        np.ascontiguousarray(np.asarray(bends_list, dtype=np.int32))
        if bends_list
        else np.zeros((0, 4), dtype=np.int32)
    )
    bend_rest_angle = np.ascontiguousarray(np.asarray(bend_angles, dtype=np.float32))

    if pinned_mask is None:
        pin = np.zeros((n_verts,), dtype=bool)
    else:
        pin = np.asarray(pinned_mask, dtype=bool).copy()
        if pin.shape != (n_verts,):
            raise ValueError(f"pinned_mask shape {pin.shape} != ({n_verts},)")

    inv_mass = np.zeros((n_verts,), dtype=np.float32)
    for vi in range(n_verts):
        if not pin[vi] and mass[vi] > 1e-12:
            inv_mass[vi] = np.float32(1.0 / mass[vi])

    ec, eoff, eids, nec = color_constraints_greedy(edges, n_verts)
    bc, boff, bids, nbc = color_constraints_greedy(bends, n_verts)

    return ClothModelData(
        n_verts=n_verts,
        n_tris=n_tris,
        n_edges=int(edges.shape[0]),
        n_bends=int(bends.shape[0]),
        n_edge_colors=nec,
        n_bend_colors=nbc,
        rest_pos=np.ascontiguousarray(pos64.astype(np.float32)),
        inv_mass=np.ascontiguousarray(inv_mass),
        tris=tri_arr,
        edges=edges,
        edge_rest_len=edge_rest_len,
        edge_colors=np.ascontiguousarray(ec),
        edge_color_offsets=np.ascontiguousarray(eoff),
        edge_color_ids=np.ascontiguousarray(eids),
        bends=bends,
        bend_rest_angle=bend_rest_angle,
        bend_colors=np.ascontiguousarray(bc),
        bend_color_offsets=np.ascontiguousarray(boff),
        bend_color_ids=np.ascontiguousarray(bids),
        pinned_mask=pin,
        material=mat,
        name=name,
        rigid_attachments=list(rigid_attachments) if rigid_attachments else [],
    )


def make_cloth_grid(
    width: float = 0.6,
    height: float = 0.6,
    nx: int = 8,
    ny: int = 8,
    *,
    origin: tuple[float, float, float] = (-0.3, -0.3, 0.8),
    plane: Literal["xy", "xz"] = "xy",
    pinned_corners: tuple[str, ...] | None = None,
    pinned_edge: Literal["top", "bottom", "left", "right"] | None = None,
    material: ClothMaterial | None = None,
    name: str = "cloth_grid",
) -> ClothModelData:
    """Create a triangulated cloth sheet with alternating diagonals and optional corner/edge pins."""
    nx_i, ny_i = max(1, int(nx)), max(1, int(ny))
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    verts = np.empty(((nx_i + 1) * (ny_i + 1), 3), dtype=np.float64)

    def vid(ix: int, iy: int) -> int:
        return iy * (nx_i + 1) + ix

    for iy in range(ny_i + 1):
        v_frac = iy / ny_i
        for ix in range(nx_i + 1):
            u_frac = ix / nx_i
            if plane == "xy":
                verts[vid(ix, iy)] = (ox + u_frac * width, oy + v_frac * height, oz)
            else:
                verts[vid(ix, iy)] = (ox + u_frac * width, oy, oz + v_frac * height)

    tris: list[tuple[int, int, int]] = []
    for iy in range(ny_i):
        for ix in range(nx_i):
            v00 = vid(ix, iy)
            v10 = vid(ix + 1, iy)
            v01 = vid(ix, iy + 1)
            v11 = vid(ix + 1, iy + 1)
            if ((ix + iy) & 1) == 0:
                tris.append((v00, v10, v11))
                tris.append((v00, v11, v01))
            else:
                tris.append((v00, v10, v01))
                tris.append((v10, v11, v01))

    pin = np.zeros(((nx_i + 1) * (ny_i + 1),), dtype=bool)
    if pinned_corners:
        corner_map = {
            "bl": vid(0, 0),
            "br": vid(nx_i, 0),
            "tl": vid(0, ny_i),
            "tr": vid(nx_i, ny_i),
        }
        for c in pinned_corners:
            if c not in corner_map:
                raise ValueError(f"Unknown corner {c!r}; choose from {sorted(corner_map)}")
            pin[corner_map[c]] = True
    if pinned_edge == "top":
        for ix in range(nx_i + 1):
            pin[vid(ix, ny_i)] = True
    elif pinned_edge == "bottom":
        for ix in range(nx_i + 1):
            pin[vid(ix, 0)] = True
    elif pinned_edge == "left":
        for iy in range(ny_i + 1):
            pin[vid(0, iy)] = True
    elif pinned_edge == "right":
        for iy in range(ny_i + 1):
            pin[vid(nx_i, iy)] = True

    return build_cloth_model(
        verts,
        np.asarray(tris, dtype=np.int32),
        material=material,
        pinned_mask=pin,
        name=name,
    )


class ClothReferenceSolver:
    """Golden CPU reference XPBD cloth solver with ISA aerodynamics, dihedral bending,
    spatial-hash thickness self-collision, and two-way rigid-body contact coupling.
    """

    def __init__(
        self,
        model: ClothModelData,
        *,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        floor_z: float | None = 0.0,
        atmosphere: AtmosphereConfig | None = None,
        enable_self_collision: bool = True,
    ) -> None:
        self.model = model
        self.gravity = np.asarray(gravity, dtype=np.float64)
        self.floor_z = floor_z
        self.atmosphere = (
            atmosphere
            if atmosphere is not None
            else AtmosphereConfig(enabled=True, elevation_m=0.0, wind_vel=(0.0, 0.0, 0.0))
        )
        self.enable_self_collision = bool(enable_self_collision)
        self.pos = model.rest_pos.astype(np.float64).copy()
        self.vel = np.zeros_like(self.pos, dtype=np.float64)
        self._inv_mass = model.inv_mass.astype(np.float64)
        self._mass = np.where(self._inv_mass > 0.0, 1.0 / np.maximum(self._inv_mass, 1e-30), 0.0)

        # Precompute 1-ring vertex adjacency so self-collision skips mesh neighbors
        adj: list[set[int]] = [{i} for i in range(model.n_verts)]
        for a, b, c in model.tris:
            ia, ib, ic = int(a), int(b), int(c)
            adj[ia].update((ib, ic))
            adj[ib].update((ia, ic))
            adj[ic].update((ia, ib))
        self._adj = adj

    def reset(self, pos: np.ndarray | None = None, vel: np.ndarray | None = None) -> None:
        self.pos = self.model.rest_pos.astype(np.float64).copy() if pos is None else np.asarray(pos, dtype=np.float64).copy()
        self.vel = np.zeros_like(self.pos) if vel is None else np.asarray(vel, dtype=np.float64).copy()

    def _compute_aero_forces(self, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
        """ISA aerodynamic drag + lift per triangle (coupled to `compute_isa_air_density`)."""
        forces = np.zeros_like(pos, dtype=np.float64)
        if not self.atmosphere.enabled:
            return forces
        rho = (
            float(self.atmosphere.air_density_override)
            if self.atmosphere.air_density_override is not None
            else compute_isa_air_density(
                elevation_m=self.atmosphere.elevation_m,
                temperature_offset_c=self.atmosphere.temperature_offset_c,
                humidity_rel=self.atmosphere.humidity_rel,
            )
        )
        if rho <= 0.0:
            return forces

        wind = np.asarray(self.atmosphere.wind_vel, dtype=np.float64)
        cd = float(self.model.material.drag_coeff)
        cl = float(self.model.material.lift_coeff)

        for a, b, c in self.model.tris:
            ia, ib, ic = int(a), int(b), int(c)
            v_rel = (vel[ia] + vel[ib] + vel[ic]) / 3.0 - wind
            v_norm = float(np.linalg.norm(v_rel))
            if v_norm < 1e-10:
                continue
            n_vec = np.cross(pos[ib] - pos[ia], pos[ic] - pos[ia])
            two_area = float(np.linalg.norm(n_vec))
            if two_area < 1e-12:
                continue
            area = 0.5 * two_area
            n_hat = n_vec / two_area
            v_n = float(np.dot(v_rel, n_hat))
            # Dissipative normal pressure drag + tangential aerodynamic drag/lift
            f_drag = -0.5 * rho * area * cd * abs(v_n) * v_n * n_hat
            f_tang = -0.5 * rho * area * cl * v_norm * (v_rel - v_n * n_hat)
            f_third = (f_drag + f_tang) / 3.0
            forces[ia] += f_third
            forces[ib] += f_third
            forces[ic] += f_third
        return forces

    def _solve_stretch_edge(
        self,
        ei: int,
        x: np.ndarray,
        x_prev: np.ndarray,
        lam_e: np.ndarray,
        dt: float,
        alpha_tilde: float,
        gamma: float,
    ) -> None:
        i0 = int(self.model.edges[ei, 0])
        i1 = int(self.model.edges[ei, 1])
        w0 = self._inv_mass[i0]
        w1 = self._inv_mass[i1]
        w_sum = w0 + w1
        if w_sum <= 0.0:
            return
        diff = x[i1] - x[i0]
        dist = float(np.linalg.norm(diff))
        if dist < 1e-12:
            return
        n = diff / dist
        c_val = dist - float(self.model.edge_rest_len[ei])
        damp = 0.0
        if gamma > 0.0:
            d_rel = (x[i1] - x_prev[i1]) - (x[i0] - x_prev[i0])
            damp = gamma * float(np.dot(n, d_rel))
        denom = (1.0 + gamma) * w_sum + alpha_tilde
        dl = -(c_val + alpha_tilde * lam_e[ei] + damp) / denom
        lam_e[ei] += dl
        if w0 > 0.0:
            x[i0] -= w0 * dl * n
        if w1 > 0.0:
            x[i1] += w1 * dl * n

    def _solve_dihedral_bend(
        self,
        qi: int,
        x: np.ndarray,
        lam_b: np.ndarray,
        alpha_tilde_b: float,
    ) -> None:
        """Exact Müller (2007) / XPBD isometric dihedral bending projection."""
        i0, i1, i2, i3 = (
            int(self.model.bends[qi, 0]),
            int(self.model.bends[qi, 1]),
            int(self.model.bends[qi, 2]),
            int(self.model.bends[qi, 3]),
        )
        w0, w1, w2, w3 = self._inv_mass[i0], self._inv_mass[i1], self._inv_mass[i2], self._inv_mass[i3]
        if (w0 + w1 + w2 + w3) <= 0.0:
            return

        p0 = x[i0]
        p1 = x[i1] - p0
        p2 = x[i2] - p0
        p3 = x[i3] - p0

        n1_raw = np.cross(p2, p1)
        n2_raw = np.cross(p1, p3)
        l1 = float(np.linalg.norm(n1_raw))
        l2 = float(np.linalg.norm(n2_raw))
        if l1 < 1e-10 or l2 < 1e-10:
            return
        n1 = n1_raw / l1
        n2 = n2_raw / l2

        d = max(-0.999999, min(0.999999, float(np.dot(n1, n2))))
        theta = math.acos(d)
        c_val = theta - float(self.model.bend_rest_angle[qi])
        if abs(c_val) < 1e-9:
            return

        sin_sq = max(1.0 - d * d, 1e-8)
        inv_sin = 1.0 / math.sqrt(sin_sq)

        # Gradients of d = n1 . n2 with respect to p2, p3, p1, p0 (shifted by p0)
        q2 = (np.cross(p1, n2) + np.cross(n1, p1) * d) / l1
        q3 = (np.cross(n1, p1) + np.cross(p1, n2) * d) / l2
        q1 = -(np.cross(p2, n2) + np.cross(n1, p2) * d) / l1 - (np.cross(n1, p3) + np.cross(p3, n2) * d) / l2
        q0 = -(q1 + q2 + q3)

        # grad(acos(d)) = -grad(d) / sqrt(1 - d^2)
        g0 = -inv_sin * q0
        g1 = -inv_sin * q1
        g2 = -inv_sin * q2
        g3 = -inv_sin * q3

        w_sum = (
            w0 * float(np.dot(g0, g0))
            + w1 * float(np.dot(g1, g1))
            + w2 * float(np.dot(g2, g2))
            + w3 * float(np.dot(g3, g3))
        )
        denom = w_sum + alpha_tilde_b
        if denom <= 1e-24:
            return
        dl = -(c_val + alpha_tilde_b * lam_b[qi]) / denom
        lam_b[qi] += dl

        if w0 > 0.0:
            x[i0] += w0 * dl * g0
        if w1 > 0.0:
            x[i1] += w1 * dl * g1
        if w2 > 0.0:
            x[i2] += w2 * dl * g2
        if w3 > 0.0:
            x[i3] += w3 * dl * g3

    def _resolve_self_collision(self, x: np.ndarray, x_prev: np.ndarray) -> int:
        """Spatial-hash cloth-cloth thickness self-collision projection."""
        h = float(self.model.material.thickness)
        if not self.enable_self_collision or h <= 1e-9:
            return 0
        cell = max(h * 1.5, 1e-4)
        inv_cell = 1.0 / cell
        grid: dict[tuple[int, int, int], list[int]] = {}
        n_v = self.model.n_verts
        for i in range(n_v):
            cx = int(math.floor(x[i, 0] * inv_cell))
            cy = int(math.floor(x[i, 1] * inv_cell))
            cz = int(math.floor(x[i, 2] * inv_cell))
            grid.setdefault((cx, cy, cz), []).append(i)

        n_contacts = 0
        h2 = h * h
        for (cx, cy, cz), bucket in grid.items():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nb = grid.get((cx + dx, cy + dy, cz + dz))
                        if not nb:
                            continue
                        for i in bucket:
                            wi = self._inv_mass[i]
                            adj_i = self._adj[i]
                            for j in nb:
                                if j <= i or j in adj_i:
                                    continue
                                wj = self._inv_mass[j]
                                w_sum = wi + wj
                                if w_sum <= 0.0:
                                    continue
                                diff = x[j] - x[i]
                                d2 = float(np.dot(diff, diff))
                                if d2 < h2:
                                    d = math.sqrt(max(d2, 1e-18))
                                    n = diff / d if d > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
                                    pen = h - d
                                    corr = pen / w_sum
                                    if wi > 0.0:
                                        x[i] -= wi * corr * n
                                    if wj > 0.0:
                                        x[j] += wj * corr * n
                                    # Mild friction damping between contacting cloth layers
                                    d_rel = (x[j] - x_prev[j]) - (x[i] - x_prev[i])
                                    d_t = d_rel - float(np.dot(d_rel, n)) * n
                                    dt_norm = float(np.linalg.norm(d_t))
                                    if dt_norm > 1e-12:
                                        fric = min(0.5 * dt_norm, self.model.material.mu_k * pen)
                                        ft = (fric / (dt_norm * w_sum)) * d_t
                                        if wi > 0.0:
                                            x[i] += wi * ft
                                        if wj > 0.0:
                                            x[j] -= wj * ft
                                    n_contacts += 1
        return n_contacts

    def min_nonadjacent_clearance(self) -> float:
        """Compute exact minimum Euclidean distance between all non-adjacent cloth vertex pairs in O(V) expected time.

        Uses an exact 27-neighbor 3D spatial hash with adaptive cell-size doubling: any pair
        with Euclidean distance `<= h` is mathematically guaranteed to fall within the same or
        an adjacent 3x3x3 cell (`|cx_i - cx_j| <= 1`), guaranteeing 0.0 exact parity with O(V^2).
        """
        n_v = self.model.n_verts
        if n_v <= 1:
            return float("inf")
        pos = np.asarray(self.pos, dtype=np.float64)
        # Estimate initial cell size h from cloth thickness & bounding-box density
        span = float(np.max(np.ptp(pos, axis=0)))
        if span <= 0.0:
            # All vertices coincident -> check if any non-adjacent pair exists
            for i in range(n_v):
                if len(self._adj[i]) < n_v - 1:
                    return 0.0
            return float("inf")
        h = max(2.0 * float(self.model.material.thickness), span / max(1.0, float(n_v) ** (1.0 / 3.0)), 1e-6)
        adj = self._adj
        px, py, pz = pos[:, 0].tolist(), pos[:, 1].tolist(), pos[:, 2].tolist()

        while True:
            inv_h = 1.0 / h
            cells: dict[tuple[int, int, int], list[int]] = {}
            c_coords: list[tuple[int, int, int]] = []
            for i in range(n_v):
                key = (int(math.floor(px[i] * inv_h)), int(math.floor(py[i] * inv_h)), int(math.floor(pz[i] * inv_h)))
                c_coords.append(key)
                lst = cells.get(key)
                if lst is None:
                    cells[key] = [i]
                else:
                    lst.append(i)

            min_d2 = float("inf")
            for i in range(n_v):
                cx, cy, cz = c_coords[i]
                xi, yi, zi = px[i], py[i], pz[i]
                adj_i = adj[i]
                for dx in (-1, 0, 1):
                    nx = cx + dx
                    for dy in (-1, 0, 1):
                        ny = cy + dy
                        for dz in (-1, 0, 1):
                            bucket = cells.get((nx, ny, cz + dz))
                            if bucket is None:
                                continue
                            for j in bucket:
                                if j <= i or j in adj_i:
                                    continue
                                ddx = px[j] - xi
                                ddy = py[j] - yi
                                ddz = pz[j] - zi
                                d2 = ddx * ddx + ddy * ddy + ddz * ddz
                                if d2 < min_d2:
                                    min_d2 = d2

            # Mathematical exactness certificate: if min_d <= h, no missed pair outside 3x3x3 can be smaller!
            if min_d2 <= h * h:
                return math.sqrt(min_d2)
            if h >= span * 2.0:
                return math.sqrt(min_d2) if math.isfinite(min_d2) else float("inf")
            h *= 2.0

    def step(
        self,
        dt: float = 0.01,
        *,
        substeps: int = 5,
        iters: int = 6,
        primitives: list[RigidPrimitive] | None = None,
        update_dynamic_primitives: bool = True,
    ) -> dict[int, np.ndarray]:
        """Advance cloth by `dt`, returning `{primitive_idx: wrench_6d}` applied ON each rigid primitive."""
        mat = self.model.material
        dt_sub = float(dt) / float(max(1, substeps))
        alpha_e = mat.compliance_stretch / (dt_sub * dt_sub)
        alpha_b = mat.compliance_bend / (dt_sub * dt_sub)
        gamma = float(mat.rayleigh_damping) / dt_sub

        prims = primitives if primitives is not None else []
        accum_impulse_6d = [np.zeros(6, dtype=np.float64) for _ in prims]
        free_mask = self._inv_mass > 0.0
        n_verts = self.model.n_verts

        for _ in range(max(1, substeps)):
            x_prev = self.pos.copy()
            f_aero = self._compute_aero_forces(self.pos, self.vel)
            if np.any(free_mask):
                acc = self.gravity[None, :] + f_aero[free_mask] * self._inv_mass[free_mask, None]
                self.vel[free_mask] += dt_sub * acc
                self.pos[free_mask] = x_prev[free_mask] + dt_sub * self.vel[free_mask]

            # Sync kinematic rigid attachments if present
            for v_idx, body_idx, local_off in self.model.rigid_attachments:
                if 0 <= body_idx < len(prims):
                    p = prims[body_idx]
                    rot = _quat_to_rotmat(p.quat)
                    self.pos[v_idx] = p.pos + rot @ np.asarray(local_off, dtype=np.float64)
                    self.vel[v_idx] = p.vel + np.cross(p.angvel, rot @ np.asarray(local_off, dtype=np.float64))

            prim_pos_prev = [p.pos.copy() for p in prims]
            prim_pos_pred: list[np.ndarray] = []
            for p in prims:
                if update_dynamic_primitives and p.inv_mass > 0.0:
                    p.vel = p.vel + dt_sub * self.gravity
                    prim_pos_pred.append(p.pos + dt_sub * p.vel)
                else:
                    prim_pos_pred.append(p.pos.copy())

            lam_e = np.zeros((self.model.n_edges,), dtype=np.float64)
            lam_b = np.zeros((self.model.n_bends,), dtype=np.float64)

            n_iters = max(1, iters)
            half_t = 0.5 * float(mat.thickness)
            for it in range(n_iters):
                # Graph-colored stretch constraints
                for c in range(self.model.n_edge_colors):
                    s = int(self.model.edge_color_offsets[c])
                    e = int(self.model.edge_color_offsets[c + 1])
                    for idx in range(s, e):
                        self._solve_stretch_edge(
                            int(self.model.edge_color_ids[idx]),
                            self.pos,
                            x_prev,
                            lam_e,
                            dt_sub,
                            alpha_e,
                            gamma,
                        )
                # Graph-colored dihedral bending constraints
                for c in range(self.model.n_bend_colors):
                    s = int(self.model.bend_color_offsets[c])
                    e = int(self.model.bend_color_offsets[c + 1])
                    for idx in range(s, e):
                        self._solve_dihedral_bend(
                            int(self.model.bend_color_ids[idx]),
                            self.pos,
                            lam_b,
                            alpha_b,
                        )

                is_last = (it + 1 == n_iters)
                # Spatial-hash cloth-cloth thickness self-collision (final iter of substep)
                if is_last and self.enable_self_collision:
                    self._resolve_self_collision(self.pos, x_prev)

                # Interleaved floor contact + Stribeck friction
                if self.floor_z is not None:
                    fz = float(self.floor_z) + half_t
                    for vi in range(n_verts):
                        if not free_mask[vi]:
                            continue
                        pen = fz - float(self.pos[vi, 2])
                        if pen > 0.0:
                            self.pos[vi, 2] = fz
                            dx_t = self.pos[vi, :2] - x_prev[vi, :2]
                            dist_t = float(np.linalg.norm(dx_t))
                            if dist_t > 1e-12:
                                mu_eff = _stribeck_mu(mat.mu_k, mat.mu_s, mat.stribeck_vs, dist_t / dt_sub)
                                corr = min(dist_t, mu_eff * pen)
                                self.pos[vi, :2] -= (corr / dist_t) * dx_t

                # Interleaved rigid-primitive contact (static every iter, dynamic on final iter)
                for bi, p in enumerate(prims):
                    w_rb_lin = p.inv_mass
                    if (not is_last) and w_rb_lin > 0.0:
                        continue
                    inv_i_w = p.world_inv_inertia()
                    p_prev = prim_pos_prev[bi]
                    p_pred = prim_pos_pred[bi]
                    mu_k = min(mat.mu_k, p.mu_k)
                    mu_s = min(mat.mu_s, p.mu_s)
                    v_s = max(mat.stribeck_vs, p.stribeck_vs)

                    for vi in range(n_verts):
                        w_v = float(self._inv_mass[vi])
                        if w_v <= 0.0:
                            continue
                        phi, n = p.signed_distance_and_normal(self.pos[vi], pos_override=p_pred)
                        pen = half_t - phi
                        if pen <= 0.0:
                            continue
                        r_arm = x_prev[vi] - p_prev
                        rxn = np.cross(r_arm, n)
                        w_rb_n = w_rb_lin + float(rxn @ (inv_i_w @ rxn))
                        denom_n = w_v + w_rb_n
                        if denom_n <= 1e-24:
                            continue
                        lam_n = pen / denom_n
                        j_n = (lam_n / dt_sub) * n

                        v_v_curr = (self.pos[vi] - x_prev[vi]) / dt_sub
                        v_rb_c = p.vel + np.cross(p.angvel, r_arm)
                        v_rel = v_v_curr - v_rb_c
                        v_t = v_rel - float(np.dot(v_rel, n)) * n
                        v_t_norm = float(np.linalg.norm(v_t))
                        j_t = np.zeros(3, dtype=np.float64)
                        if v_t_norm > 1e-12:
                            t_hat = v_t / v_t_norm
                            rxt = np.cross(r_arm, t_hat)
                            w_rb_t = w_rb_lin + float(rxt @ (inv_i_w @ rxt))
                            mu_eff = _stribeck_mu(mu_k, mu_s, v_s, v_t_norm)
                            lam_t = min((v_t_norm * dt_sub) / max(w_v + w_rb_t, 1e-24), mu_eff * lam_n)
                            j_t = -(lam_t / dt_sub) * t_hat

                        j_on_cloth = j_n + j_t
                        j_on_rigid = -j_on_cloth
                        tau_on_rigid = np.cross(r_arm, j_on_rigid)

                        self.pos[vi] += w_v * dt_sub * j_on_cloth
                        accum_impulse_6d[bi][:3] += j_on_rigid
                        accum_impulse_6d[bi][3:] += tau_on_rigid

                        if update_dynamic_primitives and w_rb_lin > 0.0:
                            p.vel = p.vel + w_rb_lin * j_on_rigid
                            p.angvel = p.angvel + inv_i_w @ tau_on_rigid
                            p_pred = p_prev + dt_sub * p.vel

            if np.any(free_mask):
                self.vel[free_mask] = (self.pos[free_mask] - x_prev[free_mask]) / dt_sub
            for bi, p in enumerate(prims):
                if update_dynamic_primitives and p.inv_mass > 0.0:
                    p.pos = prim_pos_prev[bi] + dt_sub * p.vel
                    p.quat = _integrate_quat(p.quat, p.angvel, dt_sub)

        return {bi: accum_impulse_6d[bi] / float(dt) for bi in range(len(prims))}
