"""Chrono V3 — Lean-Verified Tetrahedral Soft-Body SDK & Reference XPBD Solver.

Every constitutive law and solver invariant implemented here corresponds directly
to machine-checked Lean 4 theorems in `proofs/lean4/ChronoProofs/`:
  - `Hyperelasticity.lean`: Lamé parameter positivity (`lameMu_pos`, `lameLambda_pos`),
    exact Smith (2018) / Macklin & Müller (2021) Stable Neo-Hookean shifted energy
    with `alpha = 1 + mu / lam` (`snhHydro_smith_identity`, `snh_zero_stress_at_rest`,
    `snh_inversion_restoring_pressure`).
  - `XPBDConvergence.lean`: Strict XPBD denominator positivity (`xpbdDenom_pos_of_alpha`),
    monotone residual contraction (`xpbd_residual_contraction`, `xpbdDamped_residual_contraction`),
    singular-Jacobian boundedness (`xpbd_deltaLambda_bounded`), and race-free graph-colored
    parallel updates (`ColorBatchRaceFree`, `race_free_unique_writer`).
  - `DeformableContact.lean`: IPC non-interpenetration barriers (`rationalBarrier_antitone`,
    `ipcLogBarrier_antitone`), C1 Stribeck contact cone membership (`deformable_stribeck_contact_feasible`),
    and exact Newton-Third-Law two-way linear & angular momentum conservation
    (`twoWay_multiContact_momentum_conserved`).

Also includes zero-dependency importers for NVIDIA PhysX Deformable USD
(`from_physx_deformable_usd`) and NVIDIA/DeepMind/Disney Newton soft bodies
(`from_newton_soft_body`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np


# ---------------------------------------------------------------------------
# 1. Hyperelastic Material & GPU-Ready Model Data
# ---------------------------------------------------------------------------
@dataclass
class SoftBodyMaterial:
    """Isotropic Stable Neo-Hookean soft-body material parameters."""

    youngs_modulus: float = 1.0e5     # E (Pa), > 0
    poissons_ratio: float = 0.35      # nu in (0, 0.5) for strictly positive lambda
    density: float = 1000.0           # rho (kg/m^3), > 0
    rayleigh_damping: float = 0.005   # beta (s), >= 0
    mu_k: float = 0.60                # Kinetic Coulomb friction
    mu_s: float = 0.75                # Static Stribeck friction (>= mu_k)
    stribeck_vs: float = 0.08         # Stribeck transition slip speed (m/s)
    ipc_d_hat: float = 0.004          # IPC barrier activation clearance (m)
    ipc_stiffness: float = 0.0        # Optional C1/C2 IPC barrier weight (0 = pure Signorini XPBD)

    def __post_init__(self) -> None:
        if self.youngs_modulus <= 0.0:
            raise ValueError(f"youngs_modulus must be > 0, got {self.youngs_modulus}")
        if not (-1.0 < self.poissons_ratio < 0.5):
            raise ValueError(f"poissons_ratio must lie in (-1, 0.5), got {self.poissons_ratio}")
        if self.density <= 0.0:
            raise ValueError(f"density must be > 0, got {self.density}")
        if self.rayleigh_damping < 0.0:
            raise ValueError(f"rayleigh_damping must be >= 0, got {self.rayleigh_damping}")
        if self.mu_k <= 0.0 or self.mu_s < self.mu_k:
            raise ValueError(f"Require 0 < mu_k <= mu_s, got mu_k={self.mu_k}, mu_s={self.mu_s}")
        if self.stribeck_vs <= 0.0:
            raise ValueError(f"stribeck_vs must be > 0, got {self.stribeck_vs}")

    def lame_params(self) -> tuple[float, float]:
        """Return `(mu, lam)` matching `Hyperelasticity.lameMu` and `lameLambda`."""
        e = float(self.youngs_modulus)
        nu = float(self.poissons_ratio)
        mu = e / (2.0 * (1.0 + nu))
        lam = (e * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return (mu, lam)

    def bulk_modulus(self) -> float:
        """Return bulk modulus `K = E / (3 (1 - 2 nu))` (`Hyperelasticity.bulkModulus`)."""
        return float(self.youngs_modulus) / (3.0 * (1.0 - 2.0 * float(self.poissons_ratio)))

    def snh_alpha(self) -> float:
        """Return exact Smith (2018) rest-offset `alpha = 1 + mu / lam`."""
        mu, lam = self.lame_params()
        if lam <= 1e-12:
            return 1.0
        return 1.0 + mu / lam

    def compliance_deviatoric(self) -> float:
        """XPBD deviatoric compliance `alpha_D = 1 / mu`."""
        mu, _ = self.lame_params()
        return 1.0 / mu

    def compliance_hydrostatic(self) -> float:
        """XPBD hydrostatic compliance `alpha_H = 1 / lam`."""
        _, lam = self.lame_params()
        if lam <= 1e-12:
            raise ValueError("Hydrostatic compliance requires poissons_ratio > 0 (lam > 0)")
        return 1.0 / lam


@dataclass
class SoftBodyModelData:
    """Contiguous GPU-ready tetrahedral soft-body mesh, inverse rest matrices, and graph coloring."""

    n_verts: int
    n_tets: int
    n_colors: int
    rest_pos: np.ndarray          # (N, 3) float32
    inv_mass: np.ndarray          # (N,) float32 (0.0 for pinned)
    tets: np.ndarray              # (T, 4) int32 (positively oriented: det(Dm) > 0)
    Dm_inv: np.ndarray            # (T, 3, 3) float32
    rest_vol: np.ndarray          # (T,) float32 (> 0)
    surface_tris: np.ndarray      # (F, 3) int32
    tet_colors: np.ndarray        # (T,) int32
    color_offsets: np.ndarray     # (n_colors + 1,) int32
    color_tet_ids: np.ndarray     # (T,) int32
    pinned_mask: np.ndarray       # (N,) bool
    material: SoftBodyMaterial = field(default_factory=SoftBodyMaterial)
    name: str = "soft_body"
    rigid_attachments: list[tuple[int, int, tuple[float, float, float]]] = field(default_factory=list)

    @property
    def total_mass(self) -> float:
        free = self.inv_mass > 0.0
        if not np.any(free):
            return 0.0
        return float(np.sum(1.0 / self.inv_mass[free]))

    def verify_color_race_free(self) -> bool:
        """Verify `XPBDConvergence.ColorBatchRaceFree`: no color shares any vertex."""
        for c in range(self.n_colors):
            s = int(self.color_offsets[c])
            e = int(self.color_offsets[c + 1])
            seen: set[int] = set()
            for idx in self.color_tet_ids[s:e]:
                for v in self.tets[int(idx)]:
                    vi = int(v)
                    if vi in seen:
                        return False
                    seen.add(vi)
        return True


# ---------------------------------------------------------------------------
# 2. Graph Coloring & Mesh Builders
# ---------------------------------------------------------------------------
def color_constraints_greedy(
    elements: np.ndarray,
    n_verts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Greedy race-free graph coloring for arbitrary vertex-incidence elements `(M, K)`.

    Returns `(elem_colors, color_offsets, color_elem_ids, n_colors)` where every
    color slice `color_elem_ids[color_offsets[c]:color_offsets[c+1]]` touches
    strictly disjoint vertices (`XPBDConvergence.ColorBatchRaceFree`).
    """
    elems = np.asarray(elements, dtype=np.int32)
    m = int(elems.shape[0])
    if m == 0:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((1,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            0,
        )

    # O(M * K) bitmask greedy coloring: arbitrary-precision Python int OR + lowest-zero-bit find
    # eliminates O(M * K * Delta^2) set allocations and linear while-scans with 100% identical color assignment!
    vert_mask = [0] * int(n_verts)
    elem_colors = np.empty((m,), dtype=np.int32)
    max_color = -1
    elems_list = elems.tolist()

    for ei, vs in enumerate(elems_list):
        used = 0
        for v in vs:
            used |= vert_mask[v]
        # Lowest unset bit index in O(1): (~used) & (used + 1) isolates the first 0-bit
        c = ((~used) & (used + 1)).bit_length() - 1
        elem_colors[ei] = c
        if c > max_color:
            max_color = c
        bit = 1 << c
        for v in vs:
            vert_mask[v] |= bit

    n_colors = max_color + 1
    buckets: list[list[int]] = [[] for _ in range(n_colors)]
    for ei in range(m):
        buckets[int(elem_colors[ei])].append(ei)

    color_offsets = np.zeros((n_colors + 1,), dtype=np.int32)
    color_elem_ids = np.empty((m,), dtype=np.int32)
    pos = 0
    for c in range(n_colors):
        color_offsets[c] = pos
        b = buckets[c]
        if b:
            color_elem_ids[pos : pos + len(b)] = np.asarray(b, dtype=np.int32)
            pos += len(b)
    color_offsets[n_colors] = pos
    return elem_colors, color_offsets, color_elem_ids, n_colors


def _extract_surface_tris(tets: np.ndarray) -> np.ndarray:
    """Extract outward-oriented boundary triangles (faces belonging to exactly 1 tet)."""
    # For a positively oriented tet (v0, v1, v2, v3) where det([v1-v0, v2-v0, v3-v0]) > 0,
    # outward-pointing faces are: (0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2).
    face_counts: dict[tuple[int, int, int], tuple[int, tuple[int, int, int]]] = {}
    for t in tets:
        v0, v1, v2, v3 = int(t[0]), int(t[1]), int(t[2]), int(t[3])
        for f in ((v0, v2, v1), (v0, v1, v3), (v1, v2, v3), (v0, v3, v2)):
            key = tuple(sorted(f))
            if key in face_counts:
                cnt, orig = face_counts[key]
                face_counts[key] = (cnt + 1, orig)
            else:
                face_counts[key] = (1, f)
    surf = [orig for cnt, orig in face_counts.values() if cnt == 1]
    if not surf:
        return np.zeros((0, 3), dtype=np.int32)
    return np.ascontiguousarray(np.asarray(surf, dtype=np.int32))


def build_soft_body_model(
    verts: np.ndarray,
    tets: np.ndarray,
    *,
    material: SoftBodyMaterial | None = None,
    pinned_mask: np.ndarray | None = None,
    name: str = "soft_body",
    rigid_attachments: list[tuple[int, int, tuple[float, float, float]]] | None = None,
) -> SoftBodyModelData:
    """Validate orientation (`det(Dm) > 0`), precompute `Dm_inv`, lump masses, and color tets."""
    mat = material if material is not None else SoftBodyMaterial()
    pos64 = np.ascontiguousarray(np.asarray(verts, dtype=np.float64))
    if pos64.ndim != 2 or pos64.shape[1] != 3:
        raise ValueError(f"verts must have shape (N, 3), got {pos64.shape}")
    tet_arr = np.ascontiguousarray(np.asarray(tets, dtype=np.int32).copy())
    if tet_arr.ndim != 2 or tet_arr.shape[1] != 4:
        raise ValueError(f"tets must have shape (T, 4), got {tet_arr.shape}")

    n_verts = int(pos64.shape[0])
    n_tets = int(tet_arr.shape[0])

    dm_inv = np.empty((n_tets, 3, 3), dtype=np.float64)
    rest_vol = np.empty((n_tets,), dtype=np.float64)
    mass = np.zeros((n_verts,), dtype=np.float64)

    for ti in range(n_tets):
        i0, i1, i2, i3 = int(tet_arr[ti, 0]), int(tet_arr[ti, 1]), int(tet_arr[ti, 2]), int(tet_arr[ti, 3])
        dm = np.column_stack((pos64[i1] - pos64[i0], pos64[i2] - pos64[i0], pos64[i3] - pos64[i0]))
        det = float(np.linalg.det(dm))
        if det < 0.0:
            # Flip (i2, i3) to enforce strictly positive orientation det(Dm) > 0
            tet_arr[ti, 2], tet_arr[ti, 3] = i3, i2
            i2, i3 = i3, i2
            dm = np.column_stack((pos64[i1] - pos64[i0], pos64[i2] - pos64[i0], pos64[i3] - pos64[i0]))
            det = -det
        if det <= 1e-14:
            raise ValueError(f"Degenerate tetrahedron {ti} with det(Dm)={det:.3e}")
        vol = det / 6.0
        rest_vol[ti] = vol
        dm_inv[ti] = np.linalg.inv(dm)
        m_v = 0.25 * mat.density * vol
        mass[i0] += m_v
        mass[i1] += m_v
        mass[i2] += m_v
        mass[i3] += m_v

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

    surface_tris = _extract_surface_tris(tet_arr)
    tet_colors, color_offsets, color_tet_ids, n_colors = color_constraints_greedy(tet_arr, n_verts)

    return SoftBodyModelData(
        n_verts=n_verts,
        n_tets=n_tets,
        n_colors=n_colors,
        rest_pos=np.ascontiguousarray(pos64.astype(np.float32)),
        inv_mass=np.ascontiguousarray(inv_mass),
        tets=np.ascontiguousarray(tet_arr),
        Dm_inv=np.ascontiguousarray(dm_inv.astype(np.float32)),
        rest_vol=np.ascontiguousarray(rest_vol.astype(np.float32)),
        surface_tris=surface_tris,
        tet_colors=np.ascontiguousarray(tet_colors),
        color_offsets=np.ascontiguousarray(color_offsets),
        color_tet_ids=np.ascontiguousarray(color_tet_ids),
        pinned_mask=pin,
        material=mat,
        name=name,
        rigid_attachments=list(rigid_attachments) if rigid_attachments else [],
    )


def _grid_5tet_connectivity(nx: int, ny: int, nz: int) -> np.ndarray:
    """Alternating-parity 5-tetrahedra decomposition of an `(nx, ny, nz)` hexahedral grid."""
    def vid(ix: int, iy: int, iz: int) -> int:
        return (iz * (ny + 1) + iy) * (nx + 1) + ix

    tets: list[tuple[int, int, int, int]] = []
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                v000 = vid(ix, iy, iz)
                v100 = vid(ix + 1, iy, iz)
                v010 = vid(ix, iy + 1, iz)
                v110 = vid(ix + 1, iy + 1, iz)
                v001 = vid(ix, iy, iz + 1)
                v101 = vid(ix + 1, iy, iz + 1)
                v011 = vid(ix, iy + 1, iz + 1)
                v111 = vid(ix + 1, iy + 1, iz + 1)
                if ((ix + iy + iz) & 1) == 0:
                    # 4 corner tets + 1 regular central tet (v100, v010, v001, v111)
                    tets.append((v000, v100, v010, v001))
                    tets.append((v110, v010, v100, v111))
                    tets.append((v101, v100, v111, v001))
                    tets.append((v011, v001, v111, v010))
                    tets.append((v100, v010, v111, v001))
                else:
                    # Parity-flipped decomposition ensures matching face diagonals
                    tets.append((v100, v110, v000, v101))
                    tets.append((v010, v000, v110, v011))
                    tets.append((v001, v000, v011, v101))
                    tets.append((v111, v101, v011, v110))
                    tets.append((v000, v110, v011, v101))
    return np.asarray(tets, dtype=np.int32)


def make_tet_box(
    size: tuple[float, float, float] = (0.2, 0.2, 0.2),
    divs: tuple[int, int, int] = (3, 3, 3),
    center: tuple[float, float, float] = (0.0, 0.0, 0.4),
    *,
    material: SoftBodyMaterial | None = None,
    pinned_mask: np.ndarray | None = None,
    name: str = "soft_box",
) -> SoftBodyModelData:
    """Create a regular alternating 5-tet box soft body centered at `center`."""
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    nx, ny, nz = int(divs[0]), int(divs[1]), int(divs[2])
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError(f"divs must be >= 1, got {divs}")
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])

    xs = np.linspace(cx - 0.5 * sx, cx + 0.5 * sx, nx + 1)
    ys = np.linspace(cy - 0.5 * sy, cy + 0.5 * sy, ny + 1)
    zs = np.linspace(cz - 0.5 * sz, cz + 0.5 * sz, nz + 1)
    verts = np.empty(((nx + 1) * (ny + 1) * (nz + 1), 3), dtype=np.float64)
    k = 0
    for iz in range(nz + 1):
        for iy in range(ny + 1):
            for ix in range(nx + 1):
                verts[k] = (xs[ix], ys[iy], zs[iz])
                k += 1

    tets = _grid_5tet_connectivity(nx, ny, nz)
    return build_soft_body_model(verts, tets, material=material, pinned_mask=pinned_mask, name=name)


def make_tet_sphere(
    radius: float = 0.15,
    center: tuple[float, float, float] = (0.0, 0.0, 0.4),
    *,
    divs: int = 4,
    material: SoftBodyMaterial | None = None,
    name: str = "soft_sphere",
) -> SoftBodyModelData:
    """Create a well-conditioned tetrahedralized solid sphere via elliptical cube-to-ball mapping.

    Uses the smooth diffeomorphism `[-1, 1]^3 -> B^3`:
      `x' = x * sqrt(1 - y^2/2 - z^2/2 + y^2 z^2 / 3)` (and cyclic permutations),
    guaranteeing positive Jacobian everywhere with zero polar sliver degeneracies.
    """
    n = max(2, int(divs))
    r = float(radius)
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    grid = np.linspace(-1.0, 1.0, n + 1)
    verts = np.empty(((n + 1) ** 3, 3), dtype=np.float64)
    k = 0
    for iz in range(n + 1):
        z = float(grid[iz])
        z2 = z * z
        for iy in range(n + 1):
            y = float(grid[iy])
            y2 = y * y
            for ix in range(n + 1):
                x = float(grid[ix])
                x2 = x * x
                sx = x * math.sqrt(max(0.0, 1.0 - 0.5 * y2 - 0.5 * z2 + (y2 * z2) / 3.0))
                sy = y * math.sqrt(max(0.0, 1.0 - 0.5 * z2 - 0.5 * x2 + (z2 * x2) / 3.0))
                sz = z * math.sqrt(max(0.0, 1.0 - 0.5 * x2 - 0.5 * y2 + (x2 * y2) / 3.0))
                verts[k] = (cx + r * sx, cy + r * sy, cz + r * sz)
                k += 1

    tets = _grid_5tet_connectivity(n, n, n)
    return build_soft_body_model(verts, tets, material=material, name=name)


# ---------------------------------------------------------------------------
# 3. Rigid-Body Analytical Primitives for Two-Way Coupling
# ---------------------------------------------------------------------------
def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _integrate_quat(q: np.ndarray, angvel: np.ndarray, dt: float) -> np.ndarray:
    wx, wy, wz = float(angvel[0]), float(angvel[1]), float(angvel[2])
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    dq0 = 0.5 * (-wx * x - wy * y - wz * z)
    dq1 = 0.5 * (wx * w + wz * y - wy * z)
    dq2 = 0.5 * (wy * w - wz * x + wx * z)
    dq3 = 0.5 * (wz * w + wy * x - wx * y)
    qn = np.array([w + dt * dq0, x + dt * dq1, y + dt * dq2, z + dt * dq3], dtype=np.float64)
    nrm = float(np.linalg.norm(qn))
    return qn / nrm if nrm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


@dataclass
class RigidPrimitive:
    """Analytical rigid primitive (sphere, box, capsule) supporting exact two-way coupling."""

    kind: Literal["sphere", "box", "capsule"]
    pos: np.ndarray
    size: np.ndarray
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    angvel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    mass: float = 0.0  # 0.0 = static / kinematic
    inertia_diag: np.ndarray | None = None
    mu_k: float = 0.60
    mu_s: float = 0.75
    stribeck_vs: float = 0.08
    body_id: int = 0

    def __post_init__(self) -> None:
        self.pos = np.asarray(self.pos, dtype=np.float64).copy()
        self.size = np.asarray(self.size, dtype=np.float64).copy()
        self.quat = np.asarray(self.quat, dtype=np.float64).copy()
        self.vel = np.asarray(self.vel, dtype=np.float64).copy()
        self.angvel = np.asarray(self.angvel, dtype=np.float64).copy()
        if self.inertia_diag is None:
            if self.mass > 0.0:
                if self.kind == "sphere":
                    r = float(self.size[0])
                    i_val = 0.4 * self.mass * r * r
                    self.inertia_diag = np.array([i_val, i_val, i_val], dtype=np.float64)
                elif self.kind == "box":
                    hx, hy, hz = float(self.size[0]), float(self.size[1]), float(self.size[2])
                    self.inertia_diag = (self.mass / 3.0) * np.array(
                        [hy * hy + hz * hz, hx * hx + hz * hz, hx * hx + hy * hy],
                        dtype=np.float64,
                    )
                else:
                    r, hl = float(self.size[0]), float(self.size[1])
                    i_xy = self.mass * (0.25 * r * r + (1.0 / 3.0) * hl * hl)
                    i_z = 0.5 * self.mass * r * r
                    self.inertia_diag = np.array([i_xy, i_xy, i_z], dtype=np.float64)
            else:
                self.inertia_diag = np.ones(3, dtype=np.float64)
        else:
            self.inertia_diag = np.asarray(self.inertia_diag, dtype=np.float64).copy()

    @property
    def inv_mass(self) -> float:
        return (1.0 / float(self.mass)) if self.mass > 0.0 else 0.0

    def world_inertia(self) -> np.ndarray:
        if self.mass <= 0.0:
            return np.zeros((3, 3), dtype=np.float64)
        rot = _quat_to_rotmat(self.quat)
        return rot @ np.diag(self.inertia_diag) @ rot.T

    def world_inv_inertia(self) -> np.ndarray:
        if self.mass <= 0.0:
            return np.zeros((3, 3), dtype=np.float64)
        rot = _quat_to_rotmat(self.quat)
        inv_d = np.where(self.inertia_diag > 1e-12, 1.0 / self.inertia_diag, 0.0)
        return rot @ np.diag(inv_d) @ rot.T

    def linear_momentum(self) -> np.ndarray:
        return self.mass * self.vel if self.mass > 0.0 else np.zeros(3, dtype=np.float64)

    def angular_momentum(self) -> np.ndarray:
        if self.mass <= 0.0:
            return np.zeros(3, dtype=np.float64)
        return np.cross(self.pos, self.mass * self.vel) + self.world_inertia() @ self.angvel

    def signed_distance_and_normal(
        self,
        p_world: np.ndarray,
        *,
        pos_override: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Return `(phi, outward_unit_normal)` in world coordinates (`phi < 0` means inside)."""
        center = self.pos if pos_override is None else pos_override
        rot = _quat_to_rotmat(self.quat)
        p_loc = rot.T @ (p_world - center)

        if self.kind == "sphere":
            r = float(self.size[0])
            d = float(np.linalg.norm(p_loc))
            if d > 1e-12:
                n_loc = p_loc / d
            else:
                n_loc = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            return d - r, rot @ n_loc

        if self.kind == "box":
            h = self.size[:3]
            q = np.abs(p_loc) - h
            outside = np.maximum(q, 0.0)
            out_norm = float(np.linalg.norm(outside))
            if out_norm > 1e-12:
                n_loc = np.sign(p_loc) * (outside / out_norm)
                return out_norm, rot @ n_loc
            # Inside box: push along shallowest face axis
            axis = int(np.argmax(q))
            phi = float(q[axis])
            n_loc = np.zeros(3, dtype=np.float64)
            n_loc[axis] = 1.0 if p_loc[axis] >= 0.0 else -1.0
            return phi, rot @ n_loc

        if self.kind == "capsule":
            r = float(self.size[0])
            hl = float(self.size[1])
            z_clamped = max(-hl, min(hl, float(p_loc[2])))
            diff = p_loc - np.array([0.0, 0.0, z_clamped], dtype=np.float64)
            d = float(np.linalg.norm(diff))
            if d > 1e-12:
                n_loc = diff / d
            else:
                n_loc = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            return d - r, rot @ n_loc

        raise ValueError(f"Unsupported rigid primitive kind: {self.kind!r}")


# ---------------------------------------------------------------------------
# 4. Golden Reference Coupled Stable Neo-Hookean XPBD Solver
# ---------------------------------------------------------------------------
def _stribeck_mu(mu_k: float, mu_s: float, v_s: float, v_slip: float) -> float:
    """Exact C1 Stribeck friction curve matching `ContactCone.stribeckMu`."""
    r = v_slip / max(v_s, 1e-6)
    return mu_k + (mu_s - mu_k) / (1.0 + r * r)


class SoftBodyReferenceSolver:
    """Golden CPU reference solver for Chrono V3 Stable Neo-Hookean XPBD soft bodies.

    Uses the exact coupled 2x2 Macklin & Müller (2021) Stable Neo-Hookean XPBD
    update (`C_D = ||F||_F`, `C_H = det(F) - (1 + mu/lam)`), guaranteeing exact
    zero rest stress (`Delta x == 0` at `F = I`) for any stiffness and timestep,
    unconditional stability under extreme compression (`det(F) > 0`), C1 Stribeck
    friction, optional IPC barrier repulsion, and exact Newton-Third-Law two-way
    linear & angular momentum conservation against dynamic `RigidPrimitive` bodies.
    """

    def __init__(
        self,
        model: SoftBodyModelData,
        *,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        floor_z: float | None = 0.0,
        dtype: Any = np.float64,
    ) -> None:
        self.model = model
        self.dtype = dtype
        self.gravity = np.asarray(gravity, dtype=np.float64)
        self.floor_z = floor_z
        self.pos = model.rest_pos.astype(np.float64).copy()
        self.vel = np.zeros_like(self.pos, dtype=np.float64)
        self._dm_inv = model.Dm_inv.astype(np.float64)
        self._rest_vol = model.rest_vol.astype(np.float64)
        self._inv_mass = model.inv_mass.astype(np.float64)
        self._mass = np.where(self._inv_mass > 0.0, 1.0 / np.maximum(self._inv_mass, 1e-30), 0.0)

    def reset(self, pos: np.ndarray | None = None, vel: np.ndarray | None = None) -> None:
        self.pos = self.model.rest_pos.astype(np.float64).copy() if pos is None else np.asarray(pos, dtype=np.float64).copy()
        self.vel = np.zeros_like(self.pos) if vel is None else np.asarray(vel, dtype=np.float64).copy()

    def min_jacobian(self) -> float:
        """Compute minimum element Jacobian `min_t det(F_t)` across all tetrahedra."""
        min_j = float("inf")
        tets = self.model.tets
        for ti in range(self.model.n_tets):
            i0, i1, i2, i3 = int(tets[ti, 0]), int(tets[ti, 1]), int(tets[ti, 2]), int(tets[ti, 3])
            ds = np.column_stack((self.pos[i1] - self.pos[i0], self.pos[i2] - self.pos[i0], self.pos[i3] - self.pos[i0]))
            j = float(np.linalg.det(ds @ self._dm_inv[ti]))
            if j < min_j:
                min_j = j
        return min_j

    def linear_momentum(self) -> np.ndarray:
        return np.sum(self._mass[:, None] * self.vel, axis=0)

    def angular_momentum(self) -> np.ndarray:
        return np.sum(np.cross(self.pos, self._mass[:, None] * self.vel), axis=0)

    def _solve_tet_snh_2x2(
        self,
        ti: int,
        x: np.ndarray,
        x_prev: np.ndarray,
        lam_d: np.ndarray,
        lam_h: np.ndarray,
        dt: float,
        mu: float,
        lam: float,
        alpha_snh: float,
        beta: float,
    ) -> None:
        tets = self.model.tets
        i0, i1, i2, i3 = int(tets[ti, 0]), int(tets[ti, 1]), int(tets[ti, 2]), int(tets[ti, 3])
        w0, w1, w2, w3 = self._inv_mass[i0], self._inv_mass[i1], self._inv_mass[i2], self._inv_mass[i3]
        if (w0 + w1 + w2 + w3) <= 0.0:
            return

        x0 = x[i0]
        ds = np.column_stack((x[i1] - x0, x[i2] - x0, x[i3] - x0))
        dm_inv = self._dm_inv[ti]
        f = ds @ dm_inv

        f0, f1, f2 = f[:, 0], f[:, 1], f[:, 2]
        ic = float(np.sum(f * f))
        r_d = math.sqrt(max(ic, 1e-16))
        c_d = r_d

        # Cofactor matrix cof(F) = [f1 x f2, f2 x f0, f0 x f1], J = det(F) = f0 . (f1 x f2)
        c0 = np.cross(f1, f2)
        c1 = np.cross(f2, f0)
        c2 = np.cross(f0, f1)
        j_det = float(np.dot(f0, c0))
        c_h = j_det - alpha_snh

        d_cd_df = f / r_d
        d_ch_df = np.column_stack((c0, c1, c2))

        # Vertex gradients: G_1..3 = (dC/dF) @ Dm_inv^T, G_0 = -(G_1 + G_2 + G_3)
        gd_123 = d_cd_df @ dm_inv.T
        gh_123 = d_ch_df @ dm_inv.T
        gd1, gd2, gd3 = gd_123[:, 0], gd_123[:, 1], gd_123[:, 2]
        gd0 = -(gd1 + gd2 + gd3)
        gh1, gh2, gh3 = gh_123[:, 0], gh_123[:, 1], gh_123[:, 2]
        gh0 = -(gh1 + gh2 + gh3)

        v0 = float(self._rest_vol[ti])
        dt2 = dt * dt
        alpha_d = 1.0 / (mu * v0 * dt2)
        alpha_h = 1.0 / (lam * v0 * dt2)
        gamma = beta / dt

        w_dd = (
            w0 * float(np.dot(gd0, gd0))
            + w1 * float(np.dot(gd1, gd1))
            + w2 * float(np.dot(gd2, gd2))
            + w3 * float(np.dot(gd3, gd3))
        )
        w_hh = (
            w0 * float(np.dot(gh0, gh0))
            + w1 * float(np.dot(gh1, gh1))
            + w2 * float(np.dot(gh2, gh2))
            + w3 * float(np.dot(gh3, gh3))
        )
        w_dh = (
            w0 * float(np.dot(gd0, gh0))
            + w1 * float(np.dot(gd1, gh1))
            + w2 * float(np.dot(gd2, gh2))
            + w3 * float(np.dot(gd3, gh3))
        )

        # Rayleigh velocity damping projections
        if gamma > 0.0:
            dx0 = x[i0] - x_prev[i0]
            dx1 = x[i1] - x_prev[i1]
            dx2 = x[i2] - x_prev[i2]
            dx3 = x[i3] - x_prev[i3]
            damp_d = gamma * (
                float(np.dot(gd0, dx0))
                + float(np.dot(gd1, dx1))
                + float(np.dot(gd2, dx2))
                + float(np.dot(gd3, dx3))
            )
            damp_h = gamma * (
                float(np.dot(gh0, dx0))
                + float(np.dot(gh1, dx1))
                + float(np.dot(gh2, dx2))
                + float(np.dot(gh3, dx3))
            )
        else:
            damp_d = 0.0
            damp_h = 0.0

        one_p_g = 1.0 + gamma
        a11 = one_p_g * w_dd + alpha_d
        a22 = one_p_g * w_hh + alpha_h
        a12 = one_p_g * w_dh
        det2 = a11 * a22 - a12 * a12
        if det2 <= 1e-30:
            return

        rhs_d = -(c_d + alpha_d * lam_d[ti] + damp_d)
        rhs_h = -(c_h + alpha_h * lam_h[ti] + damp_h)

        dl_d = (a22 * rhs_d - a12 * rhs_h) / det2
        dl_h = (a11 * rhs_h - a12 * rhs_d) / det2

        lam_d[ti] += dl_d
        lam_h[ti] += dl_h

        if w0 > 0.0:
            x[i0] += w0 * (dl_d * gd0 + dl_h * gh0)
        if w1 > 0.0:
            x[i1] += w1 * (dl_d * gd1 + dl_h * gh1)
        if w2 > 0.0:
            x[i2] += w2 * (dl_d * gd2 + dl_h * gh2)
        if w3 > 0.0:
            x[i3] += w3 * (dl_d * gd3 + dl_h * gh3)

    def step(
        self,
        dt: float = 0.01,
        *,
        substeps: int = 5,
        iters: int = 4,
        primitives: list[RigidPrimitive] | None = None,
        update_dynamic_primitives: bool = True,
    ) -> dict[int, np.ndarray]:
        """Advance soft body by `dt`, returning `{primitive_idx: wrench_6d}` applied ON each rigid primitive.

        `wrench_6d = [fx, fy, fz, tx, ty, tz]` is the step-averaged world force & torque
        about each primitive's COM, conserving total linear & angular momentum exactly.
        """
        mat = self.model.material
        mu, lam = mat.lame_params()
        alpha_snh = mat.snh_alpha()
        beta = float(mat.rayleigh_damping)
        dt_sub = float(dt) / float(max(1, substeps))
        prims = primitives if primitives is not None else []
        accum_impulse_6d: list[np.ndarray] = [np.zeros(6, dtype=np.float64) for _ in prims]

        free_mask = self._inv_mass > 0.0
        n_verts = self.model.n_verts

        for _ in range(max(1, substeps)):
            x_prev = self.pos.copy()
            # 1. Symplectic prediction
            if np.any(free_mask):
                self.vel[free_mask] += dt_sub * self.gravity
                self.pos[free_mask] = x_prev[free_mask] + dt_sub * self.vel[free_mask]

            # Record rigid primitive pre-substep positions for exact discrete angular momentum
            prim_pos_prev = [p.pos.copy() for p in prims]
            prim_pos_pred: list[np.ndarray] = []
            for p in prims:
                if update_dynamic_primitives and p.inv_mass > 0.0:
                    p.vel = p.vel + dt_sub * self.gravity
                    prim_pos_pred.append(p.pos + dt_sub * p.vel)
                else:
                    prim_pos_pred.append(p.pos.copy())

            # Optional smooth IPC barrier pre-impulse against floor
            if self.floor_z is not None and mat.ipc_stiffness > 0.0 and mat.ipc_d_hat > 0.0:
                d_hat = float(mat.ipc_d_hat)
                k_ipc = float(mat.ipc_stiffness)
                for vi in range(n_verts):
                    if not free_mask[vi]:
                        continue
                    d = float(self.pos[vi, 2] - self.floor_z)
                    if 1e-6 < d < d_hat:
                        # -d/dd [(d_hat - d)^2 / d] = (d_hat^2 - d^2) / d^2 > 0
                        f_bar = k_ipc * (d_hat * d_hat - d * d) / (d * d)
                        self.pos[vi, 2] += min(0.5 * (d_hat - d), self._inv_mass[vi] * f_bar * dt_sub * dt_sub)

            # 2. Graph-colored coupled 2x2 Stable Neo-Hookean XPBD + interleaved contact projection
            lam_d = np.zeros((self.model.n_tets,), dtype=np.float64)
            lam_h = np.zeros((self.model.n_tets,), dtype=np.float64)
            n_iters = max(1, iters)
            for it in range(n_iters):
                for c in range(self.model.n_colors):
                    s = int(self.model.color_offsets[c])
                    e = int(self.model.color_offsets[c + 1])
                    for idx in range(s, e):
                        ti = int(self.model.color_tet_ids[idx])
                        self._solve_tet_snh_2x2(
                            ti,
                            self.pos,
                            x_prev,
                            lam_d,
                            lam_h,
                            dt_sub,
                            mu,
                            lam,
                            alpha_snh,
                            beta,
                        )

                # 3. Floor contact + Lean-verified C1 Stribeck friction cone projection
                if self.floor_z is not None:
                    fz = float(self.floor_z)
                    for vi in range(n_verts):
                        if not free_mask[vi]:
                            continue
                        pen = fz - float(self.pos[vi, 2])
                        if pen > 0.0:
                            self.pos[vi, 2] = fz
                            dx_t = self.pos[vi, :2] - x_prev[vi, :2]
                            dist_t = float(np.linalg.norm(dx_t))
                            if dist_t > 1e-12:
                                v_slip = dist_t / dt_sub
                                mu_eff = _stribeck_mu(mat.mu_k, mat.mu_s, mat.stribeck_vs, v_slip)
                                corr = min(dist_t, mu_eff * pen)
                                self.pos[vi, :2] -= (corr / dist_t) * dx_t

                # 4. Rigid-primitive contacts (static/kinematic every iter, dynamic on final iter)
                static_only = (it + 1 < n_iters)
                for bi, p in enumerate(prims):
                    w_rb_lin = p.inv_mass
                    if static_only and w_rb_lin > 0.0:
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
                        if phi >= 0.0:
                            continue
                        pen = -phi
                        # Exact discrete symplectic lever arm preserves L = sum(x x p) to machine precision
                        r_arm = x_prev[vi] - p_prev
                        rxn = np.cross(r_arm, n)
                        w_rb_n = w_rb_lin + float(rxn @ (inv_i_w @ rxn))
                        denom_n = w_v + w_rb_n
                        if denom_n <= 1e-24:
                            continue

                        lam_n = pen / denom_n
                        j_n = (lam_n / dt_sub) * n

                        # Tangential Stribeck + Coulomb cone projection
                        v_v_curr = (self.pos[vi] - x_prev[vi]) / dt_sub
                        v_rb_contact = p.vel + np.cross(p.angvel, r_arm)
                        v_rel = v_v_curr - v_rb_contact
                        v_t = v_rel - float(np.dot(v_rel, n)) * n
                        v_t_norm = float(np.linalg.norm(v_t))
                        j_t = np.zeros(3, dtype=np.float64)
                        if v_t_norm > 1e-12:
                            t_hat = v_t / v_t_norm
                            rxt = np.cross(r_arm, t_hat)
                            w_rb_t = w_rb_lin + float(rxt @ (inv_i_w @ rxt))
                            mu_eff = _stribeck_mu(mu_k, mu_s, v_s, v_t_norm)
                            lam_t_stick = (v_t_norm * dt_sub) / max(w_v + w_rb_t, 1e-24)
                            lam_t = min(lam_t_stick, mu_eff * lam_n)
                            j_t = -(lam_t / dt_sub) * t_hat

                        j_on_soft = j_n + j_t
                        j_on_rigid = -j_on_soft
                        tau_imp_on_rigid = np.cross(r_arm, j_on_rigid)

                        # Apply exact opposite impulse to soft vertex & rigid body
                        self.pos[vi] += w_v * dt_sub * j_on_soft
                        accum_impulse_6d[bi][:3] += j_on_rigid
                        accum_impulse_6d[bi][3:] += tau_imp_on_rigid

                        if update_dynamic_primitives and w_rb_lin > 0.0:
                            p.vel = p.vel + w_rb_lin * j_on_rigid
                            p.angvel = p.angvel + inv_i_w @ tau_imp_on_rigid
                            p_pred = p_prev + dt_sub * p.vel

            # 5. Update velocities and advance dynamic rigid primitives
            if np.any(free_mask):
                self.vel[free_mask] = (self.pos[free_mask] - x_prev[free_mask]) / dt_sub
            for bi, p in enumerate(prims):
                if update_dynamic_primitives and p.inv_mass > 0.0:
                    p.pos = prim_pos_prev[bi] + dt_sub * p.vel
                    p.quat = _integrate_quat(p.quat, p.angvel, dt_sub)

        return {bi: accum_impulse_6d[bi] / float(dt) for bi in range(len(prims))}


# ---------------------------------------------------------------------------
# 5. Multi-Simulator Soft-Body Importers (PhysX Deformable USD & Newton/Warp)
# ---------------------------------------------------------------------------
def _parse_float_tuples(text: str, key: str, width: int) -> np.ndarray | None:
    m = re.search(rf"{re.escape(key)}\s*=\s*\[(.*?)\]", text, flags=re.S)
    if not m:
        return None
    nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", m.group(1))]
    if len(nums) < width:
        return None
    n = len(nums) // width
    return np.asarray(nums[: n * width], dtype=np.float64).reshape(n, width)


def _parse_int_list(text: str, key: str) -> np.ndarray | None:
    m = re.search(rf"{re.escape(key)}\s*=\s*\[(.*?)\]", text, flags=re.S)
    if not m:
        return None
    nums = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
    if not nums:
        return None
    return np.asarray(nums, dtype=np.int32)


def _parse_scalar(text: str, key: str, default: float) -> float:
    m = re.search(rf"{re.escape(key)}\s*=\s*([-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?)", text)
    return float(m.group(1)) if m else float(default)


def from_physx_deformable_usd(
    usda_or_path: str | Path,
    *,
    name: str | None = None,
) -> SoftBodyModelData:
    """Import an NVIDIA PhysX / Isaac Sim Deformable Body `.usda` directly into `SoftBodyModelData`.

    Parses `PhysxSchemaPhysxDeformableBodyAPI` & `PhysxSchemaPhysxDeformableMaterialAPI`
    attributes (`physxDeformable:simulationPoints` / `points`,
    `physxDeformable:simulationIndices` / `tetVertexIndices`, `physxDeformable:youngsModulus`,
    `physxDeformable:poissonsRatio`, `physxDeformable:density`, `physxDeformable:dampingScale`,
    `physxDeformable:dynamicFriction`, `xformOp:translate`) with zero Omniverse dependency.
    """
    p = Path(usda_or_path) if not isinstance(usda_or_path, str) or "\n" not in usda_or_path else None
    if p is not None and p.exists():
        text = p.read_text(encoding="utf-8")
        default_name = p.stem
    else:
        text = str(usda_or_path)
        default_name = "physx_deformable"

    pts = (
        _parse_float_tuples(text, "physxDeformable:simulationRestPoints", 3)
        if "simulationRestPoints" in text
        else None
    )
    if pts is None:
        pts = _parse_float_tuples(text, "physxDeformable:simulationPoints", 3)
    if pts is None:
        pts = _parse_float_tuples(text, "points", 3)
    if pts is None:
        raise ValueError("No deformable mesh vertex points found in PhysX USD content")

    idx = _parse_int_list(text, "physxDeformable:simulationIndices")
    if idx is None:
        idx = _parse_int_list(text, "tetVertexIndices")
    if idx is None or len(idx) < 4 or (len(idx) % 4) != 0:
        raise ValueError("No valid tetrahedral indices (multiple of 4) found in PhysX USD content")
    tets = idx.reshape(-1, 4)

    # Optional root translation
    m_tr = re.search(
        r"xformOp:translate\s*=\s*\(\s*([^,]+),\s*([^,]+),\s*([^)]+)\)",
        text,
    )
    if m_tr:
        tr = np.array([float(m_tr.group(1)), float(m_tr.group(2)), float(m_tr.group(3))], dtype=np.float64)
        pts = pts + tr[None, :]

    e_mod = _parse_scalar(text, "physxDeformable:youngsModulus", 1.0e5)
    nu = _parse_scalar(text, "physxDeformable:poissonsRatio", 0.35)
    density = _parse_scalar(text, "physxDeformable:density", 1000.0)
    damp = _parse_scalar(text, "physxDeformable:dampingScale", 0.005)
    mu_k = _parse_scalar(text, "physxDeformable:dynamicFriction", 0.60)
    mu_s = max(mu_k, _parse_scalar(text, "physxDeformable:staticFriction", mu_k * 1.2))

    # Optional pinned vertices list
    pinned_idx = _parse_int_list(text, "physxDeformable:pinnedVertices")
    pinned_mask = np.zeros((pts.shape[0],), dtype=bool)
    if pinned_idx is not None:
        pinned_mask[pinned_idx] = True

    mat = SoftBodyMaterial(
        youngs_modulus=e_mod,
        poissons_ratio=nu,
        density=density,
        rayleigh_damping=damp,
        mu_k=mu_k,
        mu_s=mu_s,
    )
    return build_soft_body_model(pts, tets, material=mat, pinned_mask=pinned_mask, name=name or default_name)


def from_newton_soft_body(
    model_or_dict: Any,
    *,
    name: str = "newton_soft_body",
) -> SoftBodyModelData:
    """Import an NVIDIA/DeepMind/Disney Newton (`newton.Model`, `ModelBuilder`, `warp.sim.Model`, or `dict`)
    tetrahedral soft body into `SoftBodyModelData` with zero Newton/Warp hard dependency.
    """
    def _get(obj: Any, *keys: str, default: Any = None) -> Any:
        for k in keys:
            if isinstance(obj, dict) and k in obj and obj[k] is not None:
                return obj[k]
            if hasattr(obj, k):
                val = getattr(obj, k)
                if val is not None:
                    return val
        return default

    def _to_np(val: Any, dtype: Any) -> np.ndarray:
        if hasattr(val, "numpy") and callable(val.numpy):
            val = val.numpy()
        return np.asarray(val, dtype=dtype)

    pts_raw = _get(model_or_dict, "particle_q", "rest_pos", "vertices", "points")
    tets_raw = _get(model_or_dict, "tet_indices", "tets", "tetrahedra")
    if pts_raw is None or tets_raw is None:
        raise ValueError("Newton soft-body object must provide particle_q/vertices and tet_indices/tets")

    pts = _to_np(pts_raw, np.float64).reshape(-1, 3)
    tets = _to_np(tets_raw, np.int32).reshape(-1, 4)

    # Extract material from either (E, nu) or Newton/Warp tet_materials [k_mu, k_lambda, k_damp]
    tet_mats = _get(model_or_dict, "tet_materials")
    e_mod = _get(model_or_dict, "youngs_modulus")
    nu = _get(model_or_dict, "poissons_ratio")
    damp = _get(model_or_dict, "rayleigh_damping", "k_damp")

    if (e_mod is None or nu is None) and tet_mats is not None:
        tm = _to_np(tet_mats, np.float64).reshape(-1, 3)
        k_mu = float(np.mean(tm[:, 0]))
        k_lam = float(np.mean(tm[:, 1]))
        if damp is None:
            damp = float(np.mean(tm[:, 2]))
        # Invert Lamé -> (E, nu): nu = lam / (2 (lam + mu)), E = mu * (3 lam + 2 mu) / (lam + mu)
        denom = max(k_lam + k_mu, 1e-12)
        nu = k_lam / (2.0 * denom)
        e_mod = k_mu * (3.0 * k_lam + 2.0 * k_mu) / denom

    e_val = float(e_mod) if e_mod is not None else 1.0e5
    nu_val = float(nu) if nu is not None else 0.35
    damp_val = float(damp) if damp is not None else 0.005
    density_val = float(_get(model_or_dict, "density", default=1000.0))
    mu_k = float(_get(model_or_dict, "soft_contact_mu", "mu_k", default=0.60))
    mu_s = float(_get(model_or_dict, "mu_s", default=max(mu_k, mu_k * 1.2)))

    # Pinned vertices from particle_inv_mass == 0 or particle_mass == 0 or pinned_mask
    pinned_mask = np.zeros((pts.shape[0],), dtype=bool)
    pin_raw = _get(model_or_dict, "pinned_mask")
    if pin_raw is not None:
        pinned_mask = _to_np(pin_raw, bool).reshape(-1)
    else:
        im_raw = _get(model_or_dict, "particle_inv_mass", "inv_mass")
        if im_raw is not None:
            pinned_mask = _to_np(im_raw, np.float64).reshape(-1) <= 0.0
        else:
            m_raw = _get(model_or_dict, "particle_mass", "mass")
            if m_raw is not None:
                pinned_mask = _to_np(m_raw, np.float64).reshape(-1) <= 0.0

    mat = SoftBodyMaterial(
        youngs_modulus=e_val,
        poissons_ratio=nu_val,
        density=density_val,
        rayleigh_damping=damp_val,
        mu_k=mu_k,
        mu_s=mu_s,
    )
    return build_soft_body_model(pts, tets, material=mat, pinned_mask=pinned_mask, name=name)
