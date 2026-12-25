"""Chrono V4 — Headless Batched GPU Render2Sim2Real Engine SDK (CUDA / ROCm / Apple Metal).

Provides zero-copy batched multi-camera RGB + Metric Depth + Semantic Segmentation rendering
tightly coupled with Chrono's V1/V2.1 rigid-body physics and V3 XPBD soft-body / cloth solvers:
  - `CameraSpec`: analytical pinhole optics (`look_at` matching Lean-4-verified `pinholeFocal`)
  - `VisualDRConfig`: domain-randomized sun/sky/ground lighting, exposure, floor checkerboard,
    and stereo-depth-style RGB / depth sensor noise
  - `GeomVisualSpec` & `pack_geoms_for_render`: unified packing from `GeomVisualSpec`,
    `RigidPrimitive`, generic pose arrays, and `ChronoModelData` articulated FK
  - `ChronoRendererGPU`: thin `ctypes` client around `chrono_physics_host` (`crender_*` C-ABI)
    with direct device-to-device V3 soft-body / cloth mesh sync (`crender_sync_mesh_from_soft`)
    and raw device pointer export (`get_device_ptrs`) for zero-copy PyTorch/JAX/DLPack interop
  - `render_cpu_reference`: vectorized NumPy analytical reference raycaster for CPU CI & parity
  - `extract_semantic_bboxes_2d` & `build_scene_graph_json`: VLM-ready 2D boxes & scene graphs
  - `ChronoRenderVecEnv`: high-level multimodal RL / VLA / Diffusion environment wrapper
"""

from __future__ import annotations

import ctypes
from ctypes import c_char_p, c_int, c_uint32, c_uint64, c_void_p
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np

from .autotune import resolve_gpu_module, shared_lib_path
from .model_extractor import ChronoModelData
from .soft_body import RigidPrimitive

_CAM_STRIDE = 16
_DR_STRIDE = 24
_GEOM_STRIDE = 20
_MESH_MAT_STRIDE = 8

GEOM_KIND_TO_ID: dict[str, int] = {
    "sphere": 0,
    "box": 1,
    "capsule": 2,
    "cylinder": 3,
}

MATERIAL_MODE_TO_ID: dict[str, int] = {
    "smooth": 0,
    "wood": 1,
    "marble": 2,
    "brushed_metal": 3,
    "fabric": 4,
}


def _resolve_material_mode(mode: str | int | float) -> int:
    if isinstance(mode, (int, np.integer, float, np.floating)):
        m = int(round(float(mode)))
        if m not in (0, 1, 2, 3, 4):
            raise ValueError(f"Unknown material_mode id {m}; expected 0..4")
        return m
    key = str(mode).strip().lower()
    if key not in MATERIAL_MODE_TO_ID:
        raise ValueError(f"Unknown material_mode '{mode}'; expected {list(MATERIAL_MODE_TO_ID)}")
    return MATERIAL_MODE_TO_ID[key]

# MuJoCo `mjtGeom` (model_extractor.py: 2=sphere, 3=capsule, 5=cylinder, 6=box) -> Chrono render kind
_MJ_GEOM_TYPE_TO_RENDER: dict[int, int] = {
    2: 0,
    6: 1,
    3: 2,
    5: 3,
}


def _ptr(arr: np.ndarray | None) -> c_void_p:
    if arr is None or arr.size == 0:
        return c_void_p(0)
    return c_void_p(arr.ctypes.data)


def _norm3(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        raise ValueError(f"Zero-length 3D vector cannot be normalized: {v}")
    return v / n


def _quat_normalize_batch(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(n > 1e-12, n, 1.0)
    out = np.where(n > 1e-12, q / safe, np.array([1.0, 0.0, 0.0, 0.0], dtype=q.dtype))
    return out


def _quat_mul_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def _quat_rot_vec_batch(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) `v` by unit quaternion(s) `q = [w, x, y, z]`."""
    qw = q[..., 0:1]
    qv = q[..., 1:4]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _quat_inv_rot_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) `v` by conjugate (inverse) of unit quaternion `q = [w, x, y, z]`."""
    q_conj = np.array([q[0], -q[1], -q[2], -q[3]], dtype=v.dtype)
    qw = q_conj[0]
    qv = q_conj[1:4]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _quat_rot_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qw = q[0]
    qv = q[1:4]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _axis_angle_to_quat(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Convert unit axis `(3,)` and batched angles `(B,)` to wxyz quaternions `(B, 4)`."""
    half = 0.5 * angle
    c = np.cos(half)
    s = np.sin(half)
    ax = np.asarray(axis, dtype=np.float64).reshape((3,))
    n = np.linalg.norm(ax)
    if n > 1e-12:
        ax = ax / n
    return np.stack([c, s * ax[0], s * ax[1], s * ax[2]], axis=-1)


# ---------------------------------------------------------------------------
# 1. Camera Specification (Analytical Pinhole Optics)
# ---------------------------------------------------------------------------

@dataclass
class CameraSpec:
    """Pinhole camera pose & intrinsics matching Chrono GPU `[pos, right, up, fwd, fx, fy, cx, cy]`."""

    pos: np.ndarray
    right: np.ndarray
    up: np.ndarray
    fwd: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 128
    height: int = 128

    def __post_init__(self) -> None:
        self.pos = np.asarray(self.pos, dtype=np.float32).reshape((3,))
        self.right = np.asarray(self.right, dtype=np.float32).reshape((3,))
        self.up = np.asarray(self.up, dtype=np.float32).reshape((3,))
        self.fwd = np.asarray(self.fwd, dtype=np.float32).reshape((3,))
        self.fx = float(self.fx)
        self.fy = float(self.fy)
        self.cx = float(self.cx)
        self.cy = float(self.cy)
        self.width = int(self.width)
        self.height = int(self.height)
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError(f"Focal lengths must be > 0, got fx={self.fx}, fy={self.fy}")

    @classmethod
    def look_at(
        cls,
        eye: Sequence[float] | np.ndarray,
        target: Sequence[float] | np.ndarray,
        up: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
        fov_y_deg: float = 60.0,
        width: int = 128,
        height: int = 128,
        aspect: float | None = None,
    ) -> CameraSpec:
        """Build a pinhole camera looking from `eye` toward `target`.

        Matches Chrono GPU pinhole ray equation:
          `d = normalize(fwd + ((u + 0.5 - cx) / fx) * right - ((v + 0.5 - cy) / fy) * up)`
        and Lean 4 `ChronoProofs.Render2Sim2Real.pinholeFocal`.
        """
        if not (0.0 < float(fov_y_deg) < 180.0):
            raise ValueError(f"fov_y_deg must lie in (0, 180), got {fov_y_deg}")
        if int(width) < 1 or int(height) < 1:
            raise ValueError(f"width and height must be >= 1, got {width}x{height}")

        eye_v = np.asarray(eye, dtype=np.float64).reshape((3,))
        tgt_v = np.asarray(target, dtype=np.float64).reshape((3,))
        up_v = np.asarray(up, dtype=np.float64).reshape((3,))

        fwd = _norm3(tgt_v - eye_v)
        right_raw = np.cross(fwd, up_v)
        if float(np.linalg.norm(right_raw)) < 1e-8:
            # Degenerate view parallel to `up`; pick orthogonal fallback axis
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(fwd, fallback))) > 0.9:
                fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            right_raw = np.cross(fwd, fallback)
        right = _norm3(right_raw)
        true_up = _norm3(np.cross(right, fwd))

        tan_half_fov = math.tan(math.radians(float(fov_y_deg)) * 0.5)
        fy = (0.5 * float(height)) / tan_half_fov
        fx = fy if aspect is None else (0.5 * float(width)) / (tan_half_fov * float(aspect))
        cx = 0.5 * float(width)
        cy = 0.5 * float(height)

        return cls(
            pos=eye_v.astype(np.float32),
            right=right.astype(np.float32),
            up=true_up.astype(np.float32),
            fwd=fwd.astype(np.float32),
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            width=int(width),
            height=int(height),
        )

    def to_array(self) -> np.ndarray:
        """Pack into contiguous float32 `[16]` matching GPU C-ABI."""
        arr = np.empty((_CAM_STRIDE,), dtype=np.float32)
        arr[0:3] = self.pos
        arr[3:6] = self.right
        arr[6:9] = self.up
        arr[9:12] = self.fwd
        arr[12] = np.float32(self.fx)
        arr[13] = np.float32(self.fy)
        arr[14] = np.float32(self.cx)
        arr[15] = np.float32(self.cy)
        return arr


def pack_cameras(cameras: CameraSpec | Sequence[CameraSpec] | Sequence[Sequence[CameraSpec]] | np.ndarray, B: int) -> np.ndarray:
    """Normalize camera spec(s) or arrays into contiguous float32 `[B, C, 16]`."""
    B = int(B)
    if isinstance(cameras, CameraSpec):
        arr = np.broadcast_to(cameras.to_array()[None, None, :], (B, 1, _CAM_STRIDE)).copy()
        return np.ascontiguousarray(arr, dtype=np.float32)
    if isinstance(cameras, np.ndarray):
        a = np.asarray(cameras, dtype=np.float32)
        if a.ndim == 1 and a.shape == (_CAM_STRIDE,):
            a = np.broadcast_to(a[None, None, :], (B, 1, _CAM_STRIDE)).copy()
        elif a.ndim == 2 and a.shape[1] == _CAM_STRIDE:
            a = np.broadcast_to(a[None, :, :], (B, a.shape[0], _CAM_STRIDE)).copy()
        elif a.ndim == 3 and a.shape[0] == B and a.shape[2] == _CAM_STRIDE:
            pass
        elif a.ndim == 3 and a.shape[0] == 1 and a.shape[2] == _CAM_STRIDE:
            a = np.broadcast_to(a, (B, a.shape[1], _CAM_STRIDE)).copy()
        else:
            raise ValueError(f"Expected camera array of shape ({B}, C, 16), (C, 16), or (16,), got {a.shape}")
        return np.ascontiguousarray(a, dtype=np.float32)
    if len(cameras) == 0:
        raise ValueError("cameras sequence cannot be empty")
    first = cameras[0]
    if isinstance(first, CameraSpec):
        c_arr = np.stack([c.to_array() for c in cameras], axis=0)  # type: ignore[union-attr]
        arr = np.broadcast_to(c_arr[None, :, :], (B, c_arr.shape[0], _CAM_STRIDE)).copy()
        return np.ascontiguousarray(arr, dtype=np.float32)
    # Nested [B][C] list of CameraSpec
    if len(cameras) != B:
        raise ValueError(f"Expected {B} per-env camera lists, got {len(cameras)}")
    rows = [np.stack([c.to_array() for c in env_cams], axis=0) for env_cams in cameras]  # type: ignore[union-attr]
    return np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. Visual Domain Randomization Configuration
# ---------------------------------------------------------------------------

@dataclass
class VisualDRConfig:
    """Realistic Sim2Real visual domain randomization ranges packing into `[B, 24]` float32."""

    sun_elevation_deg: tuple[float, float] = (25.0, 75.0)
    sun_azimuth_deg: tuple[float, float] = (0.0, 360.0)
    sun_rgb_range: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.85, 0.80, 0.72),
        (1.35, 1.25, 1.15),
    )
    sky_rgb_range: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.22, 0.35, 0.55),
        (0.65, 0.78, 0.95),
    )
    ground_rgb_range: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.12, 0.12, 0.14),
        (0.38, 0.36, 0.34),
    )
    exposure_range: tuple[float, float] = (0.75, 1.35)
    rgb_noise_std_range: tuple[float, float] = (0.0, 0.025)
    depth_noise_std_range: tuple[float, float] = (0.0, 0.008)
    depth_min: float = 0.05
    depth_max: float = 10.0
    floor_z: float = 0.0
    checker_scale_range: tuple[float, float] = (0.5, 3.0)
    floor_rgb_a_range: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.35, 0.35, 0.38),
        (0.85, 0.85, 0.82),
    )
    floor_brightness_b_range: tuple[float, float] = (0.55, 0.90)
    ambient_scale_range: tuple[float, float] = (0.25, 0.65)

    @classmethod
    def sim2real_default(cls) -> VisualDRConfig:
        return cls()

    @classmethod
    def clean_nominal(cls, *, floor_z: float = 0.0, depth_min: float = 0.05, depth_max: float = 10.0) -> VisualDRConfig:
        return cls(
            sun_elevation_deg=(52.0, 52.0),
            sun_azimuth_deg=(38.0, 38.0),
            sun_rgb_range=((1.10, 1.05, 0.98), (1.10, 1.05, 0.98)),
            sky_rgb_range=((0.42, 0.58, 0.82), (0.42, 0.58, 0.82)),
            ground_rgb_range=((0.20, 0.20, 0.22), (0.20, 0.20, 0.22)),
            exposure_range=(1.0, 1.0),
            rgb_noise_std_range=(0.0, 0.0),
            depth_noise_std_range=(0.0, 0.0),
            depth_min=depth_min,
            depth_max=depth_max,
            floor_z=floor_z,
            checker_scale_range=(2.0, 2.0),
            floor_rgb_a_range=((0.65, 0.66, 0.68), (0.65, 0.66, 0.68)),
            floor_brightness_b_range=(0.72, 0.72),
            ambient_scale_range=(0.40, 0.40),
        )

    def nominal_batch(self, B: int) -> np.ndarray:
        """Return deterministic, zero-noise nominal visual parameters `[B, 24]` float32."""
        B = int(B)
        elev = math.radians(0.5 * (self.sun_elevation_deg[0] + self.sun_elevation_deg[1]))
        azim = math.radians(40.0 if self.sun_azimuth_deg == (0.0, 360.0) else 0.5 * (self.sun_azimuth_deg[0] + self.sun_azimuth_deg[1]))
        sun_dir = np.array(
            [math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), math.sin(elev)],
            dtype=np.float32,
        )
        sun_dir = sun_dir / max(1e-8, float(np.linalg.norm(sun_dir)))

        def _mid3(rng3: tuple[tuple[float, float, float], tuple[float, float, float]]) -> np.ndarray:
            return 0.5 * (np.asarray(rng3[0], dtype=np.float32) + np.asarray(rng3[1], dtype=np.float32))

        row = np.zeros((_DR_STRIDE,), dtype=np.float32)
        row[0:3] = sun_dir
        row[3:6] = _mid3(self.sun_rgb_range)
        row[6:9] = _mid3(self.sky_rgb_range)
        row[9:12] = _mid3(self.ground_rgb_range)
        row[12] = np.float32(max(0.0, 0.5 * (self.exposure_range[0] + self.exposure_range[1])))
        row[13] = np.float32(0.0)  # zero RGB noise for nominal
        row[14] = np.float32(0.0)  # zero depth noise for nominal
        row[15] = np.float32(max(0.0, self.depth_min))
        row[16] = np.float32(max(self.depth_min + 1e-3, self.depth_max))
        row[17] = np.float32(self.floor_z)
        row[18] = np.float32(max(1e-3, 0.5 * (self.checker_scale_range[0] + self.checker_scale_range[1])))
        row[19:22] = _mid3(self.floor_rgb_a_range)
        row[22] = np.float32(0.5 * (self.floor_brightness_b_range[0] + self.floor_brightness_b_range[1]))
        row[23] = np.float32(max(0.0, 0.5 * (self.ambient_scale_range[0] + self.ambient_scale_range[1])))
        return np.ascontiguousarray(np.broadcast_to(row[None, :], (B, _DR_STRIDE)).copy(), dtype=np.float32)

    def sample_batch(
        self,
        B: int,
        rng: np.random.Generator | int | None = None,
        *,
        strength: float = 1.0,
    ) -> np.ndarray:
        """Sample `[B, 24]` float32 domain-randomized visual parameters."""
        B = int(B)
        s = float(np.clip(strength, 0.0, 1.0))
        nom = self.nominal_batch(B)
        if s <= 0.0:
            return nom
        g = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

        def _lerp_u1(lo: float, hi: float, mid: float) -> np.ndarray:
            a = mid + s * (lo - mid)
            b = mid + s * (hi - mid)
            if abs(b - a) < 1e-12:
                return np.full((B,), a, dtype=np.float32)
            return g.uniform(min(a, b), max(a, b), size=(B,)).astype(np.float32)

        def _lerp_u3(rng3: tuple[tuple[float, float, float], tuple[float, float, float]], mid3: np.ndarray) -> np.ndarray:
            lo = np.asarray(rng3[0], dtype=np.float32)
            hi = np.asarray(rng3[1], dtype=np.float32)
            a = mid3 + s * (lo - mid3)
            b = mid3 + s * (hi - mid3)
            u = g.uniform(0.0, 1.0, size=(B, 3)).astype(np.float32)
            return np.minimum(a, b)[None, :] + u * np.abs(b - a)[None, :]

        elev_mid = 0.5 * (self.sun_elevation_deg[0] + self.sun_elevation_deg[1])
        azim_mid = 40.0 if self.sun_azimuth_deg == (0.0, 360.0) else 0.5 * (self.sun_azimuth_deg[0] + self.sun_azimuth_deg[1])
        elev = np.radians(_lerp_u1(self.sun_elevation_deg[0], self.sun_elevation_deg[1], elev_mid))
        azim = np.radians(_lerp_u1(self.sun_azimuth_deg[0], self.sun_azimuth_deg[1], azim_mid))
        sun_dir = np.stack([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)], axis=-1)
        sun_dir = sun_dir / np.maximum(1e-8, np.linalg.norm(sun_dir, axis=-1, keepdims=True))

        out = nom.copy()
        out[:, 0:3] = sun_dir.astype(np.float32)
        out[:, 3:6] = np.maximum(0.0, _lerp_u3(self.sun_rgb_range, nom[0, 3:6]))
        out[:, 6:9] = np.maximum(0.0, _lerp_u3(self.sky_rgb_range, nom[0, 6:9]))
        out[:, 9:12] = np.maximum(0.0, _lerp_u3(self.ground_rgb_range, nom[0, 9:12]))
        out[:, 12] = np.maximum(0.0, _lerp_u1(self.exposure_range[0], self.exposure_range[1], float(nom[0, 12])))
        out[:, 13] = np.maximum(0.0, g.uniform(self.rgb_noise_std_range[0], self.rgb_noise_std_range[1], size=(B,)).astype(np.float32) * s)
        out[:, 14] = np.maximum(0.0, g.uniform(self.depth_noise_std_range[0], self.depth_noise_std_range[1], size=(B,)).astype(np.float32) * s)
        out[:, 15] = np.float32(max(0.0, self.depth_min))
        out[:, 16] = np.float32(max(self.depth_min + 1e-3, self.depth_max))
        out[:, 17] = np.float32(self.floor_z)
        out[:, 18] = np.maximum(1e-3, _lerp_u1(self.checker_scale_range[0], self.checker_scale_range[1], float(nom[0, 18])))
        out[:, 19:22] = np.clip(_lerp_u3(self.floor_rgb_a_range, nom[0, 19:22]), 0.0, 1.0)
        out[:, 22] = np.clip(
            _lerp_u1(self.floor_brightness_b_range[0], self.floor_brightness_b_range[1], float(nom[0, 22])),
            0.0,
            1.5,
        )
        out[:, 23] = np.maximum(0.0, _lerp_u1(self.ambient_scale_range[0], self.ambient_scale_range[1], float(nom[0, 23])))
        return np.ascontiguousarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# 3. Geometry & Mesh Material Packing (`[B, G, 20]` & `[8]`)
# ---------------------------------------------------------------------------

@dataclass
class GeomVisualSpec:
    """Visual + geometric primitive specification packed into `[20]` float32 GPU layout."""

    kind: Literal["sphere", "box", "capsule", "cylinder"] | int
    pos: Sequence[float] | np.ndarray
    quat: Sequence[float] | np.ndarray = (1.0, 0.0, 0.0, 0.0)  # wxyz
    size: Sequence[float] | np.ndarray = (0.1, 0.1, 0.1)
    albedo: tuple[float, float, float] = (0.75, 0.75, 0.78)
    roughness: float = 0.45
    metallic: float = 0.05
    seg_id: int = 1
    material_mode: Literal["smooth", "wood", "marble", "brushed_metal", "fabric"] | int = 0

    def kind_id(self) -> int:
        if isinstance(self.kind, (int, np.integer)):
            k = int(self.kind)
            if k not in (0, 1, 2, 3):
                raise ValueError(f"Unknown geom kind id {k}; expected 0..3")
            return k
        key = str(self.kind).lower()
        if key not in GEOM_KIND_TO_ID:
            raise ValueError(f"Unknown geom kind '{self.kind}'; expected {list(GEOM_KIND_TO_ID)}")
        return GEOM_KIND_TO_ID[key]

    def material_mode_id(self) -> int:
        return _resolve_material_mode(self.material_mode)

    def to_array(self) -> np.ndarray:
        row = np.zeros((_GEOM_STRIDE,), dtype=np.float32)
        row[0] = np.float32(self.kind_id())
        row[1:4] = np.asarray(self.pos, dtype=np.float32).reshape((3,))
        q = np.asarray(self.quat, dtype=np.float32).reshape((4,))
        qn = float(np.linalg.norm(q))
        row[4:8] = (q / qn) if qn > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        sz = np.asarray(self.size, dtype=np.float32).reshape((-1,))
        row[8 : 8 + min(3, sz.size)] = sz[:3]
        row[11:14] = np.asarray(self.albedo, dtype=np.float32).reshape((3,))
        row[14] = np.float32(np.clip(self.roughness, 0.02, 1.0))
        row[15] = np.float32(np.clip(self.metallic, 0.0, 1.0))
        row[16] = np.float32(self.seg_id)
        row[17] = np.float32(self.material_mode_id())
        return row


@dataclass
class MeshMaterialSpec:
    """Deformable mesh PBR material packed into `[8]` float32 (`mesh_mat_8`)."""

    albedo: tuple[float, float, float] = (0.85, 0.25, 0.65)
    roughness: float = 0.40
    metallic: float = 0.05
    seg_id: int = 100
    double_sided: bool = True

    def to_array(self) -> np.ndarray:
        arr = np.zeros((_MESH_MAT_STRIDE,), dtype=np.float32)
        arr[0:3] = np.asarray(self.albedo, dtype=np.float32).reshape((3,))
        arr[3] = np.float32(np.clip(self.roughness, 0.02, 1.0))
        arr[4] = np.float32(np.clip(self.metallic, 0.0, 1.0))
        arr[5] = np.float32(self.seg_id)
        arr[6] = np.float32(1.0 if self.double_sided else 0.0)
        arr[7] = np.float32(0.0)
        return arr


def pack_mesh_material(
    mat: MeshMaterialSpec | np.ndarray | None = None,
    *,
    albedo: tuple[float, float, float] = (0.85, 0.25, 0.65),
    roughness: float = 0.40,
    metallic: float = 0.05,
    seg_id: int = 100,
    double_sided: bool = True,
) -> np.ndarray:
    if isinstance(mat, MeshMaterialSpec):
        return mat.to_array()
    if isinstance(mat, np.ndarray):
        arr = np.ascontiguousarray(mat, dtype=np.float32).reshape((_MESH_MAT_STRIDE,))
        return arr
    return MeshMaterialSpec(
        albedo=albedo,
        roughness=roughness,
        metallic=metallic,
        seg_id=seg_id,
        double_sided=double_sided,
    ).to_array()


def _forward_kinematics_model(md: ChronoModelData, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame body positions `[B, nb, 3]` and quats `[B, nb, 4]` from `qpos` `[B, nq]`."""
    q = np.asarray(qpos, dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    B = int(q.shape[0])
    nb = int(md.nb)
    xpos = np.zeros((B, nb, 3), dtype=np.float64)
    xquat = np.zeros((B, nb, 4), dtype=np.float64)
    xquat[..., 0] = 1.0

    for bi in range(nb):
        par = int(md.body_parent[bi])
        jtype = int(md.body_jnt_type[bi])
        qadr = int(md.body_qpos_adr[bi])
        bpos = md.body_pos[bi].astype(np.float64)
        bquat = md.body_quat[bi].astype(np.float64)

        if jtype == 0 and qadr >= 0 and qadr + 7 <= q.shape[1]:
            # Free root joint in world frame
            xpos[:, bi, :] = q[:, qadr : qadr + 3]
            xquat[:, bi, :] = _quat_normalize_batch(q[:, qadr + 3 : qadr + 7])
            continue

        if par < 0:
            p_pos = np.broadcast_to(bpos[None, :], (B, 3)).copy()
            p_quat = np.broadcast_to(bquat[None, :], (B, 4)).copy()
        else:
            p_pos = xpos[:, par, :] + _quat_rot_vec_batch(xquat[:, par, :], bpos[None, :])
            p_quat = _quat_mul_batch(xquat[:, par, :], np.broadcast_to(bquat[None, :], (B, 4)))

        if jtype == 1 and qadr >= 0 and qadr < q.shape[1]:
            dq = _axis_angle_to_quat(md.jnt_axis[bi], q[:, qadr])
            p_quat = _quat_mul_batch(p_quat, dq)

        xpos[:, bi, :] = p_pos
        xquat[:, bi, :] = _quat_normalize_batch(p_quat)

    return xpos, xquat


def pack_geoms_for_render(
    source: Any,
    B: int = 1,
    *,
    qpos: np.ndarray | None = None,
    albedos: Sequence[tuple[float, float, float]] | np.ndarray | None = None,
    roughness: float | Sequence[float] = 0.45,
    metallic: float | Sequence[float] = 0.05,
    seg_ids: Sequence[int] | np.ndarray | None = None,
    material_modes: str | int | Sequence[str | int] | np.ndarray | None = None,
    include_static_env: bool = True,
) -> np.ndarray:
    """Pack rigid primitives, `GeomVisualSpec`, pose dicts, or `ChronoModelData` into `[B, G, 20]` float32."""
    B = int(B)
    if source is None:
        return np.zeros((B, 0, _GEOM_STRIDE), dtype=np.float32)

    # Case 1: Already a `[B, G, 20]` or `[G, 20]` ndarray
    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] == _GEOM_STRIDE:
            arr = np.broadcast_to(arr[None, :, :], (B, arr.shape[0], _GEOM_STRIDE)).copy()
        elif arr.ndim == 3 and arr.shape[2] == _GEOM_STRIDE:
            if arr.shape[0] == 1 and B > 1:
                arr = np.broadcast_to(arr, (B, arr.shape[1], _GEOM_STRIDE)).copy()
            elif arr.shape[0] != B:
                raise ValueError(f"Expected geom batch B={B}, got {arr.shape[0]}")
        else:
            raise ValueError(f"Expected geom array shape (B, G, 20) or (G, 20), got {arr.shape}")
        return np.ascontiguousarray(arr, dtype=np.float32)

    # Case 2: ChronoModelData (MuJoCo-extracted articulated robot + static holds/walls)
    if isinstance(source, ChronoModelData):
        md = source
        if qpos is None:
            if getattr(md, "qpos0", None) is not None and md.qpos0.size == md.nq:
                q = np.broadcast_to(md.qpos0.astype(np.float64)[None, :], (B, md.nq)).copy()
            else:
                q = np.zeros((B, md.nq), dtype=np.float64)
                for bi in range(md.nb):
                    if int(md.body_jnt_type[bi]) == 0:
                        qa = int(md.body_qpos_adr[bi])
                        if qa >= 0 and qa + 7 <= md.nq:
                            q[:, qa : qa + 3] = md.body_pos[bi]
                            q[:, qa + 3 : qa + 7] = md.body_quat[bi]
        else:
            q = np.asarray(qpos, dtype=np.float64)
            if q.ndim == 1:
                q = np.broadcast_to(q[None, :], (B, md.nq)).copy()
            elif q.shape[0] == 1 and B > 1:
                q = np.broadcast_to(q, (B, md.nq)).copy()
            elif q.shape[0] != B:
                raise ValueError(f"qpos batch {q.shape[0]} does not match B={B}")

        xpos, xquat = _forward_kinematics_model(md, q)
        geoms_list: list[np.ndarray] = []

        # Default high-contrast robot color palette by body id
        palette = np.array(
            [
                [0.22, 0.56, 0.88],
                [0.88, 0.48, 0.18],
                [0.24, 0.76, 0.54],
                [0.82, 0.30, 0.42],
                [0.72, 0.68, 0.24],
                [0.54, 0.42, 0.84],
            ],
            dtype=np.float32,
        )

        for gi in range(int(md.n_rob_geom)):
            mjt = int(md.rg_type[gi])
            if mjt not in _MJ_GEOM_TYPE_TO_RENDER:
                continue
            rkind = _MJ_GEOM_TYPE_TO_RENDER[mjt]
            bi = int(md.rg_body[gi])
            lpos = md.rg_pos[gi].astype(np.float64)
            lquat = md.rg_quat[gi].astype(np.float64)
            wpos = xpos[:, bi, :] + _quat_rot_vec_batch(xquat[:, bi, :], lpos[None, :])
            wquat = _quat_normalize_batch(_quat_mul_batch(xquat[:, bi, :], np.broadcast_to(lquat[None, :], (B, 4))))
            g_arr = np.zeros((B, _GEOM_STRIDE), dtype=np.float32)
            g_arr[:, 0] = np.float32(rkind)
            g_arr[:, 1:4] = wpos.astype(np.float32)
            g_arr[:, 4:8] = wquat.astype(np.float32)
            g_arr[:, 8:11] = md.rg_size[gi].astype(np.float32)[None, :]
            if albedos is not None and gi < len(albedos):
                col = np.asarray(albedos[gi], dtype=np.float32)
            else:
                col = palette[bi % len(palette)]
            g_arr[:, 11:14] = col[None, :]
            g_arr[:, 14] = np.float32(roughness if np.isscalar(roughness) else roughness[gi])  # type: ignore[index]
            g_arr[:, 15] = np.float32(metallic if np.isscalar(metallic) else metallic[gi])  # type: ignore[index]
            g_arr[:, 16] = np.float32(seg_ids[gi] if (seg_ids is not None and gi < len(seg_ids)) else (bi + 1))
            if material_modes is not None:
                mm = material_modes if isinstance(material_modes, (str, int, np.integer, float, np.floating)) else material_modes[gi]
                g_arr[:, 17] = np.float32(_resolve_material_mode(mm))
            geoms_list.append(g_arr)

        if include_static_env:
            base_seg = int(md.nb) + 1
            for hi in range(int(md.n_hold_geom)):
                g_arr = np.zeros((B, _GEOM_STRIDE), dtype=np.float32)
                g_arr[:, 0] = 1.0  # box
                g_arr[:, 1:4] = md.hg_pos[hi].astype(np.float32)[None, :]
                g_arr[:, 4:8] = md.hg_quat[hi].astype(np.float32)[None, :]
                g_arr[:, 8:11] = md.hg_size[hi].astype(np.float32)[None, :]
                g_arr[:, 11:14] = np.array([0.85, 0.72, 0.25], dtype=np.float32)[None, :]
                g_arr[:, 14] = 0.55
                g_arr[:, 15] = 0.05
                g_arr[:, 16] = np.float32(base_seg + hi)
                geoms_list.append(g_arr)
            for wi in range(int(md.n_wall_geom)):
                g_arr = np.zeros((B, _GEOM_STRIDE), dtype=np.float32)
                g_arr[:, 0] = 1.0  # box
                g_arr[:, 1:4] = md.wg_pos[wi].astype(np.float32)[None, :]
                g_arr[:, 4:8] = md.wg_quat[wi].astype(np.float32)[None, :]
                g_arr[:, 8:11] = md.wg_size[wi].astype(np.float32)[None, :]
                g_arr[:, 11:14] = np.array([0.55, 0.58, 0.62], dtype=np.float32)[None, :]
                g_arr[:, 14] = 0.75
                g_arr[:, 15] = 0.0
                g_arr[:, 16] = np.float32(base_seg + int(md.n_hold_geom) + wi)
                geoms_list.append(g_arr)

        if not geoms_list:
            return np.zeros((B, 0, _GEOM_STRIDE), dtype=np.float32)
        return np.ascontiguousarray(np.stack(geoms_list, axis=1), dtype=np.float32)

    # Case 3: Generic rigid pose dictionary (`kinds`, `pos`, `quat`, `size`, optional material arrays)
    if isinstance(source, dict):
        pos = np.asarray(source["pos"], dtype=np.float32)
        if pos.ndim == 2:
            G = int(pos.shape[0])
            pos_b = np.broadcast_to(pos[None, :, :], (B, G, 3)).copy()
        elif pos.ndim == 3:
            B = int(pos.shape[0])
            G = int(pos.shape[1])
            pos_b = pos.copy()
        else:
            raise ValueError(f"Expected pos shape (G, 3) or (B, G, 3), got {pos.shape}")

        out = np.zeros((B, G, _GEOM_STRIDE), dtype=np.float32)
        kinds_raw = source["kinds"]
        if isinstance(kinds_raw, (list, tuple)) and kinds_raw and isinstance(kinds_raw[0], str):
            kinds_arr = np.array([GEOM_KIND_TO_ID[str(k).lower()] for k in kinds_raw], dtype=np.float32)
        else:
            kinds_arr = np.asarray(kinds_raw, dtype=np.float32)
        if kinds_arr.ndim == 1:
            out[:, :, 0] = kinds_arr[None, :]
        else:
            out[:, :, 0] = kinds_arr

        out[:, :, 1:4] = pos_b

        if "quat" in source and source["quat"] is not None:
            q = np.asarray(source["quat"], dtype=np.float32)
            out[:, :, 4:8] = q[None, :, :] if q.ndim == 2 else q
        else:
            out[:, :, 4] = 1.0

        sz = np.asarray(source["size"], dtype=np.float32)
        out[:, :, 8:11] = sz[None, :, :] if sz.ndim == 2 else sz

        alb_src = source.get("albedo", albedos)
        if alb_src is not None:
            alb = np.asarray(alb_src, dtype=np.float32)
            out[:, :, 11:14] = alb[None, :, :] if alb.ndim == 2 else alb
        else:
            out[:, :, 11:14] = np.array([0.75, 0.75, 0.78], dtype=np.float32)

        r_src = source.get("roughness", roughness)
        out[:, :, 14] = np.asarray(r_src, dtype=np.float32)
        m_src = source.get("metallic", metallic)
        out[:, :, 15] = np.asarray(m_src, dtype=np.float32)

        sid_src = source.get("seg_id", seg_ids)
        if sid_src is not None:
            s_arr = np.asarray(sid_src, dtype=np.float32)
            out[:, :, 16] = s_arr[None, :] if s_arr.ndim == 1 else s_arr
        else:
            out[:, :, 16] = np.arange(1, G + 1, dtype=np.float32)[None, :]

        mm_src = source.get("material_mode", material_modes)
        if mm_src is not None:
            if isinstance(mm_src, (str, int, np.integer, float, np.floating)):
                out[:, :, 17] = np.float32(_resolve_material_mode(mm_src))
            elif isinstance(mm_src, (list, tuple)) and mm_src and isinstance(mm_src[0], str):
                mm_arr = np.array([_resolve_material_mode(m) for m in mm_src], dtype=np.float32)
                out[:, :, 17] = mm_arr[None, :]
            else:
                mm_arr = np.asarray(mm_src, dtype=np.float32)
                out[:, :, 17] = mm_arr[None, :] if mm_arr.ndim == 1 else mm_arr
        return np.ascontiguousarray(out, dtype=np.float32)

    # Case 4: Sequence of `GeomVisualSpec` or `RigidPrimitive`
    seq = list(source)
    G = len(seq)
    if G == 0:
        return np.zeros((B, 0, _GEOM_STRIDE), dtype=np.float32)

    rows = np.zeros((G, _GEOM_STRIDE), dtype=np.float32)
    default_palette = [
        (0.20, 0.72, 0.86),
        (0.90, 0.65, 0.18),
        (0.84, 0.30, 0.38),
        (0.32, 0.78, 0.44),
        (0.65, 0.45, 0.88),
    ]
    for g, item in enumerate(seq):
        if isinstance(item, GeomVisualSpec):
            rows[g] = item.to_array()
        elif isinstance(item, RigidPrimitive):
            col = tuple(albedos[g]) if (albedos is not None and g < len(albedos)) else default_palette[g % len(default_palette)]
            r_val = float(roughness if np.isscalar(roughness) else roughness[g])  # type: ignore[index]
            m_val = float(metallic if np.isscalar(metallic) else metallic[g])  # type: ignore[index]
            s_val = int(seg_ids[g]) if (seg_ids is not None and g < len(seg_ids)) else (g + 1)
            mm_val: str | int = 0
            if material_modes is not None:
                mm_val = (
                    material_modes
                    if isinstance(material_modes, (str, int, np.integer))
                    else material_modes[g]  # type: ignore[index]
                )
            rows[g] = GeomVisualSpec(
                kind=item.kind,
                pos=item.pos,
                quat=item.quat,
                size=item.size,
                albedo=col,  # type: ignore[arg-type]
                roughness=r_val,
                metallic=m_val,
                seg_id=s_val,
                material_mode=mm_val,
            ).to_array()
        else:
            raise TypeError(f"Unsupported geom element type: {type(item)}")
    return np.ascontiguousarray(np.broadcast_to(rows[None, :, :], (B, G, _GEOM_STRIDE)).copy(), dtype=np.float32)


# ---------------------------------------------------------------------------
# 4. Native GPU Renderer Client (`ChronoRendererGPU`)
# ---------------------------------------------------------------------------

def is_gpu_render_available(backend: str = "auto", device_id: int = -1, module_path: str | Path | None = None) -> bool:
    """Return True if `chrono_physics_host` exports `crender_create` and a GPU module exists."""
    try:
        dll_p = shared_lib_path("chrono_physics_host")
        resolve_gpu_module("all", backend, module_path, device_id)
        dll = ctypes.CDLL(str(dll_p))
        return hasattr(dll, "crender_create")
    except Exception:
        return False


class ChronoRendererGPU:
    """Headless batched multi-vendor GPU Render2Sim2Real renderer (`B * C` cameras in parallel).

    Wraps `chrono_physics_host` (`crender_*` C-ABI) executing `chrono_render_rigid_f32`,
    `chrono_render_mesh_f32`, and `chrono_render_post_f32` across NVIDIA CUDA, AMD ROCm,
    and Apple Silicon Metal 3/4.
    """

    def __init__(
        self,
        B: int,
        n_cams: int = 1,
        width: int = 128,
        height: int = 128,
        *,
        max_geoms: int = 64,
        max_verts: int = 0,
        max_tris: int = 0,
        backend: str = "auto",
        device_id: int = -1,
        module_path: str | Path | None = None,
    ) -> None:
        self.B = int(B)
        self.n_cams = int(n_cams)
        self.width = int(width)
        self.height = int(height)
        self.max_geoms = int(max_geoms)
        self.max_verts = int(max_verts)
        self.max_tris = int(max_tris)
        self._closed = False
        self._h: c_void_p | int | None = None

        dll_p = shared_lib_path("chrono_physics_host")
        mod_p, eff_backend, _ = resolve_gpu_module("all", backend, module_path, device_id)
        self.backend_name = eff_backend
        self.module_path = Path(mod_p)
        self._dll = ctypes.CDLL(str(dll_p))
        self._bind()

        # Shared C-ABI exact signature:
        # crender_create(backend_name, device_id, module_path, B, n_cams, width, height, max_geoms, max_verts, max_tris)
        self._h = self._dll.crender_create(
            eff_backend.encode("utf-8"),
            int(device_id),
            str(mod_p).encode("utf-8"),
            self.B,
            self.n_cams,
            self.width,
            self.height,
            self.max_geoms,
            self.max_verts,
            self.max_tris,
        )
        if not self._h:
            raise RuntimeError(
                f"crender_create failed (backend={eff_backend}, module={mod_p}, B={self.B}, C={self.n_cams}, {self.width}x{self.height})"
            )

        # Initialize nominal VisualDR defaults so immediate render() calls are always safe
        self.set_visual_dr(VisualDRConfig.clean_nominal().nominal_batch(self.B))

    def _bind(self) -> None:
        d = self._dll
        d.crender_create.argtypes = [
            c_char_p, c_int, c_char_p,
            c_int, c_int, c_int, c_int,
            c_int, c_int, c_int,
        ]
        d.crender_create.restype = c_void_p
        d.crender_destroy.argtypes = [c_void_p]
        d.crender_destroy.restype = None
        d.crender_set_cameras.argtypes = [c_void_p, c_void_p]
        d.crender_set_cameras.restype = c_int
        d.crender_set_visual_dr.argtypes = [c_void_p, c_void_p]
        d.crender_set_visual_dr.restype = c_int
        d.crender_set_geoms.argtypes = [c_void_p, c_int, c_void_p]
        d.crender_set_geoms.restype = c_int
        d.crender_set_mesh.argtypes = [c_void_p, c_int, c_int, c_void_p, c_void_p, c_void_p]
        d.crender_set_mesh.restype = c_int
        d.crender_sync_mesh_from_soft.argtypes = [c_void_p, c_void_p, c_int, c_void_p]
        d.crender_sync_mesh_from_soft.restype = c_int
        d.crender_render.argtypes = [c_void_p, c_uint32, c_int, c_int]
        d.crender_render.restype = c_int
        d.crender_get_rgb_u8.argtypes = [c_void_p, c_void_p]
        d.crender_get_rgb_u8.restype = c_int
        d.crender_get_depth_f32.argtypes = [c_void_p, c_void_p]
        d.crender_get_depth_f32.restype = c_int
        d.crender_get_seg_i32.argtypes = [c_void_p, c_void_p]
        d.crender_get_seg_i32.restype = c_int
        d.crender_get_device_ptrs.argtypes = [c_void_p, c_void_p]
        d.crender_get_device_ptrs.restype = c_int
        if hasattr(d, "crender_render_ex"):
            d.crender_render_ex.argtypes = [c_void_p, c_uint32, c_int, c_int, c_int, c_int]
            d.crender_render_ex.restype = c_int
        if hasattr(d, "crender_get_device_ptrs_v2"):
            d.crender_get_device_ptrs_v2.argtypes = [c_void_p, c_void_p]
            d.crender_get_device_ptrs_v2.restype = c_int
        if hasattr(d, "crender_set_geom_count"):
            d.crender_set_geom_count.argtypes = [c_void_p, c_int]
            d.crender_set_geom_count.restype = c_int
        if hasattr(d, "crender_extract_seg_stats_3d"):
            d.crender_extract_seg_stats_3d.argtypes = [c_void_p, c_int, c_void_p, c_void_p, c_int, c_int]
            d.crender_extract_seg_stats_3d.restype = c_int

    def set_cameras(self, cameras: CameraSpec | Sequence[CameraSpec] | Sequence[Sequence[CameraSpec]] | np.ndarray) -> None:
        arr = pack_cameras(cameras, self.B)
        if arr.shape != (self.B, self.n_cams, _CAM_STRIDE):
            raise ValueError(f"Camera array shape {arr.shape} does not match renderer ({self.B}, {self.n_cams}, 16)")
        if self._dll.crender_set_cameras(self._h, _ptr(arr)) != 0:
            raise RuntimeError("crender_set_cameras failed")

    def set_visual_dr(self, dr_params: np.ndarray | VisualDRConfig) -> None:
        if isinstance(dr_params, VisualDRConfig):
            arr = dr_params.nominal_batch(self.B)
        else:
            a = np.asarray(dr_params, dtype=np.float32)
            if a.ndim == 1 and a.shape == (_DR_STRIDE,):
                a = np.broadcast_to(a[None, :], (self.B, _DR_STRIDE)).copy()
            elif a.ndim == 2 and a.shape == (1, _DR_STRIDE) and self.B > 1:
                a = np.broadcast_to(a, (self.B, _DR_STRIDE)).copy()
            if a.shape != (self.B, _DR_STRIDE):
                raise ValueError(f"Expected dr_params shape ({self.B}, 24), got {a.shape}")
            arr = np.ascontiguousarray(a, dtype=np.float32)
        if self._dll.crender_set_visual_dr(self._h, _ptr(arr)) != 0:
            raise RuntimeError("crender_set_visual_dr failed")

    def set_geoms(self, geoms: Any, **pack_kwargs: Any) -> None:
        arr = pack_geoms_for_render(geoms, B=self.B, **pack_kwargs)
        n_geoms = int(arr.shape[1])
        if n_geoms > self.max_geoms:
            raise ValueError(f"n_geoms={n_geoms} exceeds renderer max_geoms={self.max_geoms}")
        if self._dll.crender_set_geoms(self._h, n_geoms, _ptr(arr)) != 0:
            raise RuntimeError("crender_set_geoms failed")

    def set_mesh(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        mesh_mat: MeshMaterialSpec | np.ndarray | None = None,
    ) -> None:
        v = np.asarray(verts, dtype=np.float32)
        if v.ndim == 2 and v.shape[1] == 3:
            v = np.broadcast_to(v[None, :, :], (self.B, v.shape[0], 3)).copy()
        elif v.ndim == 3 and v.shape[0] == 1 and self.B > 1:
            v = np.broadcast_to(v, (self.B, v.shape[1], 3)).copy()
        if v.ndim != 3 or v.shape[0] != self.B or v.shape[2] != 3:
            raise ValueError(f"Expected verts shape ({self.B}, V, 3) or (V, 3), got {v.shape}")
        t = np.ascontiguousarray(tris, dtype=np.int32)
        if t.ndim != 2 or t.shape[1] != 3:
            raise ValueError(f"Expected tris shape (T, 3), got {t.shape}")
        n_verts = int(v.shape[1])
        n_tris = int(t.shape[0])
        if n_verts > self.max_verts or n_tris > self.max_tris:
            raise ValueError(
                f"Mesh (V={n_verts}, T={n_tris}) exceeds renderer capacity (max_verts={self.max_verts}, max_tris={self.max_tris})"
            )
        v_c = np.ascontiguousarray(v, dtype=np.float32)
        mat_c = pack_mesh_material(mesh_mat)
        if self._dll.crender_set_mesh(self._h, n_verts, n_tris, _ptr(v_c), _ptr(t), _ptr(mat_c)) != 0:
            raise RuntimeError("crender_set_mesh failed")

    def sync_mesh_from_soft(
        self,
        soft_or_cloth: Any,
        *,
        is_cloth: bool | None = None,
        mesh_mat: MeshMaterialSpec | np.ndarray | None = None,
    ) -> None:
        """Zero-CPU-copy device-to-device mesh sync from `ChronoSoftBodyGPU` or `ChronoClothGPU`."""
        if is_cloth is None:
            cls_name = type(soft_or_cloth).__name__.lower()
            is_cloth_flag = 1 if "cloth" in cls_name else 0
        else:
            is_cloth_flag = 1 if is_cloth else 0
        soft_h = getattr(soft_or_cloth, "_h", soft_or_cloth)
        if not soft_h:
            raise ValueError("Invalid soft/cloth handle for crender_sync_mesh_from_soft")
        mat_c = pack_mesh_material(mesh_mat)
        if self._dll.crender_sync_mesh_from_soft(self._h, soft_h, is_cloth_flag, _ptr(mat_c)) != 0:
            raise RuntimeError("crender_sync_mesh_from_soft failed")

    def render(
        self,
        frame_seed: int = 0,
        *,
        enable_mesh: bool = False,
        enable_post: bool | int = True,
        aces_tonemap: bool = False,
    ) -> None:
        if isinstance(enable_post, bool):
            post_mode = (2 if aces_tonemap else 1) if enable_post else 0
        else:
            post_mode = int(enable_post)
            if post_mode == 1 and aces_tonemap:
                post_mode = 2
        rc = self._dll.crender_render(
            self._h,
            c_uint32(int(frame_seed) & 0xFFFFFFFF),
            1 if enable_mesh else 0,
            post_mode,
        )
        if rc != 0:
            raise RuntimeError(f"crender_render failed (rc={rc})")

    def render_ex(
        self,
        frame_seed: int = 0,
        *,
        enable_mesh: bool | int = False,
        enable_post: bool | int = True,
        aces_tonemap: bool = False,
        write_hdr: bool = False,
        sync_after: bool = True,
    ) -> None:
        """Extended render dispatch supporting fused 1-pass rigid+post (`write_hdr=False`),
        async stream submission (`sync_after=False`), and explicit BVH/legacy mesh modes
        (`enable_mesh=1` auto-BVH, `2` force-BVH, `3` force-legacy).
        """
        if isinstance(enable_post, bool):
            post_mode = (2 if aces_tonemap else 1) if enable_post else 0
        else:
            post_mode = int(enable_post)
            if post_mode == 1 and aces_tonemap:
                post_mode = 2
        mesh_flag = (1 if enable_mesh else 0) if isinstance(enable_mesh, bool) else int(enable_mesh)
        if hasattr(self._dll, "crender_render_ex"):
            rc = self._dll.crender_render_ex(
                self._h,
                c_uint32(int(frame_seed) & 0xFFFFFFFF),
                mesh_flag,
                post_mode,
                1 if write_hdr else 0,
                1 if sync_after else 0,
            )
            if rc != 0:
                raise RuntimeError(f"crender_render_ex failed (rc={rc})")
            return
        self.render(
            frame_seed=frame_seed,
            enable_mesh=bool(mesh_flag),
            enable_post=post_mode,
            aces_tonemap=aces_tonemap,
        )

    def read_rgb_u8(self, out: np.ndarray | None = None) -> np.ndarray:
        shape = (self.B, self.n_cams, self.height, self.width, 3)
        buf = np.empty(shape, dtype=np.uint8) if out is None else out
        if buf.shape != shape or buf.dtype != np.uint8 or not buf.flags["C_CONTIGUOUS"]:
            raise ValueError(f"out must be contiguous uint8{shape}, got {buf.dtype}{buf.shape}")
        if self._dll.crender_get_rgb_u8(self._h, _ptr(buf)) != 0:
            raise RuntimeError("crender_get_rgb_u8 failed")
        return buf

    def read_depth_f32(self, out: np.ndarray | None = None) -> np.ndarray:
        shape = (self.B, self.n_cams, self.height, self.width)
        buf = np.empty(shape, dtype=np.float32) if out is None else out
        if buf.shape != shape or buf.dtype != np.float32 or not buf.flags["C_CONTIGUOUS"]:
            raise ValueError(f"out must be contiguous float32{shape}, got {buf.dtype}{buf.shape}")
        if self._dll.crender_get_depth_f32(self._h, _ptr(buf)) != 0:
            raise RuntimeError("crender_get_depth_f32 failed")
        return buf

    def read_seg_i32(self, out: np.ndarray | None = None) -> np.ndarray:
        shape = (self.B, self.n_cams, self.height, self.width)
        buf = np.empty(shape, dtype=np.int32) if out is None else out
        if buf.shape != shape or buf.dtype != np.int32 or not buf.flags["C_CONTIGUOUS"]:
            raise ValueError(f"out must be contiguous int32{shape}, got {buf.dtype}{buf.shape}")
        if self._dll.crender_get_seg_i32(self._h, _ptr(buf)) != 0:
            raise RuntimeError("crender_get_seg_i32 failed")
        return buf

    def get_device_ptrs(self) -> dict[str, int]:
        """Return raw GPU device pointers `[d_rgb_u8, d_depth_f32, d_seg_i32, d_rgb_f32]`."""
        ptrs = (c_uint64 * 4)()
        if self._dll.crender_get_device_ptrs(self._h, ctypes.byref(ptrs)) != 0:
            raise RuntimeError("crender_get_device_ptrs failed")
        return {
            "rgb_u8": int(ptrs[0]),
            "depth_f32": int(ptrs[1]),
            "seg_i32": int(ptrs[2]),
            "rgb_f32": int(ptrs[3]),
        }

    def geom_device_ptr(self, n_geoms: int | None = None) -> int:
        """Return raw GPU device pointer `d_geom_data` (`[B, max_geoms, 20]` float32) for zero-copy physics sync.

        If `n_geoms` is provided, updates the active geom count on the renderer context
        without any host-to-device copy.
        """
        if not hasattr(self._dll, "crender_get_device_ptrs_v2"):
            raise RuntimeError("crender_get_device_ptrs_v2 not available in loaded chrono_physics_host library")
        if n_geoms is not None:
            ng = int(n_geoms)
            if ng < 0:
                raise ValueError(f"n_geoms must be >= 0, got {ng}")
            if hasattr(self._dll, "crender_set_geom_count"):
                if self._dll.crender_set_geom_count(self._h, ng) != 0:
                    raise RuntimeError(f"crender_set_geom_count({ng}) failed")
                if ng > self.max_geoms:
                    self.max_geoms = ng
        ptrs5 = (c_uint64 * 5)()
        if self._dll.crender_get_device_ptrs_v2(self._h, ctypes.byref(ptrs5)) != 0:
            raise RuntimeError("crender_get_device_ptrs_v2 failed")
        return int(ptrs5[4])

    def extract_bboxes_3d(
        self,
        max_seg_ids: int = 256,
        id_to_label: dict[int, str] | None = None,
        *,
        include_floor: bool = False,
        min_pixels: int = 1,
        raw: bool = False,
        out_bbox_u32: np.ndarray | int | None = None,
        out_moments_f32: np.ndarray | int | None = None,
        is_device_ptr: bool = False,
        sync: bool = True,
    ) -> Any:
        """Single-pass GPU 2D semantic bbox + 3D metric-depth centroid extraction (`crender_extract_seg_stats_3d`).

        - When `is_device_ptr=True`: writes directly to device pointers `out_bbox_u32` and
          `out_moments_f32` (`[B * C, max_seg_ids, 6]`) with zero D2H copy.
        - When `raw=True`: returns `{"bbox_u32": uint32[B,C,K,6], "moments_f32": float32[B,C,K,6]}`.
        - Otherwise: returns `[B][C]` nested lists of VLM-ready 2D+3D object dicts containing
          `seg_id`, `label`, `bbox_xyxy`, `bbox_px`, `centroid_xy`, `pixel_area`,
          `visible_fraction`, `min_depth_m`, `mean_depth_m`, and `centroid_3d`.
        """
        if not hasattr(self._dll, "crender_extract_seg_stats_3d"):
            raise RuntimeError("crender_extract_seg_stats_3d not available in loaded chrono_physics_host library")
        max_ids = int(max_seg_ids)
        if max_ids <= 0:
            raise ValueError(f"max_seg_ids must be > 0, got {max_ids}")

        if is_device_ptr:
            if out_bbox_u32 is None or out_moments_f32 is None:
                raise ValueError("out_bbox_u32 and out_moments_f32 device addresses are required when is_device_ptr=True")
            rc = self._dll.crender_extract_seg_stats_3d(
                self._h,
                max_ids,
                c_void_p(int(out_bbox_u32)),
                c_void_p(int(out_moments_f32)),
                1,
                1 if sync else 0,
            )
            if rc != 0:
                raise RuntimeError(f"crender_extract_seg_stats_3d failed (rc={rc})")
            return (int(out_bbox_u32), int(out_moments_f32))

        shape = (self.B, self.n_cams, max_ids, 6)
        bbox_arr = (
            np.empty(shape, dtype=np.uint32)
            if out_bbox_u32 is None
            else out_bbox_u32
        )
        mom_arr = (
            np.empty(shape, dtype=np.float32)
            if out_moments_f32 is None
            else out_moments_f32
        )
        if not isinstance(bbox_arr, np.ndarray) or bbox_arr.shape != shape or bbox_arr.dtype != np.uint32 or not bbox_arr.flags["C_CONTIGUOUS"]:
            raise ValueError(f"out_bbox_u32 must be contiguous uint32{shape}")
        if not isinstance(mom_arr, np.ndarray) or mom_arr.shape != shape or mom_arr.dtype != np.float32 or not mom_arr.flags["C_CONTIGUOUS"]:
            raise ValueError(f"out_moments_f32 must be contiguous float32{shape}")

        rc = self._dll.crender_extract_seg_stats_3d(
            self._h, max_ids, _ptr(bbox_arr), _ptr(mom_arr), 0, 1 if sync else 0
        )
        if rc != 0:
            raise RuntimeError(f"crender_extract_seg_stats_3d failed (rc={rc})")
        if raw:
            return {"bbox_u32": bbox_arr, "moments_f32": mom_arr}

        W, H = float(self.width), float(self.height)
        total_px = float(max(1, self.width * self.height))
        inv_w = 1.0 / W
        inv_h = 1.0 / H
        start_sid = 0 if include_floor else 1
        out_batch: list[list[list[dict[str, Any]]]] = []
        for b in range(self.B):
            env_cams: list[list[dict[str, Any]]] = []
            for c in range(self.n_cams):
                bb = bbox_arr[b, c]
                mm = mom_arr[b, c]
                cnts = bb[start_sid:, 0]
                active_ids = np.flatnonzero(cnts >= int(min_pixels)) + start_sid
                objs: list[dict[str, Any]] = []
                for sid_raw in active_ids:
                    sid = int(sid_raw)
                    area = int(bb[sid, 0])
                    x0 = int(bb[sid, 1])
                    y0 = int(bb[sid, 2])
                    x1 = int(bb[sid, 3])
                    y1 = int(bb[sid, 4])
                    min_d_bits = np.uint32(bb[sid, 5])
                    min_d = float(min_d_bits.view(np.float32))
                    if not math.isfinite(min_d):
                        min_d = float("nan")
                    inv_a = 1.0 / float(area)
                    cx = (float(mm[sid, 0]) * inv_a + 0.5) * inv_w
                    cy = (float(mm[sid, 1]) * inv_a + 0.5) * inv_h
                    mean_d = float(mm[sid, 2]) * inv_a
                    c3d = [
                        float(mm[sid, 3]) * inv_a,
                        float(mm[sid, 4]) * inv_a,
                        float(mm[sid, 5]) * inv_a,
                    ]
                    label = id_to_label.get(sid, f"object_{sid}") if id_to_label is not None else f"object_{sid}"
                    objs.append(
                        {
                            "seg_id": sid,
                            "label": label,
                            "bbox_xyxy": [x0 * inv_w, y0 * inv_h, (x1 + 1) * inv_w, (y1 + 1) * inv_h],
                            "bbox_px": [x0, y0, x1, y1],
                            "centroid_xy": [cx, cy],
                            "pixel_area": area,
                            "visible_fraction": area / total_px,
                            "min_depth_m": min_d,
                            "mean_depth_m": mean_d,
                            "centroid_3d": c3d,
                        }
                    )
                objs.sort(key=lambda d: (-d["pixel_area"], d["seg_id"]))
                env_cams.append(objs)
            out_batch.append(env_cams)
        return out_batch

    def torch_views(self, *, device: Any = None, allow_host_fallback: bool = False) -> dict[str, Any]:
        """Return zero-copy PyTorch CUDA tensor views `{'rgb_u8', 'depth_f32', 'seg_i32', 'rgb_f32'}`."""
        from .torch_bridge import renderer_to_torch_views

        return renderer_to_torch_views(self, device=device, allow_host_fallback=allow_host_fallback)

    def get_torch_views(self, *, device: Any = None, allow_host_fallback: bool = False) -> dict[str, Any]:
        """Return zero-copy PyTorch CUDA tensor views from the active `ChronoRendererGPU`."""
        if self.renderer is None:
            raise RuntimeError("Zero-copy torch views require an active ChronoRendererGPU (use_cpu_reference=False)")
        return self.renderer.torch_views(device=device, allow_host_fallback=allow_host_fallback)

    def close(self) -> None:
        if not self._closed and self._h:
            self._dll.crender_destroy(self._h)
            self._h = None
            self._closed = True

    def __enter__(self) -> ChronoRendererGPU:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 5. Exact Vectorized NumPy Analytical CPU Reference Raycaster
# ---------------------------------------------------------------------------

def _hash_u32(x: np.ndarray) -> np.ndarray:
    """Stateless Murmur/PCG-style 32-bit finalizer hash for deterministic sensor noise."""
    with np.errstate(over="ignore"):
        v = x.astype(np.uint32, copy=True)
        v ^= v >> np.uint32(16)
        v = v * np.uint32(0x7FEB352D)
        v ^= v >> np.uint32(15)
        v = v * np.uint32(0x846CA68B)
        v ^= v >> np.uint32(16)
    return v


def _box_muller_noise(idx_u32: np.ndarray, seed_u32: int, channel_salt: int) -> tuple[np.ndarray, np.ndarray]:
    s_int = (int(seed_u32) + int(channel_salt) * 0x9E3779B9) & 0xFFFFFFFF
    s = np.uint32(s_int)
    s2 = np.uint32((s_int * 1664525 + 1013904223) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h1 = _hash_u32(idx_u32 ^ s)
        h2 = _hash_u32((idx_u32 + np.uint32(0x9E3779B9)) ^ s2)
    u1 = np.maximum(1e-7, (h1.astype(np.float32) + 0.5) / 4294967296.0)
    u2 = (h2.astype(np.float32) + 0.5) / 4294967296.0
    r = np.sqrt(-2.0 * np.log(u1)).astype(np.float32)
    theta = (2.0 * math.pi * u2).astype(np.float32)
    return r * np.cos(theta), r * np.sin(theta)


def _intersect_geom_rays(
    ro: np.ndarray,  # [N, 3]
    rd: np.ndarray,  # [N, 3]
    kind: int,
    gpos: np.ndarray,
    gquat: np.ndarray,
    gsize: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical ray-primitive intersection returning `(t_hit[N], normal_world[N, 3])` (`inf` on miss)."""
    N = ro.shape[0]
    t_inf = np.full((N,), np.float32(np.inf), dtype=np.float32)
    n_out = np.zeros((N, 3), dtype=np.float32)
    eps = np.float32(1e-4)

    if kind == 0:
        # Sphere: radius = size[0]
        r = np.float32(max(float(gsize[0]), 1e-6))
        oc = ro - gpos[None, :]
        b = np.sum(oc * rd, axis=-1)
        c = np.sum(oc * oc, axis=-1) - r * r
        disc = b * b - c
        hit = disc >= 0.0
        if not np.any(hit):
            return t_inf, n_out
        sq = np.sqrt(np.maximum(disc, 0.0))
        t0 = -b - sq
        t1 = -b + sq
        t = np.where(t0 > eps, t0, np.where(t1 > eps, t1, np.float32(np.inf)))
        t = np.where(hit, t, np.float32(np.inf))
        valid = np.isfinite(t)
        if np.any(valid):
            p = ro[valid] + t[valid, None] * rd[valid]
            n = (p - gpos[None, :]) / r
            n_norm = np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
            n_out[valid] = n / n_norm
        return t, n_out

    # Transform rays into local geom frame via inverse quaternion
    lo = _quat_inv_rot_vec(gquat, ro - gpos[None, :])
    ld = _quat_inv_rot_vec(gquat, rd)

    if kind == 1:
        # Oriented Box: half-extents = size[0:3]
        he = np.maximum(gsize.astype(np.float32), np.float32(1e-6))
        inv_d = np.where(np.abs(ld) > 1e-8, 1.0 / np.where(np.abs(ld) > 1e-8, ld, 1.0), np.copysign(1e12, ld))
        t1 = (-he[None, :] - lo) * inv_d
        t2 = (he[None, :] - lo) * inv_d
        tmin_v = np.minimum(t1, t2)
        tmax_v = np.maximum(t1, t2)
        t_near = np.max(tmin_v, axis=-1)
        t_far = np.min(tmax_v, axis=-1)
        hit = (t_far >= np.maximum(t_near, eps)) & (t_far > eps)
        if not np.any(hit):
            return t_inf, n_out
        t = np.where(t_near > eps, t_near, t_far)
        t = np.where(hit, t, np.float32(np.inf))
        valid = np.isfinite(t)
        if np.any(valid):
            pl = lo[valid] + t[valid, None] * ld[valid]
            rel = np.abs(pl) / he[None, :]
            axis = np.argmax(rel, axis=-1)
            nl = np.zeros_like(pl)
            ar = np.arange(pl.shape[0])
            nl[ar, axis] = np.where(pl[ar, axis] >= 0.0, 1.0, -1.0)
            n_out[valid] = _quat_rot_vec(gquat, nl)
        return t, n_out

    if kind == 2:
        # Capsule along local Z: radius = size[0], half_len = size[1]
        r = np.float32(max(float(gsize[0]), 1e-6))
        hl = np.float32(max(float(gsize[1]), 0.0))
        best_t = t_inf.copy()
        best_nl = np.zeros((N, 3), dtype=np.float32)

        # Infinite cylinder side clamped to z in [-hl, hl]
        a = ld[:, 0] * ld[:, 0] + ld[:, 1] * ld[:, 1]
        b = lo[:, 0] * ld[:, 0] + lo[:, 1] * ld[:, 1]
        c = lo[:, 0] * lo[:, 0] + lo[:, 1] * lo[:, 1] - r * r
        disc = b * b - a * c
        cyl_ok = (a > 1e-10) & (disc >= 0.0)
        if np.any(cyl_ok):
            sq = np.sqrt(np.maximum(disc, 0.0))
            safe_a = np.where(a > 1e-10, a, 1.0)
            tc0 = (-b - sq) / safe_a
            tc1 = (-b + sq) / safe_a
            for tc in (tc0, tc1):
                z_hit = lo[:, 2] + tc * ld[:, 2]
                ok = cyl_ok & (tc > eps) & (tc < best_t) & (np.abs(z_hit) <= hl)
                if np.any(ok):
                    best_t[ok] = tc[ok]
                    px = lo[ok, 0] + tc[ok] * ld[ok, 0]
                    py = lo[ok, 1] + tc[ok] * ld[ok, 1]
                    best_nl[ok, 0] = px / r
                    best_nl[ok, 1] = py / r
                    best_nl[ok, 2] = 0.0

        # Two hemispherical end-caps at z = +hl and z = -hl
        for cz in (-hl, hl):
            ocx = lo[:, 0]
            ocy = lo[:, 1]
            ocz = lo[:, 2] - cz
            sb = ocx * ld[:, 0] + ocy * ld[:, 1] + ocz * ld[:, 2]
            sc = ocx * ocx + ocy * ocy + ocz * ocz - r * r
            sdisc = sb * sb - sc
            sok = sdisc >= 0.0
            if np.any(sok):
                ssq = np.sqrt(np.maximum(sdisc, 0.0))
                ts0 = -sb - ssq
                ts1 = -sb + ssq
                ts = np.where(ts0 > eps, ts0, np.where(ts1 > eps, ts1, np.float32(np.inf)))
                ok = sok & (ts > eps) & (ts < best_t)
                if np.any(ok):
                    best_t[ok] = ts[ok]
                    pl = lo[ok] + ts[ok, None] * ld[ok]
                    nl = pl.copy()
                    nl[:, 2] -= cz
                    nl /= np.maximum(np.linalg.norm(nl, axis=-1, keepdims=True), 1e-8)
                    best_nl[ok] = nl

        valid = np.isfinite(best_t)
        if np.any(valid):
            n_out[valid] = _quat_rot_vec(gquat, best_nl[valid])
        return best_t, n_out

    if kind == 3:
        # Cylinder along local Z: radius = size[0], half_len = size[1]
        r = np.float32(max(float(gsize[0]), 1e-6))
        hl = np.float32(max(float(gsize[1]), 1e-6))
        best_t = t_inf.copy()
        best_nl = np.zeros((N, 3), dtype=np.float32)

        a = ld[:, 0] * ld[:, 0] + ld[:, 1] * ld[:, 1]
        b = lo[:, 0] * ld[:, 0] + lo[:, 1] * ld[:, 1]
        c = lo[:, 0] * lo[:, 0] + lo[:, 1] * lo[:, 1] - r * r
        disc = b * b - a * c
        cyl_ok = (a > 1e-10) & (disc >= 0.0)
        if np.any(cyl_ok):
            sq = np.sqrt(np.maximum(disc, 0.0))
            safe_a = np.where(a > 1e-10, a, 1.0)
            for tc in ((-b - sq) / safe_a, (-b + sq) / safe_a):
                z_hit = lo[:, 2] + tc * ld[:, 2]
                ok = cyl_ok & (tc > eps) & (tc < best_t) & (np.abs(z_hit) <= hl)
                if np.any(ok):
                    best_t[ok] = tc[ok]
                    best_nl[ok, 0] = (lo[ok, 0] + tc[ok] * ld[ok, 0]) / r
                    best_nl[ok, 1] = (lo[ok, 1] + tc[ok] * ld[ok, 1]) / r
                    best_nl[ok, 2] = 0.0

        # Flat caps at z = ±hl
        dz_ok = np.abs(ld[:, 2]) > 1e-8
        safe_dz = np.where(dz_ok, ld[:, 2], 1.0)
        for sign_z in (-1.0, 1.0):
            cz = sign_z * hl
            tc = (cz - lo[:, 2]) / safe_dz
            px = lo[:, 0] + tc * ld[:, 0]
            py = lo[:, 1] + tc * ld[:, 1]
            ok = dz_ok & (tc > eps) & (tc < best_t) & ((px * px + py * py) <= r * r)
            if np.any(ok):
                best_t[ok] = tc[ok]
                best_nl[ok, 0] = 0.0
                best_nl[ok, 1] = 0.0
                best_nl[ok, 2] = np.float32(sign_z)

        valid = np.isfinite(best_t)
        if np.any(valid):
            n_out[valid] = _quat_rot_vec(gquat, best_nl[valid])
        return best_t, n_out

    return t_inf, n_out


def _shade_pbr(
    rd: np.ndarray,          # [N, 3]
    normal: np.ndarray,      # [N, 3]
    albedo: np.ndarray,      # [N, 3]
    roughness: np.ndarray,   # [N]
    metallic: np.ndarray,    # [N]
    shadow_vis: np.ndarray,  # [N] in [0, 1]
    sun_dir: np.ndarray,     # [3]
    sun_rgb: np.ndarray,     # [3]
    sky_rgb: np.ndarray,     # [3]
    ground_rgb: np.ndarray,  # [3]
    ambient_scale: float,
) -> np.ndarray:
    """Physically based Lambertian + Blinn-Phong + hemisphere ambient shading."""
    # Ensure normal faces camera ray
    ndotv = np.sum(normal * (-rd), axis=-1)
    n = np.where(ndotv[:, None] >= 0.0, normal, -normal)
    ndotl = np.maximum(0.0, np.sum(n * sun_dir[None, :], axis=-1))

    # Hemisphere ambient: blend ground_rgb (n.z = -1) to sky_rgb (n.z = +1)
    hemi_t = 0.5 * (n[:, 2] + 1.0)
    hemi_col = ground_rgb[None, :] * (1.0 - hemi_t[:, None]) + sky_rgb[None, :] * hemi_t[:, None]
    ambient = float(ambient_scale) * albedo * hemi_col

    # Diffuse (energy-conserving metallic attenuation)
    kd = (1.0 - metallic)[:, None] * albedo
    diffuse = kd * (shadow_vis * ndotl)[:, None] * sun_rgb[None, :]

    # Blinn-Phong specular (exact lockstep with gpu_render.gpu)
    half_v = sun_dir[None, :] - rd
    half_v = half_v / np.maximum(np.linalg.norm(half_v, axis=-1, keepdims=True), 1e-8)
    ndoth = np.maximum(0.0, np.sum(n * half_v, axis=-1))
    r_clamped = np.clip(roughness, 0.04, 1.0)
    shininess = np.maximum(2.0, 2.0 / (r_clamped * r_clamped) - 2.0)
    f0 = 0.04 * (1.0 - metallic)[:, None] + albedo * metallic[:, None]
    spec_lobe = (ndoth ** shininess) * ((shininess + 8.0) / (8.0 * math.pi)) * ndotl * shadow_vis
    spec_lobe = np.where(ndotl > 0.0, spec_lobe, np.float32(0.0))
    specular = f0 * spec_lobe[:, None] * sun_rgb[None, :]

    return np.maximum(0.0, ambient + diffuse + specular).astype(np.float32)


def _apply_procedural_material(
    hit_pos: np.ndarray,
    albedo: np.ndarray,
    roughness: np.ndarray,
    mat_mode: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic procedural PBR albedo/roughness modulation matching V4.1 material modes 1..4."""
    if mat_mode == 1:
        # Walnut/oak wood grain rings along X/Y
        r_ring = np.sqrt((hit_pos[:, 0] * 14.0) ** 2 + (hit_pos[:, 1] * 4.0) ** 2)
        wave = 0.5 + 0.5 * np.sin(r_ring + 1.8 * np.sin(hit_pos[:, 2] * 9.0 + hit_pos[:, 0] * 6.0))
        grain = (0.72 + 0.32 * wave).astype(np.float32)
        return np.clip(albedo * grain[:, None], 0.0, 1.0), np.clip(roughness * (0.90 + 0.20 * (1.0 - wave)), 0.04, 1.0).astype(np.float32)
    if mat_mode == 2:
        # Veined marble/stone
        v = np.sin(hit_pos[:, 0] * 12.0 + 3.0 * np.sin(hit_pos[:, 1] * 9.0 + hit_pos[:, 2] * 7.0))
        vein = np.power(np.abs(v), 0.35).astype(np.float32)
        return np.clip(albedo * (0.68 + 0.34 * vein)[:, None], 0.0, 1.0), np.clip(roughness * (0.75 + 0.25 * (1.0 - vein)), 0.04, 1.0).astype(np.float32)
    if mat_mode == 3:
        # Brushed metallic anisotropic streaks
        streak = 0.5 + 0.5 * np.sin(hit_pos[:, 0] * 65.0 + hit_pos[:, 2] * 12.0)
        mod = (0.88 + 0.18 * streak).astype(np.float32)
        return np.clip(albedo * mod[:, None], 0.0, 1.0), np.clip(roughness * (0.85 + 0.25 * streak), 0.04, 1.0).astype(np.float32)
    if mat_mode == 4:
        # Woven fabric / ceramic micro-speckle
        wx = np.sin(hit_pos[:, 0] * 50.0)
        wy = np.sin(hit_pos[:, 1] * 50.0 + hit_pos[:, 2] * 50.0)
        weave = (0.84 + 0.16 * (0.5 + 0.5 * wx * wy)).astype(np.float32)
        return np.clip(albedo * weave[:, None], 0.0, 1.0), np.clip(roughness + 0.08 * (1.0 - weave), 0.04, 1.0).astype(np.float32)
    return albedo, roughness


def render_cpu_reference(
    cam_params: CameraSpec | Sequence[CameraSpec] | np.ndarray,
    dr_params: VisualDRConfig | np.ndarray,
    width: int,
    height: int,
    *,
    geom_data: np.ndarray | None = None,
    mesh_verts: np.ndarray | None = None,
    mesh_tris: np.ndarray | None = None,
    mesh_mat: MeshMaterialSpec | np.ndarray | None = None,
    frame_seed: int = 0,
    enable_mesh: bool = False,
    enable_post: bool | int = True,
    aces_tonemap: bool = False,
) -> dict[str, np.ndarray]:
    """Exact vectorized NumPy analytical mirror of Chrono V4 GPU Render2Sim2Real kernels.

    Returns dict with keys:
      - `rgb_u8`: `uint8[B, C, H, W, 3]`
      - `rgb_f32`: `float32[B, C, H, W, 3]` (linear HDR radiance before tone-map)
      - `depth_f32`: `float32[B, C, H, W]`
      - `seg_i32`: `int32[B, C, H, W]`
    """
    if isinstance(cam_params, np.ndarray):
        cams = np.asarray(cam_params, dtype=np.float32)
        if cams.ndim == 1:
            cams = cams[None, None, :]
        elif cams.ndim == 2:
            cams = cams[None, :, :]
    else:
        B_hint = int(dr_params.shape[0]) if (isinstance(dr_params, np.ndarray) and dr_params.ndim == 2) else 1
        cams = pack_cameras(cam_params, B=B_hint)
    B, C, _ = cams.shape
    if isinstance(dr_params, VisualDRConfig):
        dr = dr_params.nominal_batch(B)
    else:
        dr = np.asarray(dr_params, dtype=np.float32)
        if dr.ndim == 1:
            dr = np.broadcast_to(dr[None, :], (B, _DR_STRIDE)).copy()

    W = int(width)
    H = int(height)
    N = H * W

    rgb_f32 = np.zeros((B, C, H, W, 3), dtype=np.float32)
    depth_f32 = np.zeros((B, C, H, W), dtype=np.float32)
    seg_i32 = np.full((B, C, H, W), -1, dtype=np.int32)
    rgb_u8 = np.zeros((B, C, H, W, 3), dtype=np.uint8)

    us = np.arange(W, dtype=np.float32) + np.float32(0.5)
    vs = np.arange(H, dtype=np.float32) + np.float32(0.5)
    uu, vv = np.meshgrid(us, vs, indexing="xy")  # [H, W]
    u_flat = uu.reshape((N,))
    v_flat = vv.reshape((N,))

    g_all = np.asarray(geom_data, dtype=np.float32) if (geom_data is not None and geom_data.size > 0) else None
    if g_all is not None and g_all.ndim == 2:
        g_all = np.broadcast_to(g_all[None, :, :], (B, g_all.shape[0], _GEOM_STRIDE))
    G = int(g_all.shape[1]) if g_all is not None else 0

    m_verts = np.asarray(mesh_verts, dtype=np.float32) if (enable_mesh and mesh_verts is not None) else None
    if m_verts is not None and m_verts.ndim == 2:
        m_verts = np.broadcast_to(m_verts[None, :, :], (B, m_verts.shape[0], 3))
    m_tris = np.asarray(mesh_tris, dtype=np.int32) if (enable_mesh and mesh_tris is not None) else None
    m_mat = pack_mesh_material(mesh_mat) if enable_mesh else None

    for b in range(B):
        sun_dir = dr[b, 0:3].copy()
        sn = float(np.linalg.norm(sun_dir))
        sun_dir = sun_dir / max(sn, 1e-8)
        sun_rgb = dr[b, 3:6]
        sky_rgb = dr[b, 6:9]
        ground_rgb = dr[b, 9:12]
        exposure = float(dr[b, 12])
        rgb_noise_std = float(dr[b, 13])
        depth_noise_std = float(dr[b, 14])
        depth_min = float(dr[b, 15])
        depth_max = float(dr[b, 16])
        floor_z = float(dr[b, 17])
        checker_scale = max(1e-4, float(dr[b, 18]))
        floor_rgb_a = dr[b, 19:22]
        floor_bright_b = float(dr[b, 22])
        ambient_scale = float(dr[b, 23])

        for c in range(C):
            cam = cams[b, c]
            c_pos = cam[0:3]
            c_right = cam[3:6]
            c_up = cam[6:9]
            c_fwd = cam[9:12]
            fx, fy, cx, cy = float(cam[12]), float(cam[13]), float(cam[14]), float(cam[15])

            dx_s = (u_flat - cx) / fx
            dy_s = (v_flat - cy) / fy
            rd = c_fwd[None, :] + dx_s[:, None] * c_right[None, :] - dy_s[:, None] * c_up[None, :]
            rd = rd / np.maximum(np.linalg.norm(rd, axis=-1, keepdims=True), 1e-8)
            ro = np.broadcast_to(c_pos[None, :], (N, 3))

            best_t = np.full((N,), np.float32(depth_max), dtype=np.float32)
            hit_any = np.zeros((N,), dtype=bool)
            hit_n = np.zeros((N, 3), dtype=np.float32)
            hit_albedo = np.zeros((N, 3), dtype=np.float32)
            hit_rough = np.full((N,), np.float32(0.5), dtype=np.float32)
            hit_metal = np.zeros((N,), dtype=np.float32)
            hit_seg = np.full((N,), -1, dtype=np.int32)
            hit_geom = np.full((N,), -1, dtype=np.int32)
            is_floor = np.zeros((N,), dtype=bool)

            # 1. Infinite checkerboard floor at z = floor_z (active if floor_z > -1e5)
            if floor_z > -1e5:
                dz = rd[:, 2]
                floor_valid = np.abs(dz) > 1e-7
                safe_dz = np.where(floor_valid, dz, 1.0)
                t_fl = (np.float32(floor_z) - ro[:, 2]) / safe_dz
                fl_hit = floor_valid & (t_fl > 1e-4) & (t_fl < best_t)
                if np.any(fl_hit):
                    best_t[fl_hit] = t_fl[fl_hit]
                    hit_any[fl_hit] = True
                    is_floor[fl_hit] = True
                    hit_n[fl_hit, 0] = 0.0
                    hit_n[fl_hit, 1] = 0.0
                    hit_n[fl_hit, 2] = np.where(dz[fl_hit] > 0.0, np.float32(-1.0), np.float32(1.0))
                    px = ro[fl_hit, 0] + t_fl[fl_hit] * rd[fl_hit, 0]
                    py = ro[fl_hit, 1] + t_fl[fl_hit] * rd[fl_hit, 1]
                    chk = (np.floor(px * checker_scale).astype(np.int64) + np.floor(py * checker_scale).astype(np.int64)) & 1
                    col_fl = np.where(
                        chk[:, None] == 0,
                        floor_rgb_a[None, :],
                        (floor_rgb_a * floor_bright_b)[None, :],
                    )
                    hit_albedo[fl_hit] = col_fl
                    hit_rough[fl_hit] = 0.75
                    hit_metal[fl_hit] = 0.0
                    hit_seg[fl_hit] = 0

            # 2. Rigid primitives
            for g in range(G):
                gd = g_all[b, g]  # type: ignore[index]
                kind = int(round(float(gd[0])))
                tg, ng = _intersect_geom_rays(ro, rd, kind, gd[1:4], gd[4:8], gd[8:11])
                better = (tg > 1e-4) & (tg < best_t)
                if np.any(better):
                    best_t[better] = tg[better]
                    hit_any[better] = True
                    is_floor[better] = False
                    ng_b = ng[better]
                    flip_n = np.sum(ng_b * rd[better], axis=-1) > 0.0
                    if np.any(flip_n):
                        ng_b = np.where(flip_n[:, None], -ng_b, ng_b)
                    hit_n[better] = ng_b
                    hit_geom[better] = g
                    mat_mode = int(round(float(gd[17]))) if gd.shape[0] > 17 else 0
                    if mat_mode in (1, 2, 3, 4):
                        hp = ro[better] + tg[better, None] * rd[better]
                        alb_b = np.broadcast_to(gd[11:14][None, :], (hp.shape[0], 3)).astype(np.float32)
                        r_b = np.full((hp.shape[0],), gd[14], dtype=np.float32)
                        alb_b, r_b = _apply_procedural_material(hp, alb_b, r_b, mat_mode)
                        hit_albedo[better] = alb_b
                        hit_rough[better] = r_b
                    else:
                        hit_albedo[better] = gd[11:14]
                        hit_rough[better] = gd[14]
                    hit_metal[better] = gd[15]
                    hit_seg[better] = int(round(float(gd[16])))

            # 3. Soft analytical shadow ray against rigid primitives (sun visibility)
            shadow_vis = np.ones((N,), dtype=np.float32)
            if G > 0 and np.any(hit_any):
                ndotl_h = np.sum(hit_n * sun_dir[None, :], axis=-1)
                idx_h = np.nonzero(hit_any & (ndotl_h > 0.0))[0]
                if idx_h.size > 0:
                    sh_ro = ro[idx_h] + best_t[idx_h, None] * rd[idx_h] + np.float32(2e-3) * hit_n[idx_h]
                    sh_rd = np.broadcast_to(sun_dir[None, :], sh_ro.shape)
                    occluded = np.zeros((idx_h.shape[0],), dtype=bool)
                    for g in range(G):
                        gd = g_all[b, g]  # type: ignore[index]
                        kind = int(round(float(gd[0])))
                        ts, _ = _intersect_geom_rays(sh_ro, sh_rd, kind, gd[1:4], gd[4:8], gd[8:11])
                        occluded |= (hit_geom[idx_h] != g) & (ts > 1e-3) & (ts < 1e18)
                    shadow_vis[idx_h] = np.where(occluded, np.float32(0.25), np.float32(1.0))

            # 4. Shade rigid + floor hits and sky gradient background
            sky_t = np.clip(0.5 * (rd[:, 2] + 1.0), 0.0, 1.0)
            hdr = ground_rgb[None, :] * (1.0 - sky_t[:, None]) + sky_rgb[None, :] * sky_t[:, None]
            if np.any(hit_any):
                idx_h = np.nonzero(hit_any)[0]
                hdr[idx_h] = _shade_pbr(
                    rd[idx_h],
                    hit_n[idx_h],
                    hit_albedo[idx_h],
                    hit_rough[idx_h],
                    hit_metal[idx_h],
                    shadow_vis[idx_h],
                    sun_dir,
                    sun_rgb,
                    sky_rgb,
                    ground_rgb,
                    ambient_scale,
                )

            # 5. Optional deformable V3 soft-body / cloth triangle mesh (Möller–Trumbore)
            if enable_mesh and m_verts is not None and m_tris is not None and m_tris.shape[0] > 0:
                vb = m_verts[b]  # [V, 3]
                mesh_hit = np.zeros((N,), dtype=bool)
                mesh_n = np.zeros((N, 3), dtype=np.float32)
                double_sided = float(m_mat[6]) > 0.5  # type: ignore[index]
                for ti in range(m_tris.shape[0]):
                    i0, i1, i2 = int(m_tris[ti, 0]), int(m_tris[ti, 1]), int(m_tris[ti, 2])
                    v0 = vb[i0]
                    e1 = vb[i1] - v0
                    e2 = vb[i2] - v0
                    pvec = np.cross(rd, e2[None, :])
                    det = np.sum(e1[None, :] * pvec, axis=-1)
                    if double_sided:
                        det_ok = np.abs(det) > 1e-8
                    else:
                        det_ok = det > 1e-8
                    if not np.any(det_ok):
                        continue
                    safe_det = np.where(det_ok, det, 1.0)
                    inv_det = 1.0 / safe_det
                    tvec = ro - v0[None, :]
                    u_b = np.sum(tvec * pvec, axis=-1) * inv_det
                    qvec = np.cross(tvec, e1[None, :])
                    v_b = np.sum(rd * qvec, axis=-1) * inv_det
                    t_tri = np.sum(e2[None, :] * qvec, axis=-1) * inv_det
                    ok = det_ok & (u_b >= 0.0) & (v_b >= 0.0) & ((u_b + v_b) <= 1.0) & (t_tri > 1e-4) & (t_tri < best_t)
                    if np.any(ok):
                        fn = np.cross(e1, e2)
                        fn_l = float(np.linalg.norm(fn))
                        fn = fn / max(fn_l, 1e-8)
                        best_t[ok] = t_tri[ok]
                        mesh_hit[ok] = True
                        mesh_n[ok] = fn

                if np.any(mesh_hit):
                    idx_m = np.nonzero(mesh_hit)[0]
                    m_alb = np.broadcast_to(m_mat[0:3][None, :], (idx_m.shape[0], 3))  # type: ignore[index]
                    m_r = np.full((idx_m.shape[0],), m_mat[3], dtype=np.float32)  # type: ignore[index]
                    m_m = np.full((idx_m.shape[0],), m_mat[4], dtype=np.float32)  # type: ignore[index]
                    hdr[idx_m] = _shade_pbr(
                        rd[idx_m],
                        mesh_n[idx_m],
                        m_alb,
                        m_r,
                        m_m,
                        np.ones((idx_m.shape[0],), dtype=np.float32),
                        sun_dir,
                        sun_rgb,
                        sky_rgb,
                        ground_rgb,
                        ambient_scale,
                    )
                    hit_seg[idx_m] = int(round(float(m_mat[5])))  # type: ignore[index]

            # Store HDR + pre-post buffers
            rgb_f32[b, c] = hdr.reshape((H, W, 3))
            dep_out = best_t.copy()

            # 6. Post-processing: exposure + Reinhard (mode=1) or ACES Filmic (mode=2) + sRGB gamma + sensor noise
            if isinstance(enable_post, bool):
                post_mode = (2 if aces_tonemap else 1) if enable_post else 0
            else:
                post_mode = int(enable_post)
                if post_mode == 1 and aces_tonemap:
                    post_mode = 2
            if post_mode > 0:
                rad = np.maximum(0.0, hdr * np.float32(max(exposure, 0.0)))
                if post_mode == 2:
                    # Narkowicz ACES Filmic PBR tone-mapping curve
                    tm = np.clip(
                        (rad * (np.float32(2.51) * rad + np.float32(0.03)))
                        / (rad * (np.float32(2.43) * rad + np.float32(0.59)) + np.float32(0.14)),
                        0.0,
                        1.0,
                    )
                else:
                    tm = rad / (np.float32(1.0) + rad)
                srgb = np.power(np.clip(tm, 0.0, 1.0), np.float32(1.0 / 2.2))

                base_idx = np.uint32(((b * C + c) * N)) + np.arange(N, dtype=np.uint32)
                if rgb_noise_std > 0.0:
                    g0, g1 = _box_muller_noise(base_idx, frame_seed, 1)
                    g2, _ = _box_muller_noise(base_idx, frame_seed, 2)
                    srgb[:, 0] += np.float32(rgb_noise_std) * g0
                    srgb[:, 1] += np.float32(rgb_noise_std) * g1
                    srgb[:, 2] += np.float32(rgb_noise_std) * g2
                if depth_noise_std > 0.0:
                    _, gd_n = _box_muller_noise(base_idx, frame_seed, 3)
                    dep_out = dep_out + np.float32(depth_noise_std) * gd_n

                srgb = np.clip(srgb, 0.0, 1.0)
                rgb_u8[b, c] = np.floor(srgb * 255.0 + 0.5).astype(np.uint8).reshape((H, W, 3))
                dep_out = np.clip(dep_out, np.float32(depth_min), np.float32(depth_max))
            else:
                rgb_u8[b, c] = np.floor(np.clip(hdr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).reshape((H, W, 3))

            depth_f32[b, c] = dep_out.reshape((H, W))
            seg_i32[b, c] = hit_seg.reshape((H, W))

    return {
        "rgb_u8": rgb_u8,
        "rgb_f32": rgb_f32,
        "depth_f32": depth_f32,
        "seg_i32": seg_i32,
    }


# ---------------------------------------------------------------------------
# 6. Semantic 2D Bounding Boxes & VLM Scene-Graph Builder
# ---------------------------------------------------------------------------

def _extract_bboxes_single(
    seg_hw: np.ndarray,
    id_to_label: dict[int, str] | None,
    *,
    include_background: bool,
    include_floor: bool,
    min_pixels: int,
    depth_hw: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    H, W = int(seg_hw.shape[0]), int(seg_hw.shape[1])
    if H == 0 or W == 0:
        return []
    total_px = float(max(1, H * W))
    flat = np.asarray(seg_hw, dtype=np.int32).ravel()

    if include_background and include_floor:
        valid_idx = np.arange(flat.size, dtype=np.intp)
        sids = flat
    else:
        if include_background:
            mask = flat != 0
        elif include_floor:
            mask = flat >= 0
        else:
            mask = flat > 0
        valid_idx = np.flatnonzero(mask)
        if valid_idx.size == 0:
            return []
        sids = flat[valid_idx]

    min_sid = int(sids.min())
    max_sid = int(sids.max())
    span = max_sid - min_sid + 1

    # Single-pass O(H*W) dense bincount + ufunc.at path (zero np.unique, zero K full-image scans)
    if span <= 65536:
        inv = (sids - min_sid).astype(np.intp, copy=False)
        n_bins = span
        slot_to_sid: np.ndarray | None = None
    else:
        uniq, inv = np.unique(sids, return_inverse=True)
        n_bins = int(uniq.size)
        slot_to_sid = uniq

    counts = np.bincount(inv, minlength=n_bins)
    present = np.flatnonzero(counts >= int(min_pixels))
    if present.size == 0:
        return []

    xs = (valid_idx % W).astype(np.int32, copy=False)
    ys = (valid_idx // W).astype(np.int32, copy=False)
    sum_x = np.bincount(inv, weights=xs.astype(np.float64), minlength=n_bins)
    sum_y = np.bincount(inv, weights=ys.astype(np.float64), minlength=n_bins)

    x_min = np.full(n_bins, W, dtype=np.int32)
    x_max = np.full(n_bins, -1, dtype=np.int32)
    y_min = np.full(n_bins, H, dtype=np.int32)
    y_max = np.full(n_bins, -1, dtype=np.int32)
    np.minimum.at(x_min, inv, xs)
    np.maximum.at(x_max, inv, xs)
    np.minimum.at(y_min, inv, ys)
    np.maximum.at(y_max, inv, ys)

    d_min: np.ndarray | None = None
    fin_counts: np.ndarray | None = None
    fin_starts: np.ndarray | None = None
    d_grouped: np.ndarray | None = None
    if depth_hw is not None:
        d_flat = np.asarray(depth_hw, dtype=np.float32).ravel()
        d_val = d_flat[valid_idx] if valid_idx.size != d_flat.size else d_flat
        fin = np.isfinite(d_val)
        d_min = np.full(n_bins, np.inf, dtype=np.float64)
        inv_f = inv[fin]
        d_f = d_val[fin]
        fin_counts = np.bincount(inv_f, minlength=n_bins)
        if d_f.size > 0:
            np.minimum.at(d_min, inv_f, d_f)
            order = np.argsort(inv_f, kind="stable")
            d_grouped = d_f[order]
            fin_starts = np.empty(n_bins + 1, dtype=np.intp)
            fin_starts[0] = 0
            np.cumsum(fin_counts, out=fin_starts[1:])

    inv_w = 1.0 / float(W)
    inv_h = 1.0 / float(H)
    boxes: list[dict[str, Any]] = []
    for slot_raw in present:
        s_i = int(slot_raw)
        sid = int(slot_to_sid[s_i]) if slot_to_sid is not None else (s_i + min_sid)
        area = int(counts[s_i])
        x0, x1 = int(x_min[s_i]), int(x_max[s_i])
        y0, y1 = int(y_min[s_i]), int(y_max[s_i])
        cx = (float(sum_x[s_i]) / float(area) + 0.5) * inv_w
        cy = (float(sum_y[s_i]) / float(area) + 0.5) * inv_h
        label = id_to_label.get(sid, f"object_{sid}") if id_to_label is not None else f"object_{sid}"
        box: dict[str, Any] = {
            "seg_id": sid,
            "label": label,
            "bbox_xyxy": [x0 * inv_w, y0 * inv_h, (x1 + 1) * inv_w, (y1 + 1) * inv_h],
            "bbox_px": [x0, y0, x1, y1],
            "centroid_xy": [cx, cy],
            "pixel_area": area,
            "visible_fraction": area / total_px,
        }
        if depth_hw is not None:
            c_f = int(fin_counts[s_i]) if fin_counts is not None else 0
            if c_f > 0 and d_grouped is not None and fin_starts is not None and d_min is not None:
                sl = d_grouped[int(fin_starts[s_i]) : int(fin_starts[s_i + 1])]
                mid = c_f >> 1
                if c_f == 1:
                    med_d = float(sl[0])
                elif (c_f & 1) != 0:
                    sl.partition(mid)
                    med_d = float(sl[mid])
                else:
                    sl.partition((mid - 1, mid))
                    med_d = 0.5 * (float(sl[mid - 1]) + float(sl[mid]))
                box["median_depth_m"] = med_d
                box["min_depth_m"] = float(d_min[s_i])
            else:
                box["median_depth_m"] = float("nan")
                box["min_depth_m"] = float("nan")
        boxes.append(box)
    boxes.sort(key=lambda d: (-d["pixel_area"], d["seg_id"]))
    return boxes


def extract_semantic_bboxes_3d_cpu(
    seg_i32: np.ndarray,
    depth_f32: np.ndarray,
    cam_params: CameraSpec | Sequence[CameraSpec] | np.ndarray,
    id_to_label: dict[int, str] | None = None,
    *,
    include_floor: bool = False,
    min_pixels: int = 1,
    max_seg_ids: int | None = None,
) -> list[list[list[dict[str, Any]]]]:
    """Single-pass vectorized CPU reference mirror of `ChronoRendererGPU.extract_bboxes_3d`."""
    seg = np.asarray(seg_i32, dtype=np.int32)
    dep = np.asarray(depth_f32, dtype=np.float32)
    if seg.ndim == 2:
        seg = seg[None, None, :, :]
        dep = dep[None, None, :, :]
    elif seg.ndim == 3:
        seg = seg[None, :, :, :]
        dep = dep[None, :, :, :]
    if seg.ndim != 4 or seg.shape != dep.shape:
        raise ValueError(f"Expected matching 2D/3D/4D seg and depth arrays, got {seg.shape} vs {dep.shape}")
    B, C, H, W = seg.shape
    cams = pack_cameras(cam_params, B=B)
    if cams.shape != (B, C, _CAM_STRIDE):
        raise ValueError(f"cam_params shape {cams.shape} does not match ({B}, {C}, 16)")

    us = np.arange(W, dtype=np.float32) + np.float32(0.5)
    vs = np.arange(H, dtype=np.float32) + np.float32(0.5)
    uu, vv = np.meshgrid(us, vs, indexing="xy")
    u_flat = uu.ravel()
    v_flat = vv.ravel()
    total_px = float(max(1, H * W))
    inv_w = 1.0 / float(W)
    inv_h = 1.0 / float(H)

    out_batch: list[list[list[dict[str, Any]]]] = []
    for b in range(B):
        env_cams: list[list[dict[str, Any]]] = []
        for c in range(C):
            flat_s = seg[b, c].ravel()
            flat_d = dep[b, c].ravel()
            mask = (flat_s >= 0) if include_floor else (flat_s > 0)
            if max_seg_ids is not None:
                mask = mask & (flat_s < int(max_seg_ids))
            valid_idx = np.flatnonzero(mask)
            if valid_idx.size == 0:
                env_cams.append([])
                continue
            sids = flat_s[valid_idx]
            min_sid = int(sids.min())
            max_sid = int(sids.max())
            span = max_sid - min_sid + 1
            if span <= 65536:
                inv = (sids - min_sid).astype(np.intp, copy=False)
                n_bins = span
                slot_to_sid: np.ndarray | None = None
            else:
                uniq, inv = np.unique(sids, return_inverse=True)
                n_bins = int(uniq.size)
                slot_to_sid = uniq

            counts = np.bincount(inv, minlength=n_bins)
            present = np.flatnonzero(counts >= int(min_pixels))
            if present.size == 0:
                env_cams.append([])
                continue

            xs = (valid_idx % W).astype(np.int32, copy=False)
            ys = (valid_idx // W).astype(np.int32, copy=False)
            sum_x = np.bincount(inv, weights=xs.astype(np.float64), minlength=n_bins)
            sum_y = np.bincount(inv, weights=ys.astype(np.float64), minlength=n_bins)
            x_min = np.full(n_bins, W, dtype=np.int32)
            x_max = np.full(n_bins, -1, dtype=np.int32)
            y_min = np.full(n_bins, H, dtype=np.int32)
            y_max = np.full(n_bins, -1, dtype=np.int32)
            np.minimum.at(x_min, inv, xs)
            np.maximum.at(x_max, inv, xs)
            np.minimum.at(y_min, inv, ys)
            np.maximum.at(y_max, inv, ys)

            cam = cams[b, c]
            fx = float(cam[12]) if abs(float(cam[12])) > 1e-6 else 1.0
            fy = float(cam[13]) if abs(float(cam[13])) > 1e-6 else 1.0
            dx_s = (u_flat[valid_idx] - np.float32(cam[14])) / np.float32(fx)
            dy_s = (v_flat[valid_idx] - np.float32(cam[15])) / np.float32(fy)
            rd = cam[9:12][None, :] + dx_s[:, None] * cam[3:6][None, :] - dy_s[:, None] * cam[6:9][None, :]
            rd_n = np.linalg.norm(rd, axis=-1, keepdims=True)
            rd = np.where(rd_n > 1e-8, rd / np.maximum(rd_n, 1e-8), cam[9:12][None, :])

            dv = flat_d[valid_idx]
            dep_ok = np.isfinite(dv) & (dv >= 0.0)
            dv_use = np.where(dep_ok, np.maximum(dv, np.float32(0.0)), np.float32(0.0))
            pw = cam[0:3][None, :] + dv_use[:, None] * rd
            pw = np.where(dep_ok[:, None], pw, np.float32(0.0))

            d_min = np.full(n_bins, np.inf, dtype=np.float64)
            if np.any(dep_ok):
                np.minimum.at(d_min, inv[dep_ok], dv_use[dep_ok])
            sum_d = np.bincount(inv, weights=dv_use.astype(np.float64), minlength=n_bins)
            sum_wx = np.bincount(inv, weights=pw[:, 0].astype(np.float64), minlength=n_bins)
            sum_wy = np.bincount(inv, weights=pw[:, 1].astype(np.float64), minlength=n_bins)
            sum_wz = np.bincount(inv, weights=pw[:, 2].astype(np.float64), minlength=n_bins)

            objs: list[dict[str, Any]] = []
            for slot_raw in present:
                s_i = int(slot_raw)
                sid = int(slot_to_sid[s_i]) if slot_to_sid is not None else (s_i + min_sid)
                area = int(counts[s_i])
                x0, x1 = int(x_min[s_i]), int(x_max[s_i])
                y0, y1 = int(y_min[s_i]), int(y_max[s_i])
                inv_a = 1.0 / float(area)
                cx = (float(sum_x[s_i]) * inv_a + 0.5) * inv_w
                cy = (float(sum_y[s_i]) * inv_a + 0.5) * inv_h
                min_d = float(d_min[s_i]) if math.isfinite(float(d_min[s_i])) else float("nan")
                label = id_to_label.get(sid, f"object_{sid}") if id_to_label is not None else f"object_{sid}"
                objs.append(
                    {
                        "seg_id": sid,
                        "label": label,
                        "bbox_xyxy": [x0 * inv_w, y0 * inv_h, (x1 + 1) * inv_w, (y1 + 1) * inv_h],
                        "bbox_px": [x0, y0, x1, y1],
                        "centroid_xy": [cx, cy],
                        "pixel_area": area,
                        "visible_fraction": area / total_px,
                        "min_depth_m": min_d,
                        "mean_depth_m": float(sum_d[s_i]) * inv_a,
                        "centroid_3d": [
                            float(sum_wx[s_i]) * inv_a,
                            float(sum_wy[s_i]) * inv_a,
                            float(sum_wz[s_i]) * inv_a,
                        ],
                    }
                )
            objs.sort(key=lambda d: (-d["pixel_area"], d["seg_id"]))
            env_cams.append(objs)
        out_batch.append(env_cams)
    return out_batch


def extract_semantic_bboxes_2d(
    seg_i32: np.ndarray,
    id_to_label: dict[int, str] | None = None,
    *,
    include_background: bool = False,
    include_floor: bool = False,
    min_pixels: int = 1,
) -> Any:
    """Extract normalized 2D semantic bounding boxes, areas, and centroids from `seg_i32`.

    Accepts `[H, W]`, `[C, H, W]`, or `[B, C, H, W]` int32 masks and preserves batch nesting.
    """
    seg = np.asarray(seg_i32, dtype=np.int32)
    if seg.ndim == 2:
        return _extract_bboxes_single(
            seg, id_to_label, include_background=include_background, include_floor=include_floor, min_pixels=min_pixels
        )
    if seg.ndim == 3:
        return [
            _extract_bboxes_single(
                seg[c], id_to_label, include_background=include_background, include_floor=include_floor, min_pixels=min_pixels
            )
            for c in range(seg.shape[0])
        ]
    if seg.ndim == 4:
        return [
            [
                _extract_bboxes_single(
                    seg[b, c], id_to_label, include_background=include_background, include_floor=include_floor, min_pixels=min_pixels
                )
                for c in range(seg.shape[1])
            ]
            for b in range(seg.shape[0])
        ]
    raise ValueError(f"Expected seg_i32 with 2, 3, or 4 dims, got shape {seg.shape}")


def _scene_graph_single(
    seg_hw: np.ndarray,
    depth_hw: np.ndarray,
    id_to_label: dict[int, str] | None,
    *,
    include_floor: bool,
    min_pixels: int,
) -> dict[str, Any]:
    objects = _extract_bboxes_single(
        seg_hw,
        id_to_label,
        include_background=False,
        include_floor=include_floor,
        min_pixels=min_pixels,
        depth_hw=depth_hw,
    )

    relations: list[dict[str, Any]] = []
    n_obj = len(objects)
    if n_obj >= 2:
        cxs = np.array([o["centroid_xy"][0] for o in objects], dtype=np.float64)
        cys = np.array([o["centroid_xy"][1] for o in objects], dtype=np.float64)
        mds = np.array([o["median_depth_m"] for o in objects], dtype=np.float64)
        iu, ju = np.triu_indices(n_obj, k=1)
        dx = cxs[ju] - cxs[iu]
        dy = cys[ju] - cys[iu]
        dd = mds[ju] - mds[iu]
        dd_fin = np.isfinite(dd)
        c_x = np.where(dx > 0.05, 1, np.where(dx < -0.05, 2, 0))
        c_y = np.where(dy > 0.05, 1, np.where(dy < -0.05, 2, 0))
        c_d = np.where(dd_fin & (dd > 0.05), 1, np.where(dd_fin & (dd < -0.05), 2, 0))
        code = c_x + 3 * c_y + 9 * c_d
        active = np.flatnonzero(code)
        if active.size > 0:
            x_tok = ("", "left_of", "right_of")
            y_tok = ("", "above", "below")
            d_tok = ("", "in_front_of", "behind")
            lut: list[list[str]] = []
            for cd_i in range(3):
                for cy_i in range(3):
                    for cx_i in range(3):
                        r_list: list[str] = []
                        if cx_i:
                            r_list.append(x_tok[cx_i])
                        if cy_i:
                            r_list.append(y_tok[cy_i])
                        if cd_i:
                            r_list.append(d_tok[cd_i])
                        lut.append(r_list)
            labels = [o["label"] for o in objects]
            sids_l = [o["seg_id"] for o in objects]
            relations = [
                {
                    "subject": labels[i_o],
                    "subject_id": sids_l[i_o],
                    "object": labels[j_o],
                    "object_id": sids_l[j_o],
                    "relations": lut[c_o].copy(),
                }
                for i_o, j_o, c_o in zip(iu[active].tolist(), ju[active].tolist(), code[active].tolist())
            ]

    return {
        "image_size": [int(seg_hw.shape[1]), int(seg_hw.shape[0])],
        "objects": objects,
        "relations": relations,
    }


def build_scene_graph_json(
    seg_i32: np.ndarray,
    depth_f32: np.ndarray,
    id_to_label: dict[int, str] | None = None,
    *,
    as_json_str: bool = False,
    include_floor: bool = False,
    min_pixels: int = 1,
) -> Any:
    """Build structured VLM scene graph(s) with 2D bboxes, median depth, and spatial relations."""
    seg = np.asarray(seg_i32, dtype=np.int32)
    dep = np.asarray(depth_f32, dtype=np.float32)
    if seg.shape != dep.shape:
        raise ValueError(f"seg shape {seg.shape} must match depth shape {dep.shape}")

    if seg.ndim == 2:
        out: Any = _scene_graph_single(seg, dep, id_to_label, include_floor=include_floor, min_pixels=min_pixels)
    elif seg.ndim == 3:
        out = [
            _scene_graph_single(seg[c], dep[c], id_to_label, include_floor=include_floor, min_pixels=min_pixels)
            for c in range(seg.shape[0])
        ]
    elif seg.ndim == 4:
        out = [
            [
                _scene_graph_single(seg[b, c], dep[b, c], id_to_label, include_floor=include_floor, min_pixels=min_pixels)
                for c in range(seg.shape[1])
            ]
            for b in range(seg.shape[0])
        ]
    else:
        raise ValueError(f"Expected 2D, 3D, or 4D seg/depth arrays, got shape {seg.shape}")

    return json.dumps(out) if as_json_str else out


# ---------------------------------------------------------------------------
# 7. High-Level Multimodal Environment Wrapper (`ChronoRenderVecEnv`)
# ---------------------------------------------------------------------------

class ChronoRenderVecEnv:
    """High-level Render2Sim2Real vectorized environment returning multimodal observations.

    Combines any Chrono vectorized physics env (e.g. `ChronoVecEnv`) + `ChronoRendererGPU`
    (or CPU reference fallback) + `VisualDRConfig` + optional V3 soft-body / cloth mesh sync,
    returning:
      `{"rgb": uint8[B,C,H,W,3], "depth": float32[B,C,H,W], "seg": int32[B,C,H,W],
        "proprio": float32[B,D], "instruction": list[str]}`
    """

    def __init__(
        self,
        env: Any,
        cameras: CameraSpec | Sequence[CameraSpec] | np.ndarray,
        *,
        width: int = 128,
        height: int = 128,
        visual_dr: VisualDRConfig | None = None,
        dr_strength: float = 1.0,
        randomize_on_reset: bool = True,
        max_geoms: int = 64,
        max_verts: int = 0,
        max_tris: int = 0,
        soft_sim: Any | None = None,
        mesh_mat: MeshMaterialSpec | np.ndarray | None = None,
        geom_builder: Callable[[Any, dict[str, Any]], np.ndarray] | None = None,
        instructions: str | Sequence[str] = "complete the task",
        backend: str = "auto",
        device_id: int = -1,
        use_cpu_reference: bool = False,
        renderer: ChronoRendererGPU | None = None,
        aces_tonemap: bool = False,
        seed: int = 0,
    ) -> None:
        self.env = env
        self.num_envs = int(getattr(env, "num_envs", 1))
        self.width = int(width)
        self.height = int(height)
        self.cam_array = pack_cameras(cameras, self.num_envs)
        self.n_cams = int(self.cam_array.shape[1])
        self.visual_dr = visual_dr if visual_dr is not None else VisualDRConfig.clean_nominal()
        self.dr_strength = float(dr_strength)
        self.randomize_on_reset = bool(randomize_on_reset)
        self.soft_sim = soft_sim
        self.mesh_mat = pack_mesh_material(mesh_mat) if mesh_mat is not None else pack_mesh_material()
        self.geom_builder = geom_builder
        self.use_cpu_reference = bool(use_cpu_reference)
        self.aces_tonemap = bool(aces_tonemap)
        self._rng = np.random.default_rng(int(seed))
        self._frame_seed = int(seed)
        self._dr_batch = self.visual_dr.nominal_batch(self.num_envs)
        self._gpu_pack_g_total: int | None = None

        if isinstance(instructions, str):
            self.instructions = [instructions] * self.num_envs
        else:
            self.instructions = [str(s) for s in instructions]
            if len(self.instructions) == 1 and self.num_envs > 1:
                self.instructions = self.instructions * self.num_envs
            if len(self.instructions) != self.num_envs:
                raise ValueError(f"Expected {self.num_envs} instructions, got {len(self.instructions)}")

        self._owns_renderer = False
        self.renderer: ChronoRendererGPU | None = renderer
        if not self.use_cpu_reference and self.renderer is None:
            eff_max_v = max_verts
            eff_max_t = max_tris
            if self.soft_sim is not None and hasattr(self.soft_sim, "model"):
                eff_max_v = max(eff_max_v, int(self.soft_sim.model.n_verts))
                if hasattr(self.soft_sim.model, "tris"):
                    eff_max_t = max(eff_max_t, int(self.soft_sim.model.n_tris))
                elif hasattr(self.soft_sim.model, "surface_tris"):
                    eff_max_t = max(eff_max_t, int(self.soft_sim.model.surface_tris.shape[0]))
            self.renderer = ChronoRendererGPU(
                B=self.num_envs,
                n_cams=self.n_cams,
                width=self.width,
                height=self.height,
                max_geoms=max_geoms,
                max_verts=eff_max_v,
                max_tris=eff_max_t,
                backend=backend,
                device_id=device_id,
            )
            self._owns_renderer = True
            self.renderer.set_cameras(self.cam_array)
            self.renderer.set_visual_dr(self._dr_batch)

    def _read_live_qpos(self, proprio: np.ndarray | None) -> np.ndarray | None:
        if hasattr(self.env, "get_qpos") and callable(self.env.get_qpos):
            return np.asarray(self.env.get_qpos(), dtype=np.float32)
        sim = getattr(self.env, "sim", None)
        if sim is not None:
            st = None
            if hasattr(sim, "read_state") and callable(sim.read_state):
                st = sim.read_state()
            elif hasattr(sim, "get_state") and callable(sim.get_state):
                st = sim.get_state()
            if isinstance(st, dict) and "qpos" in st and st["qpos"] is not None:
                return np.asarray(st["qpos"], dtype=np.float32)
        if proprio is not None:
            p = np.asarray(proprio, dtype=np.float32)
            nq = int(self.env.md.nq)
            if p.ndim == 2 and p.shape[0] == self.num_envs and p.shape[1] >= nq:
                return p[:, :nq]
        return getattr(self.env, "_qpos", None)

    def _extract_geoms(self, info: dict[str, Any], proprio: np.ndarray | None = None) -> np.ndarray:
        if self.geom_builder is not None:
            return pack_geoms_for_render(self.geom_builder(self.env, info), B=self.num_envs)
        if hasattr(self.env, "get_render_geoms") and callable(self.env.get_render_geoms):
            return pack_geoms_for_render(self.env.get_render_geoms(), B=self.num_envs)
        if hasattr(self.env, "md") and isinstance(self.env.md, ChronoModelData):
            qpos = self._read_live_qpos(proprio)
            return pack_geoms_for_render(self.env.md, B=self.num_envs, qpos=qpos)
        return np.zeros((self.num_envs, 0, _GEOM_STRIDE), dtype=np.float32)

    def _try_gpu_sync_geoms(self) -> bool:
        """Zero-copy GPU pose pack from `env.sim` directly into `renderer`'s `d_geom_data`."""
        if (
            self.use_cpu_reference
            or self.renderer is None
            or self.geom_builder is not None
            or (hasattr(self.env, "get_render_geoms") and callable(self.env.get_render_geoms))
        ):
            return False
        sim = getattr(self.env, "sim", None)
        if sim is None or not bool(getattr(sim, "has_gpu_render_pack", False)):
            return False
        if not hasattr(self.renderer, "geom_device_ptr"):
            return False
        if int(getattr(sim, "B", -1)) != self.num_envs:
            return False

        def _norm_be(name: Any) -> str:
            s = str(name or "").strip().lower()
            return "rocm" if s == "hip" else s

        sim_be = _norm_be(getattr(sim, "backend_name", ""))
        ren_be = _norm_be(getattr(self.renderer, "backend_name", ""))
        if sim_be and ren_be and sim_be != ren_be:
            return False

        g_total = int(getattr(sim, "_render_g_total", 0))
        if g_total <= 0:
            if self._gpu_pack_g_total is None:
                self._gpu_pack_g_total = int(sim.upload_render_template())
            g_total = int(self._gpu_pack_g_total)
        else:
            self._gpu_pack_g_total = g_total

        if g_total <= 0:
            self.renderer.geom_device_ptr(n_geoms=0)
            return True
        d_ptr = self.renderer.geom_device_ptr(n_geoms=g_total)
        if d_ptr == 0:
            return False
        sim.sync_geoms_to_ptr(d_ptr, g_total=g_total, sync=True)
        return True

    def _render_obs(self, proprio: np.ndarray, info: dict[str, Any]) -> dict[str, Any]:
        enable_mesh = self.soft_sim is not None
        seed = self._frame_seed
        self._frame_seed = (self._frame_seed + 1) & 0xFFFFFFFF

        if not self.use_cpu_reference and self.renderer is not None:
            if not self._try_gpu_sync_geoms():
                geoms = self._extract_geoms(info, proprio=proprio)
                self.renderer.set_geoms(geoms)
            if enable_mesh:
                if hasattr(self.soft_sim, "_h"):
                    self.renderer.sync_mesh_from_soft(self.soft_sim, mesh_mat=self.mesh_mat)
                else:
                    # CPU reference soft/cloth solver fallback upload
                    verts = np.asarray(self.soft_sim.pos, dtype=np.float32)
                    tris = (
                        self.soft_sim.model.tris
                        if hasattr(self.soft_sim.model, "tris")
                        else self.soft_sim.model.surface_tris
                    )
                    self.renderer.set_mesh(verts, tris, self.mesh_mat)
            self.renderer.render(
                frame_seed=seed,
                enable_mesh=enable_mesh,
                enable_post=True,
                aces_tonemap=self.aces_tonemap,
            )
            rgb = self.renderer.read_rgb_u8()
            depth = self.renderer.read_depth_f32()
            seg = self.renderer.read_seg_i32()
        else:
            geoms = self._extract_geoms(info, proprio=proprio)
            m_verts = None
            m_tris = None
            if enable_mesh:
                if hasattr(self.soft_sim, "get_state"):
                    m_verts = self.soft_sim.get_state()["pos"]
                else:
                    m_verts = np.asarray(self.soft_sim.pos, dtype=np.float32)
                m_tris = (
                    self.soft_sim.model.tris
                    if hasattr(self.soft_sim.model, "tris")
                    else self.soft_sim.model.surface_tris
                )
            ref = render_cpu_reference(
                self.cam_array,
                self._dr_batch,
                self.width,
                self.height,
                geom_data=geoms,
                mesh_verts=m_verts,
                mesh_tris=m_tris,
                mesh_mat=self.mesh_mat,
                frame_seed=seed,
                enable_mesh=enable_mesh,
                enable_post=True,
                aces_tonemap=self.aces_tonemap,
            )
            rgb = ref["rgb_u8"]
            depth = ref["depth_f32"]
            seg = ref["seg_i32"]

        return {
            "rgb": rgb,
            "depth": depth,
            "seg": seg,
            "proprio": np.asarray(proprio, dtype=np.float32),
            "instruction": list(self.instructions),
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
            self._frame_seed = int(seed)
        if self.randomize_on_reset and self.dr_strength > 0.0:
            self._dr_batch = self.visual_dr.sample_batch(self.num_envs, self._rng, strength=self.dr_strength)
        else:
            self._dr_batch = self.visual_dr.nominal_batch(self.num_envs)
        if self.renderer is not None:
            self.renderer.set_visual_dr(self._dr_batch)

        res = self.env.reset(seed=seed, options=options) if options is not None else self.env.reset(seed=seed)
        proprio, info = res if isinstance(res, tuple) else (res, {})
        obs = self._render_obs(proprio, info)
        return obs, info

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        step_out = self.env.step(actions)
        if len(step_out) == 5:
            proprio, rew, term, trunc, info = step_out
            done = np.asarray(term, dtype=bool) | np.asarray(trunc, dtype=bool)
        else:
            proprio, rew, done, info = step_out
            term = np.asarray(done, dtype=bool)
            trunc = np.zeros_like(term)

        if self.randomize_on_reset and self.dr_strength > 0.0 and np.any(done):
            fresh = self.visual_dr.sample_batch(self.num_envs, self._rng, strength=self.dr_strength)
            self._dr_batch[done] = fresh[done]
            if self.renderer is not None:
                self.renderer.set_visual_dr(self._dr_batch)

        obs = self._render_obs(proprio, info)
        return obs, rew, term, trunc, info

    def get_torch_views(self, *, device: Any = None, allow_host_fallback: bool = False) -> dict[str, Any]:
        """Return zero-copy PyTorch CUDA tensor views from the active `ChronoRendererGPU`."""
        if self.renderer is None:
            raise RuntimeError("Zero-copy torch views require an active ChronoRendererGPU (use_cpu_reference=False)")
        return self.renderer.torch_views(device=device, allow_host_fallback=allow_host_fallback)

    def close(self) -> None:
        if self._owns_renderer and self.renderer is not None:
            self.renderer.close()
        if hasattr(self.env, "close") and callable(self.env.close):
            self.env.close()

    def __enter__(self) -> ChronoRenderVecEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "GEOM_KIND_TO_ID",
    "MATERIAL_MODE_TO_ID",
    "CameraSpec",
    "ChronoRenderVecEnv",
    "ChronoRendererGPU",
    "GeomVisualSpec",
    "MeshMaterialSpec",
    "VisualDRConfig",
    "build_scene_graph_json",
    "extract_semantic_bboxes_2d",
    "extract_semantic_bboxes_3d_cpu",
    "is_gpu_render_available",
    "pack_cameras",
    "pack_geoms_for_render",
    "pack_mesh_material",
    "render_cpu_reference",
]
