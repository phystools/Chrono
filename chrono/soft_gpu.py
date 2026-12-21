"""Chrono V3 Batched Multi-Vendor GPU Soft-Body & Cloth Clients (CUDA / ROCm / Apple Metal).

Wraps Chrono's matrix-free GPU Stable Neo-Hookean XPBD soft-body solver (`ChronoSoftBodyGPU`)
and ISA-aerodynamic XPBD cloth solver (`ChronoClothGPU`) compiled inside `chrono_all`
and driven through `chrono_physics_host` (`.dll`/`.so`/`.dylib`) with CUDA/HIP Graph capture.
"""

from __future__ import annotations

import ctypes
from ctypes import c_char_p, c_float, c_int, c_int32, c_uint32, c_void_p
from pathlib import Path

import numpy as np

from .autotune import resolve_gpu_module, shared_lib_path
from .cloth import ClothModelData
from .physics_config import AtmosphereConfig, compute_isa_air_density
from .soft_body import RigidPrimitive, SoftBodyModelData

_KIND_TO_FLOAT = {"sphere": 0.0, "box": 1.0, "capsule": 2.0}
_RB_STRIDE = 24


def pack_rigid_primitives(primitives: list[RigidPrimitive], B: int) -> np.ndarray:
    """Pack `list[RigidPrimitive]` into contiguous float32 `[B, R, 24]` device layout."""
    R = len(primitives)
    arr = np.zeros((B, R, _RB_STRIDE), dtype=np.float32)
    for r, p in enumerate(primitives):
        arr[:, r, 0] = _KIND_TO_FLOAT[p.kind]
        arr[:, r, 1:4] = p.pos.astype(np.float32)
        arr[:, r, 4:8] = p.quat.astype(np.float32)
        sz = np.zeros(3, dtype=np.float32)
        sz[: min(3, len(p.size))] = p.size[:3].astype(np.float32)
        arr[:, r, 8:11] = sz
        arr[:, r, 11:14] = p.vel.astype(np.float32)
        arr[:, r, 14:17] = p.angvel.astype(np.float32)
        arr[:, r, 17] = np.float32(p.inv_mass)
        if p.mass > 0.0 and p.inertia_diag is not None:
            inv_id = np.where(p.inertia_diag > 1e-12, 1.0 / p.inertia_diag, 0.0).astype(np.float32)
        else:
            inv_id = np.zeros(3, dtype=np.float32)
        arr[:, r, 18:21] = inv_id
        arr[:, r, 21] = np.float32(p.mu_k)
        arr[:, r, 22] = np.float32(p.mu_s)
        arr[:, r, 23] = np.float32(p.stribeck_vs)
    return np.ascontiguousarray(arr, dtype=np.float32)


def unpack_rigid_primitives(rb_data_r24: np.ndarray, primitives: list[RigidPrimitive]) -> None:
    """Update `RigidPrimitive` poses & velocities in-place from env-0 `[R, 24]` device readback."""
    for r, p in enumerate(primitives):
        if p.inv_mass <= 0.0:
            continue
        p.pos = rb_data_r24[r, 1:4].astype(np.float64).copy()
        p.quat = rb_data_r24[r, 4:8].astype(np.float64).copy()
        p.vel = rb_data_r24[r, 11:14].astype(np.float64).copy()
        p.angvel = rb_data_r24[r, 14:17].astype(np.float64).copy()


def _build_cloth_adj_csr(model: ClothModelData) -> tuple[np.ndarray, np.ndarray]:
    adj: list[set[int]] = [set() for _ in range(model.n_verts)]
    for a, b, c in model.tris:
        ia, ib, ic = int(a), int(b), int(c)
        adj[ia].update((ib, ic))
        adj[ib].update((ia, ic))
        adj[ic].update((ia, ib))
    offsets = np.zeros((model.n_verts + 1,), dtype=np.int32)
    flat: list[int] = []
    for i, nbrs in enumerate(adj):
        s = sorted(nbrs)
        flat.extend(s)
        offsets[i + 1] = len(flat)
    ids = np.ascontiguousarray(np.asarray(flat, dtype=np.int32)) if flat else np.zeros((0,), dtype=np.int32)
    return np.ascontiguousarray(offsets, dtype=np.int32), ids


def _ptr(arr: np.ndarray | None) -> c_void_p:
    if arr is None or arr.size == 0:
        return c_void_p(0)
    return c_void_p(arr.ctypes.data)


class ChronoSoftBodyGPU:
    """Batched multi-vendor GPU Stable Neo-Hookean XPBD soft-body solver (`B` parallel envs)."""

    def __init__(
        self,
        model: SoftBodyModelData,
        B: int = 1,
        *,
        backend: str = "auto",
        device_id: int = -1,
        module_path: str | Path | None = None,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        floor_z: float | None = 0.0,
        max_rigids: int = 0,
    ) -> None:
        self.model = model
        self.B = int(B)
        self.gravity = tuple(float(g) for g in gravity)
        self.floor_z = floor_z
        self._R = 0
        self._closed = False

        dll_p = shared_lib_path("chrono_physics_host")
        mod_p, eff_backend, _ = resolve_gpu_module("all", backend, module_path, device_id)
        self._dll = ctypes.CDLL(str(dll_p))
        self._bind()

        self._h = self._dll.csoft_create(
            str(mod_p).encode("utf-8"),
            eff_backend.encode("utf-8"),
            int(device_id),
            self.B,
            int(model.n_verts),
            int(model.n_tets),
            int(model.n_colors),
            int(max_rigids),
        )
        if not self._h:
            raise RuntimeError(f"csoft_create failed (module={mod_p}, backend={eff_backend})")

        b_buf = ctypes.create_string_buffer(64)
        d_buf = ctypes.create_string_buffer(256)
        self._dll.csoft_get_info(self._h, b_buf, 64, d_buf, 256)
        self.backend_name = b_buf.value.decode("utf-8", errors="replace")
        self.device_name = d_buf.value.decode("utf-8", errors="replace")

        rest = np.ascontiguousarray(model.rest_pos, dtype=np.float32)
        inv_m = np.ascontiguousarray(model.inv_mass, dtype=np.float32)
        tets = np.ascontiguousarray(model.tets, dtype=np.int32)
        dm_inv = np.ascontiguousarray(model.Dm_inv, dtype=np.float32)
        rvol = np.ascontiguousarray(model.rest_vol, dtype=np.float32)
        coff = np.ascontiguousarray(model.color_offsets, dtype=np.int32)
        cids = np.ascontiguousarray(model.color_tet_ids, dtype=np.int32)
        rc = self._dll.csoft_upload_model(
            self._h, _ptr(rest), _ptr(inv_m), _ptr(tets), _ptr(dm_inv), _ptr(rvol), _ptr(coff), _ptr(cids)
        )
        if rc != 0:
            self.close()
            raise RuntimeError("csoft_upload_model failed")

    def _bind(self) -> None:
        d = self._dll
        d.csoft_create.argtypes = [c_char_p, c_char_p, c_int, c_uint32, c_uint32, c_uint32, c_uint32, c_uint32]
        d.csoft_create.restype = c_void_p
        d.csoft_destroy.argtypes = [c_void_p]
        d.csoft_destroy.restype = None
        d.csoft_get_info.argtypes = [c_void_p, c_char_p, c_int, c_char_p, c_int]
        d.csoft_get_info.restype = None
        d.csoft_upload_model.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p]
        d.csoft_upload_model.restype = c_int
        d.csoft_set_state.argtypes = [c_void_p, c_void_p, c_void_p]
        d.csoft_set_state.restype = c_int
        d.csoft_set_rigids.argtypes = [c_void_p, c_uint32, c_void_p]
        d.csoft_set_rigids.restype = c_int
        d.csoft_step.argtypes = [
            c_void_p, c_int32, c_float, c_int32, c_int32,
            c_float, c_float, c_float, c_float,
            c_float, c_float, c_float,
            c_int32, c_float, c_float, c_float,
            c_float, c_float, c_float,
            c_int32, c_int32,
        ]
        d.csoft_step.restype = c_int
        d.csoft_get_state.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p]
        d.csoft_get_state.restype = c_int

    def reset(self, pos: np.ndarray | None = None, vel: np.ndarray | None = None) -> None:
        if pos is None:
            p = np.broadcast_to(self.model.rest_pos[None, :, :], (self.B, self.model.n_verts, 3)).copy()
        else:
            arr = np.asarray(pos, dtype=np.float32)
            p = np.broadcast_to(arr[None, :, :], (self.B, self.model.n_verts, 3)).copy() if arr.ndim == 2 else arr.copy()
        if vel is None:
            v = np.zeros((self.B, self.model.n_verts, 3), dtype=np.float32)
        else:
            arr = np.asarray(vel, dtype=np.float32)
            v = np.broadcast_to(arr[None, :, :], (self.B, self.model.n_verts, 3)).copy() if arr.ndim == 2 else arr.copy()
        p = np.ascontiguousarray(p, dtype=np.float32)
        v = np.ascontiguousarray(v, dtype=np.float32)
        if self._dll.csoft_set_state(self._h, _ptr(p), _ptr(v)) != 0:
            raise RuntimeError("csoft_set_state failed")

    def set_rigids(self, primitives: list[RigidPrimitive] | np.ndarray) -> None:
        if isinstance(primitives, np.ndarray):
            arr = np.ascontiguousarray(primitives, dtype=np.float32)
            R = int(arr.shape[1]) if arr.ndim == 3 else 0
        else:
            R = len(primitives)
            arr = pack_rigid_primitives(primitives, self.B) if R > 0 else np.zeros((self.B, 0, _RB_STRIDE), dtype=np.float32)
        self._R = R
        if self._dll.csoft_set_rigids(self._h, R, _ptr(arr)) != 0:
            raise RuntimeError("csoft_set_rigids failed")

    def step(
        self,
        num_steps: int = 1,
        *,
        dt: float = 0.01,
        substeps: int = 5,
        iters: int = 4,
        update_dynamic_primitives: bool = True,
        sync: bool = True,
    ) -> None:
        mat = self.model.material
        mu, lam = mat.lame_params()
        alpha_snh = mat.snh_alpha()
        has_floor = 1 if self.floor_z is not None else 0
        fz = float(self.floor_z) if self.floor_z is not None else 0.0
        rc = self._dll.csoft_step(
            self._h,
            int(num_steps),
            float(dt),
            int(substeps),
            int(iters),
            float(mu),
            float(lam),
            float(alpha_snh),
            float(mat.rayleigh_damping),
            float(self.gravity[0]),
            float(self.gravity[1]),
            float(self.gravity[2]),
            has_floor,
            fz,
            float(mat.ipc_stiffness),
            float(mat.ipc_d_hat),
            float(mat.mu_k),
            float(mat.mu_s),
            float(mat.stribeck_vs),
            1 if update_dynamic_primitives else 0,
            1 if sync else 0,
        )
        if rc != 0:
            raise RuntimeError("csoft_step failed")

    def get_state(self, *, include_rigids: bool = False) -> dict[str, np.ndarray]:
        pos = np.empty((self.B, self.model.n_verts, 3), dtype=np.float32)
        vel = np.empty((self.B, self.model.n_verts, 3), dtype=np.float32)
        rb_data = np.empty((self.B, self._R, _RB_STRIDE), dtype=np.float32) if (include_rigids and self._R > 0) else None
        rb_imp = np.empty((self.B, self._R, 6), dtype=np.float32) if (include_rigids and self._R > 0) else None
        rc = self._dll.csoft_get_state(self._h, _ptr(pos), _ptr(vel), _ptr(rb_data), _ptr(rb_imp))
        if rc != 0:
            raise RuntimeError("csoft_get_state failed")
        out: dict[str, np.ndarray] = {"pos": pos, "vel": vel}
        if rb_data is not None and rb_imp is not None:
            out["rb_data"] = rb_data
            out["rb_impulse"] = rb_imp
        return out

    def close(self) -> None:
        if not self._closed and getattr(self, "_h", None):
            self._dll.csoft_destroy(self._h)
            self._h = None
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ChronoClothGPU:
    """Batched multi-vendor GPU XPBD cloth solver with ISA aerodynamics & self-collision (`B` parallel envs)."""

    def __init__(
        self,
        model: ClothModelData,
        B: int = 1,
        *,
        backend: str = "auto",
        device_id: int = -1,
        module_path: str | Path | None = None,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        floor_z: float | None = 0.0,
        atmosphere: AtmosphereConfig | None = None,
        enable_self_collision: bool = True,
        max_rigids: int = 0,
    ) -> None:
        self.model = model
        self.B = int(B)
        self.gravity = tuple(float(g) for g in gravity)
        self.floor_z = floor_z
        self.atmosphere = (
            atmosphere
            if atmosphere is not None
            else AtmosphereConfig(enabled=True, elevation_m=0.0, wind_vel=(0.0, 0.0, 0.0))
        )
        self.enable_self_collision = bool(enable_self_collision)
        self._R = 0
        self._closed = False

        adj_off, adj_ids = _build_cloth_adj_csr(model)
        dll_p = shared_lib_path("chrono_physics_host")
        mod_p, eff_backend, _ = resolve_gpu_module("all", backend, module_path, device_id)
        self._dll = ctypes.CDLL(str(dll_p))
        self._bind()

        self._h = self._dll.ccloth_create(
            str(mod_p).encode("utf-8"),
            eff_backend.encode("utf-8"),
            int(device_id),
            self.B,
            int(model.n_verts),
            int(model.n_tris),
            int(model.n_edges),
            int(model.n_bends),
            int(model.n_edge_colors),
            int(model.n_bend_colors),
            int(adj_ids.size),
            int(max_rigids),
        )
        if not self._h:
            raise RuntimeError(f"ccloth_create failed (module={mod_p}, backend={eff_backend})")

        b_buf = ctypes.create_string_buffer(64)
        d_buf = ctypes.create_string_buffer(256)
        self._dll.ccloth_get_info(self._h, b_buf, 64, d_buf, 256)
        self.backend_name = b_buf.value.decode("utf-8", errors="replace")
        self.device_name = d_buf.value.decode("utf-8", errors="replace")

        rest = np.ascontiguousarray(model.rest_pos, dtype=np.float32)
        inv_m = np.ascontiguousarray(model.inv_mass, dtype=np.float32)
        tris = np.ascontiguousarray(model.tris, dtype=np.int32)
        edges = np.ascontiguousarray(model.edges, dtype=np.int32)
        elen = np.ascontiguousarray(model.edge_rest_len, dtype=np.float32)
        ecoff = np.ascontiguousarray(model.edge_color_offsets, dtype=np.int32)
        ecids = np.ascontiguousarray(model.edge_color_ids, dtype=np.int32)
        bends = np.ascontiguousarray(model.bends, dtype=np.int32)
        bang = np.ascontiguousarray(model.bend_rest_angle, dtype=np.float32)
        bcoff = np.ascontiguousarray(model.bend_color_offsets, dtype=np.int32)
        bcids = np.ascontiguousarray(model.bend_color_ids, dtype=np.int32)

        rc = self._dll.ccloth_upload_model(
            self._h,
            _ptr(rest), _ptr(inv_m), _ptr(tris),
            _ptr(edges), _ptr(elen), _ptr(ecoff), _ptr(ecids),
            _ptr(bends), _ptr(bang), _ptr(bcoff), _ptr(bcids),
            _ptr(adj_off), _ptr(adj_ids),
        )
        if rc != 0:
            self.close()
            raise RuntimeError("ccloth_upload_model failed")

    def _bind(self) -> None:
        d = self._dll
        d.ccloth_create.argtypes = [
            c_char_p, c_char_p, c_int,
            c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_uint32,
        ]
        d.ccloth_create.restype = c_void_p
        d.ccloth_destroy.argtypes = [c_void_p]
        d.ccloth_destroy.restype = None
        d.ccloth_get_info.argtypes = [c_void_p, c_char_p, c_int, c_char_p, c_int]
        d.ccloth_get_info.restype = None
        d.ccloth_upload_model.argtypes = [c_void_p] + [c_void_p] * 13
        d.ccloth_upload_model.restype = c_int
        d.ccloth_set_state.argtypes = [c_void_p, c_void_p, c_void_p]
        d.ccloth_set_state.restype = c_int
        d.ccloth_set_rigids.argtypes = [c_void_p, c_uint32, c_void_p]
        d.ccloth_set_rigids.restype = c_int
        d.ccloth_step.argtypes = [
            c_void_p, c_int32, c_float, c_int32, c_int32,
            c_float, c_float, c_float, c_float,
            c_float, c_float, c_float, c_float, c_float, c_float,
            c_float, c_float, c_float,
            c_int32, c_float, c_float, c_float, c_float,
            c_int32, c_int32, c_int32,
        ]
        d.ccloth_step.restype = c_int
        d.ccloth_get_state.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p]
        d.ccloth_get_state.restype = c_int

    def reset(self, pos: np.ndarray | None = None, vel: np.ndarray | None = None) -> None:
        if pos is None:
            p = np.broadcast_to(self.model.rest_pos[None, :, :], (self.B, self.model.n_verts, 3)).copy()
        else:
            arr = np.asarray(pos, dtype=np.float32)
            p = np.broadcast_to(arr[None, :, :], (self.B, self.model.n_verts, 3)).copy() if arr.ndim == 2 else arr.copy()
        if vel is None:
            v = np.zeros((self.B, self.model.n_verts, 3), dtype=np.float32)
        else:
            arr = np.asarray(vel, dtype=np.float32)
            v = np.broadcast_to(arr[None, :, :], (self.B, self.model.n_verts, 3)).copy() if arr.ndim == 2 else arr.copy()
        p = np.ascontiguousarray(p, dtype=np.float32)
        v = np.ascontiguousarray(v, dtype=np.float32)
        if self._dll.ccloth_set_state(self._h, _ptr(p), _ptr(v)) != 0:
            raise RuntimeError("ccloth_set_state failed")

    def set_rigids(self, primitives: list[RigidPrimitive] | np.ndarray) -> None:
        if isinstance(primitives, np.ndarray):
            arr = np.ascontiguousarray(primitives, dtype=np.float32)
            R = int(arr.shape[1]) if arr.ndim == 3 else 0
        else:
            R = len(primitives)
            arr = pack_rigid_primitives(primitives, self.B) if R > 0 else np.zeros((self.B, 0, _RB_STRIDE), dtype=np.float32)
        self._R = R
        if self._dll.ccloth_set_rigids(self._h, R, _ptr(arr)) != 0:
            raise RuntimeError("ccloth_set_rigids failed")

    def step(
        self,
        num_steps: int = 1,
        *,
        dt: float = 0.01,
        substeps: int = 5,
        iters: int = 6,
        update_dynamic_primitives: bool = True,
        sync: bool = True,
    ) -> None:
        mat = self.model.material
        if self.atmosphere.enabled:
            rho = (
                float(self.atmosphere.air_density_override)
                if self.atmosphere.air_density_override is not None
                else compute_isa_air_density(
                    elevation_m=self.atmosphere.elevation_m,
                    temperature_offset_c=self.atmosphere.temperature_offset_c,
                    humidity_rel=self.atmosphere.humidity_rel,
                )
            )
        else:
            rho = 0.0
        wx, wy, wz = (float(self.atmosphere.wind_vel[0]), float(self.atmosphere.wind_vel[1]), float(self.atmosphere.wind_vel[2]))
        has_floor = 1 if self.floor_z is not None else 0
        fz = float(self.floor_z) if self.floor_z is not None else 0.0
        rc = self._dll.ccloth_step(
            self._h,
            int(num_steps),
            float(dt),
            int(substeps),
            int(iters),
            float(mat.compliance_stretch),
            float(mat.compliance_bend),
            float(mat.rayleigh_damping),
            float(mat.thickness),
            float(rho),
            float(mat.drag_coeff),
            float(mat.lift_coeff),
            wx,
            wy,
            wz,
            float(self.gravity[0]),
            float(self.gravity[1]),
            float(self.gravity[2]),
            has_floor,
            fz,
            float(mat.mu_k),
            float(mat.mu_s),
            float(mat.stribeck_vs),
            1 if self.enable_self_collision else 0,
            1 if update_dynamic_primitives else 0,
            1 if sync else 0,
        )
        if rc != 0:
            raise RuntimeError("ccloth_step failed")

    def get_state(self, *, include_rigids: bool = False) -> dict[str, np.ndarray]:
        pos = np.empty((self.B, self.model.n_verts, 3), dtype=np.float32)
        vel = np.empty((self.B, self.model.n_verts, 3), dtype=np.float32)
        rb_data = np.empty((self.B, self._R, _RB_STRIDE), dtype=np.float32) if (include_rigids and self._R > 0) else None
        rb_imp = np.empty((self.B, self._R, 6), dtype=np.float32) if (include_rigids and self._R > 0) else None
        rc = self._dll.ccloth_get_state(self._h, _ptr(pos), _ptr(vel), _ptr(rb_data), _ptr(rb_imp))
        if rc != 0:
            raise RuntimeError("ccloth_get_state failed")
        out: dict[str, np.ndarray] = {"pos": pos, "vel": vel}
        if rb_data is not None and rb_imp is not None:
            out["rb_data"] = rb_data
            out["rb_impulse"] = rb_imp
        return out

    def close(self) -> None:
        if not self._closed and getattr(self, "_h", None):
            self._dll.ccloth_destroy(self._h)
            self._h = None
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
