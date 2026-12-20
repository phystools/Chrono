"""Multi-Vendor GPU Physics Engine Client for Chrono.

Works with ANY MuJoCo MJCF robot via `extract_mujoco_model()` on:
  - AMD ROCm (`gfx1032`/`gfx1035`/`gfx1100`/`gfx942`+)
  - NVIDIA CUDA (`sm_70..sm_120+`)
  - Apple Silicon Metal (`Apple7..Apple10+`, M1–M5+)

Runs exact MuJoCo-compatible articulated dynamics on CUDA, ROCm, and Apple Metal.
"""

from __future__ import annotations

import ctypes
from ctypes import c_char_p, c_float, c_int, c_int32, c_uint32, c_void_p
from pathlib import Path

import numpy as np

from .autotune import GpuDeviceProfileC, GpuProfile, resolve_gpu_module, shared_lib_path
from .model_extractor import ChronoModelData


def _keep_ptr(keep: list[np.ndarray], arr: np.ndarray | None, dtype: np.dtype) -> c_void_p:
    if arr is None:
        return c_void_p(0)
    a = np.ascontiguousarray(arr, dtype=dtype)
    keep.append(a)
    return c_void_p(a.ctypes.data)


class ChronoPhysics:
    """Thin ctypes client around `chrono_physics_host` (`.dll`/`.so`/`.dylib`) with buffer pinning.

    Works on arbitrary MuJoCo MJCF robots
    (from 1-body rigid objects up to 128-body articulated humanoids)!
    """

    def __init__(
        self,
        model_data: ChronoModelData,
        B: int,
        backend: str = "auto",
        device_id: int = -1,
        module_path: str | Path | None = None,
    ) -> None:
        self.B = int(B)
        self.md = model_data
        self._closed = False

        dll_p = shared_lib_path("chrono_physics_host")
        mod_p, eff_backend, _ = resolve_gpu_module("physics", backend, module_path, device_id)
        self._dll = ctypes.CDLL(str(dll_p))
        self._bind()

        if hasattr(self._dll, "hsim_create_generic"):
            self._h = self._dll.hsim_create_generic(
                str(mod_p).encode("utf-8"),
                eff_backend.encode("utf-8"),
                int(device_id),
                self.B,
                int(model_data.nb),
                int(model_data.nq),
                int(model_data.nv),
                int(model_data.nu),
            )
        else:
            self._h = self._dll.hsim_create(
                str(mod_p).encode("utf-8"), eff_backend.encode("utf-8"), int(device_id), self.B
            )
        if not self._h:
            raise RuntimeError(f"hsim_create_generic failed (module={mod_p}, backend={eff_backend})")

        b_buf = ctypes.create_string_buffer(64)
        d_buf = ctypes.create_string_buffer(256)
        self._dll.hsim_get_info(self._h, b_buf, 64, d_buf, 256)
        self.backend_name = b_buf.value.decode("utf-8", errors="replace")
        self.device_name = d_buf.value.decode("utf-8", errors="replace")
        self.device_profile: GpuProfile | None = self.get_device_profile()
        self._upload_model(model_data)

    def _bind(self) -> None:
        d = self._dll
        d.hsim_create.argtypes = [c_char_p, c_char_p, c_int, c_uint32]
        d.hsim_create.restype = c_void_p
        if hasattr(d, "hsim_create_generic"):
            d.hsim_create_generic.argtypes = [
                c_char_p, c_char_p, c_int, c_uint32, c_int32, c_int32, c_int32, c_int32
            ]
            d.hsim_create_generic.restype = c_void_p
        d.hsim_destroy.argtypes = [c_void_p]
        d.hsim_destroy.restype = None
        d.hsim_get_info.argtypes = [c_void_p, c_char_p, c_int, c_char_p, c_int]
        d.hsim_get_info.restype = None
        if hasattr(d, "hsim_get_device_profile"):
            d.hsim_get_device_profile.argtypes = [c_void_p, ctypes.POINTER(GpuDeviceProfileC)]
            d.hsim_get_device_profile.restype = c_int
        d.hsim_upload_model.argtypes = [
            c_void_p,
            c_int32, c_int32, c_int32, c_int32,
            c_int32, c_float, c_float, c_float, c_float,
            c_float, c_float, c_float,
            c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p,
        ]
        d.hsim_upload_model.restype = c_int
        if hasattr(d, "hsim_upload_hold_grid"):
            d.hsim_upload_hold_grid.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p]
            d.hsim_upload_hold_grid.restype = c_int
        if hasattr(d, "hsim_upload_jnt_tau_lim"):
            d.hsim_upload_jnt_tau_lim.argtypes = [c_void_p, c_void_p]
            d.hsim_upload_jnt_tau_lim.restype = c_int
        d.hsim_set_state.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
        d.hsim_set_state.restype = c_int
        d.hsim_step_physics.argtypes = [
            c_void_p, c_int32, c_int32, c_int32, c_void_p, c_void_p, c_void_p, c_int32,
        ]
        d.hsim_step_physics.restype = c_int
        d.hsim_get_state.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
        ]
        d.hsim_get_state.restype = c_int

    def get_device_profile(self) -> GpuProfile | None:
        if not self._h or not hasattr(self._dll, "hsim_get_device_profile"):
            return None
        out = GpuDeviceProfileC()
        if self._dll.hsim_get_device_profile(self._h, ctypes.byref(out)) == 0:
            return GpuProfile.from_ctype(out)
        return None

    def _upload_model(self, md: ChronoModelData) -> None:
        keep: list[np.ndarray] = []
        rc = self._dll.hsim_upload_model(
            self._h,
            md.nb, md.n_rob_geom, md.n_hold_geom, md.n_wall_geom,
            md.has_floor, md.floor_z, md.floor_mu, md.hg_mu, md.wg_mu,
            md.dt, md.gravity_z, md.total_mass,
            _keep_ptr(keep, md.grid_min, np.float32),
            _keep_ptr(keep, md.grid_inv_cell, np.float32),
            _keep_ptr(keep, md.body_parent, np.int32),
            _keep_ptr(keep, md.body_jnt_type, np.int32),
            _keep_ptr(keep, md.body_act_idx, np.int32),
            _keep_ptr(keep, md.body_pos, np.float32),
            _keep_ptr(keep, md.body_quat, np.float32),
            _keep_ptr(keep, md.body_ipos, np.float32),
            _keep_ptr(keep, md.body_iquat, np.float32),
            _keep_ptr(keep, md.body_mass, np.float32),
            _keep_ptr(keep, md.body_inertia, np.float32),
            _keep_ptr(keep, md.jnt_axis, np.float32),
            _keep_ptr(keep, md.jnt_lo, np.float32),
            _keep_ptr(keep, md.jnt_hi, np.float32),
            _keep_ptr(keep, md.kp, np.float32),
            _keep_ptr(keep, md.kd, np.float32),
            _keep_ptr(keep, md.tau_lim, np.float32),
            _keep_ptr(keep, md.armature, np.float32),
            _keep_ptr(keep, md.damping, np.float32),
            _keep_ptr(keep, md.rg_body, np.int32),
            _keep_ptr(keep, md.rg_type, np.int32),
            _keep_ptr(keep, md.rg_pos, np.float32),
            _keep_ptr(keep, md.rg_quat, np.float32),
            _keep_ptr(keep, md.rg_size, np.float32),
            _keep_ptr(keep, md.rg_limb, np.int32),
            _keep_ptr(keep, md.rg_part, np.int32),
            _keep_ptr(keep, md.rg_finger, np.int32),
            _keep_ptr(keep, md.rg_side, np.int32),
            _keep_ptr(keep, md.rg_palmar_n, np.float32),
            _keep_ptr(keep, md.hg_pos, np.float32),
            _keep_ptr(keep, md.hg_quat, np.float32),
            _keep_ptr(keep, md.hg_size, np.float32),
            _keep_ptr(keep, md.hg_slot, np.int32),
            _keep_ptr(keep, md.wg_pos, np.float32),
            _keep_ptr(keep, md.wg_quat, np.float32),
            _keep_ptr(keep, md.wg_size, np.float32),
            _keep_ptr(keep, md.grid_counts, np.int32),
            _keep_ptr(keep, md.grid_items, np.int32),
            _keep_ptr(keep, md.tracked_bodies if md.tracked_bodies.size > 0 else None, np.int32),
            _keep_ptr(keep, md.ee_site_bodies if md.ee_site_bodies.size > 0 else None, np.int32),
            _keep_ptr(keep, md.ee_site_pos if md.ee_site_pos.size > 0 else None, np.float32),
            _keep_ptr(keep, md.ee_site_offsets if md.ee_site_offsets.size > 0 else None, np.int32),
            _keep_ptr(keep, md.foot_ankle_bodies if md.foot_ankle_bodies.size > 0 else None, np.int32),
        )
        assert rc == 0, "hsim_upload_model failed"
        if (
            getattr(md, "hgrid_counts", None) is not None
            and getattr(md, "hgrid_items", None) is not None
            and hasattr(self._dll, "hsim_upload_hold_grid")
        ):
            rc_h = self._dll.hsim_upload_hold_grid(
                self._h,
                _keep_ptr(keep, md.hgrid_min, np.float32),
                _keep_ptr(keep, md.hgrid_inv_cell, np.float32),
                _keep_ptr(keep, md.hgrid_counts, np.int32),
                _keep_ptr(keep, md.hgrid_items, np.int32),
            )
            assert rc_h == 0, "hsim_upload_hold_grid failed"
        if md.jnt_tau_lim is not None and hasattr(self._dll, "hsim_upload_jnt_tau_lim"):
            rc_j = self._dll.hsim_upload_jnt_tau_lim(self._h, _keep_ptr(keep, md.jnt_tau_lim, np.float32))
            assert rc_j == 0, "hsim_upload_jnt_tau_lim failed"

    def set_state(self, qpos: np.ndarray | None, qvel: np.ndarray | None, ctrl: np.ndarray | None) -> None:
        keep: list[np.ndarray] = []
        rc = self._dll.hsim_set_state(
            self._h,
            _keep_ptr(keep, qpos, np.float32),
            _keep_ptr(keep, qvel, np.float32),
            _keep_ptr(keep, ctrl, np.float32),
        )
        assert rc == 0

    def step(
        self,
        num_steps: int = 1,
        decimation: int = 5,
        pg_iters: int = 8,
        tgt_slot: np.ndarray | None = None,
        tgt_smear: np.ndarray | None = None,
        tgt_pos: np.ndarray | None = None,
        sync: bool = True,
    ) -> None:
        keep: list[np.ndarray] = []
        rc = self._dll.hsim_step_physics(
            self._h,
            int(num_steps),
            int(decimation),
            int(pg_iters),
            _keep_ptr(keep, tgt_slot, np.int32),
            _keep_ptr(keep, tgt_smear, np.int32),
            _keep_ptr(keep, tgt_pos, np.float32),
            1 if sync else 0,
        )
        assert rc == 0

    def get_state(self) -> dict[str, np.ndarray]:
        B = self.B
        out = {
            "qpos": np.empty((B, self.md.nq), dtype=np.float32),
            "qvel": np.empty((B, self.md.nv), dtype=np.float32),
            "com": np.empty((B, 3), dtype=np.float32),
            "ee": np.empty((B, 4, 3), dtype=np.float32),
            "act_force": np.empty((B, max(self.md.nu, 1)), dtype=np.float32),
            "limb_total": np.empty((B, 4, 3), dtype=np.float32),
            "limb_ver_hold": np.empty((B, 4, 3), dtype=np.float32),
            "limb_palmar": np.empty((B, 2), dtype=np.float32),
            "limb_dorsal": np.empty((B, 2), dtype=np.float32),
            "max_pen": np.empty((B,), dtype=np.float32),
            "ncon": np.empty((B,), dtype=np.int32),
        }
        rc = self._dll.hsim_get_state(
            self._h,
            c_void_p(out["qpos"].ctypes.data),
            c_void_p(out["qvel"].ctypes.data),
            c_void_p(out["com"].ctypes.data),
            c_void_p(out["ee"].ctypes.data),
            c_void_p(out["act_force"].ctypes.data) if self.md.nu > 0 else c_void_p(0),
            c_void_p(out["limb_total"].ctypes.data),
            c_void_p(out["limb_ver_hold"].ctypes.data),
            c_void_p(out["limb_palmar"].ctypes.data),
            c_void_p(out["limb_dorsal"].ctypes.data),
            c_void_p(out["max_pen"].ctypes.data),
            c_void_p(out["ncon"].ctypes.data),
        )
        assert rc == 0
        return out

    def close(self) -> None:
        if not self._closed and self._h:
            self._dll.hsim_destroy(self._h)
            self._h = None
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
