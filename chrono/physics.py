"""Multi-Vendor GPU Physics Engine Client for Chrono.

Works with ANY MuJoCo MJCF robot via `extract_mujoco_model()` on:
  - AMD ROCm (`gfx1032`/`gfx1035`/`gfx1100`/`gfx942`+)
  - NVIDIA CUDA (`sm_70..sm_120+`)
  - Apple Silicon Metal (`Apple7..Apple10+`, M1–M5+)

Runs exact MuJoCo-compatible articulated dynamics on CUDA, ROCm, and Apple Metal.
"""

from __future__ import annotations

import ctypes
from ctypes import c_char_p, c_float, c_int, c_int32, c_uint32, c_uint64, c_void_p
from pathlib import Path
from typing import Sequence

import numpy as np

from .autotune import GpuDeviceProfileC, GpuProfile, resolve_gpu_module, shared_lib_path
from .domain_randomization import ChronoDR, DRSample
from .model_extractor import ChronoModelData
from .physics_config import PhysicsConfig, PhysicsMode

_RENDER_GEOM_STRIDE = 20
_MJ_GEOM_TYPE_TO_RENDER_KIND: dict[int, int] = {2: 0, 6: 1, 3: 2, 5: 3}
_RENDER_MATERIAL_MODE_TO_ID: dict[str, int] = {
    "smooth": 0,
    "wood": 1,
    "marble": 2,
    "brushed_metal": 3,
    "fabric": 4,
}


def _resolve_render_material_mode(mode: str | int | float) -> int:
    if isinstance(mode, (int, np.integer, float, np.floating)):
        m = int(round(float(mode)))
        if m not in (0, 1, 2, 3, 4):
            raise ValueError(f"Unknown material_mode id {m}; expected 0..4")
        return m
    key = str(mode).strip().lower()
    if key not in _RENDER_MATERIAL_MODE_TO_ID:
        raise ValueError(f"Unknown material_mode '{mode}'; expected {list(_RENDER_MATERIAL_MODE_TO_ID)}")
    return _RENDER_MATERIAL_MODE_TO_ID[key]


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
        mode: PhysicsMode | None = None,
        physics_config: PhysicsConfig | None = None,
    ) -> None:
        self.B = int(B)
        self.md = model_data
        self._closed = False
        self._render_g_total = 0
        if physics_config is not None:
            self.physics_config = physics_config
        elif mode == "accurate":
            self.physics_config = PhysicsConfig.accurate()
        elif mode == "light":
            self.physics_config = PhysicsConfig.light()
        else:
            self.physics_config = PhysicsConfig.from_env("light")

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
        self.set_physics_config(self.physics_config)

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
        if hasattr(d, "hsim_upload_v424_contacts"):
            d.hsim_upload_v424_contacts.argtypes = [
                c_void_p,
                c_int32,
                c_void_p, c_void_p, c_void_p, c_void_p,
                c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
                c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
                c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
                c_int32,
                c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
                c_int32,
                c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            ]
            d.hsim_upload_v424_contacts.restype = c_int
        if hasattr(d, "hsim_get_contacts"):
            d.hsim_get_contacts.argtypes = [
                c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            ]
            d.hsim_get_contacts.restype = c_int
        if hasattr(d, "hsim_set_physics_v2"):
            d.hsim_set_physics_v2.argtypes = [
                c_void_p,
                c_int32,
                c_float, c_float, c_float, c_float, c_float, c_float,
                c_float, c_float, c_float, c_float,
                c_void_p, c_void_p, c_void_p, c_void_p,
            ]
            d.hsim_set_physics_v2.restype = c_int
        if hasattr(d, "hsim_set_domain_randomization"):
            d.hsim_set_domain_randomization.argtypes = [
                c_void_p,
                c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
                c_void_p, c_void_p, c_void_p, c_void_p,
            ]
            d.hsim_set_domain_randomization.restype = c_int
        d.hsim_set_state.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
        d.hsim_set_state.restype = c_int
        if hasattr(d, "hsim_set_state_ex"):
            d.hsim_set_state_ex.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_int]
            d.hsim_set_state_ex.restype = c_int
        d.hsim_step_physics.argtypes = [
            c_void_p, c_int32, c_int32, c_int32, c_void_p, c_void_p, c_void_p, c_int32,
        ]
        d.hsim_step_physics.restype = c_int
        d.hsim_get_state.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
        ]
        d.hsim_get_state.restype = c_int
        if hasattr(d, "hsim_reset_ws_masked"):
            d.hsim_reset_ws_masked.argtypes = [c_void_p, c_void_p]
            d.hsim_reset_ws_masked.restype = c_int
        if hasattr(d, "hsim_get_device_ptrs"):
            d.hsim_get_device_ptrs.argtypes = [c_void_p, c_void_p]
            d.hsim_get_device_ptrs.restype = c_int
        if hasattr(d, "hsim_get_state_layout"):
            d.hsim_get_state_layout.argtypes = [c_void_p, c_void_p]
            d.hsim_get_state_layout.restype = c_int
        if hasattr(d, "hsim_upload_render_template"):
            d.hsim_upload_render_template.argtypes = [c_void_p, c_uint32, c_void_p]
            d.hsim_upload_render_template.restype = c_int
        if hasattr(d, "hsim_pack_render_geoms_to_ptr"):
            d.hsim_pack_render_geoms_to_ptr.argtypes = [c_void_p, c_uint64, c_uint32, c_int32]
            d.hsim_pack_render_geoms_to_ptr.restype = c_int
        if hasattr(d, "hsim_pack_render_geoms_to_host"):
            d.hsim_pack_render_geoms_to_host.argtypes = [c_void_p, c_void_p, c_uint32]
            d.hsim_pack_render_geoms_to_host.restype = c_int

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
        if hasattr(self._dll, "hsim_upload_v424_contacts"):
            n_fr = int(getattr(md, "n_free_roots", 0))
            if n_fr == 0 and md.nb > 0 and int(md.body_jnt_type[0]) == 0:
                n_fr = 1
            fr_body = getattr(md, "free_root_body", None)
            if fr_body is None and n_fr > 0:
                fr_body = np.where(md.body_jnt_type == 0)[0].astype(np.int32)
            b_ridx = getattr(md, "body_root_idx", None)
            if b_ridx is None:
                b_ridx = np.zeros((md.nb,), dtype=np.int32) if n_fr == 1 else np.full((md.nb,), -1, dtype=np.int32)
            rc_c = self._dll.hsim_upload_v424_contacts(
                self._h,
                int(n_fr),
                _keep_ptr(keep, getattr(md, "body_qpos_adr", None), np.int32),
                _keep_ptr(keep, getattr(md, "body_dof_adr", None), np.int32),
                _keep_ptr(keep, b_ridx, np.int32),
                _keep_ptr(keep, fr_body if (fr_body is not None and fr_body.size > 0) else None, np.int32),
                _keep_ptr(keep, getattr(md, "rg_floor_active", None), np.int32),
                _keep_ptr(keep, getattr(md, "rg_floor_mu", None), np.float32),
                _keep_ptr(keep, getattr(md, "rg_floor_solref", None), np.float32),
                _keep_ptr(keep, getattr(md, "rg_floor_solimp", None), np.float32),
                _keep_ptr(keep, getattr(md, "rg_floor_margin", None), np.float32),
                _keep_ptr(keep, getattr(md, "rg_contype", None), np.int32),
                _keep_ptr(keep, getattr(md, "rg_conaffinity", None), np.int32),
                _keep_ptr(keep, getattr(md, "rg_friction", None), np.float32),
                _keep_ptr(keep, getattr(md, "rg_solref", None), np.float32),
                _keep_ptr(keep, getattr(md, "rg_solimp", None), np.float32),
                _keep_ptr(keep, getattr(md, "rg_margin", None), np.float32),
                _keep_ptr(keep, getattr(md, "rg_priority", None), np.int32),
                _keep_ptr(keep, getattr(md, "rg_solmix", None), np.float32),
                _keep_ptr(keep, getattr(md, "wg_contype", None) if md.n_wall_geom > 0 else None, np.int32),
                _keep_ptr(keep, getattr(md, "wg_conaffinity", None) if md.n_wall_geom > 0 else None, np.int32),
                _keep_ptr(keep, getattr(md, "wg_mu_arr", None) if md.n_wall_geom > 0 else None, np.float32),
                _keep_ptr(keep, getattr(md, "wg_solref", None) if md.n_wall_geom > 0 else None, np.float32),
                _keep_ptr(keep, getattr(md, "wg_solimp", None) if md.n_wall_geom > 0 else None, np.float32),
                _keep_ptr(keep, getattr(md, "wg_margin", None) if md.n_wall_geom > 0 else None, np.float32),
                _keep_ptr(keep, getattr(md, "wg_priority", None) if md.n_wall_geom > 0 else None, np.int32),
                _keep_ptr(keep, getattr(md, "wg_solmix", None) if md.n_wall_geom > 0 else None, np.float32),
                int(getattr(md, "n_dyn_pairs", 0)),
                _keep_ptr(keep, getattr(md, "dp_g1", None) if getattr(md, "n_dyn_pairs", 0) > 0 else None, np.int32),
                _keep_ptr(keep, getattr(md, "dp_g2", None) if getattr(md, "n_dyn_pairs", 0) > 0 else None, np.int32),
                _keep_ptr(keep, getattr(md, "dp_mu", None) if getattr(md, "n_dyn_pairs", 0) > 0 else None, np.float32),
                _keep_ptr(keep, getattr(md, "dp_solref", None) if getattr(md, "n_dyn_pairs", 0) > 0 else None, np.float32),
                _keep_ptr(keep, getattr(md, "dp_solimp", None) if getattr(md, "n_dyn_pairs", 0) > 0 else None, np.float32),
                _keep_ptr(keep, getattr(md, "dp_margin", None) if getattr(md, "n_dyn_pairs", 0) > 0 else None, np.float32),
                int(getattr(md, "n_rw_pairs", 0)),
                _keep_ptr(keep, getattr(md, "rw_rg", None) if getattr(md, "n_rw_pairs", 0) > 0 else None, np.int32),
                _keep_ptr(keep, getattr(md, "rw_wg", None) if getattr(md, "n_rw_pairs", 0) > 0 else None, np.int32),
                _keep_ptr(keep, getattr(md, "rw_mu", None) if getattr(md, "n_rw_pairs", 0) > 0 else None, np.float32),
                _keep_ptr(keep, getattr(md, "rw_solref", None) if getattr(md, "n_rw_pairs", 0) > 0 else None, np.float32),
                _keep_ptr(keep, getattr(md, "rw_solimp", None) if getattr(md, "n_rw_pairs", 0) > 0 else None, np.float32),
                _keep_ptr(keep, getattr(md, "rw_margin", None) if getattr(md, "n_rw_pairs", 0) > 0 else None, np.float32),
            )
            assert rc_c == 0, "hsim_upload_v424_contacts failed"

    def set_physics_config(self, cfg: PhysicsConfig) -> None:
        """Apply Chrono v2.0 `--light` / `--accurate` atmosphere, contact & motor settings on GPU."""
        self.physics_config = cfg
        if not hasattr(self._dll, "hsim_set_physics_v2"):
            return
        keep: list[np.ndarray] = []
        atm = cfg.atmosphere
        con = cfg.contact
        mot = cfg.motor
        rc = self._dll.hsim_set_physics_v2(
            self._h,
            int(cfg.mode_id),
            float(atm.air_density),
            float(atm.elevation_m),
            float(atm.wind_vel[0]),
            float(atm.wind_vel[1]),
            float(atm.wind_vel[2]),
            float(atm.drag_cd if atm.enabled else 0.0),
            float(con.stribeck_ratio),
            float(con.stribeck_vs),
            float(con.restitution_damping),
            float(con.rolling_mu),
            _keep_ptr(keep, mot.omega_max, np.float32),
            _keep_ptr(keep, mot.thermal_scale, np.float32),
            _keep_ptr(keep, mot.coulomb_fric, np.float32),
            _keep_ptr(keep, mot.backlash, np.float32),
        )
        assert rc == 0, "hsim_set_physics_v2 failed"

    def apply_domain_randomization(self, dr_or_sample: ChronoDR | DRSample, *, strength: float = 1.0) -> DRSample:
        """Upload vectorized per-env Domain Randomization parameters directly to GPU memory."""
        sample = dr_or_sample.sample(strength=strength) if isinstance(dr_or_sample, ChronoDR) else dr_or_sample
        if not hasattr(self._dll, "hsim_set_domain_randomization"):
            return sample
        keep: list[np.ndarray] = []
        rc = self._dll.hsim_set_domain_randomization(
            self._h,
            _keep_ptr(keep, sample.friction_scale, np.float32),
            _keep_ptr(keep, sample.stiffness_scale, np.float32),
            _keep_ptr(keep, sample.pd_scale, np.float32),
            _keep_ptr(keep, sample.mass_scale, np.float32),
            _keep_ptr(keep, sample.motor_scale, np.float32),
            _keep_ptr(keep, sample.gravity_z, np.float32),
            _keep_ptr(keep, sample.air_density, np.float32),
            _keep_ptr(keep, sample.wind_vel, np.float32),
            _keep_ptr(keep, sample.joint_offset if self.md.nu > 0 else None, np.float32),
        )
        assert rc == 0, "hsim_set_domain_randomization failed"
        return sample

    def set_state(
        self,
        qpos: np.ndarray | None,
        qvel: np.ndarray | None,
        ctrl: np.ndarray | None,
        *,
        clear_ws: bool = True,
    ) -> None:
        keep: list[np.ndarray] = []
        if not clear_ws and hasattr(self._dll, "hsim_set_state_ex"):
            rc = self._dll.hsim_set_state_ex(
                self._h,
                _keep_ptr(keep, qpos, np.float32),
                _keep_ptr(keep, qvel, np.float32),
                _keep_ptr(keep, ctrl, np.float32),
                0,
            )
        else:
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
        eff_pg = int(pg_iters) * max(1, int(self.physics_config.contact.pg_iters_scale))
        keep: list[np.ndarray] = []
        rc = self._dll.hsim_step_physics(
            self._h,
            int(num_steps),
            int(decimation),
            eff_pg,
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

    def get_contacts(self, env_idx: int | None = None) -> dict[str, np.ndarray | int]:
        """Read back active per-env contact manifolds `(pos, normal, depth, force, bodies)` from GPU.

        When `env_idx` is `None`, returns batched arrays of shape `(B, 32, ...)`.
        When `env_idx` is an integer, returns single-env arrays sliced to `[:ncon]` with scalar `int` `ncon`.
        """
        if not hasattr(self._dll, "hsim_get_contacts"):
            raise NotImplementedError("chrono_physics_host does not export hsim_get_contacts; rebuild native library")
        B = self.B
        out = {
            "ncon": np.empty((B,), dtype=np.int32),
            "pos": np.empty((B, 32, 3), dtype=np.float32),
            "normal": np.empty((B, 32, 3), dtype=np.float32),
            "depth": np.empty((B, 32), dtype=np.float32),
            "force": np.empty((B, 32, 3), dtype=np.float32),
            "bodies": np.empty((B, 32, 2), dtype=np.int32),
        }
        rc = self._dll.hsim_get_contacts(
            self._h,
            c_void_p(out["ncon"].ctypes.data),
            c_void_p(out["pos"].ctypes.data),
            c_void_p(out["normal"].ctypes.data),
            c_void_p(out["depth"].ctypes.data),
            c_void_p(out["force"].ctypes.data),
            c_void_p(out["bodies"].ctypes.data),
        )
        assert rc == 0
        if env_idx is not None:
            e = int(env_idx)
            nc = int(out["ncon"][e])
            return {
                "ncon": nc,
                "pos": out["pos"][e, :nc].copy(),
                "normal": out["normal"][e, :nc].copy(),
                "depth": out["depth"][e, :nc].copy(),
                "force": out["force"][e, :nc].copy(),
                "bodies": out["bodies"][e, :nc].copy(),
            }
        return out

    @property
    def has_masked_ws_reset(self) -> bool:
        """True if native library exports V4.1 `hsim_reset_ws_masked` (D5)."""
        return hasattr(self._dll, "hsim_reset_ws_masked")

    @property
    def has_zero_copy_ptrs(self) -> bool:
        """True if native library exports V4.1 `hsim_get_device_ptrs`."""
        return hasattr(self._dll, "hsim_get_device_ptrs")

    @property
    def has_gpu_render_pack(self) -> bool:
        """True if native library exports zero-copy GPU pose packing (`hsim_pack_render_geoms_to_ptr`)."""
        return hasattr(self._dll, "hsim_upload_render_template") and hasattr(
            self._dll, "hsim_pack_render_geoms_to_ptr"
        )

    def build_render_template(
        self,
        *,
        albedos: Sequence[tuple[float, float, float]] | np.ndarray | None = None,
        roughness: float | Sequence[float] = 0.45,
        metallic: float | Sequence[float] = 0.05,
        seg_ids: Sequence[int] | np.ndarray | None = None,
        material_modes: str | int | Sequence[str | int] | np.ndarray | None = None,
        include_static_env: bool = True,
    ) -> np.ndarray:
        """Build static `[G_total, 20]` float32 render metadata template matching `pack_geoms_for_render`."""
        md = self.md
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
        rows: list[np.ndarray] = []
        for gi in range(int(md.n_rob_geom)):
            mjt = int(md.rg_type[gi])
            if mjt not in _MJ_GEOM_TYPE_TO_RENDER_KIND:
                continue
            rkind = _MJ_GEOM_TYPE_TO_RENDER_KIND[mjt]
            bi = int(md.rg_body[gi])
            row = np.zeros((_RENDER_GEOM_STRIDE,), dtype=np.float32)
            row[0] = np.float32(rkind)
            row[1:4] = md.rg_pos[gi].astype(np.float32)
            row[4:8] = md.rg_quat[gi].astype(np.float32)
            row[8:11] = md.rg_size[gi].astype(np.float32)
            if albedos is not None and gi < len(albedos):
                col = np.asarray(albedos[gi], dtype=np.float32)
            else:
                col = palette[bi % len(palette)]
            row[11:14] = col
            row[14] = np.float32(roughness if np.isscalar(roughness) else roughness[gi])  # type: ignore[index]
            row[15] = np.float32(metallic if np.isscalar(metallic) else metallic[gi])  # type: ignore[index]
            row[16] = np.float32(seg_ids[gi] if (seg_ids is not None and gi < len(seg_ids)) else (bi + 1))
            if material_modes is not None:
                mm = (
                    material_modes
                    if isinstance(material_modes, (str, int, np.integer, float, np.floating))
                    else material_modes[gi]
                )
                row[17] = np.float32(_resolve_render_material_mode(mm))
            row[18] = np.float32(bi)
            row[19] = 0.0
            rows.append(row)

        if include_static_env:
            base_seg = int(md.nb) + 1
            for hi in range(int(md.n_hold_geom)):
                row = np.zeros((_RENDER_GEOM_STRIDE,), dtype=np.float32)
                row[0] = 1.0
                row[1:4] = md.hg_pos[hi].astype(np.float32)
                row[4:8] = md.hg_quat[hi].astype(np.float32)
                row[8:11] = md.hg_size[hi].astype(np.float32)
                row[11:14] = np.array([0.85, 0.72, 0.25], dtype=np.float32)
                row[14] = 0.55
                row[15] = 0.05
                row[16] = np.float32(base_seg + hi)
                row[17] = 0.0
                row[18] = -1.0
                row[19] = 0.0
                rows.append(row)
            for wi in range(int(md.n_wall_geom)):
                row = np.zeros((_RENDER_GEOM_STRIDE,), dtype=np.float32)
                row[0] = 1.0
                row[1:4] = md.wg_pos[wi].astype(np.float32)
                row[4:8] = md.wg_quat[wi].astype(np.float32)
                row[8:11] = md.wg_size[wi].astype(np.float32)
                row[11:14] = np.array([0.55, 0.58, 0.62], dtype=np.float32)
                row[14] = 0.75
                row[15] = 0.0
                row[16] = np.float32(base_seg + int(md.n_hold_geom) + wi)
                row[17] = 0.0
                row[18] = -1.0
                row[19] = 0.0
                rows.append(row)

        if not rows:
            return np.zeros((0, _RENDER_GEOM_STRIDE), dtype=np.float32)
        return np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float32)

    def upload_render_template(
        self,
        geom_vis_meta: np.ndarray | None = None,
        *,
        albedos: Sequence[tuple[float, float, float]] | np.ndarray | None = None,
        roughness: float | Sequence[float] = 0.45,
        metallic: float | Sequence[float] = 0.05,
        seg_ids: Sequence[int] | np.ndarray | None = None,
        material_modes: str | int | Sequence[str | int] | np.ndarray | None = None,
        include_static_env: bool = True,
    ) -> int:
        """Upload `[G_total, 20]` visual geom template to GPU for zero-copy `sync_geoms_to_ptr`."""
        if not hasattr(self._dll, "hsim_upload_render_template"):
            raise NotImplementedError(
                "chrono_physics_host does not export hsim_upload_render_template; rebuild native library"
            )
        if geom_vis_meta is None:
            meta = self.build_render_template(
                albedos=albedos,
                roughness=roughness,
                metallic=metallic,
                seg_ids=seg_ids,
                material_modes=material_modes,
                include_static_env=include_static_env,
            )
        else:
            meta = np.ascontiguousarray(geom_vis_meta, dtype=np.float32)
            if meta.ndim != 2 or meta.shape[1] != _RENDER_GEOM_STRIDE:
                raise ValueError(f"Expected geom_vis_meta shape (G_total, 20), got {meta.shape}")
        g_total = int(meta.shape[0])
        ptr = c_void_p(meta.ctypes.data) if g_total > 0 else c_void_p(0)
        rc = self._dll.hsim_upload_render_template(self._h, c_uint32(g_total), ptr)
        if rc != 0:
            raise RuntimeError(f"hsim_upload_render_template failed (rc={rc})")
        self._render_g_total = g_total
        return g_total

    def sync_geoms_to_ptr(
        self,
        d_out_geom_ptr: int,
        g_total: int | None = None,
        *,
        sync: bool = False,
    ) -> int:
        """Zero-copy GPU pose pack directly from AoSoA32 `(S.xpos, S.xquat)` into renderer `d_geom_data`."""
        if not hasattr(self._dll, "hsim_pack_render_geoms_to_ptr"):
            raise NotImplementedError(
                "chrono_physics_host does not export hsim_pack_render_geoms_to_ptr; rebuild native library"
            )
        if self._render_g_total == 0 and g_total is None:
            self.upload_render_template()
        g_use = int(g_total) if g_total is not None else int(self._render_g_total)
        if g_use == 0:
            return 0
        rc = self._dll.hsim_pack_render_geoms_to_ptr(
            self._h,
            c_uint64(int(d_out_geom_ptr)),
            c_uint32(g_use),
            c_int32(1 if sync else 0),
        )
        if rc != 0:
            raise RuntimeError(f"hsim_pack_render_geoms_to_ptr failed (rc={rc})")
        return g_use

    def pack_render_geoms(self, g_total: int | None = None) -> np.ndarray:
        """Execute GPU `hypersim_pack_render_geoms_f32` and read back `[B, G_total, 20]` float32."""
        if not hasattr(self._dll, "hsim_pack_render_geoms_to_host"):
            raise NotImplementedError(
                "chrono_physics_host does not export hsim_pack_render_geoms_to_host; rebuild native library"
            )
        if self._render_g_total == 0 and g_total is None:
            self.upload_render_template()
        g_use = int(g_total) if g_total is not None else int(self._render_g_total)
        out = np.empty((self.B, g_use, _RENDER_GEOM_STRIDE), dtype=np.float32)
        if g_use == 0:
            return out
        rc = self._dll.hsim_pack_render_geoms_to_host(
            self._h, c_void_p(out.ctypes.data), c_uint32(g_use)
        )
        if rc != 0:
            raise RuntimeError(f"hsim_pack_render_geoms_to_host failed (rc={rc})")
        return out

    def reset_ws_masked(self, env_mask: np.ndarray) -> bool:
        """Selectively zero Delassus SPG warm-starts only for environments with `env_mask[b] != 0` (D5).

        Returns `True` when executed on GPU via `hsim_reset_ws_masked`, or `False` cleanly if the
        loaded native library has not yet been rebuilt with V4.1 exports.
        """
        mask_arr = np.asarray(env_mask)
        if mask_arr.size != self.B:
            raise ValueError(f"env_mask must have {self.B} elements, got shape {mask_arr.shape}")
        mask_i32 = np.ascontiguousarray((mask_arr.reshape((self.B,)) != 0).astype(np.int32), dtype=np.int32)
        if not hasattr(self._dll, "hsim_reset_ws_masked"):
            return False
        rc = self._dll.hsim_reset_ws_masked(self._h, c_void_p(mask_i32.ctypes.data))
        if rc != 0:
            raise RuntimeError(f"hsim_reset_ws_masked failed (rc={rc})")
        return True

    def get_device_ptrs(self) -> dict[str, int]:
        """Return raw GPU device pointers `[d_qpos, d_qvel, d_xpos, d_xquat, d_ctrl, d_qfrc_act]`."""
        if not hasattr(self._dll, "hsim_get_device_ptrs"):
            raise NotImplementedError(
                "chrono_physics_host does not export hsim_get_device_ptrs; rebuild native library for Chrono V4.1"
            )
        ptrs = (c_uint64 * 6)()
        rc = self._dll.hsim_get_device_ptrs(self._h, ctypes.byref(ptrs))
        if rc != 0:
            raise RuntimeError(f"hsim_get_device_ptrs failed (rc={rc})")
        return {
            "qpos": int(ptrs[0]),
            "qvel": int(ptrs[1]),
            "xpos": int(ptrs[2]),
            "xquat": int(ptrs[3]),
            "ctrl": int(ptrs[4]),
            "qfrc_act": int(ptrs[5]),
        }

    def get_state_layout(self) -> dict[str, int]:
        """Return physics state layout `[B, NB, nq, nv, nu, w32_stride]` (graceful fallback if unbuilt)."""
        if hasattr(self._dll, "hsim_get_state_layout"):
            dims = (c_int32 * 6)()
            rc = self._dll.hsim_get_state_layout(self._h, ctypes.byref(dims))
            if rc != 0:
                raise RuntimeError(f"hsim_get_state_layout failed (rc={rc})")
            return {
                "B": int(dims[0]),
                "NB": int(dims[1]),
                "nq": int(dims[2]),
                "nv": int(dims[3]),
                "nu": int(dims[4]),
                "w32_stride": int(dims[5]),
            }
        return {
            "B": int(self.B),
            "NB": int(self.md.nb),
            "nq": int(self.md.nq),
            "nv": int(self.md.nv),
            "nu": int(self.md.nu),
            "w32_stride": ((int(self.B) + 31) // 32) * 32,
        }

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
