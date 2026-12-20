"""Chrono Standalone Task-Agnostic GPU PPO Engine.

Works with ANY external simulator (MuJoCo, Isaac Gym/Lab, Brax, MJX, Genesis, Gymnasium,
custom C++/CUDA/ROCm envs) via either NumPy CPU arrays OR zero-copy GPU device pointers
(e.g., PyTorch CUDA tensors via `.data_ptr()`).

Powered by Chrono's single-source GPU PPO runtime:
  - NVIDIA CUDA (`sm_70..sm_120`): cuBLAS BF16/FP16 Tensor Core GEMMs + cached `W_tc` weights
    + fused gather-norm-cast + 7-in-1 coalesced batch gather + 2-launch multi-tensor AdamW.
  - AMD ROCm (`gfx1032`/`gfx1035`): native RDNA2 `v_dot2c_f32_f16` `128x64x32` GEMMs.
  - Zero environment-specific allocations or dependencies.
"""

from __future__ import annotations

import ctypes
from ctypes import c_char_p, c_float, c_int, c_int32, c_uint32, c_uint64, c_void_p
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .autotune import GpuDeviceProfileC, GpuProfile, resolve_gpu_module, shared_lib_path

NATIVE_DIR = Path(__file__).resolve().parent / "native"


def _keep_ptr(keep: list[np.ndarray], arr: np.ndarray | None, dtype: np.dtype) -> c_void_p:
    if arr is None:
        return c_void_p(0)
    a = np.ascontiguousarray(arr, dtype=dtype)
    keep.append(a)
    return c_void_p(a.ctypes.data)


def _orthogonal_init(shape: tuple[int, int], gain: float, rng: np.random.Generator) -> np.ndarray:
    rows, cols = shape
    flat = rng.standard_normal((rows, cols)).astype(np.float64)
    if rows < cols:
        flat = flat.T
    q, r = np.linalg.qr(flat)
    q *= np.sign(np.diag(r))[None, :]
    if rows < cols:
        q = q.T
    return (gain * q).astype(np.float32)


def _resolve_gpu_module(backend: str, module_path: str | Path | None) -> tuple[Path, str]:
    mod_p, eff_backend, _ = resolve_gpu_module("all", backend, module_path)
    return mod_p, eff_backend


class ChronoPPO:
    """Standalone GPU-native Actor-Critic PPO engine for arbitrary continuous-control tasks."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        *,
        critic_dim: int | None = None,
        hidden_dims: tuple[int, int, int] = (256, 128, 64),
        num_envs: int = 256,
        steps_per_env: int = 24,
        obs_normalization: bool = True,
        init_noise_std: float = 0.5,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip_param: float = 0.2,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.005,
        use_clipped_value_loss: bool = True,
        max_grad_norm: float = 1.0,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        desired_kl: float | None = 0.01,
        max_mb: int | None = None,
        seed: int = 42,
        backend: str = "auto",
        device_id: int = -1,
        module_path: str | Path | None = None,
    ) -> None:
        if len(hidden_dims) != 3:
            raise ValueError(f"hidden_dims must be a 3-tuple (h0, h1, h2), got {hidden_dims}")
        self.obs_dim = int(obs_dim)
        self.critic_dim = int(critic_dim) if critic_dim is not None else self.obs_dim
        if self.critic_dim < self.obs_dim:
            raise ValueError("critic_dim must be >= obs_dim (actor reads first obs_dim columns)")
        self.act_dim = int(act_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.B = int(num_envs)
        self.T = int(steps_per_env)
        self.obs_normalization = bool(obs_normalization)
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.clip_param = float(clip_param)
        self.value_loss_coef = float(value_loss_coef)
        self.entropy_coef = float(entropy_coef)
        self.use_clipped_value_loss = bool(use_clipped_value_loss)
        self.max_grad_norm = float(max_grad_norm)
        self.num_learning_epochs = int(num_learning_epochs)
        self.num_mini_batches = int(num_mini_batches)
        self.desired_kl = float(desired_kl) if desired_kl is not None else None
        self._closed = False

        dll_p = shared_lib_path("chrono_ppo_host")
        mod_p, eff_backend, prof = resolve_gpu_module("all", backend, module_path, device_id)
        self._dll = ctypes.CDLL(str(dll_p))
        self._bind()

        TN = self.T * self.B
        if max_mb is not None and int(max_mb) > 0:
            mb_cap = int(max_mb)
        elif prof is not None and prof.recommended_max_mb > 0:
            mb_cap = int(prof.recommended_max_mb)
        else:
            mb_cap = 131072 if (eff_backend == "cuda" and self.B >= 8192) else 16384
        eff_max_mb = max(min(self.B, mb_cap), (TN + max(self.num_mini_batches, 1) - 1) // max(self.num_mini_batches, 1))
        eff_max_mb = min(eff_max_mb, mb_cap)
        self.max_mb = int(eff_max_mb)

        self._h = self._dll.hstr_ppo_create(
            str(mod_p).encode("utf-8"), eff_backend.encode("utf-8"), int(device_id),
            self.B, self.T, self.obs_dim, self.critic_dim, self.act_dim,
            self.hidden_dims[0], self.hidden_dims[1], self.hidden_dims[2],
            self.max_mb, 1 if self.obs_normalization else 0, int(seed),
        )
        if not self._h:
            raise RuntimeError(f"hstr_ppo_create failed (module={mod_p}, backend={eff_backend})")

        bb, db = ctypes.create_string_buffer(64), ctypes.create_string_buffer(256)
        self._dll.hstr_get_info(self._h, bb, 64, db, 256)
        self.backend_name = bb.value.decode("utf-8", errors="replace")
        self.device_name = db.value.decode("utf-8", errors="replace")
        self.device_profile: GpuProfile | None = self.get_device_profile()

        self._init_weights(init_noise_std=float(init_noise_std), seed=int(seed))

    def _bind(self) -> None:
        d = self._dll
        d.hstr_ppo_create.argtypes = [
            c_char_p, c_char_p, c_int,
            c_uint32, c_uint32, c_uint32, c_uint32, c_uint32,
            c_uint32, c_uint32, c_uint32,
            c_uint32, c_int32, c_uint64,
        ]
        d.hstr_ppo_create.restype = c_void_p
        d.hstr_destroy.argtypes = [c_void_p]
        d.hstr_destroy.restype = None
        d.hstr_get_info.argtypes = [c_void_p, c_char_p, c_int, c_char_p, c_int]
        d.hstr_get_info.restype = None
        if hasattr(d, "hstr_get_device_profile"):
            d.hstr_get_device_profile.argtypes = [c_void_p, ctypes.POINTER(GpuDeviceProfileC)]
            d.hstr_get_device_profile.restype = c_int
        d.hstr_ppo_act.argtypes = [
            c_void_p, c_void_p, c_int32, c_uint32, c_int32,
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
        ]
        d.hstr_ppo_act.restype = c_int
        d.hstr_ppo_update.argtypes = [
            c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_int32, c_uint32, c_uint32,
            c_int32, c_int32,
            c_float, c_float, c_float, c_float, c_float,
            c_int32, c_float,
            ctypes.POINTER(c_float), c_int32, c_float,
            c_float, c_float, c_float, c_float,
            c_void_p,
        ]
        d.hstr_ppo_update.restype = c_int
        d.hstr_set_layer.argtypes = [c_void_p, c_int, c_int, c_void_p, c_void_p]
        d.hstr_set_layer.restype = c_int
        d.hstr_get_layer.argtypes = [c_void_p, c_int, c_int, c_void_p, c_void_p]
        d.hstr_get_layer.restype = c_int
        d.hstr_set_std.argtypes = [c_void_p, c_void_p]
        d.hstr_set_std.restype = c_int
        d.hstr_get_std.argtypes = [c_void_p, c_void_p]
        d.hstr_get_std.restype = c_int
        d.hstr_set_norm.argtypes = [c_void_p, c_int, c_void_p, c_void_p, c_void_p, c_uint64]
        d.hstr_set_norm.restype = c_int
        d.hstr_get_norm.argtypes = [c_void_p, c_int, c_void_p, c_void_p, c_void_p, ctypes.POINTER(c_uint64)]
        d.hstr_get_norm.restype = c_int
        d.hstr_reset_optimizer.argtypes = [c_void_p]
        d.hstr_reset_optimizer.restype = None

    def _layer_shapes(self, is_critic: bool) -> list[tuple[int, int]]:
        in_d = self.critic_dim if is_critic else self.obs_dim
        out_d = 1 if is_critic else self.act_dim
        h0, h1, h2 = self.hidden_dims
        return [(h0, in_d), (h1, h0), (h2, h1), (out_d, h2)]

    def get_device_profile(self) -> GpuProfile | None:
        if not self._h or not hasattr(self._dll, "hstr_get_device_profile"):
            return None
        out = GpuDeviceProfileC()
        if self._dll.hstr_get_device_profile(self._h, ctypes.byref(out)) == 0:
            return GpuProfile.from_ctype(out)
        return None

    def _init_weights(self, init_noise_std: float, seed: int) -> None:
        rng = np.random.default_rng(seed)
        keep: list[np.ndarray] = []
        gains = (float(np.sqrt(2.0)), float(np.sqrt(2.0)), float(np.sqrt(2.0)), 0.01)
        for is_c in (0, 1):
            for l_i, (od, id_) in enumerate(self._layer_shapes(bool(is_c))):
                g = gains[l_i] if not (is_c == 1 and l_i == 3) else 1.0
                W = _orthogonal_init((od, id_), g, rng)
                b = np.zeros((od,), dtype=np.float32)
                assert self._dll.hstr_set_layer(
                    self._h, is_c, l_i, _keep_ptr(keep, W, np.float32), _keep_ptr(keep, b, np.float32)
                ) == 0
        std_p = np.full((self.act_dim,), float(init_noise_std), dtype=np.float32)
        assert self._dll.hstr_set_std(self._h, _keep_ptr(keep, std_p, np.float32)) == 0
        self._dll.hstr_reset_optimizer(self._h)

    @staticmethod
    def _as_ptr(x: Any, keep: list[np.ndarray]) -> tuple[c_void_p, bool]:
        """Support NumPy arrays OR PyTorch CUDA/HIP tensors (zero-copy via `.data_ptr()`)."""
        if x is None:
            return c_void_p(0), False
        if hasattr(x, "is_cuda") and bool(x.is_cuda):
            xc = x.contiguous()
            keep.append(xc)  # type: ignore[arg-type]
            return c_void_p(int(xc.data_ptr())), True
        a = np.ascontiguousarray(x, dtype=np.float32)
        keep.append(a)
        return c_void_p(a.ctypes.data), False

    def act(
        self,
        obs: Any,
        *,
        deterministic: bool = False,
    ) -> dict[str, np.ndarray]:
        """Run GPU forward pass + Gaussian sampling on `[B, critic_dim]` (or `[B, obs_dim]` when equal)."""
        keep: list[np.ndarray] = []
        ptr, is_dev = self._as_ptr(obs, keep)
        B_in = int(obs.shape[0])
        if B_in > self.B:
            raise ValueError(f"Batch size {B_in} exceeds allocated num_envs={self.B}")
        if is_dev:
            import torch

            dev = obs.device
            out_t = {
                "actions": torch.empty((B_in, self.act_dim), dtype=torch.float32, device=dev),
                "log_prob": torch.empty((B_in,), dtype=torch.float32, device=dev),
                "mean": torch.empty((B_in, self.act_dim), dtype=torch.float32, device=dev),
                "std": torch.empty((B_in, self.act_dim), dtype=torch.float32, device=dev),
                "values": torch.empty((B_in,), dtype=torch.float32, device=dev),
            }
            rc = self._dll.hstr_ppo_act(
                self._h, ptr, 1, B_in, 1 if deterministic else 0,
                c_void_p(int(out_t["actions"].data_ptr())),
                c_void_p(int(out_t["log_prob"].data_ptr())),
                c_void_p(int(out_t["mean"].data_ptr())),
                c_void_p(int(out_t["std"].data_ptr())),
                c_void_p(int(out_t["values"].data_ptr())),
            )
            assert rc == 0, "hstr_ppo_act (device ptr) failed"
            return out_t  # type: ignore[return-value]

        out = {
            "actions": np.empty((B_in, self.act_dim), dtype=np.float32),
            "log_prob": np.empty((B_in,), dtype=np.float32),
            "mean": np.empty((B_in, self.act_dim), dtype=np.float32),
            "std": np.empty((B_in, self.act_dim), dtype=np.float32),
            "values": np.empty((B_in,), dtype=np.float32),
        }
        rc = self._dll.hstr_ppo_act(
            self._h, ptr, 0, B_in, 1 if deterministic else 0,
            c_void_p(out["actions"].ctypes.data),
            c_void_p(out["log_prob"].ctypes.data),
            c_void_p(out["mean"].ctypes.data),
            c_void_p(out["std"].ctypes.data),
            c_void_p(out["values"].ctypes.data),
        )
        assert rc == 0, "hstr_ppo_act failed"
        return out

    def update(
        self,
        obs: Any,          # (T, B, critic_dim)
        actions: Any,      # (T, B, act_dim)
        log_prob: Any,     # (T, B)
        old_mean: Any,     # (T, B, act_dim)
        old_std: Any,      # (T, B, act_dim)
        values: Any,       # (T, B)
        rewards: Any,      # (T, B)
        dones: Any,        # (T, B) float32 0/1
        last_obs: Any,     # (B, critic_dim)
        *,
        num_epochs: int | None = None,
        num_mini_batches: int | None = None,
        weight_decay: float = 0.0,
    ) -> dict[str, float]:
        """Compute GAE, ObsNorm, AdvNorm, and multi-epoch PPO AdamW update on GPU."""
        keep: list[np.ndarray] = []
        p_obs, d0 = self._as_ptr(obs, keep)
        p_act, _ = self._as_ptr(actions, keep)
        p_lp, _ = self._as_ptr(log_prob, keep)
        p_mn, _ = self._as_ptr(old_mean, keep)
        p_st, _ = self._as_ptr(old_std, keep)
        p_vl, _ = self._as_ptr(values, keep)
        p_rw, _ = self._as_ptr(rewards, keep)
        p_dn, _ = self._as_ptr(dones, keep)
        p_lo, _ = self._as_ptr(last_obs, keep)

        T_in = int(obs.shape[0])
        B_in = int(obs.shape[1])
        lr_c = c_float(self.learning_rate)
        mean4 = np.zeros((4,), dtype=np.float32)
        adaptive = 1 if (self.desired_kl is not None and self.desired_kl > 0.0) else 0
        des_kl = float(self.desired_kl) if self.desired_kl is not None else 0.0

        rc = self._dll.hstr_ppo_update(
            self._h,
            p_obs, p_act, p_lp, p_mn, p_st, p_vl, p_rw, p_dn, p_lo,
            1 if d0 else 0, T_in, B_in,
            int(num_epochs if num_epochs is not None else self.num_learning_epochs),
            int(num_mini_batches if num_mini_batches is not None else self.num_mini_batches),
            self.gamma, self.lam, self.clip_param, self.value_loss_coef, self.entropy_coef,
            1 if self.use_clipped_value_loss else 0, self.max_grad_norm,
            ctypes.byref(lr_c), adaptive, des_kl,
            0.9, 0.999, 1e-5, float(weight_decay),
            c_void_p(mean4.ctypes.data),
        )
        assert rc == 0, "hstr_ppo_update failed"
        self.learning_rate = float(lr_c.value)
        return {
            "surr_loss": float(mean4[0]),
            "val_loss": float(mean4[1]),
            "entropy": float(mean4[2]),
            "kl": float(mean4[3]),
            "lr": self.learning_rate,
        }

    def get_state_dict(self) -> dict[str, Any]:
        """Export weights + running ObsNorm stats as plain NumPy arrays (for DDP sync or checkpoints)."""
        out: dict[str, Any] = {"actor": [], "critic": [], "lr": float(self.learning_rate)}
        for is_c, key in ((0, "actor"), (1, "critic")):
            for l_i, (od, id_) in enumerate(self._layer_shapes(bool(is_c))):
                W = np.empty((od, id_), dtype=np.float32)
                b = np.empty((od,), dtype=np.float32)
                assert self._dll.hstr_get_layer(self._h, is_c, l_i, c_void_p(W.ctypes.data), c_void_p(b.ctypes.data)) == 0
                out[key].append((W, b))
        std_p = np.empty((self.act_dim,), dtype=np.float32)
        assert self._dll.hstr_get_std(self._h, c_void_p(std_p.ctypes.data)) == 0
        out["std_param"] = std_p
        if self.obs_normalization:
            for is_c, key in ((0, "actor_norm"), (1, "critic_norm")):
                dim = self.critic_dim if is_c else self.obs_dim
                m = np.empty((dim,), dtype=np.float32)
                v = np.empty((dim,), dtype=np.float32)
                s = np.empty((dim,), dtype=np.float32)
                cnt = c_uint64(0)
                assert self._dll.hstr_get_norm(
                    self._h, is_c, c_void_p(m.ctypes.data), c_void_p(v.ctypes.data), c_void_p(s.ctypes.data), ctypes.byref(cnt)
                ) == 0
                out[key] = (m, v, s, int(cnt.value))
        return out

    def set_state_dict(self, state: dict[str, Any], reset_optimizer: bool = False) -> None:
        keep: list[np.ndarray] = []
        for is_c, key in ((0, "actor"), (1, "critic")):
            for l_i, (W, b) in enumerate(state[key]):
                assert self._dll.hstr_set_layer(
                    self._h, is_c, l_i, _keep_ptr(keep, W, np.float32), _keep_ptr(keep, b, np.float32)
                ) == 0
        if "std_param" in state:
            assert self._dll.hstr_set_std(self._h, _keep_ptr(keep, state["std_param"], np.float32)) == 0
        if self.obs_normalization:
            for is_c, key in ((0, "actor_norm"), (1, "critic_norm")):
                if key in state:
                    m, v, s, cnt = state[key]
                    assert self._dll.hstr_set_norm(
                        self._h, is_c, _keep_ptr(keep, m, np.float32), _keep_ptr(keep, v, np.float32),
                        _keep_ptr(keep, s, np.float32), int(cnt)
                    ) == 0
        if "lr" in state and float(state["lr"]) > 0.0:
            self.learning_rate = float(state["lr"])
        if reset_optimizer:
            self._dll.hstr_reset_optimizer(self._h)

    def save_checkpoint(self, path: str | Path, iteration: int = 0) -> dict[str, Any]:
        """Save rsl_rl-compatible PyTorch `.pt` checkpoint."""
        import torch

        st = self.get_state_dict()
        mlp_keys = (0, 2, 4, 6)

        def _pack(is_c: bool) -> dict[str, torch.Tensor]:
            sd: dict[str, torch.Tensor] = {}
            nk = "critic_norm" if is_c else "actor_norm"
            if self.obs_normalization and nk in st:
                m, v, s, cnt = st[nk]
                dim = self.critic_dim if is_c else self.obs_dim
                sd["obs_normalizer._mean"] = torch.from_numpy(m.reshape(1, dim).copy())
                sd["obs_normalizer._var"] = torch.from_numpy(v.reshape(1, dim).copy())
                sd["obs_normalizer._std"] = torch.from_numpy(s.reshape(1, dim).copy())
                sd["obs_normalizer.count"] = torch.tensor(min(int(cnt), (1 << 62) - 1), dtype=torch.int64)
            if not is_c:
                sd["distribution.std_param"] = torch.from_numpy(st["std_param"].copy())
            for l_i, (W, b) in enumerate(st["critic" if is_c else "actor"]):
                sd[f"mlp.{mlp_keys[l_i]}.weight"] = torch.from_numpy(W.copy())
                sd[f"mlp.{mlp_keys[l_i]}.bias"] = torch.from_numpy(b.copy())
            return sd

        ckpt = {
            "actor_state_dict": _pack(False),
            "critic_state_dict": _pack(True),
            "optimizer_state_dict": {"param_groups": [{"lr": float(self.learning_rate)}]},
            "iter": int(iteration),
            "infos": None,
        }
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, str(out_p))
        return ckpt

    def load_checkpoint(self, path: str | Path, restore_lr: bool = True) -> dict[str, Any]:
        import torch

        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        mlp_keys = (0, 2, 4, 6)
        st: dict[str, Any] = {"actor": [], "critic": []}
        for key, sd in (("actor", ckpt["actor_state_dict"]), ("critic", ckpt["critic_state_dict"])):
            for mk in mlp_keys:
                st[key].append((
                    sd[f"mlp.{mk}.weight"].detach().cpu().numpy(),
                    sd[f"mlp.{mk}.bias"].detach().cpu().numpy(),
                ))
            nk = f"{key}_norm"
            if self.obs_normalization and "obs_normalizer._mean" in sd:
                st[nk] = (
                    sd["obs_normalizer._mean"].detach().cpu().numpy().ravel(),
                    sd["obs_normalizer._var"].detach().cpu().numpy().ravel(),
                    sd["obs_normalizer._std"].detach().cpu().numpy().ravel(),
                    int(sd["obs_normalizer.count"].item()),
                )
        if "distribution.std_param" in ckpt["actor_state_dict"]:
            st["std_param"] = ckpt["actor_state_dict"]["distribution.std_param"].detach().cpu().numpy()
        if restore_lr:
            pgs = (ckpt.get("optimizer_state_dict") or {}).get("param_groups") or []
            if pgs and isinstance(pgs[0], dict) and float(pgs[0].get("lr", 0.0)) > 0.0:
                st["lr"] = float(pgs[0]["lr"])
        self.set_state_dict(st, reset_optimizer=True)
        return ckpt

    def close(self) -> None:
        if not self._closed:
            if getattr(self, "_h", None):
                self._dll.hstr_destroy(self._h)
                self._h = None
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
