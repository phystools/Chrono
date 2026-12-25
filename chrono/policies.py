"""Chrono V4 — Model-Agnostic Non-PPO Embodied-AI Runtime (VLA, VLM, Diffusion, Off-Policy).

Zero-hard-PyTorch-dependency runtime (pure NumPy native with seamless PyTorch callable
and `nn.Module` interoperability) supporting:
  - `ChronoPolicy`: minimal batched policy protocol (`reset`, `act`)
  - `ActionChunkingWrapper`: Lean-4-verified convex exponential temporal ensembling
    (`ChronoProofs.Render2Sim2Real.temporalEnsemble_preserves_bounds`) with strict
    actuator safety box guarantees `[lo, hi]`
  - `ActionNormalizer`: `mean_std` and OpenVLA / Octo / pi0 `q01/q99` quantile stats
  - `VLAAdapter`: OpenVLA / pi0 / Octo / GR00T-style vision-language-action adapter
  - `VLMPlannerAdapter`: hierarchical VLM scene-graph planner + low-level controller
  - `DiffusionPolicyAdapter`: continuous action-chunk denoiser supporting both
    Rectified Flow (`euler` / `heun` ODE) and DDIM (cosine beta schedule)
  - `ChronoReplayBuffer`: vectorized multimodal sequence replay buffer
  - `LeRobotEpisodeWriter`: HuggingFace LeRobot / RLDS-compatible episode writer
  - `eval_policy_batched`: closed-loop batched rollout evaluation harness
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Literal, Protocol, Sequence, runtime_checkable

import numpy as np

from .render import build_scene_graph_json


# ---------------------------------------------------------------------------
# Internal Utilities (Zero-Hard-Torch Interop + Pure-NumPy Image Resizing)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.S | re.I)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _is_torch_tensor(x: Any) -> bool:
    return (
        x is not None
        and type(x).__module__.startswith("torch")
        and hasattr(x, "data_ptr")
        and hasattr(x, "shape")
    )


def _to_numpy(x: Any, dtype: Any = np.float32) -> np.ndarray:
    """Convert NumPy arrays, Python sequences, or PyTorch/JAX tensors to NumPy cleanly."""
    if isinstance(x, np.ndarray):
        return x.astype(dtype, copy=False) if dtype is not None else x
    if hasattr(x, "detach") and callable(x.detach):
        x = x.detach()
    if hasattr(x, "cpu") and callable(x.cpu):
        x = x.cpu()
    if hasattr(x, "numpy") and callable(x.numpy):
        arr = x.numpy()
        return arr.astype(dtype, copy=False) if dtype is not None else arr
    return np.asarray(x, dtype=dtype) if dtype is not None else np.asarray(x)


def _resize_images_bilinear(imgs: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Vectorized pure-NumPy bilinear resize for `[..., H, W, C]` float32 arrays."""
    orig_shape = imgs.shape
    in_h, in_w, ch = orig_shape[-3], orig_shape[-2], orig_shape[-1]
    if in_h == out_h and in_w == out_w:
        return imgs.astype(np.float32, copy=False)

    flat = imgs.reshape((-1, in_h, in_w, ch)).astype(np.float32, copy=False)
    # Pixel-center aligned coordinate mapping
    y = (np.arange(out_h, dtype=np.float32) + 0.5) * (in_h / float(out_h)) - 0.5
    x = (np.arange(out_w, dtype=np.float32) + 0.5) * (in_w / float(out_w)) - 0.5
    y = np.clip(y, 0.0, max(0.0, in_h - 1.0))
    x = np.clip(x, 0.0, max(0.0, in_w - 1.0))

    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)

    wy = (y - y0)[None, :, None, None]
    wx = (x - x0)[None, None, :, None]

    # Gather corners: [N, out_h, out_w, C]
    Ia = flat[:, y0, :, :][:, :, x0, :]
    Ib = flat[:, y0, :, :][:, :, x1, :]
    Ic = flat[:, y1, :, :][:, :, x0, :]
    Id = flat[:, y1, :, :][:, :, x1, :]

    top = Ia * (1.0 - wx) + Ib * wx
    bot = Ic * (1.0 - wx) + Id * wx
    out = top * (1.0 - wy) + bot * wy
    return out.reshape(orig_shape[:-3] + (out_h, out_w, ch)).astype(np.float32, copy=False)


def _extract_batch_size(obs: Any) -> int:
    if isinstance(obs, dict):
        for key in ("proprio", "rgb", "depth", "seg", "obs", "state"):
            if key in obs and obs[key] is not None:
                val = obs[key]
                if hasattr(val, "shape"):
                    shp = val.shape
                    if len(shp) >= 1:
                        return int(shp[0])
                arr = _to_numpy(val, dtype=None)
                if arr.ndim >= 1:
                    return int(arr.shape[0])
        if "instruction" in obs and isinstance(obs["instruction"], (list, tuple)):
            return len(obs["instruction"])
    if hasattr(obs, "shape"):
        shp = obs.shape
        return int(shp[0]) if len(shp) >= 2 else 1
    arr = _to_numpy(obs, dtype=None)
    return int(arr.shape[0]) if arr.ndim >= 2 else 1


def _select_camera_rgb(obs: dict[str, Any], camera_index: int) -> np.ndarray:
    if "rgb" not in obs or obs["rgb"] is None:
        raise KeyError("Observation dict must contain 'rgb'")
    rgb = _to_numpy(obs["rgb"], dtype=None)
    if rgb.ndim == 5:  # [B, C, H, W, 3]
        return rgb[:, camera_index]
    if rgb.ndim == 4:  # [B, H, W, 3]
        return rgb
    if rgb.ndim == 3:  # [H, W, 3]
        return rgb[None, ...]
    raise ValueError(f"Unsupported rgb shape {rgb.shape}")


def _select_camera_depth(obs: dict[str, Any], camera_index: int) -> np.ndarray | None:
    if "depth" not in obs or obs["depth"] is None:
        return None
    depth = _to_numpy(obs["depth"], dtype=np.float32)
    if depth.ndim == 4:  # [B, C, H, W]
        return depth[:, camera_index]
    if depth.ndim == 3:  # [B, H, W]
        return depth
    if depth.ndim == 2:  # [H, W]
        return depth[None, ...]
    raise ValueError(f"Unsupported depth shape {depth.shape}")


# ---------------------------------------------------------------------------
# 1. Core Policy Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class ChronoPolicy(Protocol):
    """Minimal batched embodied-AI policy protocol compatible with Chrono environments."""

    def reset(self, batch_size: int, env_mask: np.ndarray | None = None) -> None:
        """Reset recurrent / chunk / planner state for all envs or `env_mask` subset."""
        ...

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        """Map multimodal observation dict to continuous action array `[B, action_dim]`."""
        ...


# ---------------------------------------------------------------------------
# 2. Action Normalization & Lean-Verified Convex Temporal Ensembling
# ---------------------------------------------------------------------------

@dataclass
class ActionNormalizer:
    """Action normalization / unnormalization supporting `mean_std` and `quantile` (q01/q99)."""

    mode: Literal["none", "mean_std", "quantile"] = "none"
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    q01: np.ndarray | None = None
    q99: np.ndarray | None = None
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.mode == "mean_std":
            if self.mean is None or self.std is None:
                raise ValueError("mean_std normalizer requires both `mean` and `std`")
            self.mean = np.asarray(self.mean, dtype=np.float32)
            self.std = np.maximum(np.asarray(self.std, dtype=np.float32), self.eps)
        elif self.mode == "quantile":
            if self.q01 is None or self.q99 is None:
                raise ValueError("quantile normalizer requires both `q01` and `q99`")
            self.q01 = np.asarray(self.q01, dtype=np.float32)
            self.q99 = np.asarray(self.q99, dtype=np.float32)
        elif self.mode != "none":
            raise ValueError(f"Unknown ActionNormalizer mode '{self.mode}'")

    @classmethod
    def from_mean_std(cls, mean: Sequence[float] | np.ndarray, std: Sequence[float] | np.ndarray) -> ActionNormalizer:
        return cls(mode="mean_std", mean=np.asarray(mean, dtype=np.float32), std=np.asarray(std, dtype=np.float32))

    @classmethod
    def from_quantiles(cls, q01: Sequence[float] | np.ndarray, q99: Sequence[float] | np.ndarray) -> ActionNormalizer:
        return cls(mode="quantile", q01=np.asarray(q01, dtype=np.float32), q99=np.asarray(q99, dtype=np.float32))

    @classmethod
    def from_dataset(cls, actions: np.ndarray, mode: Literal["mean_std", "quantile"] = "quantile") -> ActionNormalizer:
        arr = np.asarray(actions, dtype=np.float32)
        flat = arr.reshape((-1, arr.shape[-1]))
        if mode == "mean_std":
            return cls.from_mean_std(np.mean(flat, axis=0), np.std(flat, axis=0))
        return cls.from_quantiles(np.quantile(flat, 0.01, axis=0), np.quantile(flat, 0.99, axis=0))

    def normalize(self, actions: np.ndarray) -> np.ndarray:
        a = _to_numpy(actions, dtype=np.float32)
        if self.mode == "none":
            return a.copy()
        if self.mode == "mean_std":
            return (a - self.mean) / self.std  # type: ignore[operator]
        span = np.maximum(self.q99 - self.q01, self.eps)  # type: ignore[operator]
        return 2.0 * (a - self.q01) / span - 1.0  # type: ignore[operator]

    def unnormalize(self, norm_actions: np.ndarray) -> np.ndarray:
        a = _to_numpy(norm_actions, dtype=np.float32)
        if self.mode == "none":
            return a.copy()
        if self.mode == "mean_std":
            return a * self.std + self.mean  # type: ignore[operator]
        return 0.5 * (a + 1.0) * (self.q99 - self.q01) + self.q01  # type: ignore[operator]


class ActionChunkingWrapper:
    """Action-chunking & Lean-4-verified convex exponential temporal ensembling wrapper.

    Implements `ChronoProofs.Render2Sim2Real.temporalEnsemble_preserves_bounds` and
    `safeActionClip_bounds`: every chunk entry is clamped into `[action_low, action_high]`
    and combined with strictly positive exponential weights `w_i = exp(-k * age_i) > 0`,
    guaranteeing the output action lies strictly inside `[action_low, action_high]`.

    Uses a contiguous vectorized circular ring buffer (`_ring_chunks[B, M_slots, H, A]`,
    `_ring_t0`, `_ring_head`, precomputed `_exp_lut`) + O(1) readout accumulator ring with
    zero per-env Python loops, plus an optional zero-copy GPU tensor path (`keep_on_gpu=True`).
    """

    def __init__(
        self,
        chunk_policy: Callable[[dict[str, Any]], Any],
        chunk_horizon: int,
        action_dim: int,
        *,
        exec_steps: int = 1,
        temporal_ensemble: bool = True,
        exp_weight_k: float = 0.01,
        action_low: float | Sequence[float] | np.ndarray = -1.0,
        action_high: float | Sequence[float] | np.ndarray = 1.0,
        keep_on_gpu: bool = False,
    ) -> None:
        if chunk_horizon < 1:
            raise ValueError(f"chunk_horizon must be >= 1, got {chunk_horizon}")
        if exec_steps < 1 or exec_steps > chunk_horizon:
            raise ValueError(f"exec_steps must lie in [1, {chunk_horizon}], got {exec_steps}")
        if action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {action_dim}")

        self.chunk_policy = chunk_policy
        self.chunk_horizon = int(chunk_horizon)
        self.action_dim = int(action_dim)
        self.exec_steps = int(exec_steps)
        self.temporal_ensemble = bool(temporal_ensemble)
        self.exp_weight_k = float(exp_weight_k)
        self.keep_on_gpu = bool(keep_on_gpu)
        self.action_low = np.broadcast_to(np.asarray(action_low, dtype=np.float32), (self.action_dim,)).copy()
        self.action_high = np.broadcast_to(np.asarray(action_high, dtype=np.float32), (self.action_dim,)).copy()
        if np.any(self.action_low > self.action_high):
            raise ValueError("action_low must be <= action_high elementwise")

        self._M_slots: int = (self.chunk_horizon // self.exec_steps) + 2
        self._exp_lut: np.ndarray = np.exp(-self.exp_weight_k * np.arange(self.chunk_horizon, dtype=np.float64))
        self._lo64: np.ndarray = self.action_low.astype(np.float64)
        self._hi64: np.ndarray = self.action_high.astype(np.float64)
        self._h_arange: np.ndarray = np.arange(self.chunk_horizon, dtype=np.int64)

        self._B: int = 0
        self._uniform_steps: bool = True
        self._b_arange: np.ndarray = np.zeros((0,), dtype=np.int64)
        self._step_idx: np.ndarray = np.zeros((0,), dtype=np.int64)
        self._has_chunk: np.ndarray = np.zeros((0,), dtype=bool)
        self._ring_chunks: np.ndarray = np.zeros((0, self._M_slots, self.chunk_horizon, self.action_dim), dtype=np.float32)
        self._ring_t0: np.ndarray = np.full((0, self._M_slots), -1, dtype=np.int64)
        self._ring_head: np.ndarray = np.zeros((0,), dtype=np.int64)
        self._acc_num: np.ndarray = np.zeros((0, self.chunk_horizon, self.action_dim), dtype=np.float64)
        self._acc_den: np.ndarray = np.zeros((0, self.chunk_horizon), dtype=np.float64)
        self._weighted_buf: np.ndarray = np.zeros((0, self.chunk_horizon, self.action_dim), dtype=np.float64)

        # Optional torch GPU ring state (lazily allocated when keep_on_gpu=True and chunk is a torch.Tensor)
        self._t_active: bool = False
        self._t_device: Any = None
        self._t_acc_dtype: Any = None
        self._t_ring_chunks: Any = None
        self._t_ring_t0: Any = None
        self._t_ring_head: Any = None
        self._t_acc_num: Any = None
        self._t_acc_den: Any = None
        self._t_exp_lut: Any = None
        self._t_lo32: Any = None
        self._t_hi32: Any = None
        self._t_lo_acc: Any = None
        self._t_hi_acc: Any = None
        self._t_h_arange: Any = None
        self._t_b_arange: Any = None

    def _alloc_torch_ring(self, B: int, device: Any, torch_mod: Any) -> None:
        acc_dtype = torch_mod.float32 if device.type == "mps" else torch_mod.float64
        self._t_device = device
        self._t_acc_dtype = acc_dtype
        self._t_ring_chunks = torch_mod.zeros(
            (B, self._M_slots, self.chunk_horizon, self.action_dim), dtype=torch_mod.float32, device=device
        )
        self._t_ring_t0 = torch_mod.full((B, self._M_slots), -1, dtype=torch_mod.int64, device=device)
        self._t_ring_head = torch_mod.zeros((B,), dtype=torch_mod.int64, device=device)
        self._t_acc_num = torch_mod.zeros((B, self.chunk_horizon, self.action_dim), dtype=acc_dtype, device=device)
        self._t_acc_den = torch_mod.zeros((B, self.chunk_horizon), dtype=acc_dtype, device=device)
        self._t_exp_lut = torch_mod.as_tensor(self._exp_lut, dtype=acc_dtype, device=device)
        self._t_lo32 = torch_mod.as_tensor(self.action_low, dtype=torch_mod.float32, device=device)
        self._t_hi32 = torch_mod.as_tensor(self.action_high, dtype=torch_mod.float32, device=device)
        self._t_lo_acc = self._t_lo32.to(acc_dtype)
        self._t_hi_acc = self._t_hi32.to(acc_dtype)
        self._t_h_arange = torch_mod.arange(self.chunk_horizon, dtype=torch_mod.int64, device=device)
        self._t_b_arange = torch_mod.arange(B, dtype=torch_mod.int64, device=device)
        self._t_active = True

    def reset(self, batch_size: int, env_mask: np.ndarray | None = None) -> None:
        B = int(batch_size)
        if env_mask is None or B != self._B:
            self._B = B
            self._uniform_steps = True
            self._b_arange = np.arange(B, dtype=np.int64)
            self._step_idx = np.zeros((B,), dtype=np.int64)
            self._has_chunk = np.zeros((B,), dtype=bool)
            self._ring_chunks = np.zeros((B, self._M_slots, self.chunk_horizon, self.action_dim), dtype=np.float32)
            self._ring_t0 = np.full((B, self._M_slots), -1, dtype=np.int64)
            self._ring_head = np.zeros((B,), dtype=np.int64)
            self._acc_num = np.zeros((B, self.chunk_horizon, self.action_dim), dtype=np.float64)
            self._acc_den = np.zeros((B, self.chunk_horizon), dtype=np.float64)
            self._weighted_buf = np.empty((B, self.chunk_horizon, self.action_dim), dtype=np.float64)
            self._t_active = False
            self._t_ring_chunks = None
        else:
            mask = np.asarray(env_mask, dtype=bool).reshape((B,))
            if np.any(mask):
                self._step_idx[mask] = 0
                self._has_chunk[mask] = False
                self._ring_t0[mask, :] = -1
                self._ring_head[mask] = 0
                self._acc_num[mask] = 0.0
                self._acc_den[mask] = 0.0
                if bool(np.all(mask)):
                    self._uniform_steps = True
                else:
                    self._uniform_steps = False
                if self._t_active and self._t_ring_chunks is not None:
                    import torch  # type: ignore[import-not-found]

                    m_t = torch.as_tensor(mask, dtype=torch.bool, device=self._t_device)
                    self._t_ring_t0[m_t] = -1
                    self._t_ring_head[m_t] = 0
                    self._t_acc_num[m_t] = 0.0
                    self._t_acc_den[m_t] = 0.0

        if hasattr(self.chunk_policy, "reset") and callable(self.chunk_policy.reset):
            self.chunk_policy.reset(B, env_mask=env_mask)

    def _call_policy_raw(self, obs: dict[str, Any]) -> Any:
        if hasattr(self.chunk_policy, "act") and callable(self.chunk_policy.act):
            return self.chunk_policy.act(obs)
        return self.chunk_policy(obs)

    def _query_chunks(self, obs: dict[str, Any], B: int) -> np.ndarray:
        raw = self._call_policy_raw(obs)
        arr = _to_numpy(raw, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape == (self.chunk_horizon, self.action_dim) and B == 1:
                arr = arr[None, :, :]
            elif arr.shape == (B, self.action_dim) and self.chunk_horizon == 1:
                arr = arr[:, None, :]
        if arr.shape != (B, self.chunk_horizon, self.action_dim):
            raise ValueError(
                f"Chunk policy returned shape {arr.shape}, expected ({B}, {self.chunk_horizon}, {self.action_dim})"
            )
        # Lean 4 safeActionClip_bounds: clamp every chunk element into [lo, hi]
        return np.clip(arr, self.action_low[None, None, :], self.action_high[None, None, :])

    def _act_torch_ring(self, B: int, need_query: np.ndarray, raw_chunks: Any | None) -> Any:
        import torch  # type: ignore[import-not-found]

        H = self.chunk_horizon
        A = self.action_dim
        if raw_chunks is not None:
            t_ch = raw_chunks
            if t_ch.ndim == 2:
                if tuple(t_ch.shape) == (H, A) and B == 1:
                    t_ch = t_ch.unsqueeze(0)
                elif tuple(t_ch.shape) == (B, A) and H == 1:
                    t_ch = t_ch.unsqueeze(1)
            if tuple(t_ch.shape) != (B, H, A):
                raise ValueError(f"Chunk policy returned shape {tuple(t_ch.shape)}, expected ({B}, {H}, {A})")
            dev = t_ch.device
            if (not self._t_active) or self._t_ring_chunks is None or self._t_device != dev or self._t_ring_chunks.shape[0] != B:
                self._alloc_torch_ring(B, dev, torch)
            t_ch = torch.clamp(t_ch.to(torch.float32), self._t_lo32.view(1, 1, A), self._t_hi32.view(1, 1, A))

            q_idx_np = np.nonzero(need_query)[0]
            slots_np = self._ring_head[q_idx_np]
            if not self.temporal_ensemble:
                self._ring_t0[q_idx_np, :] = -1
            self._ring_t0[q_idx_np, slots_np] = self._step_idx[q_idx_np]
            self._ring_head[q_idx_np] = (slots_np + 1) % self._M_slots
            self._has_chunk[q_idx_np] = True

            if q_idx_np.size == B and self._uniform_steps:
                slot0 = int(slots_np[0])
                t0_val = int(self._step_idx[0])
                if not self.temporal_ensemble:
                    self._t_ring_t0.fill_(-1)
                self._t_ring_chunks[:, slot0, :, :] = t_ch
                self._t_ring_t0[:, slot0] = t0_val
                self._t_ring_head.fill_((slot0 + 1) % self._M_slots)
                if self.temporal_ensemble:
                    s = t0_val % H
                    first_len = H - s
                    weighted = t_ch.to(self._t_acc_dtype) * self._t_exp_lut.view(1, H, 1)
                    self._t_acc_num[:, s:, :] += weighted[:, :first_len, :]
                    self._t_acc_den[:, s:] += self._t_exp_lut[:first_len]
                    if s > 0:
                        self._t_acc_num[:, :s, :] += weighted[:, first_len:, :]
                        self._t_acc_den[:, :s] += self._t_exp_lut[first_len:]
            else:
                q_t = torch.as_tensor(q_idx_np, dtype=torch.int64, device=dev)
                sl_t = torch.as_tensor(slots_np, dtype=torch.int64, device=dev)
                step_q = torch.as_tensor(self._step_idx[q_idx_np], dtype=torch.int64, device=dev)
                if not self.temporal_ensemble:
                    self._t_ring_t0[q_t, :] = -1
                self._t_ring_chunks[q_t, sl_t, :, :] = t_ch[q_t]
                self._t_ring_t0[q_t, sl_t] = step_q
                self._t_ring_head[q_t] = (sl_t + 1) % self._M_slots
                if self.temporal_ensemble:
                    slots_h = (step_q.unsqueeze(1) + self._t_h_arange.unsqueeze(0)) % H
                    weighted = t_ch[q_t].to(self._t_acc_dtype) * self._t_exp_lut.view(1, H, 1)
                    self._t_acc_num[q_t.unsqueeze(1), slots_h, :] += weighted
                    self._t_acc_den[q_t.unsqueeze(1), slots_h] += self._t_exp_lut.unsqueeze(0)

        dev = self._t_device
        if self.temporal_ensemble:
            if self._uniform_steps:
                p = int(self._step_idx[0]) % H
                a_sum = self._t_acc_num[:, p, :]
                w_sum = self._t_acc_den[:, p : p + 1]
                act_t = torch.clamp(a_sum / w_sum, self._t_lo_acc.view(1, A), self._t_hi_acc.view(1, A)).to(torch.float32)
                self._t_acc_num[:, p, :] = 0.0
                self._t_acc_den[:, p] = 0.0
            else:
                cur_pos = torch.as_tensor(self._step_idx % H, dtype=torch.int64, device=dev)
                a_sum = self._t_acc_num[self._t_b_arange, cur_pos, :]
                w_sum = self._t_acc_den[self._t_b_arange, cur_pos].unsqueeze(1)
                act_t = torch.clamp(a_sum / w_sum, self._t_lo_acc.view(1, A), self._t_hi_acc.view(1, A)).to(torch.float32)
                self._t_acc_num[self._t_b_arange, cur_pos, :] = 0.0
                self._t_acc_den[self._t_b_arange, cur_pos] = 0.0
        else:
            if self._uniform_steps:
                last_s = int((self._ring_head[0] - 1) % self._M_slots)
                age = int(self._step_idx[0] - self._ring_t0[0, last_s])
                act_t = torch.clamp(
                    self._t_ring_chunks[:, last_s, age, :], self._t_lo32.view(1, A), self._t_hi32.view(1, A)
                )
            else:
                last_s_t = (self._t_ring_head - 1) % self._M_slots
                step_t = torch.as_tensor(self._step_idx, dtype=torch.int64, device=dev)
                age_t = step_t - self._t_ring_t0[self._t_b_arange, last_s_t]
                act_t = torch.clamp(
                    self._t_ring_chunks[self._t_b_arange, last_s_t, age_t, :],
                    self._t_lo32.view(1, A),
                    self._t_hi32.view(1, A),
                )

        self._step_idx += 1
        return act_t

    def act(self, obs: dict[str, Any]) -> Any:
        B = _extract_batch_size(obs)
        if B != self._B:
            self.reset(B)

        if self._uniform_steps:
            need_all = (not bool(self._has_chunk[0])) or ((int(self._step_idx[0]) % self.exec_steps) == 0)
            any_query = need_all
            need_query = np.full((B,), need_all, dtype=bool)
        else:
            need_query = (~self._has_chunk) | ((self._step_idx % self.exec_steps) == 0)
            any_query = bool(np.any(need_query))

        if self.keep_on_gpu:
            if any_query:
                raw = self._call_policy_raw(obs)
                if _is_torch_tensor(raw):
                    return self._act_torch_ring(B, need_query, raw)
                # Fallback to NumPy ring if policy returned a non-torch array
                arr = _to_numpy(raw, dtype=np.float32)
                if arr.ndim == 2:
                    if arr.shape == (self.chunk_horizon, self.action_dim) and B == 1:
                        arr = arr[None, :, :]
                    elif arr.shape == (B, self.action_dim) and self.chunk_horizon == 1:
                        arr = arr[:, None, :]
                if arr.shape != (B, self.chunk_horizon, self.action_dim):
                    raise ValueError(
                        f"Chunk policy returned shape {arr.shape}, expected ({B}, {self.chunk_horizon}, {self.action_dim})"
                    )
                chunks: np.ndarray | None = np.clip(
                    arr, self.action_low[None, None, :], self.action_high[None, None, :]
                )
            elif self._t_active:
                return self._act_torch_ring(B, need_query, None)
            else:
                chunks = None
        else:
            chunks = self._query_chunks(obs, B) if any_query else None

        H = self.chunk_horizon
        if chunks is not None:
            if self._uniform_steps:
                slot0 = int(self._ring_head[0])
                t0_val = int(self._step_idx[0])
                if not self.temporal_ensemble:
                    self._ring_t0.fill(-1)
                self._ring_chunks[:, slot0, :, :] = chunks
                self._ring_t0[:, slot0] = t0_val
                self._ring_head.fill((slot0 + 1) % self._M_slots)
                self._has_chunk.fill(True)
                if self.temporal_ensemble:
                    s = t0_val % H
                    first_len = H - s
                    np.multiply(chunks, self._exp_lut[None, :, None], out=self._weighted_buf)
                    self._acc_num[:, s:, :] += self._weighted_buf[:, :first_len, :]
                    self._acc_den[:, s:] += self._exp_lut[:first_len]
                    if s > 0:
                        self._acc_num[:, :s, :] += self._weighted_buf[:, first_len:, :]
                        self._acc_den[:, :s] += self._exp_lut[first_len:]
            else:
                q_idx = np.nonzero(need_query)[0]
                slots = self._ring_head[q_idx]
                if not self.temporal_ensemble:
                    self._ring_t0[q_idx, :] = -1
                self._ring_chunks[q_idx, slots, :, :] = chunks[q_idx]
                self._ring_t0[q_idx, slots] = self._step_idx[q_idx]
                self._ring_head[q_idx] = (slots + 1) % self._M_slots
                self._has_chunk[q_idx] = True
                if self.temporal_ensemble:
                    slots_h = (self._step_idx[q_idx, None] + self._h_arange[None, :]) % H
                    weighted = chunks[q_idx].astype(np.float64) * self._exp_lut[None, :, None]
                    self._acc_num[q_idx[:, None], slots_h, :] += weighted
                    self._acc_den[q_idx[:, None], slots_h] += self._exp_lut[None, :]

        if self.temporal_ensemble:
            if self._uniform_steps:
                p = int(self._step_idx[0]) % H
                a_sum = self._acc_num[:, p, :]
                w_sum = self._acc_den[:, p : p + 1]
                actions = np.clip(a_sum / w_sum, self._lo64[None, :], self._hi64[None, :]).astype(np.float32)
                self._acc_num[:, p, :] = 0.0
                self._acc_den[:, p] = 0.0
            else:
                cur_pos = self._step_idx % H
                a_sum = self._acc_num[self._b_arange, cur_pos, :]
                w_sum = self._acc_den[self._b_arange, cur_pos][:, None]
                actions = np.clip(a_sum / w_sum, self._lo64[None, :], self._hi64[None, :]).astype(np.float32)
                self._acc_num[self._b_arange, cur_pos, :] = 0.0
                self._acc_den[self._b_arange, cur_pos] = 0.0
        else:
            if self._uniform_steps:
                last_s = int((self._ring_head[0] - 1) % self._M_slots)
                age = int(self._step_idx[0] - self._ring_t0[0, last_s])
                actions = np.clip(
                    self._ring_chunks[:, last_s, age, :].astype(np.float64),
                    self._lo64[None, :],
                    self._hi64[None, :],
                ).astype(np.float32)
            else:
                last_s = (self._ring_head - 1) % self._M_slots
                age = self._step_idx - self._ring_t0[self._b_arange, last_s]
                actions = np.clip(
                    self._ring_chunks[self._b_arange, last_s, age, :].astype(np.float64),
                    self._lo64[None, :],
                    self._hi64[None, :],
                ).astype(np.float32)

        self._step_idx += 1
        return actions


# ---------------------------------------------------------------------------
# 3. Vision-Language-Action Adapter (OpenVLA / pi0 / Octo / GR00T style)
# ---------------------------------------------------------------------------

class SimpleInstructionTokenizer:
    """Lightweight deterministic cached whitespace tokenizer for language-conditioned VLA policies."""

    def __init__(self, vocab: Sequence[str] | None = None, max_len: int = 16) -> None:
        self.max_len = int(max_len)
        self.vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
        self._cache: dict[str, np.ndarray] = {}
        self._cache_nofit: dict[str, np.ndarray] = {}
        if vocab is not None:
            for tok in vocab:
                self.add_token(tok)

    def add_token(self, token: str) -> int:
        key = token.strip().lower()
        if key not in self.vocab:
            self.vocab[key] = len(self.vocab)
            self._cache_nofit.clear()
        return self.vocab[key]

    def _tokenize_one(self, text: str, *, fit: bool) -> np.ndarray:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        if not fit:
            cached_nf = self._cache_nofit.get(text)
            if cached_nf is not None:
                return cached_nf
        row = np.zeros((self.max_len,), dtype=np.int32)
        words = _TOKEN_RE.findall(text.lower())
        all_known = True
        for j, w in enumerate(words[: self.max_len]):
            tid = self.vocab.get(w)
            if tid is None:
                if fit:
                    tid = self.add_token(w)
                else:
                    tid = 1
                    all_known = False
            row[j] = tid
        if fit or all_known:
            self._cache[text] = row
        else:
            self._cache_nofit[text] = row
        return row

    def __call__(self, instructions: Sequence[str], *, fit: bool = True) -> np.ndarray:
        B = len(instructions)
        if B == 0:
            return np.zeros((0, self.max_len), dtype=np.int32)
        first = instructions[0]
        if B == 1 or all((s is first or s == first) for s in instructions):
            row = self._tokenize_one(str(first), fit=fit)
            return np.broadcast_to(row[None, :], (B, self.max_len)).copy()
        out = np.empty((B, self.max_len), dtype=np.int32)
        for b, text in enumerate(instructions):
            out[b] = self._tokenize_one(str(text), fit=fit)
        return out


class VLAAdapter:
    """Adapts Vision-Language-Action models (OpenVLA / pi0 / Octo / GR00T) to `ChronoPolicy`.

    Handles:
      - RGB image selection, pure-NumPy bilinear resize, ImageNet/custom normalization,
        and NHWC/NCHW layout conversion.
      - Optional depth channel resizing & stacking (`include_depth=True`).
      - Language instruction batching & optional tokenization.
      - Proprioception passthrough.
      - Action unnormalization (`mean_std` or `q01/q99` quantile stats).
      - Optional `ActionChunkingWrapper` for multi-step action chunks `[B, H, A]`.
    """

    def __init__(
        self,
        model_fn: Callable[[dict[str, Any]], Any],
        *,
        action_dim: int | None = None,
        image_size: tuple[int, int] | None = (224, 224),
        camera_index: int = 0,
        image_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        image_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        channel_first: bool = True,
        include_depth: bool = False,
        depth_scale: float = 1.0,
        tokenizer: Callable[[list[str]], Any] | Literal["simple"] | None = None,
        default_instruction: str = "complete the task",
        action_normalizer: ActionNormalizer | None = None,
        action_low: float | Sequence[float] | np.ndarray = -1.0,
        action_high: float | Sequence[float] | np.ndarray = 1.0,
        chunk_horizon: int = 1,
        exec_steps: int = 1,
        temporal_ensemble: bool = False,
        exp_weight_k: float = 0.01,
        ml_ops: Any | None = None,
        patch_size: int | None = None,
        keep_on_gpu: bool = False,
    ) -> None:
        self.model_fn = model_fn
        self.action_dim = int(action_dim) if action_dim is not None else None
        self.image_size = (int(image_size[0]), int(image_size[1])) if image_size is not None else None
        self.camera_index = int(camera_index)
        self._image_mean_tuple = tuple(float(v) for v in image_mean)
        self._image_std_tuple = tuple(max(1e-6, float(v)) for v in image_std)
        self.image_mean = np.asarray(self._image_mean_tuple, dtype=np.float32).reshape((1, 1, 1, 3))
        self.image_std = np.asarray(self._image_std_tuple, dtype=np.float32).reshape((1, 1, 1, 3))
        self.channel_first = bool(channel_first)
        self.include_depth = bool(include_depth)
        self.depth_scale = float(depth_scale)
        self.tokenizer: Callable[[list[str]], Any] | None = (
            SimpleInstructionTokenizer() if tokenizer == "simple" else tokenizer
        )
        self.default_instruction = str(default_instruction)
        self.action_normalizer = action_normalizer if action_normalizer is not None else ActionNormalizer(mode="none")
        self.action_low = np.asarray(action_low, dtype=np.float32)
        self.action_high = np.asarray(action_high, dtype=np.float32)
        self.chunk_horizon = int(chunk_horizon)
        self.exec_steps = int(exec_steps)
        self.temporal_ensemble = bool(temporal_ensemble)
        self.exp_weight_k = float(exp_weight_k)
        self.ml_ops = ml_ops
        self.patch_size = int(patch_size) if patch_size is not None else None
        self.keep_on_gpu = bool(keep_on_gpu)

        self._chunker: ActionChunkingWrapper | None = None
        if self.chunk_horizon > 1:
            if self.action_dim is None:
                raise ValueError("action_dim must be specified when chunk_horizon > 1")
            self._chunker = ActionChunkingWrapper(
                self._predict_raw,
                chunk_horizon=self.chunk_horizon,
                action_dim=self.action_dim,
                exec_steps=self.exec_steps,
                temporal_ensemble=self.temporal_ensemble,
                exp_weight_k=self.exp_weight_k,
                action_low=self.action_low,
                action_high=self.action_high,
                keep_on_gpu=self.keep_on_gpu,
            )

    def _preprocess_instructions(self, obs: dict[str, Any], B: int) -> tuple[list[str], Any | None]:
        raw_instr = obs.get("instruction", None)
        if raw_instr is None:
            instructions = [self.default_instruction] * B
        elif isinstance(raw_instr, str):
            instructions = [raw_instr] * B
        else:
            instructions = [str(x) for x in raw_instr]
            if len(instructions) == 1 and B > 1:
                instructions = instructions * B
        tokens = self.tokenizer(instructions) if self.tokenizer is not None else None
        return instructions, tokens

    def _preprocess_torch(self, obs: dict[str, Any], raw_rgb: Any) -> dict[str, Any]:
        import torch  # type: ignore[import-not-found]
        from .torch_bridge import gpu_preprocess_rgbd

        if raw_rgb.ndim == 5:
            rgb_cam = raw_rgb[:, self.camera_index : self.camera_index + 1]
        elif raw_rgb.ndim == 4:
            rgb_cam = raw_rgb.unsqueeze(1)
        elif raw_rgb.ndim == 3:
            rgb_cam = raw_rgb.unsqueeze(0).unsqueeze(0)
        else:
            raise ValueError(f"Unsupported rgb tensor shape {tuple(raw_rgb.shape)}")
        B = int(rgb_cam.shape[0])
        dev = rgb_cam.device

        dep_cam: Any | None = None
        if self.include_depth and "depth" in obs and obs["depth"] is not None:
            raw_dep = obs["depth"]
            dep_t = raw_dep if _is_torch_tensor(raw_dep) else torch.as_tensor(raw_dep, device=dev)
            if dep_t.device != dev:
                dep_t = dep_t.to(dev, non_blocking=True)
            if dep_t.ndim == 4:
                dep_cam = dep_t[:, self.camera_index : self.camera_index + 1]
            elif dep_t.ndim == 3:
                dep_cam = dep_t.unsqueeze(1)
            elif dep_t.ndim == 2:
                dep_cam = dep_t.unsqueeze(0).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported depth tensor shape {tuple(dep_t.shape)}")

        patch_tokens: Any | None = None
        fused_fn = getattr(self.ml_ops, "fused_rgbd_patch_norm", None) if self.ml_ops is not None else None
        if fused_fn is not None and self.patch_size is not None:
            rgb_hwc = rgb_cam[:, 0]
            dep_hw = dep_cam[:, 0] if dep_cam is not None else None
            ns_arr = np.array(
                [
                    self._image_mean_tuple[0],
                    self._image_mean_tuple[1],
                    self._image_mean_tuple[2],
                    1.0 / self._image_std_tuple[0],
                    1.0 / self._image_std_tuple[1],
                    1.0 / self._image_std_tuple[2],
                ],
                dtype=np.float32,
            )
            ns_arg: Any = torch.as_tensor(ns_arr, device=dev, dtype=torch.float32) if rgb_hwc.is_cuda else ns_arr
            if rgb_hwc.is_cuda:
                if rgb_hwc.dtype == torch.uint8:
                    rgb_arg = rgb_hwc
                elif rgb_hwc.is_floating_point():
                    scale = 255.0 if float(rgb_hwc.max().item()) <= 1.5 else 1.0
                    rgb_arg = (rgb_hwc * scale).clamp(0.0, 255.0).to(torch.uint8)
                else:
                    rgb_arg = rgb_hwc.to(torch.uint8)
            else:
                rgb_arg = _to_numpy(rgb_hwc, dtype=np.uint8)
            dep_arg: Any = (
                (dep_hw.to(torch.float32) if dep_hw.is_cuda else _to_numpy(dep_hw, dtype=np.float32))
                if dep_hw is not None
                else None
            )
            pt_raw = fused_fn(
                rgb_arg,
                dep_arg,
                norm_stats=ns_arg,
                patch_size=self.patch_size,
            )
            patch_tokens = pt_raw if _is_torch_tensor(pt_raw) else torch.as_tensor(pt_raw, device=dev, dtype=torch.float32)

        out_5d = gpu_preprocess_rgbd(
            rgb_cam,
            dep_cam,
            out_hw=self.image_size,
            dtype=torch.float32,
            imagenet_norm=True,
            image_mean=self._image_mean_tuple,
            image_std=self._image_std_tuple,
            depth_scale=self.depth_scale if dep_cam is not None else None,
        )
        # [B, 1, 3 or 4, H, W] -> [B, 3 or 4, H, W]
        out_4d = out_5d[:, 0]
        if self.channel_first:
            img_tensor = out_4d[:, :3]
            depth_tensor = out_4d[:, 3:4] if dep_cam is not None else None
            rgbd_tensor = out_4d if dep_cam is not None else None
        else:
            out_nhwc = out_4d.permute(0, 2, 3, 1).contiguous()
            img_tensor = out_nhwc[..., :3]
            depth_tensor = out_nhwc[..., 3:4] if dep_cam is not None else None
            rgbd_tensor = out_nhwc if dep_cam is not None else None

        instructions, tokens = self._preprocess_instructions(obs, B)
        raw_prop = obs.get("proprio", None)
        if raw_prop is None:
            proprio = None
        elif _is_torch_tensor(raw_prop):
            proprio = raw_prop.to(device=dev, dtype=torch.float32, non_blocking=True)
        else:
            proprio = _to_numpy(raw_prop, dtype=np.float32)

        payload: dict[str, Any] = {
            "image": img_tensor,
            "instruction": instructions,
            "proprio": proprio,
        }
        if depth_tensor is not None:
            payload["depth"] = depth_tensor
            payload["rgbd"] = rgbd_tensor
        if tokens is not None:
            payload["tokens"] = tokens
        if patch_tokens is not None:
            payload["patch_tokens"] = patch_tokens
        return payload

    def preprocess(self, obs: dict[str, Any]) -> dict[str, Any]:
        raw_rgb = obs.get("rgb", None)
        if raw_rgb is not None and _is_torch_tensor(raw_rgb):
            return self._preprocess_torch(obs, raw_rgb)

        rgb_raw = _select_camera_rgb(obs, self.camera_index)
        B = int(rgb_raw.shape[0])
        img = rgb_raw.astype(np.float32)
        if rgb_raw.dtype == np.uint8 or float(np.max(img)) > 1.5:
            img = img / 255.0
        if self.image_size is not None:
            img = _resize_images_bilinear(img, self.image_size[0], self.image_size[1])
        img_norm = (img - self.image_mean) / self.image_std

        depth_out: np.ndarray | None = None
        if self.include_depth:
            dep = _select_camera_depth(obs, self.camera_index)
            if dep is not None:
                dep4 = dep[..., None] * self.depth_scale
                if self.image_size is not None:
                    dep4 = _resize_images_bilinear(dep4, self.image_size[0], self.image_size[1])
                depth_out = dep4

        if self.channel_first:
            img_tensor = np.transpose(img_norm, (0, 3, 1, 2)).copy()
            if depth_out is not None:
                depth_tensor = np.transpose(depth_out, (0, 3, 1, 2)).copy()
            else:
                depth_tensor = None
        else:
            img_tensor = img_norm
            depth_tensor = depth_out

        instructions, tokens = self._preprocess_instructions(obs, B)
        proprio = _to_numpy(obs["proprio"], dtype=np.float32) if "proprio" in obs and obs["proprio"] is not None else None

        payload: dict[str, Any] = {
            "image": img_tensor,
            "instruction": instructions,
            "proprio": proprio,
        }
        if depth_tensor is not None:
            payload["depth"] = depth_tensor
            axis = 1 if self.channel_first else -1
            payload["rgbd"] = np.concatenate([img_tensor, depth_tensor], axis=axis)
        if tokens is not None:
            payload["tokens"] = tokens
        return payload

    def _predict_raw(self, obs: dict[str, Any]) -> Any:
        payload = self.preprocess(obs)
        raw_pred = self.model_fn(payload)
        if self.keep_on_gpu and _is_torch_tensor(raw_pred):
            import torch  # type: ignore[import-not-found]

            pred_t = raw_pred.to(torch.float32)
            dev = pred_t.device
            norm = self.action_normalizer
            if norm.mode == "mean_std":
                m = torch.as_tensor(norm.mean, device=dev, dtype=torch.float32)
                s = torch.as_tensor(norm.std, device=dev, dtype=torch.float32)
                pred_t = pred_t * s + m
            elif norm.mode == "quantile":
                q01 = torch.as_tensor(norm.q01, device=dev, dtype=torch.float32)
                q99 = torch.as_tensor(norm.q99, device=dev, dtype=torch.float32)
                pred_t = 0.5 * (pred_t + 1.0) * (q99 - q01) + q01
            lo = torch.as_tensor(self.action_low, device=dev, dtype=torch.float32)
            hi = torch.as_tensor(self.action_high, device=dev, dtype=torch.float32)
            return torch.clamp(pred_t, lo, hi)
        pred = _to_numpy(raw_pred, dtype=np.float32)
        pred = self.action_normalizer.unnormalize(pred)
        return np.clip(pred, self.action_low, self.action_high).astype(np.float32, copy=False)

    def reset(self, batch_size: int, env_mask: np.ndarray | None = None) -> None:
        if self._chunker is not None:
            self._chunker.reset(batch_size, env_mask=env_mask)
        if hasattr(self.model_fn, "reset") and callable(self.model_fn.reset):
            self.model_fn.reset(batch_size, env_mask=env_mask)

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        if self._chunker is not None:
            return self._chunker.act(obs)
        out = self._predict_raw(obs)
        if out.ndim == 3 and out.shape[1] == 1:
            out = out[:, 0, :]
        return out


# ---------------------------------------------------------------------------
# 4. Hierarchical VLM Scene-Graph Planner Adapter
# ---------------------------------------------------------------------------

def parse_vlm_subgoal(raw_response: Any, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    """Parse structured JSON subgoal / waypoint response from a VLM with robust fallback."""
    default = dict(fallback) if fallback is not None else {"subgoal": "hold", "waypoint": [0.0, 0.0, 0.0]}
    if isinstance(raw_response, dict):
        merged = dict(default)
        merged.update(raw_response)
        merged["_parsed_ok"] = True
        return merged

    if not isinstance(raw_response, str):
        out = dict(default)
        out["_parsed_ok"] = False
        return out

    text = raw_response.strip()
    # Try direct JSON, then fenced ```json ... ``` block, then outermost {...}
    candidates = [text]
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        candidates.insert(0, fence.group(1))
    brace_l = text.find("{")
    brace_r = text.rfind("}")
    if brace_l != -1 and brace_r > brace_l:
        candidates.append(text[brace_l : brace_r + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                merged = dict(default)
                merged.update(obj)
                merged["_parsed_ok"] = True
                return merged
        except Exception:
            continue

    out = dict(default)
    out["_parsed_ok"] = False
    out["_raw_response"] = text
    return out


def _camera_to_16(camera: Any) -> np.ndarray:
    """Normalize `CameraSpec`, dict, or 16-float packed array into float32 `[16]`."""
    if hasattr(camera, "to_array") and callable(camera.to_array):
        return np.asarray(camera.to_array(), dtype=np.float32).reshape((16,))
    if isinstance(camera, dict):
        arr = np.empty((16,), dtype=np.float32)
        arr[0:3] = np.asarray(camera["pos"], dtype=np.float32).reshape((3,))
        arr[3:6] = np.asarray(camera["right"], dtype=np.float32).reshape((3,))
        arr[6:9] = np.asarray(camera["up"], dtype=np.float32).reshape((3,))
        arr[9:12] = np.asarray(camera["fwd"], dtype=np.float32).reshape((3,))
        arr[12] = float(camera["fx"])
        arr[13] = float(camera["fy"])
        arr[14] = float(camera["cx"])
        arr[15] = float(camera["cy"])
        return arr
    arr = _to_numpy(camera, dtype=np.float32).reshape((-1,))
    if arr.size < 16:
        raise ValueError(f"Camera array must contain at least 16 floats, got shape {arr.shape}")
    return arr[:16]


def _box_iou_2d(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix1, iy1 = max(min(ax1, ax2), min(bx1, bx2)), max(min(ay1, ay2), min(by1, by2))
    ix2, iy2 = min(max(ax1, ax2), max(bx1, bx2)), min(max(ay1, ay2), max(by1, by2))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = abs(ax2 - ax1) * abs(ay2 - ay1)
    area_b = abs(bx2 - bx1) * abs(by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-12 else 0.0


def _decode_gpu_seg_stats_3d(
    seg_stats_3d: tuple[np.ndarray, np.ndarray] | dict[str, np.ndarray],
    image_wh: tuple[int, int] | None = None,
    id_to_label: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Decode GPU `[max_seg_ids, 6]` `(bbox_u32, moments_f32)` tables into 3D object dicts."""
    if isinstance(seg_stats_3d, dict):
        bbox_u32 = _to_numpy(seg_stats_3d["bbox_u32"], dtype=np.uint32)
        moments_f32 = _to_numpy(seg_stats_3d["moments_f32"], dtype=np.float32)
    else:
        bbox_u32 = _to_numpy(seg_stats_3d[0], dtype=np.uint32)
        moments_f32 = _to_numpy(seg_stats_3d[1], dtype=np.float32)
    if bbox_u32.ndim == 4:
        bbox_u32 = bbox_u32[0, 0]
        moments_f32 = moments_f32[0, 0]
    elif bbox_u32.ndim == 3:
        bbox_u32 = bbox_u32[0]
        moments_f32 = moments_f32[0]
    counts = bbox_u32[:, 0]
    active_ids = np.nonzero(counts > 0)[0]
    if active_ids.size == 0:
        return []
    W = float(image_wh[0]) if image_wh is not None else float(max(1, int(np.max(bbox_u32[active_ids, 3])) + 1))
    H = float(image_wh[1]) if image_wh is not None else float(max(1, int(np.max(bbox_u32[active_ids, 4])) + 1))
    objs: list[dict[str, Any]] = []
    for sid_i in active_ids:
        sid = int(sid_i)
        cnt = float(counts[sid])
        x0, y0, x1, y1 = int(bbox_u32[sid, 1]), int(bbox_u32[sid, 2]), int(bbox_u32[sid, 3]), int(bbox_u32[sid, 4])
        m = moments_f32[sid]
        mean_d = float(m[2]) / cnt
        c3d = [float(m[3]) / cnt, float(m[4]) / cnt, float(m[5]) / cnt]
        lbl = id_to_label.get(sid, f"object_{sid}") if id_to_label is not None else f"object_{sid}"
        objs.append(
            {
                "seg_id": sid,
                "label": lbl,
                "bbox_xyxy": [x0 / W, y0 / H, (x1 + 1.0) / W, (y1 + 1.0) / H],
                "centroid_3d": c3d,
                "mean_depth_m": mean_d,
                "pixel_area": int(cnt),
            }
        )
    return objs


def lift_2d_grounding_to_3d_waypoints(
    grounding: Any,
    *,
    camera: Any | None = None,
    depth_hw: np.ndarray | None = None,
    seg_hw: np.ndarray | None = None,
    bboxes_3d: Sequence[dict[str, Any]] | None = None,
    seg_stats_3d: tuple[np.ndarray, np.ndarray] | dict[str, np.ndarray] | None = None,
    id_to_label: dict[int, str] | None = None,
    image_wh: tuple[int, int] | None = None,
    z_offset: float = 0.0,
    min_depth: float = 1e-3,
    max_depth: float = 100.0,
    reduction: Literal["mean", "median"] = "mean",
) -> list[dict[str, Any]]:
    """Lift VLM 2D grounded boxes into metric 3D world-frame robot waypoints.

    Fast path: consumes precomputed GPU 3D object centroids (`bboxes_3d` or raw
    `seg_stats_3d = (bbox_u32, moments_f32)` from `ChronoRendererGPU.extract_bboxes_3d`)
    in `O(G_det * G_3d)` with zero pixel loops.
    Fallback: vectorized pinhole ray unprojection (`p_w = cam_pos + depth * d_unit`)
    over `depth_hw` matching `ChronoProofs.Render2Sim2Real.pinholeUnproject3D_ray_exact`.
    """
    if isinstance(grounding, dict) and "objects" in grounding:
        det_list = list(grounding["objects"])
    elif isinstance(grounding, (list, tuple)):
        det_list = list(grounding)
    elif isinstance(grounding, dict) and any(k in grounding for k in ("bbox_xyxy", "bbox", "bbox_2d")):
        det_list = [grounding]
    else:
        det_list = []

    if not det_list:
        return []

    dep_arr = _to_numpy(depth_hw, dtype=np.float32) if depth_hw is not None else None
    seg_arr = _to_numpy(seg_hw, dtype=np.int32) if seg_hw is not None else None
    if image_wh is None and dep_arr is not None and dep_arr.ndim == 2:
        image_wh = (int(dep_arr.shape[1]), int(dep_arr.shape[0]))
    elif image_wh is None and seg_arr is not None and seg_arr.ndim == 2:
        image_wh = (int(seg_arr.shape[1]), int(seg_arr.shape[0]))

    # Assemble 3D stats catalog if provided (GPU 3D bbox/centroid fast path)
    stats_catalog: list[dict[str, Any]] = []
    if bboxes_3d is not None:
        if isinstance(bboxes_3d, dict) and "bbox_u32" in bboxes_3d and "moments_f32" in bboxes_3d:
            stats_catalog.extend(_decode_gpu_seg_stats_3d(bboxes_3d, image_wh=image_wh, id_to_label=id_to_label))
        else:
            cand_3d: Any = bboxes_3d
            # Seamlessly unwrap [B][C][objs] or [C][objs] from ChronoRendererGPU.extract_bboxes_3d(...)
            for _ in range(2):
                if isinstance(cand_3d, (list, tuple)) and cand_3d and isinstance(cand_3d[0], (list, tuple)):
                    cand_3d = cand_3d[0]
            if isinstance(cand_3d, (list, tuple)):
                stats_catalog.extend(list(cand_3d))
    if seg_stats_3d is not None:
        stats_catalog.extend(_decode_gpu_seg_stats_3d(seg_stats_3d, image_wh=image_wh, id_to_label=id_to_label))

    norm_cat: list[tuple[str, list[float], list[float], dict[str, Any]]] = []
    for obj in stats_catalog:
        c3d = obj.get("centroid_3d", obj.get("centroid_world", obj.get("pos_3d", None)))
        box = obj.get("bbox_xyxy", obj.get("bbox", None))
        if c3d is None or box is None:
            continue
        lbl_norm = _NON_ALNUM_RE.sub(" ", str(obj.get("label", "")).lower()).strip()
        norm_cat.append((lbl_norm, [float(v) for v in box[:4]], [float(v) for v in c3d[:3]], obj))

    cam16 = _camera_to_16(camera) if camera is not None else None
    waypoints: list[dict[str, Any]] = []

    for det in det_list:
        raw_box = det.get("bbox_xyxy", det.get("bbox", det.get("bbox_2d", None)))
        if raw_box is None or len(raw_box) < 4:
            continue
        box = [float(v) for v in raw_box[:4]]
        if max(abs(v) for v in box) > 1.05:
            scale_x = 1000.0 if max(abs(v) for v in box) <= 1005.0 else float(image_wh[0] if image_wh else 1000.0)
            scale_y = 1000.0 if max(abs(v) for v in box) <= 1005.0 else float(image_wh[1] if image_wh else 1000.0)
            box = [
                max(0.0, min(1.0, box[0] / scale_x)),
                max(0.0, min(1.0, box[1] / scale_y)),
                max(0.0, min(1.0, box[2] / scale_x)),
                max(0.0, min(1.0, box[3] / scale_y)),
            ]
        lbl = str(det.get("label", "object"))
        lbl_norm = _NON_ALNUM_RE.sub(" ", lbl.lower()).strip()

        # 1. Try O(G) match against GPU 3D object stats first
        if norm_cat:
            best_score = -1.0
            best_match: tuple[str, list[float], list[float], dict[str, Any]] | None = None
            best_iou = 0.0
            for cand in norm_cat:
                c_lbl, c_box, _, _ = cand
                iou = _box_iou_2d(box, c_box)
                lbl_bonus = 0.5 if (lbl_norm and c_lbl and (lbl_norm == c_lbl or lbl_norm in c_lbl or c_lbl in lbl_norm)) else 0.0
                sc = iou + lbl_bonus
                if sc > best_score and (iou > 0.05 or lbl_bonus > 0.0):
                    best_score = sc
                    best_match = cand
                    best_iou = iou
            if best_match is not None:
                c3d = best_match[2]
                wp = [c3d[0], c3d[1], c3d[2] + float(z_offset)]
                waypoints.append(
                    {
                        "label": lbl,
                        "bbox_xyxy": box,
                        "waypoint_3d": wp,
                        "centroid_3d": list(c3d),
                        "depth_m": float(best_match[3].get("mean_depth_m", best_match[3].get("median_depth_m", float("nan")))),
                        "seg_id": best_match[3].get("seg_id", None),
                        "match_iou": best_iou,
                        "source": "gpu_3d_stats",
                    }
                )
                continue

        # 2. Vectorized pinhole depth unprojection fallback
        if dep_arr is not None and cam16 is not None:
            H, W = int(dep_arr.shape[0]), int(dep_arr.shape[1])
            x0 = max(0, min(W - 1, int(math.floor(min(box[0], box[2]) * W))))
            x1 = max(x0 + 1, min(W, int(math.ceil(max(box[0], box[2]) * W))))
            y0 = max(0, min(H - 1, int(math.floor(min(box[1], box[3]) * H))))
            y1 = max(y0 + 1, min(H, int(math.ceil(max(box[1], box[3]) * H))))
            d_patch = dep_arr[y0:y1, x0:x1]
            valid = np.isfinite(d_patch) & (d_patch >= float(min_depth)) & (d_patch <= float(max_depth))
            if seg_arr is not None:
                fg = seg_arr[y0:y1, x0:x1] > 0
                if np.any(valid & fg):
                    valid = valid & fg
            ys_rel, xs_rel = np.nonzero(valid)
            if xs_rel.size > 0:
                u = (xs_rel + x0).astype(np.float64) + 0.5
                v = (ys_rel + y0).astype(np.float64) + 0.5
                d_vals = d_patch[ys_rel, xs_rel].astype(np.float64)
                c_pos = cam16[0:3].astype(np.float64)
                c_right = cam16[3:6].astype(np.float64)
                c_up = cam16[6:9].astype(np.float64)
                c_fwd = cam16[9:12].astype(np.float64)
                fx, fy, cx, cy = float(cam16[12]), float(cam16[13]), float(cam16[14]), float(cam16[15])
                dx_s = (u - cx) / fx
                dy_s = (v - cy) / fy
                rd = c_fwd[None, :] + dx_s[:, None] * c_right[None, :] - dy_s[:, None] * c_up[None, :]
                rd = rd / np.maximum(np.linalg.norm(rd, axis=-1, keepdims=True), 1e-8)
                pts_w = c_pos[None, :] + d_vals[:, None] * rd
                if reduction == "median":
                    c3d_v = np.median(pts_w, axis=0)
                    d_stat = float(np.median(d_vals))
                else:
                    c3d_v = np.mean(pts_w, axis=0)
                    d_stat = float(np.mean(d_vals))
                c3d = [float(c3d_v[0]), float(c3d_v[1]), float(c3d_v[2])]
                waypoints.append(
                    {
                        "label": lbl,
                        "bbox_xyxy": box,
                        "waypoint_3d": [c3d[0], c3d[1], c3d[2] + float(z_offset)],
                        "centroid_3d": c3d,
                        "depth_m": d_stat,
                        "pixel_count": int(xs_rel.size),
                        "source": "depth_unprojection",
                    }
                )
    return waypoints


class VLMPlannerAdapter:
    """Hierarchical VLM planner querying a VLM every `replan_interval` steps with RGB + scene graph."""

    def __init__(
        self,
        vlm_fn: Callable[[np.ndarray, dict[str, Any] | None, str, np.ndarray | None], Any] | Any,
        low_level_policy: ChronoPolicy | Callable[[dict[str, Any]], Any],
        *,
        id_to_label: dict[int, str] | None = None,
        replan_interval: int = 10,
        camera_index: int = 0,
        default_subgoal: dict[str, Any] | None = None,
        include_scene_graph: bool = True,
        vlm_batch_fn: Callable[[list[np.ndarray], list[dict[str, Any] | None], list[str], list[np.ndarray | None]], Sequence[Any]] | None = None,
        camera: Any | None = None,
    ) -> None:
        if replan_interval < 1:
            raise ValueError(f"replan_interval must be >= 1, got {replan_interval}")
        self.vlm_fn = vlm_fn
        self.vlm_batch_fn = vlm_batch_fn
        self.low_level_policy = low_level_policy
        self.id_to_label = dict(id_to_label) if id_to_label is not None else None
        self.replan_interval = int(replan_interval)
        self.camera_index = int(camera_index)
        self.camera = camera
        self.default_subgoal = (
            dict(default_subgoal) if default_subgoal is not None else {"subgoal": "hold", "waypoint": [0.0, 0.0, 0.0]}
        )
        self.include_scene_graph = bool(include_scene_graph)

        self._B: int = 0
        self._step_counts: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.last_plans: list[dict[str, Any]] = []
        self.last_scene_graphs: list[dict[str, Any] | None] = []
        self.replan_count: int = 0

    def reset(self, batch_size: int, env_mask: np.ndarray | None = None) -> None:
        B = int(batch_size)
        if env_mask is None or B != self._B:
            self._B = B
            self._step_counts = np.zeros((B,), dtype=np.int64)
            self.last_plans = [dict(self.default_subgoal) for _ in range(B)]
            self.last_scene_graphs = [None for _ in range(B)]
        else:
            mask = np.asarray(env_mask, dtype=bool).reshape((B,))
            for b in np.nonzero(mask)[0]:
                bi = int(b)
                self._step_counts[bi] = 0
                self.last_plans[bi] = dict(self.default_subgoal)
                self.last_scene_graphs[bi] = None

        if hasattr(self.low_level_policy, "reset") and callable(self.low_level_policy.reset):
            self.low_level_policy.reset(B, env_mask=env_mask)

    def lift_2d_grounding_to_3d_waypoints(
        self,
        grounding: Any,
        *,
        camera: Any | None = None,
        depth_hw: np.ndarray | None = None,
        seg_hw: np.ndarray | None = None,
        bboxes_3d: Sequence[dict[str, Any]] | None = None,
        seg_stats_3d: tuple[np.ndarray, np.ndarray] | dict[str, np.ndarray] | None = None,
        z_offset: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Lift 2D VLM detections into metric 3D world waypoints using GPU 3D stats or pinhole depth."""
        return lift_2d_grounding_to_3d_waypoints(
            grounding,
            camera=camera if camera is not None else self.camera,
            depth_hw=depth_hw,
            seg_hw=seg_hw,
            bboxes_3d=bboxes_3d,
            seg_stats_3d=seg_stats_3d,
            id_to_label=self.id_to_label,
            z_offset=z_offset,
        )

    def query_batch(
        self,
        rgb_list: list[np.ndarray],
        sg_list: list[dict[str, Any] | None],
        instr_list: list[str],
        prop_list: list[np.ndarray | None],
    ) -> list[Any]:
        """Dispatch a batched VLM query via `vlm_batch_fn`, `vlm_fn.query_batch`, or per-item `vlm_fn`."""
        if self.vlm_batch_fn is not None:
            return list(self.vlm_batch_fn(rgb_list, sg_list, instr_list, prop_list))
        qb = getattr(self.vlm_fn, "query_batch", None)
        if callable(qb):
            prompts = [
                f"{instr}\nScene graph: {json.dumps(sg)}" if sg is not None else instr
                for instr, sg in zip(instr_list, sg_list)
            ]
            return list(qb(rgb_list, prompts))
        return [
            self.vlm_fn(rgb_b, sg_b, instr_b, prop_b)
            for rgb_b, sg_b, instr_b, prop_b in zip(rgb_list, sg_list, instr_list, prop_list)
        ]

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        B = _extract_batch_size(obs)
        if B != self._B:
            self.reset(B)

        replan_envs = np.nonzero((self._step_counts % self.replan_interval) == 0)[0]
        if replan_envs.size > 0:
            rgb = _select_camera_rgb(obs, self.camera_index)
            seg = obs.get("seg", None)
            depth = obs.get("depth", None)
            bboxes_3d_obs = obs.get("bboxes_3d", None)
            proprio = (
                _to_numpy(obs["proprio"], dtype=np.float32)
                if "proprio" in obs and obs["proprio"] is not None
                else None
            )
            raw_instr = obs.get("instruction", ["complete the task"] * B)
            if isinstance(raw_instr, str):
                instructions = [raw_instr] * B
            else:
                instructions = [str(x) for x in raw_instr]

            seg_arr = _to_numpy(seg, dtype=np.int32) if (self.include_scene_graph and seg is not None) else None
            dep_arr = _to_numpy(depth, dtype=np.float32) if (self.include_scene_graph and depth is not None) else None

            rgb_batch: list[np.ndarray] = []
            sg_batch: list[dict[str, Any] | None] = []
            instr_batch: list[str] = []
            prop_batch: list[np.ndarray | None] = []

            for b_i in replan_envs:
                b = int(b_i)
                sg: dict[str, Any] | None = None
                if self.include_scene_graph:
                    if isinstance(bboxes_3d_obs, dict) and "bbox_u32" in bboxes_3d_obs and "moments_f32" in bboxes_3d_obs:
                        bb_raw = _to_numpy(bboxes_3d_obs["bbox_u32"], dtype=np.uint32)
                        mm_raw = _to_numpy(bboxes_3d_obs["moments_f32"], dtype=np.float32)
                        bb_bc = (
                            bb_raw[b, self.camera_index]
                            if bb_raw.ndim == 4
                            else (bb_raw[b] if bb_raw.ndim == 3 else bb_raw)
                        )
                        mm_bc = (
                            mm_raw[b, self.camera_index]
                            if mm_raw.ndim == 4
                            else (mm_raw[b] if mm_raw.ndim == 3 else mm_raw)
                        )
                        img_wh = (int(rgb.shape[2]), int(rgb.shape[1])) if rgb.ndim >= 3 else None
                        objs_b = _decode_gpu_seg_stats_3d((bb_bc, mm_bc), image_wh=img_wh, id_to_label=self.id_to_label)
                        sg = {"objects": objs_b, "relations": []}
                    elif bboxes_3d_obs is not None and b < len(bboxes_3d_obs):
                        item_b = bboxes_3d_obs[b]
                        if isinstance(item_b, (list, tuple)) and item_b and isinstance(item_b[0], (list, tuple)):
                            objs_b = list(item_b[self.camera_index]) if self.camera_index < len(item_b) else []
                        else:
                            objs_b = list(item_b)
                        sg = {"objects": objs_b, "relations": []}
                    elif seg_arr is not None and dep_arr is not None:
                        seg_bc = seg_arr[b, self.camera_index] if seg_arr.ndim == 4 else seg_arr[b]
                        dep_bc = dep_arr[b, self.camera_index] if dep_arr.ndim == 4 else dep_arr[b]
                        sg = build_scene_graph_json(seg_bc, dep_bc, self.id_to_label)
                self.last_scene_graphs[b] = sg
                rgb_batch.append(rgb[b])
                sg_batch.append(sg)
                instr_batch.append(instructions[b])
                prop_batch.append(proprio[b] if proprio is not None else None)

            raw_resps = self.query_batch(rgb_batch, sg_batch, instr_batch, prop_batch)
            for b_i, raw_resp in zip(replan_envs, raw_resps):
                b = int(b_i)
                self.last_plans[b] = parse_vlm_subgoal(raw_resp, fallback=self.last_plans[b])
                self.replan_count += 1

        self._step_counts += 1

        aug_obs = dict(obs)
        aug_obs["subgoal"] = list(self.last_plans)
        aug_obs["scene_graph"] = list(self.last_scene_graphs)

        if hasattr(self.low_level_policy, "act") and callable(self.low_level_policy.act):
            out = self.low_level_policy.act(aug_obs)
        else:
            out = self.low_level_policy(aug_obs)
        return _to_numpy(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# 5. Diffusion & Rectified-Flow Continuous Action-Chunk Policy Adapter
# ---------------------------------------------------------------------------

def cosine_alpha_bar_schedule(num_train_timesteps: int, s: float = 0.008) -> np.ndarray:
    """Nichol & Dhariwal (2021) cosine cumulative alpha_bar schedule in `(0, 1]`."""
    T = int(num_train_timesteps)
    steps = np.arange(T + 1, dtype=np.float64) / float(T)
    f = np.cos(((steps + s) / (1.0 + s)) * (0.5 * math.pi)) ** 2
    alpha_bar = f / f[0]
    # Drop t=0 boundary so index k in [0..T-1] corresponds to discrete step k+1
    return np.clip(alpha_bar[1:], 1e-5, 0.9999).astype(np.float64)


class DiffusionPolicyAdapter:
    """Continuous action-chunk denoiser supporting Rectified Flow and DDIM.

    Modes:
      - `mode="rectified_flow"`: integrates `dx/dt = v_theta(x, t, cond)` from Gaussian
        noise `x(0) ~ N(0, I)` at `t=0` to clean chunk `x(1)` at `t=1` using `euler` or
        2nd-order `heun` ODE integration.
      - `mode="ddim"`: reverse denoising over a cosine `alpha_bar` schedule using
        `prediction_type="epsilon"` (or `"sample"` / `"v_prediction"`), supporting both
        deterministic (`eta=0.0`) and stochastic (`eta > 0.0`) DDIM sampling.

    User-supplied `denoiser_fn(noisy_chunk, t, cond)` receives:
      - `noisy_chunk`: float32 `[B, H, A]`
      - `t`: float32 `[B]` in `[0, 1]` (for `rectified_flow`) or discrete/normalized timestep `[B]`
        (float32 in `[0, 1]` by default, or int64 indices in `[0, num_train_timesteps-1]` if
        `discrete_timestep_input=True` for `ddim`).
      - `cond`: output of `cond_fn(obs)` if provided, else `obs`.
    """

    def __init__(
        self,
        denoiser_fn: Callable[[np.ndarray, np.ndarray, Any], Any],
        chunk_horizon: int,
        action_dim: int,
        *,
        mode: Literal["rectified_flow", "ddim"] = "rectified_flow",
        n_steps: int = 10,
        solver: Literal["euler", "heun"] = "euler",
        num_train_timesteps: int = 100,
        ddim_eta: float = 0.0,
        prediction_type: Literal["epsilon", "sample", "v_prediction"] = "epsilon",
        discrete_timestep_input: bool = False,
        clip_sample_range: float | None = None,
        cond_fn: Callable[[dict[str, Any]], Any] | None = None,
        action_normalizer: ActionNormalizer | None = None,
        action_low: float | Sequence[float] | np.ndarray = -1.0,
        action_high: float | Sequence[float] | np.ndarray = 1.0,
        exec_steps: int = 1,
        temporal_ensemble: bool = True,
        exp_weight_k: float = 0.01,
        seed: int = 0,
    ) -> None:
        if mode not in ("rectified_flow", "ddim"):
            raise ValueError(f"mode must be 'rectified_flow' or 'ddim', got '{mode}'")
        if solver not in ("euler", "heun"):
            raise ValueError(f"solver must be 'euler' or 'heun', got '{solver}'")
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")

        self.denoiser_fn = denoiser_fn
        self.chunk_horizon = int(chunk_horizon)
        self.action_dim = int(action_dim)
        self.mode = mode
        self.n_steps = int(n_steps)
        self.solver = solver
        self.num_train_timesteps = int(num_train_timesteps)
        self.ddim_eta = float(ddim_eta)
        self.prediction_type = prediction_type
        self.discrete_timestep_input = bool(discrete_timestep_input)
        self.clip_sample_range = float(clip_sample_range) if clip_sample_range is not None else None
        self.cond_fn = cond_fn
        self.action_normalizer = action_normalizer if action_normalizer is not None else ActionNormalizer(mode="none")
        self.action_low = np.broadcast_to(np.asarray(action_low, dtype=np.float32), (self.action_dim,)).copy()
        self.action_high = np.broadcast_to(np.asarray(action_high, dtype=np.float32), (self.action_dim,)).copy()
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._alpha_bar = cosine_alpha_bar_schedule(self.num_train_timesteps)

        self._chunker = ActionChunkingWrapper(
            self.denoise_chunk,
            chunk_horizon=self.chunk_horizon,
            action_dim=self.action_dim,
            exec_steps=exec_steps,
            temporal_ensemble=temporal_ensemble,
            exp_weight_k=exp_weight_k,
            action_low=self.action_low,
            action_high=self.action_high,
        )

    def reset(self, batch_size: int, env_mask: np.ndarray | None = None) -> None:
        if env_mask is None:
            self._rng = np.random.default_rng(self.seed)
        self._chunker.reset(batch_size, env_mask=env_mask)

    def _denoise_rectified_flow(
        self, B: int, cond: Any, rng: np.random.Generator, init_noise: np.ndarray | None = None
    ) -> np.ndarray:
        x = (
            _to_numpy(init_noise, dtype=np.float32).copy()
            if init_noise is not None
            else rng.standard_normal((B, self.chunk_horizon, self.action_dim)).astype(np.float32)
        )
        dt = 1.0 / float(self.n_steps)
        for k in range(self.n_steps):
            t0 = k * dt
            t_vec = np.full((B,), t0, dtype=np.float32)
            v1 = _to_numpy(self.denoiser_fn(x, t_vec, cond), dtype=np.float32)
            if self.solver == "euler":
                x = x + dt * v1
            else:
                x_pred = x + dt * v1
                t1 = min(1.0, (k + 1) * dt)
                t_next = np.full((B,), t1, dtype=np.float32)
                v2 = _to_numpy(self.denoiser_fn(x_pred, t_next, cond), dtype=np.float32)
                x = x + (0.5 * dt) * (v1 + v2)
        return x

    def _denoise_ddim(
        self, B: int, cond: Any, rng: np.random.Generator, init_noise: np.ndarray | None = None
    ) -> np.ndarray:
        x = (
            _to_numpy(init_noise, dtype=np.float32).copy()
            if init_noise is not None
            else rng.standard_normal((B, self.chunk_horizon, self.action_dim)).astype(np.float32)
        )
        T = self.num_train_timesteps
        # Evenly spaced descending timestep indices in [0, T-1]
        if self.n_steps >= T:
            t_seq = np.arange(T - 1, -1, -1, dtype=np.int64)
        else:
            t_seq = np.round(np.linspace(T - 1, 0, self.n_steps)).astype(np.int64)
            t_seq = np.unique(t_seq)[::-1]

        for idx, t_i in enumerate(t_seq):
            t_int = int(t_i)
            t_prev = int(t_seq[idx + 1]) if idx + 1 < len(t_seq) else -1
            ab_t = float(self._alpha_bar[t_int])
            ab_prev = float(self._alpha_bar[t_prev]) if t_prev >= 0 else 1.0
            sqrt_ab_t = math.sqrt(ab_t)
            sqrt_one_minus_ab_t = math.sqrt(max(1e-12, 1.0 - ab_t))

            if self.discrete_timestep_input:
                t_in = np.full((B,), t_int, dtype=np.int64)
            else:
                t_in = np.full((B,), float(t_int + 1) / float(T), dtype=np.float32)

            pred = _to_numpy(self.denoiser_fn(x, t_in, cond), dtype=np.float32)
            if self.prediction_type == "epsilon":
                eps = pred
                x0_pred = (x - sqrt_one_minus_ab_t * eps) / sqrt_ab_t
            elif self.prediction_type == "sample":
                x0_pred = pred
                eps = (x - sqrt_ab_t * x0_pred) / sqrt_one_minus_ab_t
            elif self.prediction_type == "v_prediction":
                x0_pred = sqrt_ab_t * x - sqrt_one_minus_ab_t * pred
                eps = sqrt_ab_t * pred + sqrt_one_minus_ab_t * x
            else:
                raise ValueError(f"Unknown prediction_type '{self.prediction_type}'")

            if self.clip_sample_range is not None:
                x0_pred = np.clip(x0_pred, -self.clip_sample_range, self.clip_sample_range)

            if t_prev < 0:
                x = x0_pred.astype(np.float32, copy=False)
            else:
                sigma_sq = (
                    (self.ddim_eta ** 2)
                    * ((1.0 - ab_prev) / max(1e-12, 1.0 - ab_t))
                    * max(0.0, 1.0 - ab_t / max(1e-12, ab_prev))
                )
                sigma = math.sqrt(max(0.0, sigma_sq))
                dir_coeff = math.sqrt(max(0.0, 1.0 - ab_prev - sigma_sq))
                x = math.sqrt(ab_prev) * x0_pred + dir_coeff * eps
                if sigma > 0.0:
                    x = x + sigma * rng.standard_normal(x.shape).astype(np.float32)
                x = x.astype(np.float32, copy=False)
        return x

    def denoise_chunk(
        self,
        obs: dict[str, Any],
        *,
        rng: np.random.Generator | None = None,
        init_noise: np.ndarray | None = None,
    ) -> np.ndarray:
        """Generate a full denoised action chunk `[B, chunk_horizon, action_dim]`."""
        B = _extract_batch_size(obs)
        cond = self.cond_fn(obs) if self.cond_fn is not None else obs
        g = rng if rng is not None else self._rng
        if self.mode == "rectified_flow":
            chunk = self._denoise_rectified_flow(B, cond, g, init_noise=init_noise)
        else:
            chunk = self._denoise_ddim(B, cond, g, init_noise=init_noise)
        chunk = self.action_normalizer.unnormalize(chunk)
        return np.clip(chunk, self.action_low[None, None, :], self.action_high[None, None, :]).astype(np.float32)

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        return self._chunker.act(obs)


# ---------------------------------------------------------------------------
# 6. Vectorized Multimodal Sequence Replay Buffer (SAC / DreamerV3 / BC / VLA)
# ---------------------------------------------------------------------------

class ChronoReplayBuffer:
    """Multimodal sequence replay buffer for off-policy RL, World Models, and BC/VLA/Diffusion.

    Stores time-indexed ring buffers `[time_capacity, num_envs, ...]` so batched environment
    insertions are O(1) vectorized copies and sequence/chunk sampling never crosses environment
    boundaries (and respects episode `done` flags).
    """

    def __init__(
        self,
        capacity: int,
        *,
        proprio_dim: int,
        action_dim: int,
        num_envs: int = 1,
        rgb_shape: tuple[int, int, int, int] | None = None,
        depth_shape: tuple[int, int, int] | None = None,
    ) -> None:
        if capacity < 1 or num_envs < 1:
            raise ValueError("capacity and num_envs must be >= 1")
        self.num_envs = int(num_envs)
        self.time_capacity = max(1, int(capacity) // self.num_envs)
        self.capacity = self.time_capacity * self.num_envs
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.rgb_shape = tuple(int(x) for x in rgb_shape) if rgb_shape is not None else None
        self.depth_shape = tuple(int(x) for x in depth_shape) if depth_shape is not None else None

        self.proprio = np.zeros((self.time_capacity, self.num_envs, self.proprio_dim), dtype=np.float32)
        self.action = np.zeros((self.time_capacity, self.num_envs, self.action_dim), dtype=np.float32)
        self.reward = np.zeros((self.time_capacity, self.num_envs), dtype=np.float32)
        self.done = np.zeros((self.time_capacity, self.num_envs), dtype=bool)
        self.clean_streak_i32 = np.zeros((self.time_capacity, self.num_envs), dtype=np.int32)
        self.instruction_id = np.full((self.time_capacity, self.num_envs), -1, dtype=np.int32)
        self.rgb_u8: np.ndarray | None = (
            np.zeros((self.time_capacity, self.num_envs) + self.rgb_shape, dtype=np.uint8)
            if self.rgb_shape is not None
            else None
        )
        self.depth_f32: np.ndarray | None = (
            np.zeros((self.time_capacity, self.num_envs) + self.depth_shape, dtype=np.float32)
            if self.depth_shape is not None
            else None
        )

        self._instr_to_id: dict[str, int] = {}
        self.instructions: list[str] = []
        self._ptr: int = 0
        self._size_t: int = 0

    def __len__(self) -> int:
        return self._size_t * self.num_envs

    def register_instruction(self, text: str) -> int:
        key = str(text)
        if key not in self._instr_to_id:
            self._instr_to_id[key] = len(self.instructions)
            self.instructions.append(key)
        return self._instr_to_id[key]

    def _encode_instructions(self, instructions: str | Sequence[str] | np.ndarray | None) -> np.ndarray:
        if instructions is None:
            return np.full((self.num_envs,), -1, dtype=np.int32)
        if isinstance(instructions, np.ndarray):
            return np.broadcast_to(instructions.astype(np.int32), (self.num_envs,)).copy()
        if isinstance(instructions, str):
            idx = self.register_instruction(instructions)
            return np.full((self.num_envs,), idx, dtype=np.int32)
        ids = [self.register_instruction(str(s)) for s in instructions]
        if len(ids) == 1 and self.num_envs > 1:
            ids = ids * self.num_envs
        return np.asarray(ids, dtype=np.int32).reshape((self.num_envs,))

    def add_batch(
        self,
        proprio: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        *,
        rgb_u8: np.ndarray | None = None,
        depth_f32: np.ndarray | None = None,
        instructions: str | Sequence[str] | np.ndarray | None = None,
    ) -> None:
        t = self._ptr
        self.proprio[t] = _to_numpy(proprio, dtype=np.float32).reshape((self.num_envs, self.proprio_dim))
        self.action[t] = _to_numpy(action, dtype=np.float32).reshape((self.num_envs, self.action_dim))
        self.reward[t] = _to_numpy(reward, dtype=np.float32).reshape((self.num_envs,))
        done_b = _to_numpy(done, dtype=bool).reshape((self.num_envs,))
        self.done[t] = done_b
        not_done_i32 = (~done_b).astype(np.int32)
        if self._size_t == 0:
            self.clean_streak_i32[t] = not_done_i32
        else:
            prev_t = (t - 1) % self.time_capacity
            self.clean_streak_i32[t] = np.minimum(self.clean_streak_i32[prev_t] + 1, self.time_capacity) * not_done_i32
        self.instruction_id[t] = self._encode_instructions(instructions)

        if rgb_u8 is not None:
            rgb_arr = _to_numpy(rgb_u8, dtype=np.uint8)
            if self.rgb_u8 is None:
                self.rgb_shape = tuple(int(x) for x in rgb_arr.shape[1:])
                self.rgb_u8 = np.zeros((self.time_capacity, self.num_envs) + self.rgb_shape, dtype=np.uint8)
            self.rgb_u8[t] = rgb_arr

        if depth_f32 is not None:
            dep_arr = _to_numpy(depth_f32, dtype=np.float32)
            if self.depth_f32 is None:
                self.depth_shape = tuple(int(x) for x in dep_arr.shape[1:])
                self.depth_f32 = np.zeros((self.time_capacity, self.num_envs) + self.depth_shape, dtype=np.float32)
            self.depth_f32[t] = dep_arr

        self._ptr = (self._ptr + 1) % self.time_capacity
        self._size_t = min(self._size_t + 1, self.time_capacity)

    def add(
        self,
        proprio: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        *,
        rgb_u8: np.ndarray | None = None,
        depth_f32: np.ndarray | None = None,
        instruction: str | None = None,
    ) -> None:
        if self.num_envs != 1:
            raise ValueError(f"Use add_batch() when num_envs={self.num_envs} > 1")
        self.add_batch(
            np.asarray(proprio, dtype=np.float32)[None, :],
            np.asarray(action, dtype=np.float32)[None, :],
            np.asarray([reward], dtype=np.float32),
            np.asarray([done], dtype=bool),
            rgb_u8=np.asarray(rgb_u8, dtype=np.uint8)[None, ...] if rgb_u8 is not None else None,
            depth_f32=np.asarray(depth_f32, dtype=np.float32)[None, ...] if depth_f32 is not None else None,
            instructions=[instruction] if instruction is not None else None,
        )

    def _oldest_t(self) -> int:
        return self._ptr if self._size_t == self.time_capacity else 0

    def sample(self, batch_size: int, rng: np.random.Generator | int | None = None) -> dict[str, np.ndarray]:
        """Sample random single transitions `(s_t, a_t, r_t, done_t, s_{t+1})`."""
        if self._size_t < 2:
            raise RuntimeError("Need at least 2 stored timesteps to sample transitions with next_proprio")
        g = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        oldest = self._oldest_t()
        rel_t = g.integers(0, self._size_t - 1, size=int(batch_size))
        t_idx = (oldest + rel_t) % self.time_capacity
        t_next = (t_idx + 1) % self.time_capacity
        b_idx = g.integers(0, self.num_envs, size=int(batch_size))

        batch: dict[str, np.ndarray] = {
            "proprio": self.proprio[t_idx, b_idx].copy(),
            "next_proprio": self.proprio[t_next, b_idx].copy(),
            "action": self.action[t_idx, b_idx].copy(),
            "reward": self.reward[t_idx, b_idx].copy(),
            "done": self.done[t_idx, b_idx].copy(),
            "instruction_id": self.instruction_id[t_idx, b_idx].copy(),
        }
        if self.rgb_u8 is not None:
            batch["rgb_u8"] = self.rgb_u8[t_idx, b_idx].copy()
            batch["next_rgb_u8"] = self.rgb_u8[t_next, b_idx].copy()
        if self.depth_f32 is not None:
            batch["depth_f32"] = self.depth_f32[t_idx, b_idx].copy()
            batch["next_depth_f32"] = self.depth_f32[t_next, b_idx].copy()
        return batch

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator | int | None = None,
        *,
        respect_done: bool = True,
    ) -> dict[str, np.ndarray]:
        """Sample contiguous temporal sequences `[batch_size, seq_len, ...]` within single envs."""
        L = int(seq_len)
        if L < 1:
            raise ValueError(f"seq_len must be >= 1, got {L}")
        if self._size_t < L:
            raise RuntimeError(f"Buffer has only {self._size_t} timesteps, need seq_len={L}")
        g = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        oldest = self._oldest_t()
        max_start = self._size_t - L + 1

        if respect_done and L > 1:
            req_streak = L - 1
            end_base = oldest + (L - 2)
            N = int(batch_size)
            # O(N) vectorized rejection over O(1)-maintained clean_streak_i32 (independent of T and L).
            n_trials = 16
            prop_s = g.integers(0, max_start, size=(N, n_trials))
            prop_b = g.integers(0, self.num_envs, size=(N, n_trials))
            prop_end = (end_base + prop_s) % self.time_capacity
            ok = self.clean_streak_i32[prop_end, prop_b] >= req_streak
            if bool(np.all(np.any(ok, axis=1))):
                first_r = np.argmax(ok, axis=1)
                row_idx = np.arange(N, dtype=np.int64)
                rel_starts = prop_s[row_idx, first_r].astype(np.int64, copy=False)
                b_idx = prop_b[row_idx, first_r].astype(np.int64, copy=False)
            else:
                # Sparse valid-density fallback: O(T*B) vectorized streak check (zero Python loops, zero L factor).
                t_ends = (end_base + np.arange(max_start, dtype=np.int64)) % self.time_capacity
                valid_flat = np.flatnonzero((self.clean_streak_i32[t_ends] >= req_streak).ravel())
                if valid_flat.size == 0:
                    raise RuntimeError(
                        f"No episode-clean sequences of length {L} available (set respect_done=False to allow crossing)"
                    )
                chosen_flat = valid_flat[g.integers(0, valid_flat.size, size=N)]
                rel_starts = (chosen_flat // self.num_envs).astype(np.int64, copy=False)
                b_idx = (chosen_flat % self.num_envs).astype(np.int64, copy=False)
        else:
            rel_starts = g.integers(0, max_start, size=int(batch_size))
            b_idx = g.integers(0, self.num_envs, size=int(batch_size))

        offsets = np.arange(L, dtype=np.int64)[None, :]  # [1, L]
        t_mat = (oldest + rel_starts[:, None] + offsets) % self.time_capacity  # [N, L]
        b_mat = np.broadcast_to(b_idx[:, None], t_mat.shape)

        batch: dict[str, np.ndarray] = {
            "proprio": self.proprio[t_mat, b_mat].copy(),
            "action": self.action[t_mat, b_mat].copy(),
            "reward": self.reward[t_mat, b_mat].copy(),
            "done": self.done[t_mat, b_mat].copy(),
            "instruction_id": self.instruction_id[t_mat, b_mat].copy(),
        }
        if self.rgb_u8 is not None:
            batch["rgb_u8"] = self.rgb_u8[t_mat, b_mat].copy()
        if self.depth_f32 is not None:
            batch["depth_f32"] = self.depth_f32[t_mat, b_mat].copy()
        return batch


# ---------------------------------------------------------------------------
# 7. HuggingFace LeRobot / RLDS-Compatible Episode Writer
# ---------------------------------------------------------------------------

class _StreamingFeatureStats:
    """O(1)-memory streaming Chan/Welford mean/std + bounded reservoir quantile tracker."""

    def __init__(self, dim: int, *, reservoir_size: int = 8192, seed: int = 0) -> None:
        self.dim = int(dim)
        self.reservoir_size = max(16, int(reservoir_size))
        self.count: int = 0
        self.mean = np.zeros((self.dim,), dtype=np.float64)
        self.m2 = np.zeros((self.dim,), dtype=np.float64)
        self.min_v = np.full((self.dim,), np.inf, dtype=np.float64)
        self.max_v = np.full((self.dim,), -np.inf, dtype=np.float64)
        self._reservoir = np.empty((self.reservoir_size, self.dim), dtype=np.float64)
        self._res_fill: int = 0
        self._rng = np.random.default_rng(int(seed))

    def update(self, batch: np.ndarray) -> None:
        arr = np.asarray(batch, dtype=np.float64).reshape((-1, self.dim))
        n_b = int(arr.shape[0])
        if n_b == 0:
            return
        # 1. Exact parallel Welford / Chan merge for mean, variance, min, max
        b_mean = np.mean(arr, axis=0)
        b_m2 = np.sum((arr - b_mean) ** 2, axis=0)
        b_min = np.min(arr, axis=0)
        b_max = np.max(arr, axis=0)
        prev_n = self.count
        if prev_n == 0:
            self.mean = b_mean
            self.m2 = b_m2
            self.min_v = b_min
            self.max_v = b_max
            self.count = n_b
        else:
            tot = prev_n + n_b
            delta = b_mean - self.mean
            self.mean = self.mean + delta * (float(n_b) / float(tot))
            self.m2 = self.m2 + b_m2 + (delta * delta) * (float(prev_n) * float(n_b) / float(tot))
            self.min_v = np.minimum(self.min_v, b_min)
            self.max_v = np.maximum(self.max_v, b_max)
            self.count = tot

        # 2. Vectorized Vitter Algorithm-R bounded reservoir for O(1)-memory quantiles
        rem_start = 0
        if self._res_fill < self.reservoir_size:
            take = min(self.reservoir_size - self._res_fill, n_b)
            self._reservoir[self._res_fill : self._res_fill + take] = arr[:take]
            self._res_fill += take
            rem_start = take
        if rem_start < n_b:
            n_rem = n_b - rem_start
            global_idx = np.arange(prev_n + rem_start, prev_n + n_b, dtype=np.int64)
            # Sample uniform int j in [0, global_idx] per item via float64 uniform
            slots = np.floor(self._rng.random(n_rem) * (global_idx + 1).astype(np.float64)).astype(np.int64)
            keep = slots < self.reservoir_size
            if np.any(keep):
                self._reservoir[slots[keep]] = arr[rem_start:][keep]

    def summary(self) -> dict[str, list[float]]:
        if self.count == 0:
            zeros = [0.0] * self.dim
            return {"mean": zeros, "std": zeros, "min": zeros, "max": zeros, "q01": zeros, "q99": zeros}
        std = np.sqrt(np.maximum(0.0, self.m2 / float(self.count)))
        res = self._reservoir[: self._res_fill]
        q01 = np.quantile(res, 0.01, axis=0)
        q99 = np.quantile(res, 0.99, axis=0)
        return {
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in std],
            "min": [float(v) for v in self.min_v],
            "max": [float(v) for v in self.max_v],
            "q01": [float(v) for v in q01],
            "q99": [float(v) for v in q99],
        }


class LeRobotEpisodeWriter:
    """Streams Chrono Render2Sim2Real episodes into LeRobot / RLDS-compatible layout.

    Directory structure:
      - `<root>/data/episode_000000.npz`, ...
      - `<root>/meta/info.json`
      - `<root>/meta/episodes.jsonl`
      - `<root>/meta/stats.json`
    """

    def __init__(
        self,
        root_dir: str | Path,
        *,
        fps: float = 20.0,
        robot_type: str = "chrono_robot",
        camera_names: Sequence[str] | None = None,
        overwrite: bool = False,
        stats_reservoir_size: int = 8192,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.data_dir = self.root_dir / "data"
        self.meta_dir = self.root_dir / "meta"
        self.fps = float(fps)
        self.robot_type = str(robot_type)
        self.camera_names = list(camera_names) if camera_names is not None else None
        self.stats_reservoir_size = int(stats_reservoir_size)

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self._episodes_jsonl = self.meta_dir / "episodes.jsonl"
        if overwrite and self._episodes_jsonl.exists():
            self._episodes_jsonl.unlink()

        self._ep_idx: int = 0
        self._total_frames: int = 0
        self._tasks: dict[str, int] = {}
        self._buf: dict[str, list[Any]] = self._new_buf()
        self._action_stats: _StreamingFeatureStats | None = None
        self._state_stats: _StreamingFeatureStats | None = None
        self._features_meta: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _new_buf() -> dict[str, list[Any]]:
        return {"rgb": [], "depth": [], "proprio": [], "action": [], "reward": [], "done": [], "task": []}

    def _task_id(self, task: str) -> int:
        if task not in self._tasks:
            self._tasks[task] = len(self._tasks)
        return self._tasks[task]

    def add_step(
        self,
        obs_single: dict[str, Any],
        action: np.ndarray,
        reward: float = 0.0,
        done: bool = False,
        *,
        task: str | None = None,
    ) -> None:
        if "rgb" in obs_single and obs_single["rgb"] is not None:
            rgb = _to_numpy(obs_single["rgb"], dtype=np.uint8)
            if rgb.ndim == 3:
                rgb = rgb[None, ...]  # [1, H, W, 3]
            self._buf["rgb"].append(rgb)
        if "depth" in obs_single and obs_single["depth"] is not None:
            dep = _to_numpy(obs_single["depth"], dtype=np.float32)
            if dep.ndim == 2:
                dep = dep[None, ...]  # [1, H, W]
            self._buf["depth"].append(dep)
        if "proprio" in obs_single and obs_single["proprio"] is not None:
            self._buf["proprio"].append(_to_numpy(obs_single["proprio"], dtype=np.float32).reshape((-1,)))
        self._buf["action"].append(_to_numpy(action, dtype=np.float32).reshape((-1,)))
        self._buf["reward"].append(float(reward))
        self._buf["done"].append(bool(done))
        t_str = task if task is not None else str(obs_single.get("instruction", "default_task"))
        self._buf["task"].append(t_str)

    def end_episode(self, *, task: str | None = None, success: bool | None = None) -> Path:
        n_steps = len(self._buf["action"])
        if n_steps == 0:
            raise RuntimeError("Cannot end an empty episode; call add_step() first")

        ep_idx = self._ep_idx
        ep_rel = f"data/episode_{ep_idx:06d}.npz"
        ep_path = self.root_dir / ep_rel

        actions = np.stack(self._buf["action"], axis=0).astype(np.float32)
        rewards = np.asarray(self._buf["reward"], dtype=np.float32)
        dones = np.asarray(self._buf["done"], dtype=bool)
        ep_task = task if task is not None else self._buf["task"][0]
        t_idx = self._task_id(ep_task)

        payload: dict[str, np.ndarray] = {
            "action": actions,
            "reward": rewards,
            "done": dones,
            "frame_index": np.arange(n_steps, dtype=np.int64),
            "episode_index": np.full((n_steps,), ep_idx, dtype=np.int64),
            "timestamp": np.arange(n_steps, dtype=np.float32) / np.float32(self.fps),
            "task_index": np.full((n_steps,), t_idx, dtype=np.int64),
        }
        if self._action_stats is None:
            self._action_stats = _StreamingFeatureStats(
                int(actions.shape[-1]), reservoir_size=self.stats_reservoir_size, seed=0
            )
        self._action_stats.update(actions)
        self._features_meta["action"] = {"dtype": "float32", "shape": [int(actions.shape[-1])]}

        if self._buf["proprio"]:
            states = np.stack(self._buf["proprio"], axis=0).astype(np.float32)
            payload["observation.state"] = states
            if self._state_stats is None:
                self._state_stats = _StreamingFeatureStats(
                    int(states.shape[-1]), reservoir_size=self.stats_reservoir_size, seed=1
                )
            self._state_stats.update(states)
            self._features_meta["observation.state"] = {"dtype": "float32", "shape": [int(states.shape[-1])]}

        if self._buf["rgb"]:
            rgb_all = np.stack(self._buf["rgb"], axis=0).astype(np.uint8)  # [T, C, H, W, 3]
            n_cams = rgb_all.shape[1]
            cam_names = self.camera_names or [f"cam_{c}" for c in range(n_cams)]
            for c in range(n_cams):
                key = f"observation.images.{cam_names[c]}"
                payload[key] = rgb_all[:, c]
                self._features_meta[key] = {"dtype": "uint8", "shape": list(rgb_all[:, c].shape[1:])}

        if self._buf["depth"]:
            dep_all = np.stack(self._buf["depth"], axis=0).astype(np.float32)  # [T, C, H, W]
            n_cams = dep_all.shape[1]
            cam_names = self.camera_names or [f"cam_{c}" for c in range(n_cams)]
            for c in range(n_cams):
                key = f"observation.depth.{cam_names[c]}"
                payload[key] = dep_all[:, c]
                self._features_meta[key] = {"dtype": "float32", "shape": list(dep_all[:, c].shape[1:])}

        np.savez_compressed(ep_path, **payload)

        ep_rec: dict[str, Any] = {
            "episode_index": ep_idx,
            "tasks": [ep_task],
            "length": n_steps,
            "total_reward": float(np.sum(rewards)),
            "file": ep_rel,
        }
        if success is not None:
            ep_rec["success"] = bool(success)
        with self._episodes_jsonl.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(ep_rec) + "\n")

        self._ep_idx += 1
        self._total_frames += n_steps
        self._buf = self._new_buf()
        return ep_path

    def write_episode(
        self,
        *,
        actions: np.ndarray,
        proprio: np.ndarray | None = None,
        rgb: np.ndarray | None = None,
        depth: np.ndarray | None = None,
        rewards: np.ndarray | None = None,
        dones: np.ndarray | None = None,
        task: str = "default_task",
        success: bool | None = None,
    ) -> Path:
        act = _to_numpy(actions, dtype=np.float32)
        T = int(act.shape[0])
        for t in range(T):
            obs_t: dict[str, Any] = {}
            if proprio is not None:
                obs_t["proprio"] = proprio[t]
            if rgb is not None:
                obs_t["rgb"] = rgb[t]
            if depth is not None:
                obs_t["depth"] = depth[t]
            r_t = float(rewards[t]) if rewards is not None else 0.0
            d_t = bool(dones[t]) if dones is not None else (t == T - 1)
            self.add_step(obs_t, act[t], reward=r_t, done=d_t, task=task)
        return self.end_episode(task=task, success=success)

    @staticmethod
    def _feature_stats(arrays: list[np.ndarray]) -> dict[str, list[float]]:
        cat = np.concatenate(arrays, axis=0).astype(np.float64)
        return {
            "mean": [float(v) for v in np.mean(cat, axis=0)],
            "std": [float(v) for v in np.std(cat, axis=0)],
            "min": [float(v) for v in np.min(cat, axis=0)],
            "max": [float(v) for v in np.max(cat, axis=0)],
            "q01": [float(v) for v in np.quantile(cat, 0.01, axis=0)],
            "q99": [float(v) for v in np.quantile(cat, 0.99, axis=0)],
        }

    def finalize(self) -> dict[str, Any]:
        info = {
            "codebase_version": "v2.0",
            "simulator": "Chrono V4 Render2Sim2Real",
            "robot_type": self.robot_type,
            "fps": self.fps,
            "total_episodes": self._ep_idx,
            "total_frames": self._total_frames,
            "total_tasks": len(self._tasks),
            "tasks": {str(v): k for k, v in self._tasks.items()},
            "data_path": "data/episode_{episode_index:06d}.npz",
            "features": self._features_meta,
        }
        (self.meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

        stats: dict[str, Any] = {}
        if self._action_stats is not None and self._action_stats.count > 0:
            stats["action"] = self._action_stats.summary()
        if self._state_stats is not None and self._state_stats.count > 0:
            stats["observation.state"] = self._state_stats.summary()
        (self.meta_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        return info

    def __enter__(self) -> LeRobotEpisodeWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._buf["action"]:
            self.end_episode()
        self.finalize()


# ---------------------------------------------------------------------------
# 8. Closed-Loop Batched Evaluation Harness
# ---------------------------------------------------------------------------

def eval_policy_batched(
    env: Any,
    policy: ChronoPolicy,
    n_steps: int,
    *,
    seed: int = 0,
    reset_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run closed-loop batched evaluation of any `ChronoPolicy` on a vectorized Chrono env."""
    rk = dict(reset_kwargs) if reset_kwargs is not None else {}
    res = env.reset(seed=seed, **rk)
    obs = res[0] if isinstance(res, tuple) else res
    B = int(getattr(env, "num_envs", _extract_batch_size(obs)))
    policy.reset(B)

    ep_ret = np.zeros((B,), dtype=np.float64)
    ep_len = np.zeros((B,), dtype=np.int64)
    completed_returns: list[float] = []
    completed_lengths: list[int] = []
    completed_successes: list[float] = []
    step_rewards: list[float] = []
    act_min = float("inf")
    act_max = float("-inf")

    t0 = time.perf_counter()
    for _ in range(int(n_steps)):
        actions = _to_numpy(policy.act(obs), dtype=np.float32)
        act_min = min(act_min, float(np.min(actions)))
        act_max = max(act_max, float(np.max(actions)))

        step_out = env.step(actions)
        if len(step_out) == 5:
            obs, rew, term, trunc, info = step_out
            done = np.asarray(term, dtype=bool) | np.asarray(trunc, dtype=bool)
        else:
            obs, rew, done, info = step_out
            done = np.asarray(done, dtype=bool)

        rew_arr = np.asarray(rew, dtype=np.float64).reshape((B,))
        done_arr = done.reshape((B,))
        step_rewards.append(float(np.mean(rew_arr)))
        ep_ret += rew_arr
        ep_len += 1

        if np.any(done_arr):
            done_ids = np.nonzero(done_arr)[0]
            succ_arr = info.get("success", None) if isinstance(info, dict) else None
            for b in done_ids:
                bi = int(b)
                completed_returns.append(float(ep_ret[bi]))
                completed_lengths.append(int(ep_len[bi]))
                if succ_arr is not None:
                    s_np = np.asarray(succ_arr)
                    completed_successes.append(float(s_np[bi]) if s_np.ndim > 0 else float(s_np))
            ep_ret[done_ids] = 0.0
            ep_len[done_ids] = 0
            policy.reset(B, env_mask=done_arr)

    wall_s = max(1e-9, time.perf_counter() - t0)
    if completed_returns:
        mean_ret = float(np.mean(completed_returns))
        std_ret = float(np.std(completed_returns))
        mean_len = float(np.mean(completed_lengths))
    else:
        mean_ret = float(np.mean(ep_ret))
        std_ret = float(np.std(ep_ret))
        mean_len = float(np.mean(ep_len))

    return {
        "num_envs": B,
        "n_steps": int(n_steps),
        "episodes_completed": len(completed_returns),
        "mean_episode_return": mean_ret,
        "std_episode_return": std_ret,
        "mean_episode_length": mean_len,
        "mean_step_reward": float(np.mean(step_rewards)) if step_rewards else 0.0,
        "success_rate": float(np.mean(completed_successes)) if completed_successes else None,
        "wall_time_s": wall_s,
        "env_steps_per_s": float(B * int(n_steps)) / wall_s,
        "action_min": act_min if math.isfinite(act_min) else 0.0,
        "action_max": act_max if math.isfinite(act_max) else 0.0,
    }


class DtInvariantSmoother:
    """Exact dt-invariant exponential smoother with optional physical velocity reachability clamping.

    Uses `alpha(dt) = 1.0 - exp(-dt / tau) = -expm1(-dt / tau)` (with exact limits
    `alpha = 1.0` when `tau == 0, dt > 0` and `alpha = 0.0` when `dt == 0`) so step responses
    are invariant to control frequency (`2x step(dt/2) == step(dt)` to machine precision).
    Optional per-channel `max_vel` enforces physical reachability `|y_new - y_prev| <= max_vel * dt`.

    Supports both NumPy arrays and zero-copy PyTorch tensors (`keep_on_gpu` safe), arbitrary
    `[D]` or `[B, D]` shapes, vectorized `O(1)` per-step ops, and partial `reset(env_mask=...)`.
    """

    def __init__(
        self,
        tau: float | Sequence[float] | np.ndarray,
        *,
        max_vel: float | Sequence[float] | np.ndarray | None = None,
        action_low: float | Sequence[float] | np.ndarray | None = None,
        action_high: float | Sequence[float] | np.ndarray | None = None,
    ) -> None:
        tau_arr = np.asarray(tau, dtype=np.float64)
        if np.any(~np.isfinite(tau_arr)) or np.any(tau_arr < 0.0):
            raise ValueError("tau must be finite and >= 0 elementwise")
        self.tau = tau_arr.copy()
        self._tau_zero = self.tau <= 0.0
        self._safe_tau = np.where(self._tau_zero, 1.0, self.tau)

        if max_vel is not None:
            mv = np.asarray(max_vel, dtype=np.float64)
            if np.any(~np.isfinite(mv)) or np.any(mv < 0.0):
                raise ValueError("max_vel must be finite and >= 0 elementwise")
            self.max_vel: np.ndarray | None = mv.copy()
        else:
            self.max_vel = None

        self.action_low: np.ndarray | None = (
            np.asarray(action_low, dtype=np.float64).copy() if action_low is not None else None
        )
        self.action_high: np.ndarray | None = (
            np.asarray(action_high, dtype=np.float64).copy() if action_high is not None else None
        )
        if self.action_low is not None and self.action_high is not None:
            if np.any(self.action_low > self.action_high):
                raise ValueError("action_low must be <= action_high elementwise")

        # NumPy state (float64 internal state for exact multi-rate dt-invariance)
        self._state_np: np.ndarray | None = None
        self._init_np: np.ndarray | None = None
        # PyTorch GPU/CPU state (lazily allocated on device when step() receives a torch.Tensor)
        self._state_t: Any = None
        self._init_t: Any = None
        self._t_cache_dev: Any = None
        self._t_tau: Any = None
        self._t_tau_zero: Any = None
        self._t_safe_tau: Any = None
        self._t_max_vel: Any = None
        self._t_lo: Any = None
        self._t_hi: Any = None

    def alpha(self, dt: float | Sequence[float] | np.ndarray) -> np.ndarray:
        """Compute exact `alpha(dt) = 1 - exp(-dt / tau)` as float64 array."""
        dt_arr = np.asarray(dt, dtype=np.float64)
        if np.any(~np.isfinite(dt_arr)) or np.any(dt_arr < 0.0):
            raise ValueError("dt must be finite and >= 0")
        dt_b = dt_arr[:, None] if (dt_arr.ndim == 1 and self.tau.ndim >= 1) else dt_arr
        raw = -np.expm1(-dt_b / self._safe_tau)
        return np.where(dt_b <= 0.0, 0.0, np.where(self._tau_zero, 1.0, raw))

    def _ensure_torch_consts(self, device: Any, torch_mod: Any) -> Any:
        acc_dtype = torch_mod.float32 if device.type == "mps" else torch_mod.float64
        if self._t_cache_dev != device or self._t_tau is None:
            self._t_cache_dev = device
            self._t_tau = torch_mod.as_tensor(self.tau, device=device, dtype=acc_dtype)
            self._t_tau_zero = torch_mod.as_tensor(self._tau_zero, device=device, dtype=torch_mod.bool)
            self._t_safe_tau = torch_mod.as_tensor(self._safe_tau, device=device, dtype=acc_dtype)
            self._t_max_vel = (
                torch_mod.as_tensor(self.max_vel, device=device, dtype=acc_dtype)
                if self.max_vel is not None
                else None
            )
            self._t_lo = (
                torch_mod.as_tensor(self.action_low, device=device, dtype=acc_dtype)
                if self.action_low is not None
                else None
            )
            self._t_hi = (
                torch_mod.as_tensor(self.action_high, device=device, dtype=acc_dtype)
                if self.action_high is not None
                else None
            )
        return acc_dtype

    def _clamp_np(self, y: np.ndarray) -> np.ndarray:
        if self.action_low is not None:
            y = np.maximum(y, self.action_low)
        if self.action_high is not None:
            y = np.minimum(y, self.action_high)
        return y

    def _clamp_torch(self, y: Any, torch_mod: Any) -> Any:
        if self._t_lo is not None:
            y = torch_mod.maximum(y, self._t_lo)
        if self._t_hi is not None:
            y = torch_mod.minimum(y, self._t_hi)
        return y

    def reset(
        self,
        batch_size: int | None = None,
        env_mask: Any | None = None,
        *,
        init_state: Any | None = None,
    ) -> None:
        """Reset all environments or a boolean `env_mask` subset, with optional `init_state`."""
        if env_mask is None:
            self._state_np = None
            self._init_np = None
            self._state_t = None
            self._init_t = None
            if init_state is not None:
                if _is_torch_tensor(init_state):
                    import torch  # type: ignore[import-not-found]

                    acc_dt = self._ensure_torch_consts(init_state.device, torch)
                    st = self._clamp_torch(init_state.detach().to(dtype=acc_dt).clone(), torch)
                    self._state_t = st
                    b_shape = (int(st.shape[0]),) if st.ndim >= 2 else (1,)
                    self._init_t = torch.ones(b_shape, device=st.device, dtype=torch.bool)
                else:
                    st_np = self._clamp_np(np.asarray(init_state, dtype=np.float64).copy())
                    self._state_np = st_np
                    b_shape = (int(st_np.shape[0]),) if st_np.ndim >= 2 else (1,)
                    self._init_np = np.ones(b_shape, dtype=bool)
            return

        # Partial masked reset across batch axis 0
        if self._state_np is not None:
            mask_np = np.asarray(env_mask, dtype=bool).reshape((self._state_np.shape[0],))
            if init_state is not None:
                st_in = self._clamp_np(np.asarray(init_state, dtype=np.float64))
                self._state_np[mask_np] = st_in[mask_np] if st_in.shape == self._state_np.shape else st_in
                if self._init_np is not None:
                    self._init_np[mask_np] = True
            elif self._init_np is not None:
                self._init_np[mask_np] = False

        if self._state_t is not None:
            import torch  # type: ignore[import-not-found]

            dev = self._state_t.device
            m_t = env_mask if _is_torch_tensor(env_mask) else torch.as_tensor(env_mask, dtype=torch.bool, device=dev)
            m_t = m_t.to(device=dev, dtype=torch.bool, non_blocking=True).reshape((self._state_t.shape[0],))
            if init_state is not None:
                acc_dt = self._ensure_torch_consts(dev, torch)
                st_in_t = init_state if _is_torch_tensor(init_state) else torch.as_tensor(init_state, device=dev)
                st_in_t = self._clamp_torch(st_in_t.detach().to(device=dev, dtype=acc_dt), torch)
                m_view = m_t.view((m_t.shape[0],) + (1,) * (self._state_t.ndim - 1))
                self._state_t = torch.where(m_view, st_in_t, self._state_t)
                if self._init_t is not None:
                    self._init_t = self._init_t | m_t
            elif self._init_t is not None:
                self._init_t = self._init_t & (~m_t)

    def _step_torch(self, x: Any, dt: Any) -> Any:
        import torch  # type: ignore[import-not-found]

        dev = x.device
        orig_dtype = x.dtype
        acc_dt = self._ensure_torch_consts(dev, torch)
        x_acc = x.to(dtype=acc_dt)

        if _is_torch_tensor(dt):
            dt_t = dt.to(device=dev, dtype=acc_dt, non_blocking=True)
            if dt_t.ndim == 1 and x_acc.ndim >= 2:
                dt_t = dt_t.view((dt_t.shape[0],) + (1,) * (x_acc.ndim - 1))
        else:
            dt_np = np.asarray(dt, dtype=np.float64)
            if np.any(~np.isfinite(dt_np)) or np.any(dt_np < 0.0):
                raise ValueError("dt must be finite and >= 0")
            if dt_np.ndim == 1 and x_acc.ndim >= 2:
                dt_np = dt_np.reshape((dt_np.shape[0],) + (1,) * (x_acc.ndim - 1))
            dt_t = torch.as_tensor(dt_np, device=dev, dtype=acc_dt)

        alpha = torch.where(
            dt_t <= 0.0,
            torch.zeros((), device=dev, dtype=acc_dt),
            torch.where(self._t_tau_zero, torch.ones((), device=dev, dtype=acc_dt), -torch.expm1(-dt_t / self._t_safe_tau)),
        )

        x_clamped = self._clamp_torch(x_acc, torch)
        if self._state_t is None or self._state_t.shape != x_acc.shape or self._state_t.device != dev:
            self._state_t = x_clamped.detach()
            b_shape = (int(x_acc.shape[0]),) if x_acc.ndim >= 2 else (1,)
            self._init_t = torch.ones(b_shape, device=dev, dtype=torch.bool)
            return x_clamped.to(dtype=orig_dtype)

        y_prev = self._state_t
        delta = alpha * (x_acc - y_prev)
        if self._t_max_vel is not None:
            max_d = self._t_max_vel * dt_t
            delta = torch.clamp(delta, -max_d, max_d)
        y_smooth = self._clamp_torch(y_prev + delta, torch)

        if self._init_t is not None and x_acc.ndim >= 2:
            init_view = self._init_t.view((self._init_t.shape[0],) + (1,) * (x_acc.ndim - 1))
            y_new = torch.where(init_view, y_smooth, x_clamped)
            self._init_t = torch.ones_like(self._init_t)
        elif self._init_t is not None and not bool(self._init_t.all()):
            y_new = x_clamped
            self._init_t = torch.ones_like(self._init_t)
        else:
            y_new = y_smooth

        self._state_t = y_new.detach()
        return y_new.to(dtype=orig_dtype)

    def step(self, x: Any, dt: float | Sequence[float] | np.ndarray | Any) -> Any:
        """Advance smoother by `dt` seconds toward target `x` (`[D]` or `[B, D]`)."""
        if _is_torch_tensor(x):
            return self._step_torch(x, dt)

        x_in = np.asarray(x)
        out_dtype = x_in.dtype if np.issubdtype(x_in.dtype, np.floating) else np.float32
        x_f64 = x_in.astype(np.float64, copy=False)

        dt_arr = np.asarray(dt, dtype=np.float64)
        if np.any(~np.isfinite(dt_arr)) or np.any(dt_arr < 0.0):
            raise ValueError("dt must be finite and >= 0")
        dt_b = dt_arr.reshape((dt_arr.shape[0],) + (1,) * (x_f64.ndim - 1)) if (dt_arr.ndim == 1 and x_f64.ndim >= 2) else dt_arr

        raw_a = -np.expm1(-dt_b / self._safe_tau)
        alpha = np.where(dt_b <= 0.0, 0.0, np.where(self._tau_zero, 1.0, raw_a))

        x_clamped = self._clamp_np(x_f64)
        if self._state_np is None or self._state_np.shape != x_f64.shape:
            self._state_np = x_clamped.copy()
            b_shape = (int(x_f64.shape[0]),) if x_f64.ndim >= 2 else (1,)
            self._init_np = np.ones(b_shape, dtype=bool)
            return self._state_np.astype(out_dtype, copy=False)

        y_prev = self._state_np
        delta = alpha * (x_f64 - y_prev)
        if self.max_vel is not None:
            max_d = self.max_vel * dt_b
            delta = np.clip(delta, -max_d, max_d)
        y_smooth = self._clamp_np(y_prev + delta)

        if self._init_np is not None and not bool(np.all(self._init_np)):
            if x_f64.ndim >= 2:
                init_view = self._init_np.reshape((self._init_np.shape[0],) + (1,) * (x_f64.ndim - 1))
                y_new = np.where(init_view, y_smooth, x_clamped)
            else:
                y_new = x_clamped.copy()
            self._init_np.fill(True)
        else:
            y_new = y_smooth

        self._state_np = y_new
        return y_new.astype(out_dtype, copy=False)

    def __call__(self, x: Any, dt: float | Sequence[float] | np.ndarray | Any) -> Any:
        return self.step(x, dt)


__all__ = [
    "ActionChunkingWrapper",
    "ActionNormalizer",
    "ChronoPolicy",
    "ChronoReplayBuffer",
    "DiffusionPolicyAdapter",
    "DtInvariantSmoother",
    "LeRobotEpisodeWriter",
    "SimpleInstructionTokenizer",
    "VLAAdapter",
    "VLMPlannerAdapter",
    "cosine_alpha_bar_schedule",
    "eval_policy_batched",
    "lift_2d_grounding_to_3d_waypoints",
    "parse_vlm_subgoal",
]
