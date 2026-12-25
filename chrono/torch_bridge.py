"""Chrono V4.1 — Zero-Copy GPU Bridge, VRAM Replay Buffer & Policy Acceleration.

Zero hard PyTorch import at module load time: pure-NumPy users can import `chrono`
and `chrono.torch_bridge` without PyTorch installed. PyTorch is lazily imported only
when bridge functions or GPU buffers are invoked.

Key components:
  - `cuda_ptr_to_torch`: true zero-copy CUDA/HIP tensor view via `__cuda_array_interface__`
  - `renderer_to_torch_views`: zero-copy `{"rgb_u8", "depth_f32", "seg_i32", "rgb_f32"}` views
  - `physics_to_torch_views`: zero-copy physics state views from `ChronoPhysics.get_device_ptrs()`
  - `gpu_preprocess_rgbd`: fused GPU `F.interpolate` + normalize + optional color/cutout DR
  - `ChronoGPUReplayBuffer`: 100% VRAM-resident multimodal ring buffer with sub-ms sequence sampling
  - `CompiledPolicyAccelerator`: BF16/FP16 AMP + optional `torch.compile` + CUDA Graph capture/replay
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Lazy PyTorch Loader & `__cuda_array_interface__` Zero-Copy Views
# ---------------------------------------------------------------------------

def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for chrono.torch_bridge GPU tensor interop. "
            "Install PyTorch (`pip install torch`) to use zero-copy CUDA views and acceleration."
        ) from exc
    return torch


def _is_torch_tensor(x: Any) -> bool:
    cls_mod = type(x).__module__
    return cls_mod.startswith("torch") and hasattr(x, "data_ptr") and hasattr(x, "shape")


def _resolve_cai_dtype(dtype: Any, torch_mod: Any) -> tuple[str, Any | None]:
    """Map torch/numpy/string dtype to `(cai_typestr, optional_post_view_torch_dtype)`."""
    if isinstance(dtype, str):
        key = dtype.strip().lower().replace("torch.", "").replace("np.", "")
    elif isinstance(dtype, np.dtype):
        key = dtype.name
    elif hasattr(dtype, "__name__") and not str(dtype).startswith("torch."):
        key = str(dtype.__name__).lower()
    else:
        key = str(dtype).replace("torch.", "").lower()

    aliases = {
        "uint8": ("|u1", None),
        "byte": ("|u1", None),
        "int8": ("|i1", None),
        "uint16": ("<u2", None),
        "int16": ("<i2", None),
        "int32": ("<i4", None),
        "int": ("<i4", None),
        "int64": ("<i8", None),
        "long": ("<i8", None),
        "float16": ("<f2", None),
        "half": ("<f2", None),
        "float32": ("<f4", None),
        "float": ("<f4", None),
        "float64": ("<f8", None),
        "double": ("<f8", None),
        "bool": ("|b1", None),
        "bfloat16": ("<i2", torch_mod.bfloat16),
    }
    if key not in aliases:
        raise ValueError(f"Unsupported CUDA array interface dtype: {dtype!r}")
    return aliases[key]


class _CudaArrayView:
    """Minimal zero-copy `__cuda_array_interface__` v3 descriptor over a raw device pointer."""

    def __init__(
        self,
        ptr: int,
        shape: Sequence[int],
        typestr: str,
        *,
        strides: Sequence[int] | None = None,
        read_only: bool = False,
    ) -> None:
        if int(ptr) == 0:
            raise ValueError("Cannot create CUDA tensor view over a null (0) device pointer")
        self.__cuda_array_interface__: dict[str, Any] = {
            "shape": tuple(int(s) for s in shape),
            "typestr": str(typestr),
            "data": (int(ptr), bool(read_only)),
            "version": 3,
            "strides": tuple(int(s) for s in strides) if strides is not None else None,
        }


def cuda_ptr_to_torch(
    ptr: int,
    shape: tuple[int, ...] | Sequence[int],
    dtype: Any = "float32",
    device: Any = None,
    *,
    strides: Sequence[int] | None = None,
    read_only: bool = False,
) -> Any:
    """Create a TRUE zero-copy PyTorch CUDA tensor view over a raw Chrono GPU pointer.

    Uses `__cuda_array_interface__` (`torch.as_tensor(_CudaArrayView(...), device=...)`)
    with ZERO D2H/H2D copy. The returned tensor shares the exact underlying device address
    (`tensor.data_ptr() == ptr`) and remains valid while the owning Chrono object is alive.
    """
    torch = _require_torch()
    if int(ptr) == 0:
        raise ValueError("Device pointer is null (0); cannot wrap as PyTorch CUDA tensor")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch CUDA/HIP backend is not available; zero-copy cuda_ptr_to_torch requires a CUDA/ROCm PyTorch build"
        )

    typestr, post_view_dtype = _resolve_cai_dtype(dtype, torch)
    view = _CudaArrayView(
        int(ptr),
        tuple(int(s) for s in shape),
        typestr,
        strides=strides,
        read_only=read_only,
    )
    target_device = device if device is not None else "cuda"
    tensor = torch.as_tensor(view, device=target_device)
    if post_view_dtype is not None:
        tensor = tensor.view(post_view_dtype)
    return tensor


def renderer_to_torch_views(
    renderer: Any,
    *,
    device: Any = None,
    allow_host_fallback: bool = False,
) -> dict[str, Any]:
    """Wrap `ChronoRendererGPU` buffers as zero-copy PyTorch CUDA tensors.

    Returns dict with keys:
      - `"rgb_u8"`: `uint8[B, C, H, W, 3]`
      - `"depth_f32"`: `float32[B, C, H, W]`
      - `"seg_i32"`: `int32[B, C, H, W]`
      - `"rgb_f32"`: `float32[B, C, H, W, 3]`
    """
    torch = _require_torch()
    B = int(renderer.B)
    C = int(renderer.n_cams)
    H = int(renderer.height)
    W = int(renderer.width)
    backend = str(getattr(renderer, "backend_name", "cuda")).lower()

    if torch.cuda.is_available() and backend in ("cuda", "rocm", "hip"):
        ptrs = renderer.get_device_ptrs()
        return {
            "rgb_u8": cuda_ptr_to_torch(ptrs["rgb_u8"], (B, C, H, W, 3), torch.uint8, device=device),
            "depth_f32": cuda_ptr_to_torch(ptrs["depth_f32"], (B, C, H, W), torch.float32, device=device),
            "seg_i32": cuda_ptr_to_torch(ptrs["seg_i32"], (B, C, H, W), torch.int32, device=device),
            "rgb_f32": cuda_ptr_to_torch(ptrs["rgb_f32"], (B, C, H, W, 3), torch.float32, device=device),
        }

    if allow_host_fallback:
        dev = torch.device(device) if device is not None else torch.device("cpu")
        rgb_u8 = torch.from_numpy(renderer.read_rgb_u8()).to(dev)
        depth_f32 = torch.from_numpy(renderer.read_depth_f32()).to(dev)
        seg_i32 = torch.from_numpy(renderer.read_seg_i32()).to(dev)
        rgb_f32 = rgb_u8.to(torch.float32) / 255.0
        return {
            "rgb_u8": rgb_u8,
            "depth_f32": depth_f32,
            "seg_i32": seg_i32,
            "rgb_f32": rgb_f32,
        }

    raise RuntimeError(
        f"Zero-copy renderer_to_torch_views requires CUDA/HIP PyTorch (renderer backend={backend}, "
        f"torch.cuda.is_available()={torch.cuda.is_available()}). Pass allow_host_fallback=True for CPU staging."
    )


def physics_to_torch_views(
    sim: Any,
    *,
    device: Any = None,
) -> dict[str, Any]:
    """Wrap `ChronoPhysics` GPU state buffers as zero-copy PyTorch CUDA tensors.

    Returns SoA/AoSoA32 device views matching `hsim_get_device_ptrs` + `hsim_get_state_layout`:
      - `"qpos"`: `float32[nq, B]`
      - `"qvel"`: `float32[nv, B]`
      - `"xpos"`: `float32[w32_stride // 32, NB, 3, 32]`
      - `"xquat"`: `float32[w32_stride // 32, NB, 4, 32]`
      - `"ctrl"`: `float32[max(nu, 1), B]`
      - `"qfrc_act"`: `float32[max(nu, 1), B]`
    """
    torch = _require_torch()
    ptrs = sim.get_device_ptrs()
    layout = sim.get_state_layout()
    B = int(layout["B"])
    NB = int(layout["NB"])
    nq = int(layout["nq"])
    nv = int(layout["nv"])
    nu = max(1, int(layout["nu"]))
    w32_blocks = max(1, int(layout["w32_stride"]) // 32)

    views: dict[str, Any] = {}
    specs = {
        "qpos": (nq, B),
        "qvel": (nv, B),
        "xpos": (w32_blocks, NB, 3, 32),
        "xquat": (w32_blocks, NB, 4, 32),
        "ctrl": (nu, B),
        "qfrc_act": (nu, B),
    }
    for name, shape in specs.items():
        if ptrs.get(name, 0) != 0:
            views[name] = cuda_ptr_to_torch(ptrs[name], shape, torch.float32, device=device)
    return views


# ---------------------------------------------------------------------------
# Fused GPU RGB-D Preprocessing (`F.interpolate` + Normalize + Optional DR)
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_IMAGENET_STATS_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}


def _get_imagenet_stats(
    torch_mod: Any,
    device: Any,
    image_mean: Sequence[float] | None = None,
    image_std: Sequence[float] | None = None,
) -> tuple[Any, Any]:
    mean_tup = tuple(float(v) for v in image_mean) if image_mean is not None else _IMAGENET_MEAN
    std_tup = tuple(max(1e-6, float(v)) for v in image_std) if image_std is not None else _IMAGENET_STD
    key = (str(device), mean_tup, std_tup)
    cached = _IMAGENET_STATS_CACHE.get(key)
    if cached is None:
        mean = torch_mod.tensor(mean_tup, device=device, dtype=torch_mod.float32).view(1, 3, 1, 1)
        std = torch_mod.tensor(std_tup, device=device, dtype=torch_mod.float32).view(1, 3, 1, 1)
        cached = (mean, std)
        _IMAGENET_STATS_CACHE[key] = cached
    return cached


def _default_fast_dtype(torch_mod: Any, device: Any) -> Any:
    dev = torch_mod.device(device)
    if dev.type == "cuda":
        if hasattr(torch_mod.cuda, "is_bf16_supported") and torch_mod.cuda.is_bf16_supported():
            return torch_mod.bfloat16
        return torch_mod.float16
    return torch_mod.float32


def gpu_preprocess_rgbd(
    rgb_u8_tensor: Any,
    depth_f32_tensor: Any | None = None,
    out_hw: tuple[int, int] | None = (64, 64),
    depth_max: float = 4.0,
    dr_jitter: bool = False,
    *,
    dtype: Any | None = None,
    imagenet_norm: bool = True,
    image_mean: Sequence[float] | None = None,
    image_std: Sequence[float] | None = None,
    depth_scale: float | None = None,
) -> Any:
    """Fused GPU RGB-D preprocessing returning `[B, C, 4, H_out, W_out]` (or 3 ch if depth is None).

    Eliminates CPU NumPy resize/normalize staging:
      1. Converts `rgb_u8` (`[B, C, H, W, 3]` or `[B, H, W, 3]`) directly on GPU to `[B*C, 3, H, W]`
      2. Fused bilinear `F.interpolate` to `out_hw` (skipped if `out_hw is None` or matches `(H, W)`)
      3. Optional `dr_jitter=True`: vectorized on-device brightness/contrast/gain + cutout augmentation
      4. ImageNet/custom normalization + clamped normalized depth (or `depth * depth_scale`)
      5. Casts directly to `bfloat16` / `float16` (CUDA default) or `dtype`
    """
    torch = _require_torch()
    F = torch.nn.functional

    rgb = rgb_u8_tensor if _is_torch_tensor(rgb_u8_tensor) else torch.as_tensor(rgb_u8_tensor)
    if rgb.ndim == 4:
        # [B, H, W, 3] -> [B, 1, H, W, 3]
        rgb = rgb.unsqueeze(1)
    elif rgb.ndim != 5:
        raise ValueError(f"Expected rgb_u8_tensor with shape [B, C, H, W, 3] or [B, H, W, 3], got {tuple(rgb.shape)}")

    B, C, H, W, Ch = rgb.shape
    if Ch != 3:
        raise ValueError(f"Expected last RGB channel dim=3, got {Ch}")

    dev = rgb.device
    out_h, out_w = (int(out_hw[0]), int(out_hw[1])) if out_hw is not None else (int(H), int(W))
    target_dtype = dtype if dtype is not None else _default_fast_dtype(torch, dev)

    # [B, C, H, W, 3] -> [B*C, 3, H, W] float32 in [0, 1]
    x_rgb = rgb.reshape(B * C, H, W, 3).permute(0, 3, 1, 2).contiguous().to(torch.float32)
    if rgb.dtype == torch.uint8:
        x_rgb.mul_(1.0 / 255.0)
    else:
        # Handle float tensors already in [0, 255] vs [0, 1] cleanly without host sync for uint8
        x_rgb = torch.where(x_rgb > 1.5, x_rgb * (1.0 / 255.0), x_rgb)

    if (H, W) != (out_h, out_w):
        x_rgb = F.interpolate(x_rgb, size=(out_h, out_w), mode="bilinear", align_corners=False)

    if dr_jitter:
        N = B * C
        # Vectorized brightness + contrast + per-channel gain jitter on GPU
        gain = 1.0 + (torch.rand((N, 3, 1, 1), device=dev, dtype=torch.float32) - 0.5) * 0.25
        bias = (torch.rand((N, 1, 1, 1), device=dev, dtype=torch.float32) - 0.5) * 0.12
        x_rgb = torch.clamp(x_rgb * gain + bias, 0.0, 1.0)

        # Vectorized random rectangular cutout mask (1 patch per image, zero CPU sync)
        cut_h = max(1, out_h // 6)
        cut_w = max(1, out_w // 6)
        y0 = torch.randint(0, max(1, out_h - cut_h + 1), (N, 1, 1), device=dev)
        x0 = torch.randint(0, max(1, out_w - cut_w + 1), (N, 1, 1), device=dev)
        yy = torch.arange(out_h, device=dev).view(1, out_h, 1)
        xx = torch.arange(out_w, device=dev).view(1, 1, out_w)
        cut_mask = (yy >= y0) & (yy < (y0 + cut_h)) & (xx >= x0) & (xx < (x0 + cut_w))
        x_rgb = x_rgb.masked_fill(cut_mask.unsqueeze(1), 0.0)

    if imagenet_norm:
        mean, std = _get_imagenet_stats(torch, dev, image_mean=image_mean, image_std=image_std)
        x_rgb = (x_rgb - mean) / std

    if depth_f32_tensor is not None:
        dep = depth_f32_tensor if _is_torch_tensor(depth_f32_tensor) else torch.as_tensor(depth_f32_tensor, device=dev)
        if dep.device != dev:
            dep = dep.to(dev, non_blocking=True)
        if dep.ndim == 3:
            dep = dep.unsqueeze(1)
        elif dep.ndim != 4:
            raise ValueError(
                f"Expected depth_f32_tensor with shape [B, C, H, W] or [B, H, W], got {tuple(dep.shape)}"
            )
        x_dep = dep.reshape(B * C, 1, dep.shape[-2], dep.shape[-1]).to(torch.float32)
        if depth_scale is not None:
            x_dep = x_dep * float(depth_scale)
            if (x_dep.shape[-2], x_dep.shape[-1]) != (out_h, out_w):
                x_dep = F.interpolate(x_dep, size=(out_h, out_w), mode="bilinear", align_corners=False)
        else:
            if (x_dep.shape[-2], x_dep.shape[-1]) != (out_h, out_w):
                x_dep = F.interpolate(x_dep, size=(out_h, out_w), mode="bilinear", align_corners=False)
            inv_dmax = 1.0 / max(1e-6, float(depth_max))
            x_dep = torch.clamp(torch.nan_to_num(x_dep, nan=float(depth_max), posinf=float(depth_max), neginf=0.0), 0.0, float(depth_max)) * inv_dmax
        x_out = torch.cat([x_rgb, x_dep], dim=1)
        out_ch = 4
    else:
        x_out = x_rgb
        out_ch = 3

    return x_out.to(target_dtype).reshape(B, C, out_ch, out_h, out_w)


# ---------------------------------------------------------------------------
# 100% GPU-VRAM Resident Multimodal Ring Replay Buffer
# ---------------------------------------------------------------------------

class ChronoGPUReplayBuffer:
    """100% GPU-VRAM resident ring buffer for high-throughput off-policy RL, World Models & VLA.

    Stores time-indexed ring tensors `[time_capacity, num_envs, ...]`:
      - `rgb_u8`: `uint8` (optional)
      - `depth_f32`: `float32` (optional)
      - `proprio_f16`: `float16` (or `bfloat16`)
      - `action_f16`: `float16` (or `bfloat16`)
      - `reward_f32`: `float32`
      - `done_u8`: `uint8`

    Zero CPU staging on `add_batch(...)`, `sample(...)`, and `sample_sequences(...)`.
    """

    def __init__(
        self,
        capacity: int,
        *,
        proprio_dim: int,
        action_dim: int,
        num_envs: int = 1,
        rgb_shape: tuple[int, ...] | None = None,
        depth_shape: tuple[int, ...] | None = None,
        device: Any | None = None,
        state_dtype: str | Any = "float16",
    ) -> None:
        torch = _require_torch()
        if capacity < 1 or num_envs < 1:
            raise ValueError("capacity and num_envs must be >= 1")
        self._torch = torch
        self.num_envs = int(num_envs)
        self.time_capacity = max(1, int(capacity) // self.num_envs)
        self.capacity = self.time_capacity * self.num_envs
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.rgb_shape = tuple(int(x) for x in rgb_shape) if rgb_shape is not None else None
        self.depth_shape = tuple(int(x) for x in depth_shape) if depth_shape is not None else None

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if isinstance(state_dtype, str):
            sd = state_dtype.strip().lower()
            self.state_dtype = {
                "float16": torch.float16,
                "fp16": torch.float16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }[sd]
        else:
            self.state_dtype = state_dtype

        self.proprio_f16 = torch.zeros(
            (self.time_capacity, self.num_envs, self.proprio_dim),
            dtype=self.state_dtype,
            device=self.device,
        )
        self.action_f16 = torch.zeros(
            (self.time_capacity, self.num_envs, self.action_dim),
            dtype=self.state_dtype,
            device=self.device,
        )
        self.reward_f32 = torch.zeros(
            (self.time_capacity, self.num_envs),
            dtype=torch.float32,
            device=self.device,
        )
        self.done_u8 = torch.zeros(
            (self.time_capacity, self.num_envs),
            dtype=torch.uint8,
            device=self.device,
        )
        self.clean_streak_i32 = torch.zeros(
            (self.time_capacity, self.num_envs),
            dtype=torch.int32,
            device=self.device,
        )
        self.rgb_u8: Any | None = (
            torch.zeros((self.time_capacity, self.num_envs) + self.rgb_shape, dtype=torch.uint8, device=self.device)
            if self.rgb_shape is not None
            else None
        )
        self.depth_f32: Any | None = (
            torch.zeros((self.time_capacity, self.num_envs) + self.depth_shape, dtype=torch.float32, device=self.device)
            if self.depth_shape is not None
            else None
        )

        self._ptr: int = 0
        self._size_t: int = 0

    def __len__(self) -> int:
        return self._size_t * self.num_envs

    @property
    def memory_bytes(self) -> int:
        total = 0
        for t in (
            self.proprio_f16,
            self.action_f16,
            self.reward_f32,
            self.done_u8,
            self.clean_streak_i32,
            self.rgb_u8,
            self.depth_f32,
        ):
            if t is not None:
                total += int(t.numel() * t.element_size())
        return total

    def _as_dev(self, x: Any, dtype: Any) -> Any:
        torch = self._torch
        t = x if _is_torch_tensor(x) else torch.as_tensor(x)
        if t.device != self.device or t.dtype != dtype:
            t = t.to(device=self.device, dtype=dtype, non_blocking=True)
        return t

    def add_batch(
        self,
        proprio: Any,
        action: Any,
        reward: Any,
        done: Any,
        *,
        rgb_u8: Any | None = None,
        depth_f32: Any | None = None,
    ) -> None:
        """Zero-copy in-VRAM ring insertion for a batch of `num_envs` transitions."""
        torch = self._torch
        t = self._ptr
        self.proprio_f16[t].copy_(
            self._as_dev(proprio, self.state_dtype).reshape(self.num_envs, self.proprio_dim),
            non_blocking=True,
        )
        self.action_f16[t].copy_(
            self._as_dev(action, self.state_dtype).reshape(self.num_envs, self.action_dim),
            non_blocking=True,
        )
        self.reward_f32[t].copy_(
            self._as_dev(reward, torch.float32).reshape(self.num_envs),
            non_blocking=True,
        )
        done_t = self._as_dev(done, torch.uint8).reshape(self.num_envs)
        self.done_u8[t].copy_(done_t, non_blocking=True)
        # O(1) incremental consecutive clean-transition streak ending at slot t (zero D2H sync).
        not_done = (done_t == 0).to(torch.int32)
        if self._size_t == 0:
            self.clean_streak_i32[t].copy_(not_done, non_blocking=True)
        else:
            prev_t = (t - 1) % self.time_capacity
            next_streak = torch.clamp(self.clean_streak_i32[prev_t] + 1, max=self.time_capacity) * not_done
            self.clean_streak_i32[t].copy_(next_streak, non_blocking=True)

        if rgb_u8 is not None:
            rgb_t = self._as_dev(rgb_u8, torch.uint8)
            if self.rgb_u8 is None:
                self.rgb_shape = tuple(int(s) for s in rgb_t.shape[1:])
                self.rgb_u8 = torch.zeros(
                    (self.time_capacity, self.num_envs) + self.rgb_shape,
                    dtype=torch.uint8,
                    device=self.device,
                )
            self.rgb_u8[t].copy_(rgb_t, non_blocking=True)

        if depth_f32 is not None:
            dep_t = self._as_dev(depth_f32, torch.float32)
            if self.depth_f32 is None:
                self.depth_shape = tuple(int(s) for s in dep_t.shape[1:])
                self.depth_f32 = torch.zeros(
                    (self.time_capacity, self.num_envs) + self.depth_shape,
                    dtype=torch.float32,
                    device=self.device,
                )
            self.depth_f32[t].copy_(dep_t, non_blocking=True)

        self._ptr = (self._ptr + 1) % self.time_capacity
        self._size_t = min(self._size_t + 1, self.time_capacity)

    def _oldest_t(self) -> int:
        return self._ptr if self._size_t == self.time_capacity else 0

    def sample(
        self,
        batch_size: int,
        *,
        out_dtype: Any | None = None,
    ) -> dict[str, Any]:
        """Sample single transitions `(s_t, a_t, r_t, done_t, s_{t+1})` 100% on GPU."""
        torch = self._torch
        if self._size_t < 2:
            raise RuntimeError("Need at least 2 stored timesteps to sample transitions with next_proprio")
        N = int(batch_size)
        oldest = self._oldest_t()
        rel_t = torch.randint(0, self._size_t - 1, (N,), device=self.device)
        t_idx = (oldest + rel_t) % self.time_capacity
        t_next = (t_idx + 1) % self.time_capacity
        b_idx = torch.randint(0, self.num_envs, (N,), device=self.device)

        prop = self.proprio_f16[t_idx, b_idx]
        next_prop = self.proprio_f16[t_next, b_idx]
        act = self.action_f16[t_idx, b_idx]
        if out_dtype is not None:
            prop = prop.to(out_dtype)
            next_prop = next_prop.to(out_dtype)
            act = act.to(out_dtype)

        batch: dict[str, Any] = {
            "proprio": prop,
            "next_proprio": next_prop,
            "action": act,
            "reward": self.reward_f32[t_idx, b_idx],
            "done": self.done_u8[t_idx, b_idx].to(torch.float32),
        }
        if self.rgb_u8 is not None:
            batch["rgb_u8"] = self.rgb_u8[t_idx, b_idx]
            batch["next_rgb_u8"] = self.rgb_u8[t_next, b_idx]
        if self.depth_f32 is not None:
            batch["depth_f32"] = self.depth_f32[t_idx, b_idx]
            batch["next_depth_f32"] = self.depth_f32[t_next, b_idx]
        return batch

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        *,
        respect_done: bool = True,
        out_dtype: Any | None = None,
        zero_sync: bool = False,
    ) -> dict[str, Any]:
        """O(1)-in-T vectorized GPU sequence sampling `[batch_size, seq_len, ...]` via `clean_streak_i32`.

        Eliminates `unfold(0, L-1, 1)` `O(T*B*L)` tensor materialization and `torch.nonzero`
        D2H synchronizations. Set `zero_sync=True` on GPU for strict zero-D2H-sync sampling
        when the buffer is guaranteed to contain at least one episode-clean sequence.
        """
        torch = self._torch
        N = int(batch_size)
        L = int(seq_len)
        if L < 1:
            raise ValueError(f"seq_len must be >= 1, got {L}")
        if self._size_t < L:
            raise RuntimeError(f"Buffer has only {self._size_t} timesteps, need seq_len={L}")

        oldest = self._oldest_t()
        max_start = self._size_t - L + 1

        if respect_done and L > 1:
            req_streak = L - 1
            end_base = oldest + (L - 2)
            if zero_sync and self.device.type == "cuda":
                t_ends = (end_base + torch.arange(max_start, device=self.device)) % self.time_capacity
                valid_flat = (self.clean_streak_i32[t_ends] >= req_streak).reshape(-1)
                cdf = valid_flat.to(torch.int64).cumsum(0)
                total_t = cdf[-1:]
                u = torch.rand((N,), device=self.device, dtype=torch.float64)
                targets = torch.floor(u * total_t.to(torch.float64)).to(torch.int64) + 1
                flat_idx = torch.searchsorted(cdf, targets, right=False)
                rel_starts = torch.div(flat_idx, self.num_envs, rounding_mode="floor")
                b_idx = flat_idx % self.num_envs
            else:
                # O(N) vectorized rejection over incremental clean_streak_i32 (independent of T and L).
                n_trials = 16
                prop_s = torch.randint(0, max_start, (N, n_trials), device=self.device)
                prop_b = torch.randint(0, self.num_envs, (N, n_trials), device=self.device)
                prop_end = (end_base + prop_s) % self.time_capacity
                ok = self.clean_streak_i32[prop_end, prop_b] >= req_streak  # [N, n_trials]
                row_ok = ok.any(dim=1)
                if bool(row_ok.all()):
                    first_r = ok.to(torch.uint8).argmax(dim=1)
                    row_idx = torch.arange(N, device=self.device)
                    rel_starts = prop_s[row_idx, first_r]
                    b_idx = prop_b[row_idx, first_r]
                else:
                    # Sparse valid-density fallback: O(T*B) streak check + cumsum/searchsorted (0 unfold, 0 nonzero).
                    t_ends = (end_base + torch.arange(max_start, device=self.device)) % self.time_capacity
                    valid_flat = (self.clean_streak_i32[t_ends] >= req_streak).reshape(-1)
                    cdf = valid_flat.to(torch.int64).cumsum(0)
                    total = int(cdf[-1].item())
                    if total == 0:
                        raise RuntimeError(
                            f"No episode-clean sequences of length {L} available (set respect_done=False to allow crossing)"
                        )
                    targets = torch.randint(1, total + 1, (N,), device=self.device, dtype=torch.int64)
                    flat_idx = torch.searchsorted(cdf, targets, right=False)
                    rel_starts = torch.div(flat_idx, self.num_envs, rounding_mode="floor")
                    b_idx = flat_idx % self.num_envs
        else:
            rel_starts = torch.randint(0, max_start, (N,), device=self.device)
            b_idx = torch.randint(0, self.num_envs, (N,), device=self.device)

        offsets = torch.arange(L, device=self.device).unsqueeze(0)  # [1, L]
        t_mat = (oldest + rel_starts.unsqueeze(1) + offsets) % self.time_capacity  # [N, L]
        b_mat = b_idx.unsqueeze(1).expand(N, L)

        prop = self.proprio_f16[t_mat, b_mat]
        act = self.action_f16[t_mat, b_mat]
        if out_dtype is not None:
            prop = prop.to(out_dtype)
            act = act.to(out_dtype)

        batch: dict[str, Any] = {
            "proprio": prop,
            "action": act,
            "reward": self.reward_f32[t_mat, b_mat],
            "done": self.done_u8[t_mat, b_mat],
        }
        if self.rgb_u8 is not None:
            batch["rgb_u8"] = self.rgb_u8[t_mat, b_mat]
        if self.depth_f32 is not None:
            batch["depth_f32"] = self.depth_f32[t_mat, b_mat]
        return batch


# ---------------------------------------------------------------------------
# CompiledPolicyAccelerator: AMP (BF16/FP16) + torch.compile + CUDA Graphs
# ---------------------------------------------------------------------------

def _tree_signature(obj: Any) -> Any:
    if _is_torch_tensor(obj):
        return ("T", tuple(obj.shape), str(obj.dtype), str(obj.device))
    if isinstance(obj, dict):
        return ("D", tuple((k, _tree_signature(v)) for k, v in sorted(obj.items())))
    if isinstance(obj, (tuple, list)):
        return (type(obj).__name__, tuple(_tree_signature(v) for v in obj))
    return ("V", type(obj).__name__, obj if isinstance(obj, (int, float, bool, str, type(None))) else id(obj))


def _tree_has_cuda_tensor(obj: Any) -> bool:
    if _is_torch_tensor(obj):
        return bool(obj.is_cuda)
    if isinstance(obj, dict):
        return any(_tree_has_cuda_tensor(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return any(_tree_has_cuda_tensor(v) for v in obj)
    return False


def _tree_clone(obj: Any) -> Any:
    if _is_torch_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _tree_clone(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_tree_clone(v) for v in obj)
    if isinstance(obj, list):
        return [_tree_clone(v) for v in obj]
    return obj


def _tree_copy_(dst: Any, src: Any) -> None:
    if _is_torch_tensor(dst):
        dst.copy_(src, non_blocking=True)
    elif isinstance(dst, dict):
        for k in dst:
            _tree_copy_(dst[k], src[k])
    elif isinstance(dst, (tuple, list)):
        for d_item, s_item in zip(dst, src):
            _tree_copy_(d_item, s_item)


class CompiledPolicyAccelerator:
    """Universal PyTorch policy accelerator: BF16/FP16 AMP + `torch.compile` + CUDA Graphs.

    Wraps any PyTorch `nn.Module` or callable (`ACT`, `ConsistencyFlow`, `VLA`, `WorldModel`,
    `FastTD3/SAC`, `DecisionTransformer`) for ultra-low-latency closed-loop GPU rollouts.
    Gracefully degrades to eager AMP / FP32 on CPU or environments without Triton/CUDA.
    """

    def __init__(
        self,
        policy_fn: Callable[..., Any],
        *,
        amp: bool = True,
        amp_dtype: str | Any = "auto",
        compile_model: bool = False,
        compile_mode: str = "reduce-overhead",
        use_cuda_graph: bool = False,
        warmup_iters: int = 3,
        allow_recapture: bool = True,
        no_grad: bool = True,
        clone_graph_output: bool = False,
    ) -> None:
        torch = _require_torch()
        self._torch = torch
        self.raw_policy = policy_fn
        self.amp = bool(amp)
        self.amp_dtype_req = amp_dtype
        self.compile_requested = bool(compile_model)
        self.compile_mode = str(compile_mode)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.warmup_iters = max(1, int(warmup_iters))
        self.allow_recapture = bool(allow_recapture)
        self.no_grad = bool(no_grad)
        self.clone_graph_output = bool(clone_graph_output)

        self.compiled = False
        self.compile_error: str | None = None
        self._exec_fn: Callable[..., Any] = policy_fn
        if self.compile_requested and hasattr(torch, "compile"):
            # Avoid nested CUDAGraph capture collision if caller requests both compile + explicit CUDA Graph
            eff_mode = "default" if (self.use_cuda_graph and self.compile_mode == "reduce-overhead") else self.compile_mode
            try:
                self._exec_fn = torch.compile(policy_fn, mode=eff_mode)
                self.compiled = True
            except Exception as exc:
                self.compile_error = f"{type(exc).__name__}: {exc}"
                self._exec_fn = policy_fn
                self.compiled = False

        self._graph: Any | None = None
        self._graph_sig: Any | None = None
        self._failed_graph_sigs: set[Any] = set()
        self._static_args: Any | None = None
        self._static_kwargs: Any | None = None
        self._static_out: Any | None = None
        self.graph_replays: int = 0
        self.eager_calls: int = 0
        self.graph_error: str | None = None

    def _resolve_amp_dtype(self, is_cuda: bool) -> Any:
        torch = self._torch
        if isinstance(self.amp_dtype_req, str):
            req = self.amp_dtype_req.strip().lower()
            if req == "auto":
                if is_cuda:
                    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                        return torch.bfloat16
                    return torch.float16
                return torch.bfloat16
            return {
                "bf16": torch.bfloat16,
                "bfloat16": torch.bfloat16,
                "fp16": torch.float16,
                "float16": torch.float16,
                "fp32": torch.float32,
                "float32": torch.float32,
            }[req]
        return self.amp_dtype_req

    def _run_once(self, args: tuple[Any, ...], kwargs: dict[str, Any], is_cuda: bool) -> Any:
        torch = self._torch
        if self.amp:
            amp_dt = self._resolve_amp_dtype(is_cuda)
            use_amp = (amp_dt != torch.float32) and (is_cuda or amp_dt == torch.bfloat16)
        else:
            amp_dt = torch.float32
            use_amp = False
        dev_type = "cuda" if is_cuda else "cpu"

        if self.no_grad:
            with torch.inference_mode():
                if use_amp:
                    with torch.amp.autocast(device_type=dev_type, dtype=amp_dt):
                        return self._exec_fn(*args, **kwargs)
                return self._exec_fn(*args, **kwargs)
        if use_amp:
            with torch.amp.autocast(device_type=dev_type, dtype=amp_dt):
                return self._exec_fn(*args, **kwargs)
        return self._exec_fn(*args, **kwargs)

    def _capture_graph(self, args: tuple[Any, ...], kwargs: dict[str, Any], sig: Any) -> bool:
        torch = self._torch
        try:
            static_args = _tree_clone(args)
            static_kwargs = _tree_clone(kwargs)

            side_stream = torch.cuda.Stream()
            side_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side_stream):
                for _ in range(self.warmup_iters):
                    _ = self._run_once(static_args, static_kwargs, is_cuda=True)
            torch.cuda.current_stream().wait_stream(side_stream)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out = self._run_once(static_args, static_kwargs, is_cuda=True)

            self._graph = g
            self._graph_sig = sig
            self._static_args = static_args
            self._static_kwargs = static_kwargs
            self._static_out = static_out
            return True
        except Exception as exc:
            self.graph_error = f"{type(exc).__name__}: {exc}"
            self.reset_graph()
            return False

    def reset_graph(self) -> None:
        self._graph = None
        self._graph_sig = None
        self._failed_graph_sigs.clear()
        self._static_args = None
        self._static_kwargs = None
        self._static_out = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        torch = self._torch
        is_cuda = torch.cuda.is_available() and (_tree_has_cuda_tensor(args) or _tree_has_cuda_tensor(kwargs))

        if self.use_cuda_graph and is_cuda:
            sig = (_tree_signature(args), _tree_signature(kwargs))
            if self._graph is not None and sig == self._graph_sig:
                _tree_copy_(self._static_args, args)
                _tree_copy_(self._static_kwargs, kwargs)
                self._graph.replay()
                self.graph_replays += 1
                return _tree_clone(self._static_out) if self.clone_graph_output else self._static_out
            if sig not in self._failed_graph_sigs and (self._graph is None or self.allow_recapture):
                if self._capture_graph(args, kwargs, sig):
                    self._graph.replay()
                    self.graph_replays += 1
                    return _tree_clone(self._static_out) if self.clone_graph_output else self._static_out
                self._failed_graph_sigs.add(sig)

        self.eager_calls += 1
        return self._run_once(args, kwargs, is_cuda=is_cuda)

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "amp_enabled": self.amp,
            "compiled": self.compiled,
            "compile_error": self.compile_error,
            "cuda_graph_requested": self.use_cuda_graph,
            "cuda_graph_captured": self._graph is not None,
            "graph_replays": self.graph_replays,
            "eager_calls": self.eager_calls,
            "graph_error": self.graph_error,
        }


# ---------------------------------------------------------------------------
# Fused O(1) Foreach EMA & FP32 Loss-Outside-Autocast Helpers (Zero Eager Torch)
# ---------------------------------------------------------------------------

def foreach_lerp_ema(
    ema_params: Sequence[Any],
    src_params: Sequence[Any],
    decay: float,
) -> int:
    """Update EMA target parameters in-place with O(1) multi-tensor kernel launch overhead.

    Computes `ema_p <- decay * ema_p + (1 - decay) * src_p` for all matching pairs
    using `torch._foreach_lerp_` grouped by `(device, dtype)` (eliminating per-parameter
    Python/WDDM dispatch storms during training), with a clean per-tensor fallback.
    Returns the number of updated tensors.
    """
    torch = _require_torch()
    d = float(decay)
    if not (0.0 <= d <= 1.0):
        raise ValueError(f"EMA decay must be in [0, 1], got {d}")
    weight = 1.0 - d
    ema_list = list(ema_params)
    src_list = list(src_params)
    if len(ema_list) != len(src_list):
        raise ValueError(f"EMA parameter length mismatch: {len(ema_list)} vs {len(src_list)}")
    if not ema_list:
        return 0

    with torch.no_grad():
        groups: dict[tuple[str, Any], tuple[list[Any], list[Any]]] = {}
        for ep, sp in zip(ema_list, src_list):
            if ep.shape != sp.shape:
                raise ValueError(f"EMA shape mismatch: {tuple(ep.shape)} vs {tuple(sp.shape)}")
            sp_cast = sp.detach()
            if sp_cast.device != ep.device or sp_cast.dtype != ep.dtype:
                sp_cast = sp_cast.to(device=ep.device, dtype=ep.dtype, non_blocking=True)
            key = (str(ep.device), ep.dtype)
            if key not in groups:
                groups[key] = ([], [])
            groups[key][0].append(ep)
            groups[key][1].append(sp_cast)

        has_foreach = hasattr(torch, "_foreach_lerp_")
        for dst_g, src_g in groups.values():
            if has_foreach and len(dst_g) > 1:
                torch._foreach_lerp_(dst_g, src_g, weight)
            else:
                for ep, sp in zip(dst_g, src_g):
                    ep.lerp_(sp, weight)
    return len(ema_list)


def fp32_loss_outside_autocast(
    loss_fn: Callable[..., Any],
    *args: Any,
    device_type: str | None = None,
    **kwargs: Any,
) -> Any:
    """Evaluate a loss/reduction callable in full FP32 with AMP autocast explicitly disabled.

    Prevents BF16/FP16 mantissa truncation in reduction losses (e.g. Huber, MSE, KL,
    cosine/contrastive losses) while preserving full autograd backpropagation into
    upstream AMP layers. Converts floating-point tensor inputs cleanly to `torch.float32`.
    """
    torch = _require_torch()

    def _to_fp32(obj: Any) -> Any:
        if _is_torch_tensor(obj):
            return obj.float() if obj.is_floating_point() else obj
        if isinstance(obj, dict):
            return {k: _to_fp32(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return tuple(_to_fp32(v) for v in obj)
        if isinstance(obj, list):
            return [_to_fp32(v) for v in obj]
        return obj

    dev_type = device_type
    if dev_type is None:
        dev_type = "cuda" if (_tree_has_cuda_tensor(args) or _tree_has_cuda_tensor(kwargs)) else "cpu"

    fp32_args = tuple(_to_fp32(a) for a in args)
    fp32_kwargs = {k: _to_fp32(v) for k, v in kwargs.items()}
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        return loss_fn(*fp32_args, **fp32_kwargs)


__all__ = [
    "ChronoGPUReplayBuffer",
    "CompiledPolicyAccelerator",
    "cuda_ptr_to_torch",
    "foreach_lerp_ema",
    "fp32_loss_outside_autocast",
    "gpu_preprocess_rgbd",
    "physics_to_torch_views",
    "renderer_to_torch_views",
]
