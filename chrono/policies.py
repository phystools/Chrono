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
                arr = _to_numpy(obs[key], dtype=None)
                if arr.ndim >= 1:
                    return int(arr.shape[0])
        if "instruction" in obs and isinstance(obs["instruction"], (list, tuple)):
            return len(obs["instruction"])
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
        self.action_low = np.broadcast_to(np.asarray(action_low, dtype=np.float32), (self.action_dim,)).copy()
        self.action_high = np.broadcast_to(np.asarray(action_high, dtype=np.float32), (self.action_dim,)).copy()
        if np.any(self.action_low > self.action_high):
            raise ValueError("action_low must be <= action_high elementwise")

        self._B: int = 0
        self._step_idx: np.ndarray = np.zeros((0,), dtype=np.int64)
        # Per-env list of (start_step, chunk[H, A]) tuples
        self._history: list[list[tuple[int, np.ndarray]]] = []

    def reset(self, batch_size: int, env_mask: np.ndarray | None = None) -> None:
        B = int(batch_size)
        if env_mask is None or B != self._B:
            self._B = B
            self._step_idx = np.zeros((B,), dtype=np.int64)
            self._history = [[] for _ in range(B)]
        else:
            mask = np.asarray(env_mask, dtype=bool).reshape((B,))
            for b in np.nonzero(mask)[0]:
                self._step_idx[int(b)] = 0
                self._history[int(b)].clear()

        if hasattr(self.chunk_policy, "reset") and callable(self.chunk_policy.reset):
            self.chunk_policy.reset(B, env_mask=env_mask)

    def _query_chunks(self, obs: dict[str, Any], B: int) -> np.ndarray:
        if hasattr(self.chunk_policy, "act") and callable(self.chunk_policy.act):
            raw = self.chunk_policy.act(obs)
        else:
            raw = self.chunk_policy(obs)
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

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        B = _extract_batch_size(obs)
        if B != self._B:
            self.reset(B)

        need_query = np.array(
            [
                (len(self._history[b]) == 0) or (int(self._step_idx[b]) % self.exec_steps == 0)
                for b in range(B)
            ],
            dtype=bool,
        )
        if np.any(need_query):
            chunks = self._query_chunks(obs, B)
            for b in np.nonzero(need_query)[0]:
                bi = int(b)
                if not self.temporal_ensemble:
                    self._history[bi].clear()
                self._history[bi].append((int(self._step_idx[bi]), chunks[bi]))

        actions = np.empty((B, self.action_dim), dtype=np.float32)
        lo64 = self.action_low.astype(np.float64)
        hi64 = self.action_high.astype(np.float64)

        for b in range(B):
            t_cur = int(self._step_idx[b])
            alive: list[tuple[int, np.ndarray]] = []
            w_sum = 0.0
            a_sum = np.zeros((self.action_dim,), dtype=np.float64)
            for t0, ch in self._history[b]:
                age = t_cur - t0
                if 0 <= age < self.chunk_horizon:
                    alive.append((t0, ch))
                    if self.temporal_ensemble:
                        # Strictly positive exponential decay weight (age=0 -> w=1.0)
                        w = math.exp(-self.exp_weight_k * float(age))
                        w_sum += w
                        a_sum += w * ch[age].astype(np.float64)
            self._history[b] = alive
            if self.temporal_ensemble:
                # Lean 4 temporalEnsemble_preserves_bounds (float64 + ULP safety clip)
                act_b = np.clip(a_sum / w_sum, lo64, hi64)
            else:
                t0, ch = alive[-1]
                act_b = np.clip(ch[t_cur - t0].astype(np.float64), lo64, hi64)
            actions[b] = act_b.astype(np.float32)
            self._step_idx[b] = t_cur + 1

        return actions


# ---------------------------------------------------------------------------
# 3. Vision-Language-Action Adapter (OpenVLA / pi0 / Octo / GR00T style)
# ---------------------------------------------------------------------------

class SimpleInstructionTokenizer:
    """Lightweight deterministic whitespace tokenizer for language-conditioned VLA policies."""

    def __init__(self, vocab: Sequence[str] | None = None, max_len: int = 16) -> None:
        self.max_len = int(max_len)
        self.vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
        if vocab is not None:
            for tok in vocab:
                self.add_token(tok)

    def add_token(self, token: str) -> int:
        key = token.strip().lower()
        if key not in self.vocab:
            self.vocab[key] = len(self.vocab)
        return self.vocab[key]

    def __call__(self, instructions: Sequence[str], *, fit: bool = True) -> np.ndarray:
        B = len(instructions)
        out = np.zeros((B, self.max_len), dtype=np.int32)
        for b, text in enumerate(instructions):
            words = re.findall(r"[a-z0-9_]+", str(text).lower())
            for j, w in enumerate(words[: self.max_len]):
                if w not in self.vocab:
                    if fit:
                        self.add_token(w)
                    else:
                        out[b, j] = 1
                        continue
                out[b, j] = self.vocab[w]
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
    ) -> None:
        self.model_fn = model_fn
        self.action_dim = int(action_dim) if action_dim is not None else None
        self.image_size = (int(image_size[0]), int(image_size[1])) if image_size is not None else None
        self.camera_index = int(camera_index)
        self.image_mean = np.asarray(image_mean, dtype=np.float32).reshape((1, 1, 1, 3))
        self.image_std = np.maximum(np.asarray(image_std, dtype=np.float32).reshape((1, 1, 1, 3)), 1e-6)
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
            )

    def preprocess(self, obs: dict[str, Any]) -> dict[str, Any]:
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

    def _predict_raw(self, obs: dict[str, Any]) -> np.ndarray:
        payload = self.preprocess(obs)
        pred = _to_numpy(self.model_fn(payload), dtype=np.float32)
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
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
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


class VLMPlannerAdapter:
    """Hierarchical VLM planner querying a VLM every `replan_interval` steps with RGB + scene graph."""

    def __init__(
        self,
        vlm_fn: Callable[[np.ndarray, dict[str, Any] | None, str, np.ndarray | None], Any],
        low_level_policy: ChronoPolicy | Callable[[dict[str, Any]], Any],
        *,
        id_to_label: dict[int, str] | None = None,
        replan_interval: int = 10,
        camera_index: int = 0,
        default_subgoal: dict[str, Any] | None = None,
        include_scene_graph: bool = True,
    ) -> None:
        if replan_interval < 1:
            raise ValueError(f"replan_interval must be >= 1, got {replan_interval}")
        self.vlm_fn = vlm_fn
        self.low_level_policy = low_level_policy
        self.id_to_label = dict(id_to_label) if id_to_label is not None else None
        self.replan_interval = int(replan_interval)
        self.camera_index = int(camera_index)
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

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        B = _extract_batch_size(obs)
        if B != self._B:
            self.reset(B)

        rgb = _select_camera_rgb(obs, self.camera_index)
        seg = obs.get("seg", None)
        depth = obs.get("depth", None)
        proprio = _to_numpy(obs["proprio"], dtype=np.float32) if "proprio" in obs and obs["proprio"] is not None else None
        raw_instr = obs.get("instruction", ["complete the task"] * B)
        if isinstance(raw_instr, str):
            instructions = [raw_instr] * B
        else:
            instructions = [str(x) for x in raw_instr]

        for b in range(B):
            if int(self._step_counts[b]) % self.replan_interval == 0:
                sg: dict[str, Any] | None = None
                if self.include_scene_graph and seg is not None and depth is not None:
                    seg_arr = _to_numpy(seg, dtype=np.int32)
                    dep_arr = _to_numpy(depth, dtype=np.float32)
                    seg_bc = seg_arr[b, self.camera_index] if seg_arr.ndim == 4 else seg_arr[b]
                    dep_bc = dep_arr[b, self.camera_index] if dep_arr.ndim == 4 else dep_arr[b]
                    sg = build_scene_graph_json(seg_bc, dep_bc, self.id_to_label)
                self.last_scene_graphs[b] = sg
                prop_b = proprio[b] if proprio is not None else None
                raw_resp = self.vlm_fn(rgb[b], sg, instructions[b], prop_b)
                self.last_plans[b] = parse_vlm_subgoal(raw_resp, fallback=self.last_plans[b])
                self.replan_count += 1
            self._step_counts[b] += 1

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
        self.done[t] = _to_numpy(done, dtype=bool).reshape((self.num_envs,))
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
            # Build valid (rel_t, b) start pairs where done[t .. t+L-2] has no True entries
            t_all = (oldest + np.arange(self._size_t)) % self.time_capacity
            done_ordered = self.done[t_all]  # [size_t, B]
            valid_starts: list[tuple[int, int]] = []
            for s in range(max_start):
                ok_envs = ~np.any(done_ordered[s : s + L - 1], axis=0)
                for b in np.nonzero(ok_envs)[0]:
                    valid_starts.append((s, int(b)))
            if not valid_starts:
                raise RuntimeError(
                    f"No episode-clean sequences of length {L} available (set respect_done=False to allow crossing)"
                )
            pick = g.integers(0, len(valid_starts), size=int(batch_size))
            rel_starts = np.array([valid_starts[int(i)][0] for i in pick], dtype=np.int64)
            b_idx = np.array([valid_starts[int(i)][1] for i in pick], dtype=np.int64)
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
    ) -> None:
        self.root_dir = Path(root_dir)
        self.data_dir = self.root_dir / "data"
        self.meta_dir = self.root_dir / "meta"
        self.fps = float(fps)
        self.robot_type = str(robot_type)
        self.camera_names = list(camera_names) if camera_names is not None else None

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self._episodes_jsonl = self.meta_dir / "episodes.jsonl"
        if overwrite and self._episodes_jsonl.exists():
            self._episodes_jsonl.unlink()

        self._ep_idx: int = 0
        self._total_frames: int = 0
        self._tasks: dict[str, int] = {}
        self._buf: dict[str, list[Any]] = self._new_buf()
        self._all_actions: list[np.ndarray] = []
        self._all_states: list[np.ndarray] = []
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
        self._all_actions.append(actions)
        self._features_meta["action"] = {"dtype": "float32", "shape": [int(actions.shape[-1])]}

        if self._buf["proprio"]:
            states = np.stack(self._buf["proprio"], axis=0).astype(np.float32)
            payload["observation.state"] = states
            self._all_states.append(states)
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
        if self._all_actions:
            stats["action"] = self._feature_stats(self._all_actions)
        if self._all_states:
            stats["observation.state"] = self._feature_stats(self._all_states)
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


__all__ = [
    "ActionChunkingWrapper",
    "ActionNormalizer",
    "ChronoPolicy",
    "ChronoReplayBuffer",
    "DiffusionPolicyAdapter",
    "LeRobotEpisodeWriter",
    "SimpleInstructionTokenizer",
    "VLAAdapter",
    "VLMPlannerAdapter",
    "cosine_alpha_bar_schedule",
    "eval_policy_batched",
    "parse_vlm_subgoal",
]
