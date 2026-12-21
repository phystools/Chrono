"""Chrono V4.1 — Expanded Non-PPO Embodied-AI Model Zoo (6 Accelerated Model Families).

Zero hard PyTorch import at module load time: pure-NumPy adapters and the VLM evaluation
harness import instantly without PyTorch, while the 5 PyTorch `nn.Module` architectures are
lazily constructed on first access via PEP 562 `__getattr__`.

Model families:
  1. `ACTPolicyNet` & `ACTPolicyAdapter` — Action Chunking with Transformers (CVAE + Transformer
     Encoder-Decoder + Lean-4-verified convex `ActionChunkingWrapper`)
  2. `ShortcutConsistencyFlowNet` & `ConsistencyFlowPolicyAdapter` — 1-step & 2-step Shortcut /
     Consistency Rectified-Flow action-chunk generation (5x–10x faster than 10-step RF/DDIM)
  3. `LatentRSSMWorldModel` & `WorldModelMPPIAdapter` — TD-MPC2 / DreamerV3-style latent dynamics
     & reward model + GPU-batched MPPI / CEM trajectory shooting planner (`K` rollouts x `H` horizon)
  4. `FastTD3SACAgent` & `OffPolicySACAdapter` — LayerNorm clipped-double-Q SAC / TD3 with direct
     `ChronoGPUReplayBuffer` 100% VRAM updates
  5. `DecisionTransformerNet` & `DecisionTransformerAdapter` — Causal GPT-style Transformer over
     `(Return-to-Go, State, Action)` context windows with rolling history & partial resets
  6. `OpenWeightsVLMClient` & `PhotorealisticVLMEvaluator` — Real HuggingFace (`Qwen2.5-VL`,
     `Qwen2-VL`, `SmolVLM`) & OpenAI-compatible HTTP VLM evaluation for 2D grounding IoU,
     rigid/deformable physics QA, and closed-loop subgoal planning
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import urllib.request
from typing import Any, Callable, Literal, Sequence

import numpy as np

from .policies import (
    ActionChunkingWrapper,
    ActionNormalizer,
    _extract_batch_size,
    _to_numpy,
    parse_vlm_subgoal,
)
from .render import extract_semantic_bboxes_2d


# ---------------------------------------------------------------------------
# Shared Internal Helpers (Zero Top-Level Torch Dependency)
# ---------------------------------------------------------------------------

def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch") and hasattr(x, "data_ptr") and hasattr(x, "shape")


def _extract_proprio(obs: Any) -> Any:
    if isinstance(obs, dict):
        for key in ("proprio", "obs", "state"):
            if key in obs and obs[key] is not None:
                return obs[key]
        raise KeyError("Observation dict must contain 'proprio', 'obs', or 'state'")
    return obs


def _extract_image(obs: Any) -> Any | None:
    if isinstance(obs, dict):
        for key in ("rgbd", "image", "rgb"):
            if key in obs and obs[key] is not None:
                return obs[key]
    return None


def _try_get_module_device(obj: Any) -> Any | None:
    if hasattr(obj, "parameters") and callable(obj.parameters):
        try:
            p = next(obj.parameters())
            return p.device
        except StopIteration:
            return None
    raw = getattr(obj, "raw_policy", None)
    if raw is not None and raw is not obj:
        return _try_get_module_device(raw)
    return None


def _ensure_torch_on_device(x: Any, device: Any, torch_mod: Any, dtype: Any | None = None) -> Any:
    t = x if _is_torch_tensor(x) else torch_mod.as_tensor(x)
    if dtype is None:
        dtype = torch_mod.float32
    if t.device != device or t.dtype != dtype:
        t = t.to(device=device, dtype=dtype, non_blocking=True)
    return t


def _prepare_image_nchw_torch(img: Any, device: Any, torch_mod: Any) -> Any:
    """Convert `[B, C, ch, H, W]`, `[B, C, H, W, 3]`, `[B, ch, H, W]`, or `[B, H, W, 3]` -> `[B, ch, H, W]`."""
    t = img if _is_torch_tensor(img) else torch_mod.as_tensor(img)
    if t.ndim == 5:
        if t.shape[-1] in (1, 3, 4):  # [B, C, H, W, ch] -> take cam 0
            t = t[:, 0].permute(0, 3, 1, 2)
        else:  # [B, C, ch, H, W] -> take cam 0
            t = t[:, 0]
    elif t.ndim == 4:
        if t.shape[-1] in (1, 3, 4) and t.shape[1] not in (1, 3, 4):
            t = t.permute(0, 3, 1, 2)
    t = t.to(device=device, dtype=torch_mod.float32, non_blocking=True)
    if img.dtype == np.uint8 or (hasattr(img, "dtype") and img.dtype == torch_mod.uint8):
        t = t * (1.0 / 255.0)
    return t.contiguous()


# ---------------------------------------------------------------------------
# Lazy PyTorch `nn.Module` Factory (5 Embodied-AI Neural Architectures)
# ---------------------------------------------------------------------------

_TORCH_CLASSES: dict[str, Any] | None = None
_TORCH_CLASS_NAMES = (
    "ACTPolicyNet",
    "ShortcutConsistencyFlowNet",
    "LatentRSSMWorldModel",
    "FastTD3SACAgent",
    "DecisionTransformerNet",
)


def _build_torch_models() -> dict[str, Any]:
    global _TORCH_CLASSES
    if _TORCH_CLASSES is not None:
        return _TORCH_CLASSES

    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to instantiate neural network models from chrono.model_zoo. "
            "Install PyTorch (`pip install torch`) or use NumPy callables with the adapters."
        ) from exc

    def _sinusoidal_pos_encoding(seq_len: int, d_model: int, device: Any = None) -> Any:
        pos = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / float(d_model))
        )
        pe = torch.zeros((seq_len, d_model), dtype=torch.float32, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        return pe.unsqueeze(0)  # [1, seq_len, d_model]

    def _sinusoidal_scalar_embed(x: Any, dim: int) -> Any:
        half = dim // 2
        freqs = torch.exp(
            torch.arange(half, device=x.device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half - 1))
        )
        args = x.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.to(x.dtype)

    class _LiteVisualEncoder(nn.Module):
        """Compact stride-2 ConvNet visual tokenizer (`[B, C_in, H, W] -> [B, d_model]`)."""

        def __init__(self, in_channels: int, d_model: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(64, d_model, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.LayerNorm(d_model),
            )

        def forward(self, image: Any) -> Any:
            return self.net(image)

    # -----------------------------------------------------------------------
    # Family 1: ACTPolicyNet (Action Chunking with Transformers, CVAE + Enc-Dec)
    # -----------------------------------------------------------------------
    class ACTPolicyNet(nn.Module):
        """Action Chunking with Transformers (CVAE latent + Sinusoidal Enc-Dec Transformer)."""

        def __init__(
            self,
            obs_dim: int,
            action_dim: int,
            chunk_horizon: int = 16,
            *,
            d_model: int = 128,
            n_heads: int = 4,
            num_enc_layers: int = 2,
            num_dec_layers: int = 2,
            latent_dim: int = 32,
            img_channels: int = 0,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.obs_dim = int(obs_dim)
            self.action_dim = int(action_dim)
            self.chunk_horizon = int(chunk_horizon)
            self.d_model = int(d_model)
            self.latent_dim = int(latent_dim)
            self.img_channels = int(img_channels)

            self.proprio_proj = nn.Linear(self.obs_dim, d_model)
            self.action_proj = nn.Linear(self.action_dim, d_model)
            self.visual_enc = _LiteVisualEncoder(img_channels, d_model) if img_channels > 0 else None

            # CVAE latent encoder: [CLS, proprio, a_0..a_{H-1}] -> (mu, logvar)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            cvae_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.cvae_encoder = nn.TransformerEncoder(
                cvae_layer, num_layers=max(1, num_enc_layers), enable_nested_tensor=False
            )
            self.latent_head = nn.Linear(d_model, 2 * latent_dim)
            self.latent_to_model = nn.Linear(latent_dim, d_model)

            # Policy Transformer Encoder-Decoder
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_enc_layers, enable_nested_tensor=False)

            dec_layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_dec_layers)
            self.action_queries = nn.Parameter(torch.randn(1, self.chunk_horizon, d_model) * 0.02)
            self.action_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, self.action_dim),
                nn.Tanh(),
            )
            self.register_buffer("dec_pos_enc", _sinusoidal_pos_encoding(self.chunk_horizon, d_model), persistent=False)
            self.register_buffer(
                "cvae_pos_enc", _sinusoidal_pos_encoding(self.chunk_horizon + 2, d_model), persistent=False
            )
            self.register_buffer("enc_pos_enc", _sinusoidal_pos_encoding(4, d_model), persistent=False)

        def encode_latent(self, proprio: Any, actions: Any) -> tuple[Any, Any, Any]:
            B = proprio.shape[0]
            cls_tok = self.cls_token.expand(B, -1, -1)
            p_tok = self.proprio_proj(proprio).unsqueeze(1)
            a_tok = self.action_proj(actions)
            seq = torch.cat([cls_tok, p_tok, a_tok], dim=1) + self.cvae_pos_enc[:, : actions.shape[1] + 2].to(
                proprio.dtype
            )
            h = self.cvae_encoder(seq)[:, 0, :]
            mu, logvar = torch.chunk(self.latent_head(h), 2, dim=-1)
            logvar = torch.clamp(logvar, -10.0, 2.0)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            return z, mu, logvar

        def predict_chunk(self, proprio: Any, image: Any | None = None, z: Any | None = None) -> Any:
            """CUDA-Graph-friendly inference forward returning `[B, H, A]`."""
            B = proprio.shape[0]
            if z is None:
                z = torch.zeros((B, self.latent_dim), device=proprio.device, dtype=proprio.dtype)
            tokens = [self.latent_to_model(z).unsqueeze(1), self.proprio_proj(proprio).unsqueeze(1)]
            if self.visual_enc is not None and image is not None:
                tokens.append(self.visual_enc(image).unsqueeze(1))
            src = torch.cat(tokens, dim=1)
            src = src + self.enc_pos_enc[:, : src.shape[1]].to(src.dtype)
            mem = self.encoder(src)
            tgt = self.action_queries.expand(B, -1, -1) + self.dec_pos_enc.to(src.dtype)
            dec = self.decoder(tgt, mem)
            return self.action_head(dec)

        def forward(
            self,
            proprio: Any,
            image: Any | None = None,
            actions: Any | None = None,
        ) -> tuple[Any, Any, Any]:
            if actions is not None:
                z, mu, logvar = self.encode_latent(proprio, actions)
            else:
                B = proprio.shape[0]
                z = torch.zeros((B, self.latent_dim), device=proprio.device, dtype=proprio.dtype)
                mu = z
                logvar = z
            pred = self.predict_chunk(proprio, image=image, z=z)
            return pred, mu, logvar

        def compute_loss(
            self,
            proprio: Any,
            target_actions: Any,
            *,
            image: Any | None = None,
            kl_weight: float = 10.0,
        ) -> tuple[Any, dict[str, float]]:
            pred, mu, logvar = self.forward(proprio, image=image, actions=target_actions)
            l1 = F.l1_loss(pred, target_actions)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            loss = l1 + float(kl_weight) * kl
            return loss, {"l1_loss": float(l1.detach()), "kl_loss": float(kl.detach()), "total_loss": float(loss.detach())}

    # -----------------------------------------------------------------------
    # Family 2: ShortcutConsistencyFlowNet (1-step & 2-step Shortcut/Consistency RF)
    # -----------------------------------------------------------------------
    class _FiLMResBlock(nn.Module):
        def __init__(self, hidden_dim: int, cond_dim: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(hidden_dim)
            self.fc1 = nn.Linear(hidden_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, hidden_dim)
            self.film = nn.Linear(cond_dim, hidden_dim * 2)

        def forward(self, x: Any, c: Any) -> Any:
            scale, shift = torch.chunk(self.film(c), 2, dim=-1)
            h = self.norm(x) * (1.0 + scale) + shift
            h = self.fc2(F.silu(self.fc1(h)))
            return x + h

    class ShortcutConsistencyFlowNet(nn.Module):
        """1-step / 2-step Shortcut & Consistency Rectified-Flow action chunk generator.

        Conditioned on `(a_tau, tau, dt_step, cond)` so a single forward pass (`dt_step=1.0`)
        or 2-step jump (`dt_step=0.5`) generates full `[B, H, A]` action chunks 5x–10x faster
        than standard 10-step DDIM / Rectified Flow!
        """

        def __init__(
            self,
            cond_dim: int,
            action_dim: int,
            chunk_horizon: int = 8,
            *,
            hidden_dim: int = 256,
            num_blocks: int = 3,
            time_embed_dim: int = 64,
            img_channels: int = 0,
        ) -> None:
            super().__init__()
            self.cond_dim = int(cond_dim)
            self.action_dim = int(action_dim)
            self.chunk_horizon = int(chunk_horizon)
            self.flat_dim = self.chunk_horizon * self.action_dim
            self.hidden_dim = int(hidden_dim)
            self.time_embed_dim = int(time_embed_dim)
            self.img_channels = int(img_channels)

            self.visual_enc = _LiteVisualEncoder(img_channels, hidden_dim) if img_channels > 0 else None
            cond_in = self.cond_dim + 2 * self.time_embed_dim + (hidden_dim if img_channels > 0 else 0)
            self.cond_mlp = nn.Sequential(
                nn.Linear(cond_in, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
            )
            self.in_proj = nn.Linear(self.flat_dim, hidden_dim)
            self.blocks = nn.ModuleList([_FiLMResBlock(hidden_dim, hidden_dim) for _ in range(num_blocks)])
            self.out_norm = nn.LayerNorm(hidden_dim)
            self.out_proj = nn.Linear(hidden_dim, self.flat_dim)

        def forward(
            self,
            a_tau: Any,
            tau: Any,
            dt_step: Any,
            cond: Any,
            image: Any | None = None,
        ) -> Any:
            B = a_tau.shape[0]
            x_flat = a_tau.reshape(B, self.flat_dim)
            t_emb = _sinusoidal_scalar_embed(tau.reshape(B), self.time_embed_dim)
            d_emb = _sinusoidal_scalar_embed(dt_step.reshape(B), self.time_embed_dim)
            c_parts = [cond.reshape(B, self.cond_dim), t_emb, d_emb]
            if self.visual_enc is not None:
                if image is not None:
                    c_parts.append(self.visual_enc(image))
                else:
                    c_parts.append(torch.zeros((B, self.hidden_dim), device=a_tau.device, dtype=a_tau.dtype))
            c = self.cond_mlp(torch.cat(c_parts, dim=-1))
            h = self.in_proj(x_flat)
            for blk in self.blocks:
                h = blk(h, c)
            v_flat = self.out_proj(self.out_norm(h))
            return v_flat.reshape(B, self.chunk_horizon, self.action_dim)

        def sample(
            self,
            cond: Any,
            *,
            n_steps: int = 1,
            image: Any | None = None,
            init_noise: Any | None = None,
        ) -> Any:
            """Generate `[B, H, A]` chunk in `n_steps` (1-step or 2-step fast closed-loop mode)."""
            B = cond.shape[0]
            steps = max(1, int(n_steps))
            x = (
                init_noise
                if init_noise is not None
                else torch.randn((B, self.chunk_horizon, self.action_dim), device=cond.device, dtype=cond.dtype)
            )
            dt = 1.0 / float(steps)
            dt_vec = torch.full((B,), dt, device=cond.device, dtype=cond.dtype)
            for k in range(steps):
                tau_vec = torch.full((B,), k * dt, device=cond.device, dtype=cond.dtype)
                v = self.forward(x, tau_vec, dt_vec, cond, image=image)
                x = x + dt * v
            return x

        def compute_shortcut_loss(
            self,
            clean_actions: Any,
            cond: Any,
            *,
            image: Any | None = None,
            bootstrap_frac: float = 0.25,
        ) -> tuple[Any, dict[str, float]]:
            """Combined flow-matching + self-consistency shortcut bootstrap loss."""
            B = clean_actions.shape[0]
            dev = clean_actions.device
            dt_dtype = clean_actions.dtype
            x0 = torch.randn_like(clean_actions)
            n_boot = min(B - 1, max(0, int(round(B * float(bootstrap_frac))))) if B >= 2 else 0
            n_fm = B - n_boot

            # 1. Standard Rectified-Flow matching on first n_fm samples (dt_step = 0)
            tau_fm = torch.rand((n_fm,), device=dev, dtype=dt_dtype)
            x_t_fm = (1.0 - tau_fm.view(-1, 1, 1)) * x0[:n_fm] + tau_fm.view(-1, 1, 1) * clean_actions[:n_fm]
            dt_zero = torch.zeros((n_fm,), device=dev, dtype=dt_dtype)
            img_fm = image[:n_fm] if image is not None else None
            v_pred_fm = self.forward(x_t_fm, tau_fm, dt_zero, cond[:n_fm], image=img_fm)
            v_tgt_fm = clean_actions[:n_fm] - x0[:n_fm]
            fm_loss = F.mse_loss(v_pred_fm, v_tgt_fm)

            # 2. Self-consistency shortcut bootstrap: s(x_t, t, 2d) == 0.5*(s(x_t, t, d) + s(x_mid, t+d, d))
            boot_loss = torch.zeros((), device=dev, dtype=dt_dtype)
            if n_boot > 0:
                cond_b = cond[n_fm:]
                img_b = image[n_fm:] if image is not None else None
                d_choices = torch.tensor([0.125, 0.25, 0.5], device=dev, dtype=dt_dtype)
                d_half = d_choices[torch.randint(0, len(d_choices), (n_boot,), device=dev)]
                tau_b = torch.rand((n_boot,), device=dev, dtype=dt_dtype) * torch.clamp(1.0 - 2.0 * d_half, min=0.0)
                x_t_b = (1.0 - tau_b.view(-1, 1, 1)) * x0[n_fm:] + tau_b.view(-1, 1, 1) * clean_actions[n_fm:]
                with torch.no_grad():
                    v1 = self.forward(x_t_b, tau_b, d_half, cond_b, image=img_b)
                    x_mid = x_t_b + d_half.view(-1, 1, 1) * v1
                    v2 = self.forward(x_mid, tau_b + d_half, d_half, cond_b, image=img_b)
                    v_tgt_b = 0.5 * (v1 + v2)
                v_pred_b = self.forward(x_t_b, tau_b, 2.0 * d_half, cond_b, image=img_b)
                boot_loss = F.mse_loss(v_pred_b, v_tgt_b)

            total = fm_loss + boot_loss
            return total, {
                "fm_loss": float(fm_loss.detach()),
                "bootstrap_loss": float(boot_loss.detach()),
                "total_loss": float(total.detach()),
            }

    # -----------------------------------------------------------------------
    # Family 3: LatentRSSMWorldModel (TD-MPC2 / DreamerV3 Latent Dynamics)
    # -----------------------------------------------------------------------
    class LatentRSSMWorldModel(nn.Module):
        """TD-MPC2 / DreamerV3-style learned latent encoder, gated dynamics, reward & value heads."""

        def __init__(
            self,
            obs_dim: int,
            action_dim: int,
            *,
            latent_dim: int = 128,
            hidden_dim: int = 256,
            img_channels: int = 0,
        ) -> None:
            super().__init__()
            self.obs_dim = int(obs_dim)
            self.action_dim = int(action_dim)
            self.latent_dim = int(latent_dim)
            self.hidden_dim = int(hidden_dim)
            self.img_channels = int(img_channels)

            self.visual_enc = _LiteVisualEncoder(img_channels, hidden_dim) if img_channels > 0 else None
            enc_in = self.obs_dim + (hidden_dim if img_channels > 0 else 0)
            self.encoder = nn.Sequential(
                nn.Linear(enc_in, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, latent_dim),
                nn.LayerNorm(latent_dim),
            )
            self.dynamics = nn.Sequential(
                nn.Linear(latent_dim + action_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, latent_dim),
            )
            self.dyn_norm = nn.LayerNorm(latent_dim)
            self.reward_head = nn.Sequential(
                nn.Linear(latent_dim + action_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.value_head = nn.Sequential(
                nn.Linear(latent_dim + action_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )

        def encode(self, obs: Any, image: Any | None = None) -> Any:
            if self.visual_enc is not None:
                if image is not None:
                    vis = self.visual_enc(image)
                else:
                    vis = torch.zeros((obs.shape[0], self.hidden_dim), device=obs.device, dtype=obs.dtype)
                x = torch.cat([obs, vis], dim=-1)
            else:
                x = obs
            return self.encoder(x)

        def transition(self, z: Any, action: Any) -> Any:
            za = torch.cat([z, action], dim=-1)
            return self.dyn_norm(z + self.dynamics(za))

        def predict_reward(self, z: Any, action: Any) -> Any:
            return self.reward_head(torch.cat([z, action], dim=-1)).squeeze(-1)

        def predict_value(self, z: Any, action: Any) -> Any:
            return self.value_head(torch.cat([z, action], dim=-1)).squeeze(-1)

        def imagine_rollout(
            self,
            z0: Any,
            action_seqs: Any,
            *,
            gamma: float = 0.99,
            use_terminal_value: bool = True,
        ) -> tuple[Any, Any, Any]:
            """Vectorized GPU imagination of `B x K` parallel trajectories over `H` steps.

            Args:
                z0: `[B, D]` or `[B, K, D]` initial latent state.
                action_seqs: `[B, K, H, A]` candidate action trajectories.

            Returns:
                `(z_traj [B, K, H, D], r_traj [B, K, H], total_return [B, K])`
            """
            B, K, H, A = action_seqs.shape
            if z0.ndim == 2:
                z = z0.unsqueeze(1).expand(B, K, self.latent_dim).reshape(B * K, self.latent_dim)
            else:
                z = z0.reshape(B * K, self.latent_dim)

            z_list = []
            r_list = []
            ret = torch.zeros((B * K,), device=action_seqs.device, dtype=action_seqs.dtype)
            disc = 1.0
            for t in range(H):
                a_t = action_seqs[:, :, t, :].reshape(B * K, A)
                r_t = self.predict_reward(z, a_t)
                z = self.transition(z, a_t)
                ret = ret + disc * r_t
                disc *= float(gamma)
                z_list.append(z.reshape(B, K, self.latent_dim))
                r_list.append(r_t.reshape(B, K))

            if use_terminal_value and H > 0:
                a_last = action_seqs[:, :, -1, :].reshape(B * K, A)
                ret = ret + disc * self.predict_value(z, a_last)

            return torch.stack(z_list, dim=2), torch.stack(r_list, dim=2), ret.reshape(B, K)

        def compute_world_model_loss(
            self,
            obs_seq: Any,
            act_seq: Any,
            rew_seq: Any,
            *,
            gamma: float = 0.99,
            rho: float = 0.5,
        ) -> tuple[Any, dict[str, float]]:
            """Multi-step latent consistency + reward + discounted value loss on `[B, L, ...]`."""
            B, L, _ = obs_seq.shape
            if L < 2:
                raise ValueError(f"World model training requires seq_len >= 2, got {L}")
            z_pred = self.encode(obs_seq[:, 0])
            dyn_loss = torch.zeros((), device=obs_seq.device, dtype=obs_seq.dtype)
            rew_loss = torch.zeros((), device=obs_seq.device, dtype=obs_seq.dtype)
            val_loss = torch.zeros((), device=obs_seq.device, dtype=obs_seq.dtype)
            w = 1.0
            for t in range(L - 1):
                a_t = act_seq[:, t]
                r_hat = self.predict_reward(z_pred, a_t)
                q_hat = self.predict_value(z_pred, a_t)
                z_next_pred = self.transition(z_pred, a_t)
                with torch.no_grad():
                    z_next_tgt = self.encode(obs_seq[:, t + 1])
                    q_next = self.predict_value(z_next_tgt, act_seq[:, min(t + 1, L - 1)])
                    q_tgt = rew_seq[:, t] + float(gamma) * q_next
                dyn_loss = dyn_loss + w * F.mse_loss(z_next_pred, z_next_tgt)
                rew_loss = rew_loss + w * F.mse_loss(r_hat, rew_seq[:, t])
                val_loss = val_loss + w * F.mse_loss(q_hat, q_tgt)
                z_pred = z_next_pred
                w *= float(rho)
            total = dyn_loss + rew_loss + 0.5 * val_loss
            return total, {
                "dyn_loss": float(dyn_loss.detach()),
                "rew_loss": float(rew_loss.detach()),
                "val_loss": float(val_loss.detach()),
                "total_loss": float(total.detach()),
            }

    # -----------------------------------------------------------------------
    # Family 4: FastTD3SACAgent (LayerNorm Clipped-Double-Q SAC / TD3)
    # -----------------------------------------------------------------------
    class _LayerNormQNet(nn.Module):
        def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(obs_dim + action_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, obs: Any, act: Any) -> Any:
            return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)

    class FastTD3SACAgent(nn.Module):
        """Sample-efficient off-policy continuous control (LayerNorm Clipped-Double-Q SAC / TD3)."""

        def __init__(
            self,
            obs_dim: int,
            action_dim: int,
            *,
            hidden_dim: int = 256,
            algo: Literal["sac", "td3"] = "sac",
            gamma: float = 0.99,
            tau: float = 0.005,
            actor_lr: float = 3e-4,
            critic_lr: float = 3e-4,
            alpha_lr: float = 3e-4,
            init_alpha: float = 0.2,
            policy_noise: float = 0.2,
            noise_clip: float = 0.5,
            img_channels: int = 0,
        ) -> None:
            super().__init__()
            if algo not in ("sac", "td3"):
                raise ValueError(f"algo must be 'sac' or 'td3', got {algo!r}")
            self.obs_dim = int(obs_dim)
            self.action_dim = int(action_dim)
            self.hidden_dim = int(hidden_dim)
            self.algo = algo
            self.gamma = float(gamma)
            self.tau = float(tau)
            self.policy_noise = float(policy_noise)
            self.noise_clip = float(noise_clip)
            self.img_channels = int(img_channels)

            self.visual_enc = _LiteVisualEncoder(img_channels, hidden_dim) if img_channels > 0 else None
            feat_dim = self.obs_dim + (hidden_dim if img_channels > 0 else 0)

            self.actor_trunk = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.actor_mean = nn.Linear(hidden_dim, action_dim)
            self.actor_log_std = nn.Linear(hidden_dim, action_dim) if algo == "sac" else None

            self.q1 = _LayerNormQNet(feat_dim, action_dim, hidden_dim)
            self.q2 = _LayerNormQNet(feat_dim, action_dim, hidden_dim)
            self.q1_target = _LayerNormQNet(feat_dim, action_dim, hidden_dim)
            self.q2_target = _LayerNormQNet(feat_dim, action_dim, hidden_dim)
            self.q1_target.load_state_dict(self.q1.state_dict())
            self.q2_target.load_state_dict(self.q2.state_dict())
            for p in list(self.q1_target.parameters()) + list(self.q2_target.parameters()):
                p.requires_grad_(False)

            self.log_alpha = nn.Parameter(torch.tensor(math.log(max(1e-4, float(init_alpha))), dtype=torch.float32))
            self.target_entropy = -float(action_dim)
            self._actor_lr = float(actor_lr)
            self._critic_lr = float(critic_lr)
            self._alpha_lr = float(alpha_lr)
            self._optimizers_ready = False
            self._actor_opt: Any = None
            self._critic_opt: Any = None
            self._alpha_opt: Any = None
            self._update_step = 0

        def _ensure_optimizers(self) -> None:
            if self._optimizers_ready:
                return
            actor_params = list(self.actor_trunk.parameters()) + list(self.actor_mean.parameters())
            if self.actor_log_std is not None:
                actor_params += list(self.actor_log_std.parameters())
            critic_params = list(self.q1.parameters()) + list(self.q2.parameters())
            if self.visual_enc is not None:
                critic_params += list(self.visual_enc.parameters())
            self._actor_opt = torch.optim.Adam(actor_params, lr=self._actor_lr)
            self._critic_opt = torch.optim.Adam(critic_params, lr=self._critic_lr)
            self._alpha_opt = torch.optim.Adam([self.log_alpha], lr=self._alpha_lr)
            self._optimizers_ready = True

        def _features(self, obs: Any, image: Any | None = None) -> Any:
            if self.visual_enc is not None:
                vis = (
                    self.visual_enc(image)
                    if image is not None
                    else torch.zeros((obs.shape[0], self.hidden_dim), device=obs.device, dtype=obs.dtype)
                )
                return torch.cat([obs, vis], dim=-1)
            return obs

        def act_tensor(self, obs: Any, *, image: Any | None = None, deterministic: bool = False) -> tuple[Any, Any]:
            feat = self._features(obs, image=image)
            h = self.actor_trunk(feat)
            mu = self.actor_mean(h)
            if self.algo == "td3" or self.actor_log_std is None:
                act = torch.tanh(mu)
                if not deterministic:
                    act = torch.clamp(act + 0.1 * torch.randn_like(act), -1.0, 1.0)
                return act, torch.zeros((obs.shape[0],), device=obs.device, dtype=obs.dtype)

            log_std = torch.clamp(self.actor_log_std(h), -5.0, 2.0)
            std = torch.exp(log_std)
            if deterministic:
                raw = mu
                act = torch.tanh(raw)
                logp = torch.zeros((obs.shape[0],), device=obs.device, dtype=obs.dtype)
                return act, logp

            eps = torch.randn_like(mu)
            raw = mu + std * eps
            act = torch.tanh(raw)
            # Squashed Gaussian log-prob with tanh Jacobian correction
            logp = -0.5 * (eps.pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
            logp = logp - torch.log(torch.clamp(1.0 - act.pow(2), min=1e-6))
            return act, logp.sum(dim=-1)

        def forward(self, obs: Any, image: Any | None = None) -> Any:
            """Deterministic forward pass `[B, A]` (ideal for CUDA Graph / `torch.compile`)."""
            act, _ = self.act_tensor(obs, image=image, deterministic=True)
            return act

        def update_from_batch(
            self,
            batch: dict[str, Any],
            *,
            update_actor: bool = True,
        ) -> dict[str, float]:
            self._ensure_optimizers()
            dev = next(self.parameters()).device
            obs = batch["proprio"].to(device=dev, dtype=torch.float32, non_blocking=True)
            next_obs = batch["next_proprio"].to(device=dev, dtype=torch.float32, non_blocking=True)
            act = batch["action"].to(device=dev, dtype=torch.float32, non_blocking=True)
            rew = batch["reward"].to(device=dev, dtype=torch.float32, non_blocking=True)
            done = batch["done"].to(device=dev, dtype=torch.float32, non_blocking=True)

            alpha = self.log_alpha.exp().detach()
            with torch.no_grad():
                next_feat = self._features(next_obs)
                if self.algo == "sac":
                    next_act, next_logp = self.act_tensor(next_obs, deterministic=False)
                    q_next = torch.minimum(self.q1_target(next_feat, next_act), self.q2_target(next_feat, next_act))
                    q_next = q_next - alpha * next_logp
                else:
                    next_act, _ = self.act_tensor(next_obs, deterministic=True)
                    noise = torch.clamp(torch.randn_like(next_act) * self.policy_noise, -self.noise_clip, self.noise_clip)
                    next_act = torch.clamp(next_act + noise, -1.0, 1.0)
                    q_next = torch.minimum(self.q1_target(next_feat, next_act), self.q2_target(next_feat, next_act))
                y_tgt = rew + self.gamma * (1.0 - done) * q_next

            feat = self._features(obs)
            q1_val = self.q1(feat, act)
            q2_val = self.q2(feat, act)
            critic_loss = F.mse_loss(q1_val, y_tgt) + F.mse_loss(q2_val, y_tgt)

            self._critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            self._critic_opt.step()

            actor_loss_val = 0.0
            alpha_loss_val = 0.0
            if update_actor:
                feat_det = feat.detach()
                pi_act, pi_logp = self.act_tensor(obs, deterministic=(self.algo == "td3"))
                q_pi = torch.minimum(self.q1(feat_det, pi_act), self.q2(feat_det, pi_act))
                actor_loss = (alpha * pi_logp - q_pi).mean() if self.algo == "sac" else (-q_pi).mean()

                self._actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                self._actor_opt.step()
                actor_loss_val = float(actor_loss.detach())

                if self.algo == "sac":
                    alpha_loss = -(self.log_alpha * (pi_logp.detach() + self.target_entropy)).mean()
                    self._alpha_opt.zero_grad(set_to_none=True)
                    alpha_loss.backward()
                    self._alpha_opt.step()
                    alpha_loss_val = float(alpha_loss.detach())

            # Polyak soft target update
            with torch.no_grad():
                for p, pt in zip(self.q1.parameters(), self.q1_target.parameters()):
                    pt.data.lerp_(p.data, self.tau)
                for p, pt in zip(self.q2.parameters(), self.q2_target.parameters()):
                    pt.data.lerp_(p.data, self.tau)

            self._update_step += 1
            return {
                "critic_loss": float(critic_loss.detach()),
                "actor_loss": actor_loss_val,
                "alpha_loss": alpha_loss_val,
                "alpha": float(self.log_alpha.exp().detach()),
                "q_mean": float(q1_val.detach().mean()),
            }

        def update_from_replay_buffer(
            self,
            replay_buffer: Any,
            batch_size: int = 256,
            *,
            gradient_steps: int = 1,
            policy_delay: int = 2,
        ) -> dict[str, float]:
            """Direct 100% GPU-VRAM update loop from `ChronoGPUReplayBuffer`."""
            agg: dict[str, float] = {}
            steps = max(1, int(gradient_steps))
            for _ in range(steps):
                batch = replay_buffer.sample(batch_size)
                upd_actor = (self.algo == "sac") or ((self._update_step + 1) % max(1, int(policy_delay)) == 0)
                metrics = self.update_from_batch(batch, update_actor=upd_actor)
                for k, v in metrics.items():
                    agg[k] = agg.get(k, 0.0) + v / float(steps)
            return agg

    # -----------------------------------------------------------------------
    # Family 5: DecisionTransformerNet (Causal GPT via Flash/SDPA `is_causal=True`)
    # -----------------------------------------------------------------------
    class _CausalGPTBlock(nn.Module):
        """Pre-LN causal GPT block using `F.scaled_dot_product_attention(..., is_causal=True)`.

        Eliminates `nn.TransformerEncoder` mask-inspection CPU syncs so CUDA Graph capture
        and BF16 FlashAttention/cuDNN SDPA work cleanly with zero stream stalls.
        """

        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
            super().__init__()
            if d_model % n_heads != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
            self.d_model = int(d_model)
            self.n_heads = int(n_heads)
            self.head_dim = self.d_model // self.n_heads
            self.dropout = float(dropout)
            self.ln1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Linear(d_model * 4, d_model),
            )

        def forward(self, x: Any) -> Any:
            B, T, D = x.shape
            h = self.ln1(x)
            qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)  # [B, nh, T, hd]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            p_drop = self.dropout if self.training else 0.0
            attn = F.scaled_dot_product_attention(q, k, v, dropout_p=p_drop, is_causal=True)
            attn = attn.transpose(1, 2).reshape(B, T, D)
            x = x + self.proj(attn)
            x = x + self.mlp(self.ln2(x))
            return x

    class DecisionTransformerNet(nn.Module):
        """Causal GPT-style Transformer over interleaved `(Return-to-Go, State, Action)` windows."""

        def __init__(
            self,
            obs_dim: int,
            action_dim: int,
            *,
            d_model: int = 128,
            n_heads: int = 4,
            num_layers: int = 3,
            context_len: int = 16,
            max_ep_len: int = 2048,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.obs_dim = int(obs_dim)
            self.action_dim = int(action_dim)
            self.d_model = int(d_model)
            self.context_len = int(context_len)
            self.max_ep_len = int(max_ep_len)

            self.embed_timestep = nn.Embedding(self.max_ep_len, d_model)
            self.embed_return = nn.Linear(1, d_model)
            self.embed_state = nn.Linear(self.obs_dim, d_model)
            self.embed_action = nn.Linear(self.action_dim, d_model)
            self.embed_ln = nn.LayerNorm(d_model)

            self.blocks = nn.ModuleList([_CausalGPTBlock(d_model, n_heads, dropout=dropout) for _ in range(num_layers)])
            self.predict_action = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, self.action_dim),
                nn.Tanh(),
            )

        def forward(
            self,
            returns_to_go: Any,
            states: Any,
            actions: Any,
            timesteps: Any,
        ) -> Any:
            """Map `(RTG [B, K, 1], states [B, K, S], actions [B, K, A], timesteps [B, K]) -> pred_actions [B, K, A]`."""
            B, K, _ = states.shape
            t_idx = torch.clamp(timesteps.to(torch.long), 0, self.max_ep_len - 1)
            t_emb = self.embed_timestep(t_idx)
            r_emb = self.embed_return(returns_to_go) + t_emb
            s_emb = self.embed_state(states) + t_emb
            a_emb = self.embed_action(actions) + t_emb

            # Interleave: [R_0, s_0, a_0, R_1, s_1, a_1, ...] -> [B, 3*K, d_model]
            h = torch.stack([r_emb, s_emb, a_emb], dim=2).reshape(B, 3 * K, self.d_model)
            h = self.embed_ln(h)
            for blk in self.blocks:
                h = blk(h)

            # Action a_t is predicted causally from state token s_t (index 3*t + 1)
            s_out = h[:, 1::3, :]
            return self.predict_action(s_out)

        def compute_loss(
            self,
            returns_to_go: Any,
            states: Any,
            actions: Any,
            timesteps: Any,
            *,
            mask: Any | None = None,
        ) -> Any:
            pred = self.forward(returns_to_go, states, actions, timesteps)
            sq = (pred - actions).pow(2)
            if mask is not None:
                m = mask.unsqueeze(-1).to(sq.dtype)
                return (sq * m).sum() / torch.clamp(m.sum() * self.action_dim, min=1.0)
            return sq.mean()

    _TORCH_CLASSES = {
        "ACTPolicyNet": ACTPolicyNet,
        "ShortcutConsistencyFlowNet": ShortcutConsistencyFlowNet,
        "LatentRSSMWorldModel": LatentRSSMWorldModel,
        "FastTD3SACAgent": FastTD3SACAgent,
        "DecisionTransformerNet": DecisionTransformerNet,
    }
    return _TORCH_CLASSES


def __getattr__(name: str) -> Any:
    if name in _TORCH_CLASS_NAMES:
        cls = _build_torch_models()[name]
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Family 1 Adapter: ACTPolicyAdapter
# ---------------------------------------------------------------------------

class ACTPolicyAdapter:
    """ChronoPolicy adapter for ACT (Action Chunking with Transformers).

    Supports both PyTorch GPU `ACTPolicyNet` (with optional `CompiledPolicyAccelerator`)
    and pure-NumPy chunk callables, wrapped in Chrono's Lean-4-verified convex
    `ActionChunkingWrapper` + `ActionNormalizer`.
    """

    def __init__(
        self,
        model: Any,
        *,
        chunk_horizon: int = 16,
        action_dim: int | None = None,
        exec_steps: int = 1,
        temporal_ensemble: bool = True,
        exp_weight_k: float = 0.01,
        action_normalizer: ActionNormalizer | None = None,
        action_low: float | Sequence[float] | np.ndarray = -1.0,
        action_high: float | Sequence[float] | np.ndarray = 1.0,
        accelerator: Any | None = None,
    ) -> None:
        self.model = model
        self.accelerator = accelerator
        self.chunk_horizon = int(getattr(model, "chunk_horizon", chunk_horizon))
        eff_act_dim = action_dim if action_dim is not None else getattr(model, "action_dim", None)
        if eff_act_dim is None:
            raise ValueError("action_dim must be provided when model does not define .action_dim")
        self.action_dim = int(eff_act_dim)
        self.action_normalizer = action_normalizer if action_normalizer is not None else ActionNormalizer(mode="none")
        self.action_low = np.broadcast_to(np.asarray(action_low, dtype=np.float32), (self.action_dim,)).copy()
        self.action_high = np.broadcast_to(np.asarray(action_high, dtype=np.float32), (self.action_dim,)).copy()

        self._chunker = ActionChunkingWrapper(
            self.predict_chunk,
            chunk_horizon=self.chunk_horizon,
            action_dim=self.action_dim,
            exec_steps=exec_steps,
            temporal_ensemble=temporal_ensemble,
            exp_weight_k=exp_weight_k,
            action_low=self.action_low,
            action_high=self.action_high,
        )

    def reset(self, batch_size: int, env_mask: np.ndarray | None = None) -> None:
        self._chunker.reset(batch_size, env_mask=env_mask)

    def predict_chunk(self, obs: dict[str, Any]) -> np.ndarray:
        dev = _try_get_module_device(self.model)
        if dev is not None:
            import torch  # type: ignore[import-not-found]

            prop = _ensure_torch_on_device(_extract_proprio(obs), dev, torch)
            img_raw = _extract_image(obs)
            has_vis = getattr(self.model, "visual_enc", None) is not None
            img_t = _prepare_image_nchw_torch(img_raw, dev, torch) if (has_vis and img_raw is not None) else None

            if self.accelerator is not None:
                raw = self.accelerator(prop, img_t) if img_t is not None else self.accelerator(prop)
            else:
                with torch.inference_mode():
                    if hasattr(self.model, "predict_chunk"):
                        raw = self.model.predict_chunk(prop, image=img_t)
                    else:
                        out = self.model(prop, image=img_t)
                        raw = out[0] if isinstance(out, tuple) else out
            chunk = _to_numpy(raw, dtype=np.float32)
        else:
            raw = self.model(obs)
            if isinstance(raw, tuple):
                raw = raw[0]
            chunk = _to_numpy(raw, dtype=np.float32)

        chunk = self.action_normalizer.unnormalize(chunk)
        return np.clip(chunk, self.action_low[None, None, :], self.action_high[None, None, :]).astype(np.float32)

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        return self._chunker.act(obs)


# ---------------------------------------------------------------------------
# Family 2 Adapter: ConsistencyFlowPolicyAdapter (1-Step & 2-Step Shortcut RF)
# ---------------------------------------------------------------------------

class ConsistencyFlowPolicyAdapter:
    """ChronoPolicy adapter for 1-step & 2-step Shortcut / Consistency Rectified-Flow policies.

    Generates full `[B, H, A]` action chunks in 1 or 2 NFEs (5x–10x faster than 10-step RF/DDIM),
    with Lean-4 convex `ActionChunkingWrapper` temporal ensembling and optional GPU acceleration.
    """

    def __init__(
        self,
        model_or_fn: Any,
        *,
        chunk_horizon: int = 8,
        action_dim: int | None = None,
        n_steps: int = 1,
        exec_steps: int = 1,
        temporal_ensemble: bool = True,
        exp_weight_k: float = 0.01,
        action_normalizer: ActionNormalizer | None = None,
        action_low: float | Sequence[float] | np.ndarray = -1.0,
        action_high: float | Sequence[float] | np.ndarray = 1.0,
        seed: int = 0,
        accelerator: Any | None = None,
    ) -> None:
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")
        self.model = model_or_fn
        self.accelerator = accelerator
        self.chunk_horizon = int(getattr(model_or_fn, "chunk_horizon", chunk_horizon))
        eff_act_dim = action_dim if action_dim is not None else getattr(model_or_fn, "action_dim", None)
        if eff_act_dim is None:
            raise ValueError("action_dim must be specified when model does not expose .action_dim")
        self.action_dim = int(eff_act_dim)
        self.n_steps = int(n_steps)
        self.action_normalizer = action_normalizer if action_normalizer is not None else ActionNormalizer(mode="none")
        self.action_low = np.broadcast_to(np.asarray(action_low, dtype=np.float32), (self.action_dim,)).copy()
        self.action_high = np.broadcast_to(np.asarray(action_high, dtype=np.float32), (self.action_dim,)).copy()
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        self._chunker = ActionChunkingWrapper(
            self.sample_chunk,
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

    def sample_chunk(
        self,
        obs: dict[str, Any],
        *,
        init_noise: Any | None = None,
    ) -> np.ndarray:
        dev = _try_get_module_device(self.model)
        if dev is not None:
            import torch  # type: ignore[import-not-found]

            cond = _ensure_torch_on_device(_extract_proprio(obs), dev, torch)
            B = int(cond.shape[0])
            has_vis = getattr(self.model, "visual_enc", None) is not None
            img_raw = _extract_image(obs)
            img_t = _prepare_image_nchw_torch(img_raw, dev, torch) if (has_vis and img_raw is not None) else None

            if init_noise is not None:
                x = _ensure_torch_on_device(init_noise, dev, torch)
            else:
                x = torch.randn((B, self.chunk_horizon, self.action_dim), device=dev, dtype=cond.dtype)

            dt = 1.0 / float(self.n_steps)
            dt_vec = torch.full((B,), dt, device=dev, dtype=cond.dtype)
            for k in range(self.n_steps):
                tau_vec = torch.full((B,), k * dt, device=dev, dtype=cond.dtype)
                if self.accelerator is not None:
                    v = (
                        self.accelerator(x, tau_vec, dt_vec, cond, img_t)
                        if img_t is not None
                        else self.accelerator(x, tau_vec, dt_vec, cond)
                    )
                else:
                    with torch.inference_mode():
                        v = self.model(x, tau_vec, dt_vec, cond, image=img_t)
                x = x + dt * v
            chunk = _to_numpy(x, dtype=np.float32)
        else:
            B = _extract_batch_size(obs)
            cond_np = _to_numpy(_extract_proprio(obs), dtype=np.float32)
            x_np = (
                _to_numpy(init_noise, dtype=np.float32).copy()
                if init_noise is not None
                else self._rng.standard_normal((B, self.chunk_horizon, self.action_dim)).astype(np.float32)
            )
            dt = 1.0 / float(self.n_steps)
            dt_vec_np = np.full((B,), dt, dtype=np.float32)
            for k in range(self.n_steps):
                tau_vec_np = np.full((B,), k * dt, dtype=np.float32)
                v_np = _to_numpy(self.model(x_np, tau_vec_np, dt_vec_np, cond_np), dtype=np.float32)
                x_np = x_np + dt * v_np
            chunk = x_np

        chunk = self.action_normalizer.unnormalize(chunk)
        return np.clip(chunk, self.action_low[None, None, :], self.action_high[None, None, :]).astype(np.float32)

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        return self._chunker.act(obs)


# ---------------------------------------------------------------------------
# Family 3 Adapter: WorldModelMPPIAdapter (GPU-Batched MPPI / CEM Planner)
# ---------------------------------------------------------------------------

class WorldModelMPPIAdapter:
    """GPU-Batched MPPI / CEM trajectory shooting planner over `LatentRSSMWorldModel` (or NumPy WM).

    Runs `B * K` parallel imagined trajectories x `H` horizon steps vectorized on GPU with
    warm-started shifted mean plans and strict `[action_low, action_high]` clamping.
    """

    def __init__(
        self,
        world_model: Any,
        *,
        action_dim: int | None = None,
        horizon: int = 8,
        num_samples: int = 64,
        num_iters: int = 3,
        num_elites: int = 16,
        temperature: float = 0.5,
        gamma: float = 0.99,
        init_std: float = 0.5,
        min_std: float = 0.05,
        momentum: float = 0.1,
        warm_start: bool = True,
        action_low: float | Sequence[float] | np.ndarray = -1.0,
        action_high: float | Sequence[float] | np.ndarray = 1.0,
        seed: int = 0,
        accelerator: Any | None = None,
    ) -> None:
        self.world_model = world_model
        self.accelerator = accelerator
        eff_act_dim = action_dim if action_dim is not None else getattr(world_model, "action_dim", None)
        if eff_act_dim is None:
            raise ValueError("action_dim must be specified when world_model does not define .action_dim")
        self.action_dim = int(eff_act_dim)
        self.horizon = max(1, int(horizon))
        self.num_samples = max(2, int(num_samples))
        self.num_iters = max(1, int(num_iters))
        self.num_elites = min(self.num_samples, max(1, int(num_elites)))
        self.temperature = float(temperature)
        self.gamma = float(gamma)
        self.init_std = float(init_std)
        self.min_std = float(min_std)
        self.momentum = float(momentum)
        self.warm_start = bool(warm_start)
        self.action_low = np.broadcast_to(np.asarray(action_low, dtype=np.float32), (self.action_dim,)).copy()
        self.action_high = np.broadcast_to(np.asarray(action_high, dtype=np.float32), (self.action_dim,)).copy()
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        self._B: int = 0
        self._plan_mean_np: np.ndarray | None = None
        self._plan_mean_t: Any | None = None

    def reset(self, batch_size: int, env_mask: np.ndarray | None = None) -> None:
        B = int(batch_size)
        if env_mask is None or B != self._B:
            self._B = B
            self._plan_mean_np = np.zeros((B, self.horizon, self.action_dim), dtype=np.float32)
            self._plan_mean_t = None
            if env_mask is None:
                self._rng = np.random.default_rng(self.seed)
        else:
            mask = np.asarray(env_mask, dtype=bool).reshape((B,))
            if self._plan_mean_np is not None:
                self._plan_mean_np[mask] = 0.0
            if self._plan_mean_t is not None:
                import torch  # type: ignore[import-not-found]

                m_t = torch.as_tensor(mask, device=self._plan_mean_t.device, dtype=torch.bool)
                self._plan_mean_t[m_t] = 0.0

    def _plan_torch(self, obs: dict[str, Any], dev: Any) -> np.ndarray:
        import torch  # type: ignore[import-not-found]

        prop = _ensure_torch_on_device(_extract_proprio(obs), dev, torch)
        B = int(prop.shape[0])
        if B != self._B:
            self.reset(B)

        has_vis = getattr(self.world_model, "visual_enc", None) is not None
        img_raw = _extract_image(obs)
        img_t = _prepare_image_nchw_torch(img_raw, dev, torch) if (has_vis and img_raw is not None) else None

        lo = torch.as_tensor(self.action_low, device=dev, dtype=torch.float32).view(1, 1, 1, self.action_dim)
        hi = torch.as_tensor(self.action_high, device=dev, dtype=torch.float32).view(1, 1, 1, self.action_dim)

        if self._plan_mean_t is None or self._plan_mean_t.shape[0] != B or self._plan_mean_t.device != dev:
            mean = torch.zeros((B, self.horizon, self.action_dim), device=dev, dtype=torch.float32)
        elif self.warm_start:
            mean = torch.zeros_like(self._plan_mean_t)
            if self.horizon > 1:
                mean[:, :-1, :] = self._plan_mean_t[:, 1:, :]
        else:
            mean = torch.zeros((B, self.horizon, self.action_dim), device=dev, dtype=torch.float32)

        std = torch.full((B, self.horizon, self.action_dim), self.init_std, device=dev, dtype=torch.float32)

        amp_enabled = (dev.type == "cuda") and (self.accelerator is None or getattr(self.accelerator, "amp", True))
        amp_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        with torch.inference_mode():
            with torch.amp.autocast(device_type="cuda" if dev.type == "cuda" else "cpu", dtype=amp_dtype, enabled=amp_enabled):
                z0 = self.world_model.encode(prop, image=img_t)

                for _ in range(self.num_iters):
                    eps = torch.randn((B, self.num_samples, self.horizon, self.action_dim), device=dev, dtype=torch.float32)
                    cand = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * eps, lo, hi)
                    if self.accelerator is not None:
                        _, _, returns = self.accelerator(z0, cand)
                    else:
                        _, _, returns = self.world_model.imagine_rollout(z0, cand, gamma=self.gamma)

                    returns_f32 = returns.to(torch.float32)
                    elite_vals, elite_idx = torch.topk(returns_f32, k=self.num_elites, dim=1)  # [B, E]
                    gather_idx = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(B, self.num_elites, self.horizon, self.action_dim)
                    elites = torch.gather(cand, dim=1, index=gather_idx)  # [B, E, H, A]

                    score = self.temperature * (elite_vals - elite_vals.max(dim=1, keepdim=True).values)
                    weights = torch.softmax(score, dim=1).view(B, self.num_elites, 1, 1)
                    new_mean = (weights * elites).sum(dim=1)
                    new_var = (weights * (elites - new_mean.unsqueeze(1)).pow(2)).sum(dim=1)
                    new_std = torch.clamp(torch.sqrt(new_var + 1e-6), min=self.min_std, max=2.0)

                    mean = self.momentum * mean + (1.0 - self.momentum) * new_mean
                    std = new_std

        self._plan_mean_t = mean.detach()
        act0 = torch.clamp(mean[:, 0, :], lo.view(1, -1), hi.view(1, -1))
        return _to_numpy(act0, dtype=np.float32)

    def _plan_numpy(self, obs: dict[str, Any]) -> np.ndarray:
        prop = _to_numpy(_extract_proprio(obs), dtype=np.float32)
        B = int(prop.shape[0])
        if B != self._B or self._plan_mean_np is None:
            self.reset(B)

        if self.warm_start and self._plan_mean_np is not None:
            mean = np.zeros_like(self._plan_mean_np)
            if self.horizon > 1:
                mean[:, :-1, :] = self._plan_mean_np[:, 1:, :]
        else:
            mean = np.zeros((B, self.horizon, self.action_dim), dtype=np.float32)
        std = np.full((B, self.horizon, self.action_dim), self.init_std, dtype=np.float32)

        lo = self.action_low[None, None, None, :]
        hi = self.action_high[None, None, None, :]

        z0 = self.world_model.encode(prop) if hasattr(self.world_model, "encode") else prop
        for _ in range(self.num_iters):
            eps = self._rng.standard_normal((B, self.num_samples, self.horizon, self.action_dim)).astype(np.float32)
            cand = np.clip(mean[:, None, :, :] + std[:, None, :, :] * eps, lo, hi)
            if hasattr(self.world_model, "imagine_rollout"):
                _, _, returns = self.world_model.imagine_rollout(z0, cand)
                returns = np.asarray(returns, dtype=np.float32)
            else:
                returns = np.asarray(self.world_model(z0, cand), dtype=np.float32)

            # Select top-K elites per env
            elite_idx = np.argsort(-returns, axis=1)[:, : self.num_elites]
            rows = np.arange(B)[:, None]
            elite_vals = returns[rows, elite_idx]  # [B, E]
            elites = cand[rows, elite_idx]  # [B, E, H, A]
            scaled = self.temperature * (elite_vals - np.max(elite_vals, axis=1, keepdims=True))
            w = np.exp(scaled)
            w = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-8)
            w4 = w[:, :, None, None]
            new_mean = np.sum(w4 * elites, axis=1)
            new_std = np.clip(np.sqrt(np.sum(w4 * (elites - new_mean[:, None, :, :]) ** 2, axis=1) + 1e-6), self.min_std, 2.0)
            mean = self.momentum * mean + (1.0 - self.momentum) * new_mean
            std = new_std

        self._plan_mean_np = mean.astype(np.float32, copy=False)
        return np.clip(mean[:, 0, :], self.action_low[None, :], self.action_high[None, :]).astype(np.float32)

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        dev = _try_get_module_device(self.world_model)
        if dev is not None:
            return self._plan_torch(obs, dev)
        return self._plan_numpy(obs)


# ---------------------------------------------------------------------------
# Family 4 Adapter: OffPolicySACAdapter (FastTD3 / SAC)
# ---------------------------------------------------------------------------

class OffPolicySACAdapter:
    """ChronoPolicy adapter for `FastTD3SACAgent` (and custom off-policy actors)."""

    def __init__(
        self,
        agent: Any,
        *,
        action_dim: int | None = None,
        deterministic: bool = True,
        action_normalizer: ActionNormalizer | None = None,
        action_low: float | Sequence[float] | np.ndarray = -1.0,
        action_high: float | Sequence[float] | np.ndarray = 1.0,
        accelerator: Any | None = None,
    ) -> None:
        self.agent = agent
        self.accelerator = accelerator
        self.deterministic = bool(deterministic)
        eff_dim = action_dim if action_dim is not None else getattr(agent, "action_dim", None)
        self.action_dim = int(eff_dim) if eff_dim is not None else None
        self.action_normalizer = action_normalizer if action_normalizer is not None else ActionNormalizer(mode="none")
        self.action_low = np.asarray(action_low, dtype=np.float32)
        self.action_high = np.asarray(action_high, dtype=np.float32)

    def reset(self, batch_size: int, env_mask: np.ndarray | None = None) -> None:
        if hasattr(self.agent, "reset") and callable(self.agent.reset):
            self.agent.reset(batch_size, env_mask=env_mask)

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        dev = _try_get_module_device(self.agent)
        if dev is not None:
            import torch  # type: ignore[import-not-found]

            prop = _ensure_torch_on_device(_extract_proprio(obs), dev, torch)
            has_vis = getattr(self.agent, "visual_enc", None) is not None
            img_raw = _extract_image(obs)
            img_t = _prepare_image_nchw_torch(img_raw, dev, torch) if (has_vis and img_raw is not None) else None
            if self.accelerator is not None and self.deterministic:
                act_t = self.accelerator(prop, img_t) if img_t is not None else self.accelerator(prop)
            else:
                with torch.inference_mode():
                    if hasattr(self.agent, "act_tensor"):
                        act_t, _ = self.agent.act_tensor(prop, image=img_t, deterministic=self.deterministic)
                    else:
                        act_t = self.agent(prop)
            act = _to_numpy(act_t, dtype=np.float32)
        else:
            raw = self.agent(obs)
            act = _to_numpy(raw[0] if isinstance(raw, tuple) else raw, dtype=np.float32)

        act = self.action_normalizer.unnormalize(act)
        return np.clip(act, self.action_low, self.action_high).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Family 5 Adapter: DecisionTransformerAdapter (Rolling Context Window)
# ---------------------------------------------------------------------------

class DecisionTransformerAdapter:
    """ChronoPolicy adapter for `DecisionTransformerNet` with rolling `(RTG, s, a, t)` context buffer."""

    def __init__(
        self,
        model: Any,
        *,
        obs_dim: int | None = None,
        action_dim: int | None = None,
        context_len: int | None = None,
        target_return: float = 100.0,
        return_scale: float = 1.0,
        action_low: float | Sequence[float] | np.ndarray = -1.0,
        action_high: float | Sequence[float] | np.ndarray = 1.0,
        accelerator: Any | None = None,
    ) -> None:
        self.model = model
        self.accelerator = accelerator
        self.obs_dim = int(obs_dim if obs_dim is not None else getattr(model, "obs_dim"))
        self.action_dim = int(action_dim if action_dim is not None else getattr(model, "action_dim"))
        self.context_len = int(context_len if context_len is not None else getattr(model, "context_len", 16))
        self.target_return = float(target_return)
        self.return_scale = max(1e-6, float(return_scale))
        self.action_low = np.broadcast_to(np.asarray(action_low, dtype=np.float32), (self.action_dim,)).copy()
        self.action_high = np.broadcast_to(np.asarray(action_high, dtype=np.float32), (self.action_dim,)).copy()

        self._B: int = 0
        self._rtg_buf: np.ndarray = np.zeros((0, self.context_len, 1), dtype=np.float32)
        self._state_buf: np.ndarray = np.zeros((0, self.context_len, self.obs_dim), dtype=np.float32)
        self._act_buf: np.ndarray = np.zeros((0, self.context_len, self.action_dim), dtype=np.float32)
        self._ts_buf: np.ndarray = np.zeros((0, self.context_len), dtype=np.int64)
        self._cur_rtg: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._cur_step: np.ndarray = np.zeros((0,), dtype=np.int64)

    def reset(
        self,
        batch_size: int,
        env_mask: np.ndarray | None = None,
        *,
        target_return: float | None = None,
    ) -> None:
        B = int(batch_size)
        tgt = float(target_return) if target_return is not None else self.target_return
        init_rtg = tgt / self.return_scale
        if env_mask is None or B != self._B:
            self._B = B
            self._rtg_buf = np.zeros((B, self.context_len, 1), dtype=np.float32)
            self._state_buf = np.zeros((B, self.context_len, self.obs_dim), dtype=np.float32)
            self._act_buf = np.zeros((B, self.context_len, self.action_dim), dtype=np.float32)
            self._ts_buf = np.zeros((B, self.context_len), dtype=np.int64)
            self._cur_rtg = np.full((B,), init_rtg, dtype=np.float32)
            self._cur_step = np.zeros((B,), dtype=np.int64)
        else:
            mask = np.asarray(env_mask, dtype=bool).reshape((B,))
            self._rtg_buf[mask] = 0.0
            self._state_buf[mask] = 0.0
            self._act_buf[mask] = 0.0
            self._ts_buf[mask] = 0
            self._cur_rtg[mask] = init_rtg
            self._cur_step[mask] = 0

    def observe_reward(self, rewards: np.ndarray | Sequence[float]) -> None:
        """Decrement remaining return-to-go by observed step rewards."""
        rew = _to_numpy(rewards, dtype=np.float32).reshape((self._B,))
        self._cur_rtg = self._cur_rtg - (rew / self.return_scale)

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        prop = _to_numpy(_extract_proprio(obs), dtype=np.float32)
        if prop.ndim == 1:
            prop = prop[None, :]
        B = int(prop.shape[0])
        if B != self._B:
            self.reset(B)

        # Optional per-step reward hook inside obs dict
        if isinstance(obs, dict) and "reward" in obs and obs["reward"] is not None:
            self.observe_reward(obs["reward"])

        # Roll context window left by 1 and write latest (RTG, state, placeholder_action=0, timestep)
        if self.context_len > 1:
            self._rtg_buf[:, :-1, :] = self._rtg_buf[:, 1:, :]
            self._state_buf[:, :-1, :] = self._state_buf[:, 1:, :]
            self._act_buf[:, :-1, :] = self._act_buf[:, 1:, :]
            self._ts_buf[:, :-1] = self._ts_buf[:, 1:]

        self._rtg_buf[:, -1, 0] = self._cur_rtg
        self._state_buf[:, -1, :] = prop[:, : self.obs_dim]
        self._act_buf[:, -1, :] = 0.0
        self._ts_buf[:, -1] = self._cur_step

        dev = _try_get_module_device(self.model)
        if dev is not None:
            import torch  # type: ignore[import-not-found]

            r_t = torch.as_tensor(self._rtg_buf, device=dev, dtype=torch.float32)
            s_t = torch.as_tensor(self._state_buf, device=dev, dtype=torch.float32)
            a_t = torch.as_tensor(self._act_buf, device=dev, dtype=torch.float32)
            ts_t = torch.as_tensor(self._ts_buf, device=dev, dtype=torch.long)
            if self.accelerator is not None:
                pred_seq = self.accelerator(r_t, s_t, a_t, ts_t)
            else:
                with torch.inference_mode():
                    pred_seq = self.model(r_t, s_t, a_t, ts_t)
            pred_last = _to_numpy(pred_seq[:, -1, :], dtype=np.float32)
        else:
            pred_seq = _to_numpy(
                self.model(self._rtg_buf, self._state_buf, self._act_buf, self._ts_buf),
                dtype=np.float32,
            )
            pred_last = pred_seq[:, -1, :] if pred_seq.ndim == 3 else pred_seq

        act = np.clip(pred_last, self.action_low[None, :], self.action_high[None, :]).astype(np.float32)
        self._act_buf[:, -1, :] = act
        self._cur_step += 1
        return act


# ---------------------------------------------------------------------------
# Family 6: OpenWeightsVLMClient & PhotorealisticVLMEvaluator
# ---------------------------------------------------------------------------

def _extract_json_candidates(raw_text: str) -> list[str]:
    text = raw_text.strip()
    cands: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*([\{\[].*?[\}\]])\s*```", text, flags=re.S | re.I):
        cands.append(m.group(1))
    cands.append(text)
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        l_idx = text.find(open_ch)
        r_idx = text.rfind(close_ch)
        if l_idx != -1 and r_idx > l_idx:
            cands.append(text[l_idx : r_idx + 1])
    return cands


def _encode_rgb_png_base64(image_rgb: np.ndarray) -> str:
    arr = np.asarray(image_rgb, dtype=np.uint8)
    try:
        from PIL import Image  # type: ignore[import-not-found]

        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except ImportError:
        # Pure-stdlib uncompressed PNG encoder fallback
        import struct
        import zlib

        H, W, _ = arr.shape
        raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(H))

        def _chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
        return base64.b64encode(png).decode("ascii")


def compute_bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Exact 2D IoU for `[x1, y1, x2, y2]` bounding boxes in any shared coordinate frame."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    ax1, ax2 = min(ax1, ax2), max(ax1, ax2)
    ay1, ay2 = min(ay1, ay2), max(ay1, ay2)
    bx1, bx2 = min(bx1, bx2), max(bx1, bx2)
    by1, by2 = min(by1, by2), max(by1, by2)

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 1e-12:
        return 0.0
    return float(inter / union)


def _normalize_bbox_xyxy(
    coords: Sequence[float],
    *,
    image_wh: tuple[int, int] | None = None,
) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in coords[:4]]
    m = max(abs(x1), abs(y1), abs(x2), abs(y2))
    if m <= 1.05:
        sx, sy = 1.0, 1.0
    elif m <= 1005.0 and (image_wh is None or max(image_wh) <= 1005):
        # Qwen2.5-VL / Qwen2-VL native 0..1000 normalized coordinate convention
        sx, sy = 1000.0, 1000.0
    elif image_wh is not None and image_wh[0] > 0 and image_wh[1] > 0:
        sx, sy = float(image_wh[0]), float(image_wh[1])
    else:
        sx, sy = 1000.0, 1000.0

    nx1 = max(0.0, min(1.0, x1 / sx))
    ny1 = max(0.0, min(1.0, y1 / sy))
    nx2 = max(0.0, min(1.0, x2 / sx))
    ny2 = max(0.0, min(1.0, y2 / sy))
    return [min(nx1, nx2), min(ny1, ny2), max(nx1, nx2), max(ny1, ny2)]


def parse_grounding_json(
    raw_response: Any,
    *,
    image_wh: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Parse VLM 2D grounding JSON (`0..1000` or `0..1` coords) into normalized `[x1, y1, x2, y2]`."""
    parsed_obj: Any = None
    if isinstance(raw_response, (dict, list)):
        parsed_obj = raw_response
    elif isinstance(raw_response, str):
        for cand in _extract_json_candidates(raw_response):
            try:
                parsed_obj = json.loads(cand)
                break
            except Exception:
                continue

    items: list[dict[str, Any]] = []
    if isinstance(parsed_obj, dict):
        if "objects" in parsed_obj and isinstance(parsed_obj["objects"], list):
            raw_list = parsed_obj["objects"]
        elif "detections" in parsed_obj and isinstance(parsed_obj["detections"], list):
            raw_list = parsed_obj["detections"]
        elif any(k in parsed_obj for k in ("bbox", "bbox_2d", "bbox_xyxy", "box")):
            raw_list = [parsed_obj]
        else:
            # Handle {"label": [x1, y1, x2, y2], ...} shorthand
            raw_list = [
                {"label": k, "bbox": v}
                for k, v in parsed_obj.items()
                if isinstance(v, (list, tuple)) and len(v) == 4
            ]
    elif isinstance(parsed_obj, list):
        raw_list = parsed_obj
    else:
        raw_list = []

    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        raw_box = None
        for bk in ("bbox", "bbox_2d", "bbox_xyxy", "box", "box_2d"):
            if bk in entry and isinstance(entry[bk], (list, tuple)) and len(entry[bk]) >= 4:
                raw_box = entry[bk]
                break
        if raw_box is None:
            continue
        try:
            norm_box = _normalize_bbox_xyxy(raw_box, image_wh=image_wh)
        except (TypeError, ValueError):
            continue
        label = str(entry.get("label", entry.get("name", entry.get("object", "object")))).strip()
        items.append({"label": label, "bbox_xyxy": norm_box, "raw_bbox": [float(v) for v in raw_box[:4]]})

    # Fallback regex for Qwen-style `label: [x1, y1, x2, y2]` if JSON parsing produced nothing
    if not items and isinstance(raw_response, str):
        for m in re.finditer(
            r'["\']?([A-Za-z0-9_\- ]{2,40})["\']?\s*[:\-]\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
            raw_response,
        ):
            lbl = m.group(1).strip()
            coords = [float(m.group(i)) for i in range(2, 6)]
            items.append({"label": lbl, "bbox_xyxy": _normalize_bbox_xyxy(coords, image_wh=image_wh), "raw_bbox": coords})

    return {"objects": items, "_parsed_ok": len(items) > 0}


def parse_physics_qa_json(raw_response: Any) -> dict[str, Any]:
    """Parse structured physics/deformable-state QA JSON `{"answer", "confidence", "reasoning"}`."""
    if isinstance(raw_response, dict):
        return {
            "answer": raw_response.get("answer", ""),
            "confidence": float(raw_response.get("confidence", 1.0)),
            "reasoning": str(raw_response.get("reasoning", "")),
            "_parsed_ok": "answer" in raw_response,
        }
    if not isinstance(raw_response, str):
        return {"answer": "", "confidence": 0.0, "reasoning": "", "_parsed_ok": False}

    for cand in _extract_json_candidates(raw_response):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "answer" in obj:
                return {
                    "answer": obj["answer"],
                    "confidence": float(obj.get("confidence", 1.0)),
                    "reasoning": str(obj.get("reasoning", "")),
                    "_parsed_ok": True,
                }
        except Exception:
            continue

    # Clean fallback extraction if model responded in plain text
    txt = raw_response.strip()
    m = re.search(r"(?:answer\s*[:=]\s*)([A-Za-z0-9_\.\-]+)", txt, flags=re.I)
    ans = m.group(1) if m else (txt.split()[0].strip(".,:;\"'") if txt else "")
    return {"answer": ans, "confidence": 0.5, "reasoning": txt, "_parsed_ok": False}


def parse_subgoal_plan_json(raw_response: Any, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    """Parse closed-loop subgoal planning JSON `{"target", "action", "waypoint_xy", "done", "reasoning"}`."""
    default = {
        "stage": "approach",
        "target": "object",
        "action": "hold",
        "waypoint_xy": [0.0, 0.0],
        "dx": 0.0,
        "dy": 0.0,
        "done": False,
        "reasoning": "",
    }
    if fallback is not None:
        default.update(fallback)
    parsed = parse_vlm_subgoal(raw_response, fallback=default)
    # Normalize waypoint_xy <-> (dx, dy)
    if "waypoint_xy" in parsed and isinstance(parsed["waypoint_xy"], (list, tuple)) and len(parsed["waypoint_xy"]) >= 2:
        wp = [float(parsed["waypoint_xy"][0]), float(parsed["waypoint_xy"][1])]
        parsed["waypoint_xy"] = wp
        if "dx" not in raw_response if isinstance(raw_response, dict) else True:
            parsed.setdefault("dx", wp[0])
            parsed.setdefault("dy", wp[1])
    elif "dx" in parsed and "dy" in parsed:
        parsed["waypoint_xy"] = [float(parsed["dx"]), float(parsed["dy"])]
    parsed["done"] = bool(parsed.get("done", False))
    parsed["action"] = str(parsed.get("action", "hold")).strip().lower()
    parsed["target"] = str(parsed.get("target", "object")).strip()
    parsed["reasoning"] = str(parsed.get("reasoning", "")).strip()
    return parsed


class OpenWeightsVLMClient:
    """Unified VLM client for local HuggingFace GPUs (`Qwen2.5-VL`, `Qwen2-VL`, `SmolVLM`) & OpenAI HTTP."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        *,
        backend: Literal["hf", "openai_http", "callable"] = "hf",
        api_base: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        infer_fn: Callable[[np.ndarray, str], str] | None = None,
        dtype: str = "auto",
        device_map: str = "auto",
        timeout_s: float = 60.0,
    ) -> None:
        self.model_id = str(model_id)
        self.backend = backend
        self.api_base = str(api_base).rstrip("/")
        self.api_key = str(api_key)
        self.infer_fn = infer_fn
        self.dtype = str(dtype)
        self.device_map = str(device_map)
        self.timeout_s = float(timeout_s)
        self._hf_model: Any = None
        self._hf_processor: Any = None

        if backend == "callable" and infer_fn is None:
            raise ValueError("backend='callable' requires infer_fn(image_rgb, prompt) -> str")

    def _ensure_hf_loaded(self) -> None:
        if self._hf_model is not None:
            return
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]

        if self.dtype == "auto":
            torch_dtype = (
                torch.bfloat16
                if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
                else (torch.float16 if torch.cuda.is_available() else torch.float32)
            )
        else:
            torch_dtype = getattr(torch, self.dtype)

        mid_low = self.model_id.lower()
        if "qwen2.5-vl" in mid_low and hasattr(transformers, "Qwen2_5_VLForConditionalGeneration"):
            model_cls = transformers.Qwen2_5_VLForConditionalGeneration
        elif "qwen2-vl" in mid_low and hasattr(transformers, "Qwen2VLForConditionalGeneration"):
            model_cls = transformers.Qwen2VLForConditionalGeneration
        elif hasattr(transformers, "AutoModelForImageTextToText"):
            model_cls = transformers.AutoModelForImageTextToText
        else:
            model_cls = transformers.AutoModelForVision2Seq

        self._hf_processor = transformers.AutoProcessor.from_pretrained(self.model_id)
        self._hf_model = model_cls.from_pretrained(
            self.model_id,
            torch_dtype=torch_dtype,
            device_map=self.device_map,
        )
        self._hf_model.eval()

    def query(
        self,
        image_rgb: np.ndarray,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        arr = np.asarray(image_rgb, dtype=np.uint8)
        if self.backend == "callable":
            assert self.infer_fn is not None
            return str(self.infer_fn(arr, prompt))

        if self.backend == "openai_http":
            b64 = _encode_rgb_png_base64(arr)
            messages: list[dict[str, Any]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            )
            payload = {
                "model": self.model_id,
                "messages": messages,
                "max_tokens": int(max_new_tokens),
                "temperature": float(temperature),
            }
            req = urllib.request.Request(
                f"{self.api_base}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"])

        # Local HuggingFace GPU inference (`Qwen2.5-VL`, `Qwen2-VL`, `SmolVLM`)
        self._ensure_hf_loaded()
        import torch  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]

        pil_img = Image.fromarray(arr)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt},
                ],
            }
        )
        text = self._hf_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._hf_processor(text=[text], images=[pil_img], padding=True, return_tensors="pt")
        dev = next(self._hf_model.parameters()).device
        inputs = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inputs.items()}
        gen_kwargs: dict[str, Any] = {"max_new_tokens": int(max_new_tokens)}
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            out_ids = self._hf_model.generate(**inputs, **gen_kwargs)
        in_len = int(inputs["input_ids"].shape[1])
        trimmed = out_ids[:, in_len:]
        return str(self._hf_processor.batch_decode(trimmed, skip_special_tokens=True)[0]).strip()


class PhotorealisticVLMEvaluator:
    """Quantitative VLM benchmark harness for 2D grounding IoU, Physics QA, and Closed-Loop Subgoal Planning."""

    def __init__(self, client: OpenWeightsVLMClient | None = None) -> None:
        self.client = client

    @staticmethod
    def build_grounding_prompt(
        target_labels: Sequence[str],
        *,
        coord_scale: Literal["0..1000", "0..1"] = "0..1000",
    ) -> str:
        lbl_str = ", ".join(f'"{lbl}"' for lbl in target_labels)
        if coord_scale == "0..1000":
            scale_desc = "integer coordinates in [0, 1000] where [0,0] is top-left and [1000,1000] is bottom-right"
        else:
            scale_desc = "normalized float coordinates in [0.0, 1.0]"
        return (
            f"Locate the following visible objects in the image: [{lbl_str}]. "
            f"Return STRICT JSON only with schema "
            f'{{"objects": [{{"label": "<exact label>", "bbox": [x1, y1, x2, y2]}}]}} '
            f"using {scale_desc}. Do not include extra commentary."
        )

    @staticmethod
    def _match_label(pred_label: str, gt_label: str) -> float:
        p = re.sub(r"[^a-z0-9]+", " ", pred_label.lower()).strip()
        g = re.sub(r"[^a-z0-9]+", " ", gt_label.lower()).strip()
        if not p or not g:
            return 0.0
        if p == g:
            return 1.0
        if p in g or g in p:
            return 0.8
        p_toks, g_toks = set(p.split()), set(g.split())
        inter = len(p_toks & g_toks)
        return float(inter) / float(max(1, len(p_toks | g_toks)))

    @classmethod
    def evaluate_grounding(
        cls,
        pred_raw_or_parsed: Any,
        gt_boxes_or_seg: Any,
        id_to_label: dict[int, str] | None = None,
        *,
        image_wh: tuple[int, int] | None = None,
        iou_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Compute exact per-object & mean 2D IoU against `extract_semantic_bboxes_2d` ground truth."""
        if isinstance(gt_boxes_or_seg, np.ndarray):
            gt_boxes = extract_semantic_bboxes_2d(gt_boxes_or_seg, id_to_label)
            if image_wh is None and gt_boxes_or_seg.ndim == 2:
                image_wh = (int(gt_boxes_or_seg.shape[1]), int(gt_boxes_or_seg.shape[0]))
        else:
            gt_boxes = list(gt_boxes_or_seg)

        if isinstance(pred_raw_or_parsed, dict) and "objects" in pred_raw_or_parsed and "_parsed_ok" in pred_raw_or_parsed:
            parsed = pred_raw_or_parsed
        else:
            parsed = parse_grounding_json(pred_raw_or_parsed, image_wh=image_wh)
        preds = parsed["objects"]

        per_object: list[dict[str, Any]] = []
        used_pred: set[int] = set()
        ious: list[float] = []
        hits = 0

        for gt in gt_boxes:
            gt_lbl = str(gt["label"])
            gt_box = gt["bbox_xyxy"]
            best_idx = -1
            best_score = -1.0
            best_iou = 0.0

            for pi, pr in enumerate(preds):
                if pi in used_pred:
                    continue
                lbl_sim = cls._match_label(pr["label"], gt_lbl)
                iou = compute_bbox_iou(pr["bbox_xyxy"], gt_box)
                if lbl_sim >= 0.4:
                    score = lbl_sim + iou
                    if score > best_score:
                        best_score = score
                        best_idx = pi
                        best_iou = iou

            # If no label match, allow best-IoU fallback match only when IoU > 0.1
            if best_idx < 0:
                for pi, pr in enumerate(preds):
                    if pi in used_pred:
                        continue
                    iou = compute_bbox_iou(pr["bbox_xyxy"], gt_box)
                    if iou > best_iou and iou > 0.1:
                        best_iou = iou
                        best_idx = pi

            if best_idx >= 0:
                used_pred.add(best_idx)
                matched_pred = preds[best_idx]
            else:
                matched_pred = None
                best_iou = 0.0

            ious.append(best_iou)
            if best_iou >= float(iou_threshold):
                hits += 1
            per_object.append(
                {
                    "label": gt_lbl,
                    "gt_bbox_xyxy": list(gt_box),
                    "pred_bbox_xyxy": list(matched_pred["bbox_xyxy"]) if matched_pred is not None else None,
                    "pred_label": matched_pred["label"] if matched_pred is not None else None,
                    "iou": best_iou,
                    "pass": best_iou >= float(iou_threshold),
                }
            )

        n_gt = len(gt_boxes)
        return {
            "mean_iou": float(np.mean(ious)) if ious else 0.0,
            "acc_at_50": float(hits) / float(n_gt) if n_gt > 0 else 0.0,
            "iou_threshold": float(iou_threshold),
            "gt_count": n_gt,
            "pred_count": len(preds),
            "matched_count": sum(1 for r in per_object if r["pred_bbox_xyxy"] is not None),
            "parsed_ok": bool(parsed["_parsed_ok"]),
            "per_object": per_object,
        }

    @staticmethod
    def build_physics_qa_prompt(question: str, *, choices: Sequence[str] | None = None) -> str:
        choice_txt = f" Valid answers: {', '.join(choices)}." if choices else ""
        return (
            f"Inspect the robotics scene carefully and answer the physics / deformable-state question:\n"
            f"Question: {question}{choice_txt}\n"
            f'Return STRICT JSON only: {{"answer": "<concise answer>", "confidence": 0.95, "reasoning": "<1 sentence>"}}'
        )

    @staticmethod
    def _score_single_qa(pred_ans: Any, expected: Any, q_type: str = "exact", tolerance: float = 0.15) -> bool:
        if q_type == "numeric":
            try:
                p_num = float(re.findall(r"-?\d+(?:\.\d+)?", str(pred_ans))[0])
                e_num = float(expected)
                return abs(p_num - e_num) <= float(tolerance)
            except Exception:
                return False

        p_norm = re.sub(r"[^a-z0-9]+", " ", str(pred_ans).lower()).strip()
        if isinstance(expected, (list, tuple, set)):
            exp_list = [re.sub(r"[^a-z0-9]+", " ", str(e).lower()).strip() for e in expected]
        else:
            exp_list = [re.sub(r"[^a-z0-9]+", " ", str(expected).lower()).strip()]

        if q_type == "boolean":
            yes_set = {"yes", "true", "1", "y"}
            no_set = {"no", "false", "0", "n"}
            p_b = True if p_norm in yes_set else (False if p_norm in no_set else None)
            e_b = True if exp_list[0] in yes_set else (False if exp_list[0] in no_set else None)
            return (p_b is not None) and (p_b == e_b)

        return any((p_norm == e) or (e in p_norm) or (p_norm in e and len(p_norm) >= 2) for e in exp_list if e)

    @classmethod
    def evaluate_physics_qa(
        cls,
        responses: Sequence[Any],
        qa_items: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Score a batch of VLM physics & deformable-state QA responses against ground truth."""
        if len(responses) != len(qa_items):
            raise ValueError(f"Expected {len(qa_items)} responses, got {len(responses)}")
        results: list[dict[str, Any]] = []
        n_correct = 0
        n_parsed = 0
        for resp, item in zip(responses, qa_items):
            parsed = parse_physics_qa_json(resp)
            if parsed["_parsed_ok"]:
                n_parsed += 1
            q_type = str(item.get("type", "exact"))
            tol = float(item.get("tolerance", 0.15))
            ok = cls._score_single_qa(parsed["answer"], item["expected"], q_type=q_type, tolerance=tol)
            if ok:
                n_correct += 1
            results.append(
                {
                    "question": item.get("question", ""),
                    "expected": item["expected"],
                    "predicted": parsed["answer"],
                    "correct": ok,
                    "parsed_ok": parsed["_parsed_ok"],
                    "confidence": parsed["confidence"],
                    "reasoning": parsed["reasoning"],
                }
            )
        n = len(qa_items)
        return {
            "accuracy": float(n_correct) / float(n) if n > 0 else 0.0,
            "correct": n_correct,
            "total": n,
            "parse_rate": float(n_parsed) / float(n) if n > 0 else 0.0,
            "items": results,
        }

    @staticmethod
    def build_subgoal_plan_prompt(
        instruction: str,
        *,
        scene_graph: dict[str, Any] | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> str:
        ctx_parts = [f"Task instruction: {instruction}"]
        if scene_graph is not None:
            ctx_parts.append(f"Visible objects: {json.dumps(scene_graph.get('objects', []))}")
        if telemetry is not None:
            ctx_parts.append(f"Physics telemetry: {json.dumps(telemetry)}")
        ctx_parts.append(
            "Plan the next closed-loop robot subgoal. Return STRICT JSON only with schema: "
            '{"stage": "<approach|push|compress|place|done>", "target": "<object>", '
            '"action": "<approach|push|grasp|compress|release|hold|done>", '
            '"waypoint_xy": [x_m, y_m], "dx": 0.0, "dy": 0.0, "done": false, "reasoning": "<1 sentence>"}'
        )
        return "\n".join(ctx_parts)

    @staticmethod
    def evaluate_subgoal_plan(
        raw_response: Any,
        *,
        expected_target: str | None = None,
        expected_actions: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        parsed = parse_subgoal_plan_json(raw_response)
        target_ok = True
        if expected_target is not None:
            target_ok = expected_target.lower() in parsed["target"].lower()
        action_ok = True
        if expected_actions is not None:
            action_ok = parsed["action"].lower() in {a.lower() for a in expected_actions}
        wp = parsed.get("waypoint_xy", [0.0, 0.0])
        wp_finite = isinstance(wp, list) and len(wp) == 2 and all(math.isfinite(float(v)) for v in wp)
        return {
            "plan": parsed,
            "parsed_ok": bool(parsed.get("_parsed_ok", False)),
            "target_match": target_ok,
            "action_match": action_ok,
            "waypoint_finite": wp_finite,
            "valid": bool(parsed.get("_parsed_ok", False)) and target_ok and action_ok and wp_finite,
        }

    def run_eval_suite(
        self,
        image_rgb: np.ndarray,
        *,
        gt_boxes_or_seg: Any | None = None,
        id_to_label: dict[int, str] | None = None,
        qa_items: Sequence[dict[str, Any]] | None = None,
        plan_instruction: str | None = None,
        scene_graph: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run grounding, physics QA, and subgoal planning end-to-end against `self.client`."""
        if self.client is None:
            raise RuntimeError("PhotorealisticVLMEvaluator.run_eval_suite requires an OpenWeightsVLMClient")
        H, W = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        out: dict[str, Any] = {}

        if gt_boxes_or_seg is not None:
            gt_boxes = (
                extract_semantic_bboxes_2d(gt_boxes_or_seg, id_to_label)
                if isinstance(gt_boxes_or_seg, np.ndarray)
                else list(gt_boxes_or_seg)
            )
            labels = [b["label"] for b in gt_boxes]
            g_prompt = self.build_grounding_prompt(labels)
            g_raw = self.client.query(image_rgb, g_prompt)
            out["grounding"] = self.evaluate_grounding(g_raw, gt_boxes, image_wh=(W, H))

        if qa_items:
            qa_resps = [
                self.client.query(image_rgb, self.build_physics_qa_prompt(it["question"], choices=it.get("choices")))
                for it in qa_items
            ]
            out["physics_qa"] = self.evaluate_physics_qa(qa_resps, qa_items)

        if plan_instruction:
            p_prompt = self.build_subgoal_plan_prompt(plan_instruction, scene_graph=scene_graph)
            p_raw = self.client.query(image_rgb, p_prompt)
            out["subgoal_plan"] = self.evaluate_subgoal_plan(p_raw)

        return out


__all__ = [
    "ACTPolicyAdapter",
    "ACTPolicyNet",
    "ConsistencyFlowPolicyAdapter",
    "DecisionTransformerAdapter",
    "DecisionTransformerNet",
    "FastTD3SACAgent",
    "LatentRSSMWorldModel",
    "OffPolicySACAdapter",
    "OpenWeightsVLMClient",
    "PhotorealisticVLMEvaluator",
    "ShortcutConsistencyFlowNet",
    "WorldModelMPPIAdapter",
    "compute_bbox_iou",
    "parse_grounding_json",
    "parse_physics_qa_json",
    "parse_subgoal_plan_json",
]
