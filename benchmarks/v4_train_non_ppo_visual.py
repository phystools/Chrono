#!/usr/bin/env python3
"""Chrono V4 Render2Sim2Real — Non-PPO Visuomotor Diffusion & VLA Training Showcase.

Trains TWO genuine NON-PPO / NON-RL embodied-AI policies end-to-end on Colab GPU
using live Chrono V4 GPU Render2Sim2Real RGB-D camera observations (`64x64`),
randomized `VisualDRConfig` lighting/textures/sensor noise, and live V3 deformable
XPBD soft-body objects (`ChronoSoftBodyGPU`):

  1. Model A — Visuomotor Rectified-Flow / Diffusion Action-Chunking Policy
     Task: Visual Push-to-Target with Deformable V3 Soft-Body Gel Cube Obstacle.
     Architecture: 4-stage RGB-D CNN + Spatial Softmax + FiLM-conditioned Residual MLP
     velocity field `v_theta(a_tau, tau | rgb_d, proprio)`, trained with pure supervised
     Conditional Flow Matching MSE loss `||v_theta - (a_1 - a_0)||^2`.
     Evaluated closed-loop via `DiffusionPolicyAdapter(mode="rectified_flow", n_steps=10)`
     + Lean-verified convex `ActionChunkingWrapper`.

  2. Model B — Language-Conditioned VLA (Vision-Language-Action) Action-Chunking Policy
     Task: Multi-Task Language-Guided Reaching across randomized object layouts & VisualDR:
       - "reach cyan sphere"
       - "reach gold box"
       - "reach magenta gel cube" (live V3 deformable soft body)
     Architecture: Language-FiLM RGB-D CNN + Spatial Softmax + Learned Token Transformer
     Language Encoder + Dual Supervised BC + Flow-Matching Action-Chunk Head `[H=8, A=2]`.
     Evaluated closed-loop via `VLAAdapter` + `ActionChunkingWrapper`.

Outputs:
  - `v4_non_ppo_results.json`
  - `v4_non_ppo_training_showcase.mp4`  (1280x720 @ 24 fps, H.264 yuv420p)
  - `v4_non_ppo_training_showcase.gif`
  - `v4_non_ppo_training_filmstrip.png` (3x4 Epoch 0 / Mid / Converged visual grid)
  - `v4_render_throughput_and_curves.png` (Render throughput + loss & closed-loop curves)
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

from chrono import (
    ActionChunkingWrapper,
    CameraSpec,
    ChronoRendererGPU,
    ChronoSoftBodyGPU,
    DiffusionPolicyAdapter,
    RigidPrimitive,
    SoftBodyMaterial,
    VLAAdapter,
    VisualDRConfig,
    extract_semantic_bboxes_2d,
    make_tet_box,
    pack_rigid_primitives,
)


# ---------------------------------------------------------------------------
# 0. Helpers: Chrono V4 SDK Glue, Seeds, Colormaps & Typography
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cam_vec16(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    width: int,
    height: int,
    fov_y_deg: float = 54.0,
) -> np.ndarray:
    cam = CameraSpec.look_at(
        eye=eye,
        target=target,
        up=(0.0, 0.0, 1.0),
        fov_y_deg=fov_y_deg,
        width=width,
        height=height,
    )
    if hasattr(cam, "to_array"):
        arr = np.asarray(cam.to_array(), dtype=np.float32)
    elif hasattr(cam, "as_array"):
        arr = np.asarray(cam.as_array(), dtype=np.float32)
    else:
        arr = np.asarray(cam, dtype=np.float32)
    return arr.reshape(16)


def _sample_dr(dr_cfg: VisualDRConfig, B: int, rng: np.random.Generator) -> np.ndarray:
    arr = dr_cfg.sample_batch(B, rng)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _make_dr_config(noise_scale: float = 1.0) -> VisualDRConfig:
    """Build a realistic VisualDRConfig resilient to minor field-name variations."""
    sig = inspect.signature(VisualDRConfig)
    params = set(sig.parameters.keys())
    wanted: dict[str, Any] = {
        "sun_azimuth_deg": (0.0, 360.0),
        "sun_elevation_deg": (32.0, 72.0),
        "exposure_range": (0.88, 1.20),
        "rgb_noise_std": 0.014 * noise_scale,
        "depth_noise_std": 0.008 * noise_scale,
        "rgb_noise_std_range": (0.004 * noise_scale, 0.018 * noise_scale),
        "depth_noise_std_range": (0.002 * noise_scale, 0.010 * noise_scale),
        "floor_z": 0.0,
        "depth_min": 0.25,
        "depth_max": 3.5,
    }
    kwargs = {k: v for k, v in wanted.items() if k in params}
    return VisualDRConfig(**kwargs)


def _make_renderer(
    B: int,
    width: int,
    height: int,
    max_geoms: int,
    max_verts: int,
    max_tris: int,
    backend: str = "auto",
) -> ChronoRendererGPU:
    return ChronoRendererGPU(
        B=B,
        n_cams=1,
        width=width,
        height=height,
        max_geoms=max_geoms,
        max_verts=max_verts,
        max_tris=max_tris,
        backend=backend,
    )


def _sync_or_set_mesh(
    renderer: ChronoRendererGPU,
    soft_sim: ChronoSoftBodyGPU,
    surface_tris: np.ndarray,
    mesh_mat_8: np.ndarray,
) -> None:
    """Upload live V3 deformed soft-body mesh to ChronoRendererGPU."""
    pos = soft_sim.get_state()["pos"]  # [B, V, 3] float32
    renderer.set_mesh(
        np.ascontiguousarray(pos, dtype=np.float32),
        np.ascontiguousarray(surface_tris, dtype=np.int32),
        np.ascontiguousarray(mesh_mat_8, dtype=np.float32),
    )


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def depth_to_colormap_u8(depth_hw: np.ndarray, d_min: float = 0.85, d_max: float = 2.65) -> np.ndarray:
    """Convert metric depth [H, W] to crisp perceptual Turbo colormap uint8 [H, W, 3]."""
    norm = np.clip((depth_hw - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0)
    # Invert so closer objects are brighter/warmer
    rgba = matplotlib.colormaps["turbo"](1.0 - norm)
    return (rgba[:, :, :3] * 255.0).astype(np.uint8)


SEG_PALETTE: dict[int, tuple[int, int, int]] = {
    -1: (18, 22, 34),      # sky
    0: (34, 41, 56),       # floor
    1: (92, 108, 134),     # walls / end-effector
    2: (36, 214, 238),     # pusher / cyan sphere
    3: (244, 186, 48),     # puck / gold box
    4: (66, 222, 132),     # goal / magenta gel (overridden per task)
    5: (238, 72, 188),     # soft-body gel cube
}


def seg_to_rgb_with_bboxes(
    seg_hw: np.ndarray,
    id_to_label: dict[int, str],
    palette_override: dict[int, tuple[int, int, int]] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Colorize semantic segmentation + draw live VLM 2D bounding boxes from `extract_semantic_bboxes_2d`."""
    pal = dict(SEG_PALETTE)
    if palette_override:
        pal.update(palette_override)

    H, W = seg_hw.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:, :] = pal[-1]
    for sid, col in pal.items():
        if sid == -1:
            continue
        mask = seg_hw == sid
        if np.any(mask):
            rgb[mask] = col

    # Call official Chrono V4 extract_semantic_bboxes_2d
    bboxes_raw = extract_semantic_bboxes_2d(seg_hw[None, None, :, :], id_to_label)
    boxes = bboxes_raw[0][0] if (isinstance(bboxes_raw, list) and bboxes_raw and isinstance(bboxes_raw[0], list)) else (
        bboxes_raw[0] if isinstance(bboxes_raw, list) and bboxes_raw else []
    )
    if isinstance(boxes, dict):
        boxes = list(boxes.values())

    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    font = _load_font(max(10, H // 22), bold=True)
    for b in boxes:
        if not isinstance(b, dict):
            continue
        lbl = str(b.get("label", b.get("name", "")))
        if lbl in ("floor", "walls", "sky", ""):
            continue
        xyxy = b.get("bbox_xyxy", b.get("bbox", None))
        if xyxy is None or len(xyxy) != 4:
            continue
        x0, y0, x1, y1 = [float(v) for v in xyxy]
        # Handle normalized [0, 1] vs pixel coordinates cleanly
        if max(x1, y1) <= 1.05:
            px0, py0, px1, py1 = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)
        else:
            px0, py0, px1, py1 = int(x0), int(y0), int(x1), int(y1)
        px0 = max(1, min(W - 2, px0))
        py0 = max(1, min(H - 2, py0))
        px1 = max(px0 + 2, min(W - 2, px1))
        py1 = max(py0 + 2, min(H - 2, py1))
        sid = int(b.get("seg_id", b.get("id", 2)))
        col = pal.get(sid, (255, 255, 255))
        bright = tuple(min(255, int(c * 1.15 + 35)) for c in col)
        draw.rectangle([px0, py0, px1, py1], outline=bright, width=2)
        ty = max(1, py0 - max(12, H // 18))
        draw.rectangle([px0, ty, min(W - 1, px0 + len(lbl) * 7 + 8), ty + max(12, H // 18)], fill=(12, 16, 26))
        draw.text((px0 + 3, ty + 1), lbl, fill=bright, font=font)

    return np.asarray(img, dtype=np.uint8), boxes


# ---------------------------------------------------------------------------
# 1. Batched GPU Visual Environments (Task A: Push+SoftBody, Task B: VLA Reach)
# ---------------------------------------------------------------------------

def _pack_arena_walls(geom_buf: np.ndarray, start_idx: int) -> int:
    """Write 4 sleek low border walls into geom_buf[B, G, 20]."""
    walls = [
        ((0.0, 0.74, 0.035), (0.76, 0.025, 0.035)),
        ((0.0, -0.74, 0.035), (0.76, 0.025, 0.035)),
        ((0.74, 0.0, 0.035), (0.025, 0.74, 0.035)),
        ((-0.74, 0.0, 0.035), (0.025, 0.74, 0.035)),
    ]
    for i, (pos, half) in enumerate(walls):
        g = start_idx + i
        geom_buf[:, g, 0] = 1.0  # box
        geom_buf[:, g, 1:4] = np.array(pos, dtype=np.float32)
        geom_buf[:, g, 4] = 1.0  # quat w=1
        geom_buf[:, g, 8:11] = np.array(half, dtype=np.float32)
        geom_buf[:, g, 11:14] = np.array([0.16, 0.20, 0.28], dtype=np.float32)
        geom_buf[:, g, 14] = 0.65  # roughness
        geom_buf[:, g, 15] = 0.15  # metallic
        geom_buf[:, g, 16] = 1.0   # seg_id = walls
    return start_idx + 4


class BatchedPushSoftBodyEnv:
    """Task A: Visual Push-to-Target with Live V3 Deformable Soft-Body Gel Cube.

    Observations:
      - `rgb`:     uint8  [B, 64, 64, 3] from ChronoRendererGPU with active VisualDR
      - `depth`:   float32 [B, 64, 64]   from ChronoRendererGPU
      - `seg`:     int32  [B, 64, 64]    from ChronoRendererGPU
      - `proprio`: float32 [B, 4] = [agent_x, agent_y, agent_vx, agent_vy] ONLY!
                   (Puck, goal, and deformable gel cube MUST be perceived visually!)
    """

    R_AGENT = 0.085
    R_PUCK = 0.080
    R_GOAL = 0.165
    R_GEL = 0.120
    DT = 0.05
    V_MAX = 1.25
    MAX_STEPS = 80

    ID_TO_LABEL = {
        0: "floor",
        1: "walls",
        2: "pusher",
        3: "puck",
        4: "goal",
        5: "gel_cube",
    }

    PALETTE = {
        -1: (18, 22, 34),
        0: (34, 41, 56),
        1: (78, 92, 118),
        2: (36, 214, 238),   # cyan pusher
        3: (246, 98, 72),    # coral-red puck
        4: (56, 224, 134),   # emerald goal
        5: (238, 72, 188),   # magenta gel cube
    }

    def __init__(
        self,
        B: int,
        width: int = 64,
        height: int = 64,
        backend: str = "auto",
        noise_scale: float = 1.0,
    ) -> None:
        self.B = int(B)
        self.width = int(width)
        self.height = int(height)
        self.backend = backend
        self.dr_cfg = _make_dr_config(noise_scale=noise_scale)

        # V3 Deformable Soft-Body Gel Cube (27 verts, 40 tets, 48 surface tris)
        mat = SoftBodyMaterial(
            youngs_modulus=2.2e4,
            poissons_ratio=0.35,
            density=1050.0,
            rayleigh_damping=0.012,
        )
        self.soft_model = make_tet_box(
            size=(0.18, 0.18, 0.18),
            divs=(2, 2, 2),
            center=(0.0, 0.0, 0.095),
            material=mat,
        )
        self.soft_sim = ChronoSoftBodyGPU(
            self.soft_model,
            B=self.B,
            backend=backend,
            gravity=(0.0, 0.0, -9.81),
            floor_z=0.0,
            max_rigids=2,
        )
        self.renderer = _make_renderer(
            B=self.B,
            width=self.width,
            height=self.height,
            max_geoms=12,
            max_verts=self.soft_model.n_verts,
            max_tris=len(self.soft_model.surface_tris),
            backend=backend,
        )

        # Elevated angled perspective camera overlooking entire arena
        cam16 = _cam_vec16(
            eye=(0.0, -1.28, 1.32),
            target=(0.0, 0.04, 0.04),
            width=self.width,
            height=self.height,
            fov_y_deg=54.0,
        )
        self.cam_batch = np.broadcast_to(cam16[None, None, :], (self.B, 1, 16)).copy()
        self.renderer.set_cameras(self.cam_batch)

        self.mesh_mat_8 = np.array(
            [0.92, 0.22, 0.72, 0.28, 0.10, 5.0, 1.0, 0.0], dtype=np.float32
        )
        self.geom_buf = np.zeros((self.B, 9, 20), dtype=np.float32)
        self.rb_buf = np.zeros((self.B, 2, 24), dtype=np.float32)

        # Dynamic state arrays
        self.agent_pos = np.zeros((self.B, 2), dtype=np.float32)
        self.agent_vel = np.zeros((self.B, 2), dtype=np.float32)
        self.puck_pos = np.zeros((self.B, 2), dtype=np.float32)
        self.puck_vel = np.zeros((self.B, 2), dtype=np.float32)
        self.goal_pos = np.zeros((self.B, 2), dtype=np.float32)
        self.gel_pos = np.zeros((self.B, 2), dtype=np.float32)
        self.dr_batch = np.zeros((self.B, 24), dtype=np.float32)
        self.step_count = 0
        self.frame_seed = 0

    def reset(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        self.step_count = 0
        self.agent_vel.fill(0.0)
        self.puck_vel.fill(0.0)

        for b in range(self.B):
            # Sample well-conditioned push geometry with gel obstacle beside corridor
            gx = float(rng.uniform(-0.44, 0.44))
            gy = float(rng.uniform(0.24, 0.48))
            for _ in range(40):
                px = float(rng.uniform(-0.34, 0.34))
                py = float(rng.uniform(-0.22, 0.04))
                d_pg = math.hypot(gx - px, gy - py)
                if 0.36 <= d_pg <= 0.68:
                    break
            ux = (gx - px) / max(d_pg, 1e-6)
            uy = (gy - py) / max(d_pg, 1e-6)
            # Perpendicular side for soft-body gel cube
            side = 1.0 if rng.random() < 0.5 else -1.0
            nx, ny = -uy * side, ux * side
            mx, my = 0.5 * (px + gx), 0.5 * (py + gy)
            offset = float(rng.uniform(0.24, 0.32))
            ox = float(np.clip(mx + nx * offset, -0.46, 0.46))
            oy = float(np.clip(my + ny * offset, -0.26, 0.36))
            # Ensure gel cube doesn't overlap puck or goal
            if math.hypot(ox - px, oy - py) < 0.24 or math.hypot(ox - gx, oy - gy) < 0.25:
                ox = float(np.clip(mx - nx * 0.28, -0.46, 0.46))
                oy = float(np.clip(my - ny * 0.28, -0.26, 0.36))

            # Pusher starts behind/lower half with randomized lateral offset
            for _ in range(40):
                ax = float(np.clip(px - ux * rng.uniform(0.24, 0.36) + rng.uniform(-0.22, 0.22), -0.52, 0.52))
                ay = float(np.clip(py - uy * rng.uniform(0.24, 0.36) + rng.uniform(-0.14, 0.10), -0.54, 0.10))
                if math.hypot(ax - px, ay - py) >= 0.22 and math.hypot(ax - ox, ay - oy) >= 0.26:
                    break

            self.goal_pos[b] = (gx, gy)
            self.puck_pos[b] = (px, py)
            self.gel_pos[b] = (ox, oy)
            self.agent_pos[b] = (ax, ay)

        # Reset soft-body gel cubes to each env's gel_pos
        rest = self.soft_model.rest_pos[None, :, :].copy()  # [1, V, 3]
        pos_init = np.repeat(rest, self.B, axis=0)
        pos_init[:, :, 0] += self.gel_pos[:, None, 0]
        pos_init[:, :, 1] += self.gel_pos[:, None, 1]
        self.soft_sim.reset(pos=pos_init)

        # Sample fresh VisualDR per episode
        self.dr_batch = _sample_dr(self.dr_cfg, self.B, rng)
        self.renderer.set_visual_dr(self.dr_batch)
        self.frame_seed = int(rng.integers(0, 1_000_000))
        return self.render_obs()

    def set_exact_state(
        self,
        agent_pos: np.ndarray,
        agent_vel: np.ndarray,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        goal_pos: np.ndarray,
        gel_pos: np.ndarray,
        dr_batch: np.ndarray,
        soft_pos: np.ndarray | None = None,
        frame_seed: int = 0,
    ) -> dict[str, np.ndarray]:
        self.agent_pos = agent_pos.copy()
        self.agent_vel = agent_vel.copy()
        self.puck_pos = puck_pos.copy()
        self.puck_vel = puck_vel.copy()
        self.goal_pos = goal_pos.copy()
        self.gel_pos = gel_pos.copy()
        self.dr_batch = dr_batch.copy()
        if soft_pos is not None:
            self.soft_sim.reset(pos=soft_pos)
        else:
            pos_init = np.repeat(self.soft_model.rest_pos[None, :, :], self.B, axis=0)
            pos_init[:, :, 0] += self.gel_pos[:, None, 0]
            pos_init[:, :, 1] += self.gel_pos[:, None, 1]
            self.soft_sim.reset(pos=pos_init)
        self.renderer.set_visual_dr(self.dr_batch)
        self.frame_seed = int(frame_seed)
        return self.render_obs()

    def _pack_geoms_and_rigids(self) -> None:
        self.geom_buf.fill(0.0)
        idx = _pack_arena_walls(self.geom_buf, 0)  # 0..3

        # 4: Goal zone disc (flat emerald cylinder)
        g = idx
        self.geom_buf[:, g, 0] = 3.0  # cylinder
        self.geom_buf[:, g, 1] = self.goal_pos[:, 0]
        self.geom_buf[:, g, 2] = self.goal_pos[:, 1]
        self.geom_buf[:, g, 3] = 0.008
        self.geom_buf[:, g, 4] = 1.0
        self.geom_buf[:, g, 8] = self.R_GOAL
        self.geom_buf[:, g, 9] = 0.008
        self.geom_buf[:, g, 11:14] = np.array([0.10, 0.88, 0.44], dtype=np.float32)
        self.geom_buf[:, g, 14] = 0.35
        self.geom_buf[:, g, 15] = 0.05
        self.geom_buf[:, g, 16] = 4.0

        # 5: Goal center ring beacon (bright inner sphere)
        g = idx + 1
        self.geom_buf[:, g, 0] = 0.0  # sphere
        self.geom_buf[:, g, 1] = self.goal_pos[:, 0]
        self.geom_buf[:, g, 2] = self.goal_pos[:, 1]
        self.geom_buf[:, g, 3] = 0.022
        self.geom_buf[:, g, 4] = 1.0
        self.geom_buf[:, g, 8] = 0.036
        self.geom_buf[:, g, 11:14] = np.array([0.55, 1.00, 0.68], dtype=np.float32)
        self.geom_buf[:, g, 14] = 0.20
        self.geom_buf[:, g, 15] = 0.10
        self.geom_buf[:, g, 16] = 4.0

        # 6: Pusher body (cyan cylinder)
        g = idx + 2
        self.geom_buf[:, g, 0] = 3.0
        self.geom_buf[:, g, 1] = self.agent_pos[:, 0]
        self.geom_buf[:, g, 2] = self.agent_pos[:, 1]
        self.geom_buf[:, g, 3] = 0.068
        self.geom_buf[:, g, 4] = 1.0
        self.geom_buf[:, g, 8] = self.R_AGENT
        self.geom_buf[:, g, 9] = 0.068
        self.geom_buf[:, g, 11:14] = np.array([0.08, 0.78, 0.94], dtype=np.float32)
        self.geom_buf[:, g, 14] = 0.24
        self.geom_buf[:, g, 15] = 0.40
        self.geom_buf[:, g, 16] = 2.0

        # 7: Pusher cap dome (bright white-cyan sphere)
        g = idx + 3
        self.geom_buf[:, g, 0] = 0.0
        self.geom_buf[:, g, 1] = self.agent_pos[:, 0]
        self.geom_buf[:, g, 2] = self.agent_pos[:, 1]
        self.geom_buf[:, g, 3] = 0.138
        self.geom_buf[:, g, 4] = 1.0
        self.geom_buf[:, g, 8] = 0.048
        self.geom_buf[:, g, 11:14] = np.array([0.82, 0.96, 1.00], dtype=np.float32)
        self.geom_buf[:, g, 14] = 0.18
        self.geom_buf[:, g, 15] = 0.20
        self.geom_buf[:, g, 16] = 2.0

        # 8: Target rigid puck (coral-red cylinder)
        g = idx + 4
        self.geom_buf[:, g, 0] = 3.0
        self.geom_buf[:, g, 1] = self.puck_pos[:, 0]
        self.geom_buf[:, g, 2] = self.puck_pos[:, 1]
        self.geom_buf[:, g, 3] = 0.045
        self.geom_buf[:, g, 4] = 1.0
        self.geom_buf[:, g, 8] = self.R_PUCK
        self.geom_buf[:, g, 9] = 0.045
        self.geom_buf[:, g, 11:14] = np.array([0.96, 0.24, 0.18], dtype=np.float32)
        self.geom_buf[:, g, 14] = 0.22
        self.geom_buf[:, g, 15] = 0.30
        self.geom_buf[:, g, 16] = 3.0

        # Pack rigid collider primitives for ChronoSoftBodyGPU two-way interaction
        self.rb_buf.fill(0.0)
        # Rigid 0: pusher sphere
        self.rb_buf[:, 0, 0] = 0.0  # sphere
        self.rb_buf[:, 0, 1] = self.agent_pos[:, 0]
        self.rb_buf[:, 0, 2] = self.agent_pos[:, 1]
        self.rb_buf[:, 0, 3] = 0.085
        self.rb_buf[:, 0, 4] = 1.0
        self.rb_buf[:, 0, 8] = self.R_AGENT + 0.01
        self.rb_buf[:, 0, 11] = self.agent_vel[:, 0]
        self.rb_buf[:, 0, 12] = self.agent_vel[:, 1]
        self.rb_buf[:, 0, 21] = 0.5
        self.rb_buf[:, 0, 22] = 0.6
        self.rb_buf[:, 0, 23] = 0.08
        # Rigid 1: puck sphere
        self.rb_buf[:, 1, 0] = 0.0
        self.rb_buf[:, 1, 1] = self.puck_pos[:, 0]
        self.rb_buf[:, 1, 2] = self.puck_pos[:, 1]
        self.rb_buf[:, 1, 3] = 0.065
        self.rb_buf[:, 1, 4] = 1.0
        self.rb_buf[:, 1, 8] = self.R_PUCK + 0.01
        self.rb_buf[:, 1, 11] = self.puck_vel[:, 0]
        self.rb_buf[:, 1, 12] = self.puck_vel[:, 1]
        self.rb_buf[:, 1, 21] = 0.5
        self.rb_buf[:, 1, 22] = 0.6
        self.rb_buf[:, 1, 23] = 0.08

    def step(self, action_b2: np.ndarray) -> dict[str, np.ndarray]:
        act = np.clip(np.asarray(action_b2, dtype=np.float32).reshape(self.B, 2), -1.0, 1.0)
        v_cmd = act * self.V_MAX
        self.agent_vel = 0.32 * self.agent_vel + 0.68 * v_cmd
        self.agent_pos = np.clip(self.agent_pos + self.agent_vel * self.DT, -0.62, 0.62)

        # Pusher -> Puck rigid contact
        diff = self.puck_pos - self.agent_pos
        dist = np.linalg.norm(diff, axis=1, keepdims=True)
        min_d = self.R_AGENT + self.R_PUCK
        hit = (dist[:, 0] < min_d)
        if np.any(hit):
            n = diff[hit] / np.maximum(dist[hit], 1e-6)
            pen = (min_d - dist[hit])
            self.puck_pos[hit] += n * pen * 0.92
            self.agent_pos[hit] -= n * pen * 0.08
            rel_v = np.sum((self.agent_vel[hit] - self.puck_vel[hit]) * n, axis=1, keepdims=True)
            imp = np.maximum(rel_v, 0.0) * 1.18
            self.puck_vel[hit] += n * imp

        # Soft elastic pushback from V3 gel cube center (two-way compliant response)
        for pos_arr, vel_arr, r_obj in (
            (self.agent_pos, self.agent_vel, self.R_AGENT),
            (self.puck_pos, self.puck_vel, self.R_PUCK),
        ):
            dg = pos_arr - self.gel_pos
            dg_n = np.linalg.norm(dg, axis=1, keepdims=True)
            min_g = r_obj + self.R_GEL
            ghit = dg_n[:, 0] < min_g
            if np.any(ghit):
                gn = dg[ghit] / np.maximum(dg_n[ghit], 1e-6)
                gpen = min_g - dg_n[ghit]
                pos_arr[ghit] += gn * gpen * 0.45
                vel_arr[ghit] += gn * gpen * 3.5

        # Puck friction & wall bounce
        self.puck_vel *= 0.74
        self.puck_pos += self.puck_vel * self.DT
        hit_x = np.abs(self.puck_pos[:, 0]) > 0.60
        hit_y = np.abs(self.puck_pos[:, 1]) > 0.60
        self.puck_pos[:, 0] = np.clip(self.puck_pos[:, 0], -0.60, 0.60)
        self.puck_pos[:, 1] = np.clip(self.puck_pos[:, 1], -0.60, 0.60)
        self.puck_vel[hit_x, 0] *= -0.35
        self.puck_vel[hit_y, 1] *= -0.35

        # Step V3 GPU deformable soft-body gel cube with live rigid colliders
        self._pack_geoms_and_rigids()
        self.soft_sim.set_rigids(self.rb_buf)
        self.soft_sim.step(1, dt=0.025, substeps=4, iters=3, update_dynamic_primitives=False, sync=True)

        self.step_count += 1
        self.frame_seed += 1
        return self.render_obs()

    def render_obs(self) -> dict[str, np.ndarray]:
        self._pack_geoms_and_rigids()
        self.renderer.set_geoms(self.geom_buf)
        _sync_or_set_mesh(self.renderer, self.soft_sim, self.soft_model.surface_tris, self.mesh_mat_8)
        self.renderer.render(frame_seed=self.frame_seed, enable_mesh=True, enable_post=True)
        rgb = self.renderer.read_rgb_u8()[:, 0]      # [B, H, W, 3]
        depth = self.renderer.read_depth_f32()[:, 0] # [B, H, W]
        seg = self.renderer.read_seg_i32()[:, 0]     # [B, H, W]
        proprio = np.concatenate([self.agent_pos, self.agent_vel], axis=1).astype(np.float32)
        return {"rgb": rgb, "depth": depth, "seg": seg, "proprio": proprio}

    def expert_action(self) -> np.ndarray:
        """Smooth geometric push-to-goal expert with gel-cube obstacle avoidance."""
        actions = np.zeros((self.B, 2), dtype=np.float32)
        for b in range(self.B):
            ap = self.agent_pos[b]
            pp = self.puck_pos[b]
            gp = self.goal_pos[b]
            op = self.gel_pos[b]

            to_goal = gp - pp
            d_pg = float(np.linalg.norm(to_goal))
            if d_pg < 0.085:
                actions[b] = 0.0
                continue

            u = to_goal / max(d_pg, 1e-6)
            r_pa = ap - pp
            s_along = float(np.dot(r_pa, u))
            perp = r_pa - s_along * u
            d_perp = float(np.linalg.norm(perp))

            if s_along > -0.095:
                # Navigate around puck toward staging point behind puck
                if d_perp > 0.04:
                    side = perp / d_perp
                else:
                    # Pick side away from gel cube
                    c1 = np.array([-u[1], u[0]], dtype=np.float32)
                    side = c1 if np.dot(pp + c1 * 0.25 - op, c1) >= 0 else -c1
                wp = pp + side * 0.24 - u * 0.15
                cmd = (wp - ap) * 4.5
            elif d_perp > 0.070:
                wp = pp - u * 0.195
                cmd = (wp - ap) * 4.8
            else:
                # Aligned behind puck -> drive smoothly into goal
                wp = pp + u * min(0.16, d_pg)
                cmd = (wp - ap) * 5.2

            # Smooth repulsion around soft-body gel cube
            d_og = ap - op
            dist_o = float(np.linalg.norm(d_og))
            if dist_o < 0.27:
                rep = d_og / max(dist_o, 1e-5)
                tang = np.array([-rep[1], rep[0]], dtype=np.float32)
                if np.dot(tang, cmd) < 0:
                    tang = -tang
                w = (0.27 - dist_o) / 0.27
                cmd = cmd + (rep * 1.1 + tang * 0.7) * w

            norm = float(np.linalg.norm(cmd))
            if norm > 1.0:
                cmd = cmd / norm
            actions[b] = np.clip(cmd, -1.0, 1.0)
        return actions

    def puck_goal_dist(self) -> np.ndarray:
        return np.linalg.norm(self.puck_pos - self.goal_pos, axis=1)

    def success_mask(self) -> np.ndarray:
        return self.puck_goal_dist() <= self.R_GOAL

    def close(self) -> None:
        self.renderer.close()
        self.soft_sim.close()


class BatchedVLAReachEnv:
    """Task B: Multi-Task Language-Conditioned Reaching with V3 Soft-Body Gel Cube.

    Prompts:
      0: "reach cyan sphere"
      1: "reach gold box"
      2: "reach magenta gel cube" (live V3 deformable soft body!)
    """

    PROMPTS = [
        "reach cyan sphere",
        "reach gold box",
        "reach magenta gel cube",
    ]
    R_AGENT = 0.075
    DT = 0.05
    V_MAX = 1.25
    MAX_STEPS = 52
    SUCCESS_DIST = 0.215

    ID_TO_LABEL = {
        0: "floor",
        1: "agent",
        2: "cyan_sphere",
        3: "gold_box",
        4: "magenta_gel",
        5: "walls",
    }

    PALETTE = {
        -1: (18, 22, 34),
        0: (34, 41, 56),
        1: (236, 240, 248),  # pearl agent
        2: (36, 218, 242),   # cyan sphere
        3: (246, 192, 48),   # gold box
        4: (238, 72, 188),   # magenta gel cube
        5: (78, 92, 118),    # walls
    }

    def __init__(
        self,
        B: int,
        width: int = 64,
        height: int = 64,
        backend: str = "auto",
        noise_scale: float = 1.0,
    ) -> None:
        self.B = int(B)
        self.width = int(width)
        self.height = int(height)
        self.backend = backend
        self.dr_cfg = _make_dr_config(noise_scale=noise_scale)

        mat = SoftBodyMaterial(
            youngs_modulus=1.8e4,
            poissons_ratio=0.35,
            density=1050.0,
            rayleigh_damping=0.012,
        )
        self.soft_model = make_tet_box(
            size=(0.18, 0.18, 0.18),
            divs=(2, 2, 2),
            center=(0.0, 0.0, 0.095),
            material=mat,
        )
        self.soft_sim = ChronoSoftBodyGPU(
            self.soft_model,
            B=self.B,
            backend=backend,
            gravity=(0.0, 0.0, -9.81),
            floor_z=0.0,
            max_rigids=1,
        )
        self.renderer = _make_renderer(
            B=self.B,
            width=self.width,
            height=self.height,
            max_geoms=12,
            max_verts=self.soft_model.n_verts,
            max_tris=len(self.soft_model.surface_tris),
            backend=backend,
        )
        cam16 = _cam_vec16(
            eye=(0.0, -1.26, 1.30),
            target=(0.0, 0.04, 0.05),
            width=self.width,
            height=self.height,
            fov_y_deg=54.0,
        )
        self.cam_batch = np.broadcast_to(cam16[None, None, :], (self.B, 1, 16)).copy()
        self.renderer.set_cameras(self.cam_batch)

        self.mesh_mat_8 = np.array(
            [0.94, 0.18, 0.70, 0.26, 0.12, 4.0, 1.0, 0.0], dtype=np.float32
        )
        self.geom_buf = np.zeros((self.B, 8, 20), dtype=np.float32)
        self.rb_buf = np.zeros((self.B, 1, 24), dtype=np.float32)

        self.agent_pos = np.zeros((self.B, 2), dtype=np.float32)
        self.agent_vel = np.zeros((self.B, 2), dtype=np.float32)
        # obj_pos[b, 0] = cyan sphere, [b, 1] = gold box, [b, 2] = magenta gel cube
        self.obj_pos = np.zeros((self.B, 3, 2), dtype=np.float32)
        self.inst_ids = np.zeros((self.B,), dtype=np.int64)
        self.dr_batch = np.zeros((self.B, 24), dtype=np.float32)
        self.step_count = 0
        self.frame_seed = 0

    def reset(
        self,
        rng: np.random.Generator,
        forced_inst_ids: np.ndarray | None = None,
    ) -> dict[str, Any]:
        self.step_count = 0
        self.agent_vel.fill(0.0)

        if forced_inst_ids is not None:
            self.inst_ids = np.asarray(forced_inst_ids, dtype=np.int64).copy()
        else:
            self.inst_ids = np.arange(self.B, dtype=np.int64) % 3
            rng.shuffle(self.inst_ids)

        for b in range(self.B):
            ax = float(rng.uniform(-0.42, 0.42))
            ay = float(rng.uniform(-0.50, -0.22))
            self.agent_pos[b] = (ax, ay)

            # Sample 3 well-separated object positions across randomized slots
            pts: list[tuple[float, float]] = []
            for _k in range(3):
                for _attempt in range(80):
                    ox = float(rng.uniform(-0.48, 0.48))
                    oy = float(rng.uniform(-0.10, 0.48))
                    if math.hypot(ox - ax, oy - ay) < 0.30:
                        continue
                    if all(math.hypot(ox - px, oy - py) >= 0.34 for px, py in pts):
                        pts.append((ox, oy))
                        break
                else:
                    pts.append((-0.40 + 0.40 * _k, 0.28))
            rng.shuffle(pts)
            for k in range(3):
                self.obj_pos[b, k] = pts[k]

        pos_init = np.repeat(self.soft_model.rest_pos[None, :, :], self.B, axis=0)
        pos_init[:, :, 0] += self.obj_pos[:, 2, 0:1]
        pos_init[:, :, 1] += self.obj_pos[:, 2, 1:2]
        self.soft_sim.reset(pos=pos_init)

        self.dr_batch = _sample_dr(self.dr_cfg, self.B, rng)
        self.renderer.set_visual_dr(self.dr_batch)
        self.frame_seed = int(rng.integers(0, 1_000_000))
        return self.render_obs()

    def set_exact_state(
        self,
        agent_pos: np.ndarray,
        agent_vel: np.ndarray,
        obj_pos: np.ndarray,
        inst_ids: np.ndarray,
        dr_batch: np.ndarray,
        soft_pos: np.ndarray | None = None,
        frame_seed: int = 0,
    ) -> dict[str, Any]:
        self.agent_pos = agent_pos.copy()
        self.agent_vel = agent_vel.copy()
        self.obj_pos = obj_pos.copy()
        self.inst_ids = inst_ids.copy()
        self.dr_batch = dr_batch.copy()
        if soft_pos is not None:
            self.soft_sim.reset(pos=soft_pos)
        else:
            pos_init = np.repeat(self.soft_model.rest_pos[None, :, :], self.B, axis=0)
            pos_init[:, :, 0] += self.obj_pos[:, 2, 0:1]
            pos_init[:, :, 1] += self.obj_pos[:, 2, 1:2]
            self.soft_sim.reset(pos=pos_init)
        self.renderer.set_visual_dr(self.dr_batch)
        self.frame_seed = int(frame_seed)
        return self.render_obs()

    def _pack_geoms_and_rigids(self) -> None:
        self.geom_buf.fill(0.0)
        idx = _pack_arena_walls(self.geom_buf, 0)
        # Re-tag wall seg_id = 5 so agent gets 1
        self.geom_buf[:, 0:4, 16] = 5.0

        # 4: Agent base (pearl-white cylinder)
        g = idx
        self.geom_buf[:, g, 0] = 3.0
        self.geom_buf[:, g, 1] = self.agent_pos[:, 0]
        self.geom_buf[:, g, 2] = self.agent_pos[:, 1]
        self.geom_buf[:, g, 3] = 0.065
        self.geom_buf[:, g, 4] = 1.0
        self.geom_buf[:, g, 8] = self.R_AGENT
        self.geom_buf[:, g, 9] = 0.065
        self.geom_buf[:, g, 11:14] = np.array([0.94, 0.96, 0.99], dtype=np.float32)
        self.geom_buf[:, g, 14] = 0.22
        self.geom_buf[:, g, 15] = 0.25
        self.geom_buf[:, g, 16] = 1.0

        # 5: Agent amber indicator dome
        g = idx + 1
        self.geom_buf[:, g, 0] = 0.0
        self.geom_buf[:, g, 1] = self.agent_pos[:, 0]
        self.geom_buf[:, g, 2] = self.agent_pos[:, 1]
        self.geom_buf[:, g, 3] = 0.132
        self.geom_buf[:, g, 4] = 1.0
        self.geom_buf[:, g, 8] = 0.042
        self.geom_buf[:, g, 11:14] = np.array([1.00, 0.48, 0.12], dtype=np.float32)
        self.geom_buf[:, g, 14] = 0.20
        self.geom_buf[:, g, 15] = 0.15
        self.geom_buf[:, g, 16] = 1.0

        # 6: Cyan sphere (target 0)
        g = idx + 2
        self.geom_buf[:, g, 0] = 0.0  # sphere
        self.geom_buf[:, g, 1] = self.obj_pos[:, 0, 0]
        self.geom_buf[:, g, 2] = self.obj_pos[:, 0, 1]
        self.geom_buf[:, g, 3] = 0.098
        self.geom_buf[:, g, 4] = 1.0
        self.geom_buf[:, g, 8] = 0.098
        self.geom_buf[:, g, 11:14] = np.array([0.06, 0.86, 0.98], dtype=np.float32)
        self.geom_buf[:, g, 14] = 0.20
        self.geom_buf[:, g, 15] = 0.35
        self.geom_buf[:, g, 16] = 2.0

        # 7: Gold box (target 1)
        g = idx + 3
        self.geom_buf[:, g, 0] = 1.0  # box
        self.geom_buf[:, g, 1] = self.obj_pos[:, 1, 0]
        self.geom_buf[:, g, 2] = self.obj_pos[:, 1, 1]
        self.geom_buf[:, g, 3] = 0.088
        self.geom_buf[:, g, 4] = 1.0
        self.geom_buf[:, g, 8:11] = np.array([0.088, 0.088, 0.088], dtype=np.float32)
        self.geom_buf[:, g, 11:14] = np.array([0.98, 0.74, 0.10], dtype=np.float32)
        self.geom_buf[:, g, 14] = 0.24
        self.geom_buf[:, g, 15] = 0.55
        self.geom_buf[:, g, 16] = 3.0

        # Rigid collider for V3 soft-body gel cube (target 2)
        self.rb_buf.fill(0.0)
        self.rb_buf[:, 0, 0] = 0.0
        self.rb_buf[:, 0, 1] = self.agent_pos[:, 0]
        self.rb_buf[:, 0, 2] = self.agent_pos[:, 1]
        self.rb_buf[:, 0, 3] = 0.085
        self.rb_buf[:, 0, 4] = 1.0
        self.rb_buf[:, 0, 8] = self.R_AGENT + 0.012
        self.rb_buf[:, 0, 11] = self.agent_vel[:, 0]
        self.rb_buf[:, 0, 12] = self.agent_vel[:, 1]
        self.rb_buf[:, 0, 21] = 0.5
        self.rb_buf[:, 0, 22] = 0.6
        self.rb_buf[:, 0, 23] = 0.08

    def step(self, action_b2: np.ndarray) -> dict[str, Any]:
        act = np.clip(np.asarray(action_b2, dtype=np.float32).reshape(self.B, 2), -1.0, 1.0)
        self.agent_vel = 0.30 * self.agent_vel + 0.70 * (act * self.V_MAX)
        self.agent_pos = np.clip(self.agent_pos + self.agent_vel * self.DT, -0.62, 0.62)

        # Gentle contact stop against rigid objects (sphere & box)
        for k, rad in ((0, 0.098), (1, 0.096)):
            d = self.agent_pos - self.obj_pos[:, k]
            dn = np.linalg.norm(d, axis=1, keepdims=True)
            min_d = self.R_AGENT + rad * 0.78
            hit = dn[:, 0] < min_d
            if np.any(hit):
                n = d[hit] / np.maximum(dn[hit], 1e-6)
                self.agent_pos[hit] = self.obj_pos[hit, k] + n * min_d
                self.agent_vel[hit] *= 0.3

        self._pack_geoms_and_rigids()
        self.soft_sim.set_rigids(self.rb_buf)
        self.soft_sim.step(1, dt=0.025, substeps=4, iters=3, update_dynamic_primitives=False, sync=True)

        self.step_count += 1
        self.frame_seed += 1
        return self.render_obs()

    def render_obs(self) -> dict[str, Any]:
        self._pack_geoms_and_rigids()
        self.renderer.set_geoms(self.geom_buf)
        _sync_or_set_mesh(self.renderer, self.soft_sim, self.soft_model.surface_tris, self.mesh_mat_8)
        self.renderer.render(frame_seed=self.frame_seed, enable_mesh=True, enable_post=True)
        rgb = self.renderer.read_rgb_u8()[:, 0]
        depth = self.renderer.read_depth_f32()[:, 0]
        seg = self.renderer.read_seg_i32()[:, 0]
        proprio = np.concatenate([self.agent_pos, self.agent_vel], axis=1).astype(np.float32)
        instructions = [self.PROMPTS[int(i)] for i in self.inst_ids]
        return {
            "rgb": rgb,
            "depth": depth,
            "seg": seg,
            "proprio": proprio,
            "instruction": instructions,
            "inst_id": self.inst_ids.copy(),
        }

    def expert_action(self) -> np.ndarray:
        actions = np.zeros((self.B, 2), dtype=np.float32)
        for b in range(self.B):
            ap = self.agent_pos[b]
            tid = int(self.inst_ids[b])
            tp = self.obj_pos[b, tid]
            diff = tp - ap
            dist = float(np.linalg.norm(diff))
            # For soft-body gel cube, press gently into contact edge to trigger visible squish
            stop_d = 0.105 if tid == 2 else 0.130
            if dist <= stop_d:
                actions[b] = 0.0
                continue
            cmd = (diff / max(dist, 1e-6)) * min(1.0, (dist - stop_d + 0.06) * 4.5)
            # Smoothly steer around the two non-target distractors
            for k in range(3):
                if k == tid:
                    continue
                dk = ap - self.obj_pos[b, k]
                dn = float(np.linalg.norm(dk))
                if dn < 0.24:
                    rep = dk / max(dn, 1e-5)
                    tang = np.array([-rep[1], rep[0]], dtype=np.float32)
                    if np.dot(tang, cmd) < 0:
                        tang = -tang
                    w = (0.24 - dn) / 0.24
                    cmd = cmd + (rep * 0.9 + tang * 0.8) * w
            nrm = float(np.linalg.norm(cmd))
            if nrm > 1.0:
                cmd = cmd / nrm
            actions[b] = np.clip(cmd, -1.0, 1.0)
        return actions

    def target_dist(self) -> np.ndarray:
        idx = np.arange(self.B)
        tp = self.obj_pos[idx, self.inst_ids]
        return np.linalg.norm(self.agent_pos - tp, axis=1)

    def success_mask(self) -> np.ndarray:
        d_all = np.linalg.norm(self.agent_pos[:, None, :] - self.obj_pos, axis=2)  # [B, 3]
        idx = np.arange(self.B)
        d_tgt = d_all[idx, self.inst_ids]
        nearest = np.argmin(d_all, axis=1)
        return (d_tgt <= self.SUCCESS_DIST) & (nearest == self.inst_ids)

    def close(self) -> None:
        self.renderer.close()
        self.soft_sim.close()


# ---------------------------------------------------------------------------
# 2. Neural Architectures (PURE Non-PPO Supervised Flow-Matching & VLA)
# ---------------------------------------------------------------------------

class SpatialSoftmax(nn.Module):
    """Differentiable 2D Spatial Softmax preserving exact visual object coordinates."""

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        ys = torch.linspace(-1.0, 1.0, height)
        xs = torch.linspace(-1.0, 1.0, width)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("pos_x", grid_x.reshape(1, 1, -1))
        self.register_buffer("pos_y", grid_y.reshape(1, 1, -1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [B, C, H, W] -> [B, 2*C]
        B, C, H, W = feat.shape
        attn = F.softmax(feat.reshape(B, C, H * W), dim=-1)
        ex = torch.sum(attn * self.pos_x, dim=-1)
        ey = torch.sum(attn * self.pos_y, dim=-1)
        return torch.cat([ex, ey], dim=-1)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] in [0, 1]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * (2.0 * math.pi)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLMResBlock(nn.Module):
    def __init__(self, hidden: int, cond_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.film = nn.Linear(cond_dim, hidden * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm1(self.fc1(x))
        h = F.silu(h * (1.0 + gamma) + beta)
        h = self.norm2(self.fc2(h))
        return x + F.silu(h)


class RGBDSpatialEncoder(nn.Module):
    """4-stage RGB-D CNN with optional FiLM conditioning + Spatial Softmax (64x64 -> 288D)."""

    def __init__(self, cond_dim: int = 0) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(4, 48, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
        )
        self.film3 = nn.Linear(cond_dim, 192) if cond_dim > 0 else None
        self.film4 = nn.Linear(cond_dim, 192) if cond_dim > 0 else None
        self.spatial_softmax = SpatialSoftmax(8, 8)
        self.out_dim = 96 * 2 + 96  # 288

    def forward(self, rgbd: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(rgbd)  # 32x32
        h = self.conv2(h)     # 16x16
        h = self.conv3(h)     # 8x8
        if self.film3 is not None and cond is not None:
            g, b = self.film3(cond).chunk(2, dim=-1)
            h = h * (1.0 + g[:, :, None, None]) + b[:, :, None, None]
        h = self.conv4(h)     # 8x8
        if self.film4 is not None and cond is not None:
            g, b = self.film4(cond).chunk(2, dim=-1)
            h = h * (1.0 + g[:, :, None, None]) + b[:, :, None, None]
        kp = self.spatial_softmax(h)         # [B, 128]
        gp = h.mean(dim=(2, 3))              # [B, 64]
        return torch.cat([kp, gp], dim=-1)   # [B, 192]


class VisuomotorFlowPolicy(nn.Module):
    """Model A: Rectified-Flow Diffusion Action-Chunking Policy (`H=8, A=2`)."""

    def __init__(self, chunk_len: int = 8, act_dim: int = 2, proprio_dim: int = 4, hidden: int = 256) -> None:
        super().__init__()
        self.chunk_len = chunk_len
        self.act_dim = act_dim
        self.flat_act = chunk_len * act_dim

        self.vision = RGBDSpatialEncoder(cond_dim=0)
        self.proprio_mlp = nn.Sequential(
            nn.Linear(proprio_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(self.vision.out_dim + 64, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(64),
            nn.Linear(64, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.in_proj = nn.Linear(self.flat_act, hidden)
        self.blocks = nn.ModuleList([FiLMResBlock(hidden, hidden) for _ in range(3)])
        self.out_head = nn.Linear(hidden, self.flat_act)

    def encode_obs(self, rgbd: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        v = self.vision(rgbd)
        p = self.proprio_mlp(proprio)
        return self.cond_proj(torch.cat([v, p], dim=-1))

    def predict_velocity(self, a_tau: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B = a_tau.shape[0]
        x = self.in_proj(a_tau.reshape(B, self.flat_act))
        c = cond + self.time_emb(tau.reshape(B))
        for blk in self.blocks:
            x = blk(x, c)
        return self.out_head(x).reshape(B, self.chunk_len, self.act_dim)


VLA_VOCAB = {
    "<pad>": 0,
    "reach": 1,
    "cyan": 2,
    "sphere": 3,
    "gold": 4,
    "box": 5,
    "magenta": 6,
    "gel": 7,
    "cube": 8,
    "<unk>": 9,
}


def tokenize_prompts(prompts: list[str], max_len: int = 5) -> np.ndarray:
    out = np.zeros((len(prompts), max_len), dtype=np.int64)
    for i, text in enumerate(prompts):
        toks = str(text).lower().strip().split()[:max_len]
        for j, tok in enumerate(toks):
            out[i, j] = VLA_VOCAB.get(tok, VLA_VOCAB["<unk>"])
    return out


class LanguageTokenEncoder(nn.Module):
    """Learned Token + 2-Layer Self-Attention Transformer Prompt Encoder."""

    def __init__(self, vocab_size: int = len(VLA_VOCAB), d_model: int = 96, max_len: int = 5) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=192,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.out_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 128), nn.SiLU())

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: [B, L]
        pad_mask = token_ids == 0
        x = self.tok_emb(token_ids) + self.pos_emb[:, : token_ids.shape[1], :]
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).float().unsqueeze(-1)
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.out_proj(pooled)  # [B, 128]


class ChronoVLAPolicy(nn.Module):
    """Model B: Language-Conditioned VLA Action-Chunking Policy (BC + Flow-Matching)."""

    def __init__(self, chunk_len: int = 8, act_dim: int = 2, proprio_dim: int = 4, hidden: int = 256) -> None:
        super().__init__()
        self.chunk_len = chunk_len
        self.act_dim = act_dim
        self.flat_act = chunk_len * act_dim

        self.lang_enc = LanguageTokenEncoder()
        self.vision = RGBDSpatialEncoder(cond_dim=128)
        self.proprio_mlp = nn.Sequential(
            nn.Linear(proprio_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.vision.out_dim + 128 + 64, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        # Deterministic BC Action-Chunk Head
        self.bc_head = nn.Linear(hidden, self.flat_act)
        # Conditional Flow-Matching Head (pi0-style dual objective)
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(64),
            nn.Linear(64, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.flow_in = nn.Linear(self.flat_act, hidden)
        self.flow_blocks = nn.ModuleList([FiLMResBlock(hidden, hidden) for _ in range(2)])
        self.flow_out = nn.Linear(hidden, self.flat_act)

    def encode_multimodal(self, rgbd: torch.Tensor, token_ids: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        lang = self.lang_enc(token_ids)
        vis = self.vision(rgbd, cond=lang)
        prop = self.proprio_mlp(proprio)
        return self.fusion(torch.cat([vis, lang, prop], dim=-1))

    def predict_bc_chunk(self, cond: torch.Tensor) -> torch.Tensor:
        B = cond.shape[0]
        return torch.tanh(self.bc_head(cond)).reshape(B, self.chunk_len, self.act_dim)

    def predict_flow_velocity(self, a_tau: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B = a_tau.shape[0]
        x = self.flow_in(a_tau.reshape(B, self.flat_act))
        c = cond + self.time_emb(tau.reshape(B))
        for blk in self.flow_blocks:
            x = blk(x, c)
        return self.flow_out(x).reshape(B, self.chunk_len, self.act_dim)

    @torch.no_grad()
    def sample_refined_chunk(self, rgbd: torch.Tensor, token_ids: torch.Tensor, proprio: torch.Tensor, n_steps: int = 6) -> torch.Tensor:
        """Blend BC anchor with deterministic Rectified-Flow refinement from zero-noise midpoint."""
        cond = self.encode_multimodal(rgbd, token_ids, proprio)
        bc_chunk = self.predict_bc_chunk(cond)
        # Integrate learned flow from zero initial vector (deterministic ODE mean path)
        a = torch.zeros_like(bc_chunk)
        dt = 1.0 / n_steps
        for k in range(n_steps):
            tau = torch.full((a.shape[0],), (k + 0.5) * dt, device=a.device, dtype=a.dtype)
            a = a + dt * self.predict_flow_velocity(a, tau, cond)
        return torch.clamp(0.78 * bc_chunk + 0.22 * a, -1.0, 1.0)


def _obs_to_rgbd_tensor(rgb_u8: np.ndarray, depth_f32: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(device=device, dtype=torch.float32) / 255.0
    rgb_t = rgb_t.permute(0, 3, 1, 2)  # [B, 3, H, W]
    d_norm = np.clip((depth_f32 - 0.5) / 2.5, 0.0, 1.0)
    d_t = torch.from_numpy(np.ascontiguousarray(d_norm)).to(device=device, dtype=torch.float32).unsqueeze(1)
    return torch.cat([rgb_t, d_t], dim=1)


# ---------------------------------------------------------------------------
# 3. Chrono V4 Adapter Wrappers (`DiffusionPolicyAdapter`, `VLAAdapter`, `ActionChunkingWrapper`)
# ---------------------------------------------------------------------------

def wrap_model_a_chrono_adapter(
    model: VisuomotorFlowPolicy,
    device: torch.device,
    *,
    n_steps: int = 10,
    exec_steps: int = 4,
    temporal_k: float = 0.25,
) -> DiffusionPolicyAdapter:
    """Wrap Model A strictly via Chrono V4 `DiffusionPolicyAdapter` (with built-in Lean-verified `ActionChunkingWrapper`)."""
    model.eval()

    def _cond_fn(obs: dict[str, Any]) -> torch.Tensor:
        with torch.no_grad():
            rgbd = _obs_to_rgbd_tensor(obs["rgb"], obs["depth"], device)
            prop = torch.from_numpy(np.ascontiguousarray(obs["proprio"])).to(device=device, dtype=torch.float32)
            return model.encode_obs(rgbd, prop)

    def _velocity_fn(noisy_chunk: np.ndarray, t_vec: np.ndarray, cond_emb: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            a_t = torch.from_numpy(np.ascontiguousarray(noisy_chunk)).to(device=device, dtype=torch.float32)
            tau = torch.from_numpy(np.asarray(t_vec, dtype=np.float32)).to(device=device).reshape(a_t.shape[0])
            return model.predict_velocity(a_t, tau, cond_emb).cpu().numpy()

    return DiffusionPolicyAdapter(
        denoiser_fn=_velocity_fn,
        chunk_horizon=model.chunk_len,
        action_dim=2,
        mode="rectified_flow",
        n_steps=n_steps,
        solver="heun",
        cond_fn=_cond_fn,
        action_low=-1.0,
        action_high=1.0,
        exec_steps=exec_steps,
        temporal_ensemble=True,
        exp_weight_k=temporal_k,
        seed=42,
    )


def wrap_model_b_chrono_adapter(
    model: ChronoVLAPolicy,
    device: torch.device,
    *,
    exec_steps: int = 4,
    temporal_k: float = 0.25,
) -> VLAAdapter:
    """Wrap Model B strictly via Chrono V4 `VLAAdapter` (with built-in Lean-verified `ActionChunkingWrapper`)."""
    model.eval()

    def _vla_callable(payload: dict[str, Any]) -> np.ndarray:
        img = payload["image"]  # [B, 3, 64, 64] float32 in [0, 1]
        dep = payload["depth"]  # [B, 1, 64, 64] metric depth
        dep_norm = np.clip((dep - 0.5) / 2.5, 0.0, 1.0).astype(np.float32)
        rgbd_np = np.concatenate([img, dep_norm], axis=1)
        toks = payload["tokens"]
        prop = payload["proprio"]
        with torch.no_grad():
            rgbd_t = torch.from_numpy(np.ascontiguousarray(rgbd_np)).to(device=device, dtype=torch.float32)
            t_ids = torch.from_numpy(np.ascontiguousarray(toks)).to(device=device, dtype=torch.long)
            prop_t = torch.from_numpy(np.ascontiguousarray(prop)).to(device=device, dtype=torch.float32)
            return model.sample_refined_chunk(rgbd_t, t_ids, prop_t, n_steps=6).cpu().numpy()

    return VLAAdapter(
        model_fn=_vla_callable,
        action_dim=2,
        image_size=(64, 64),
        image_mean=(0.0, 0.0, 0.0),
        image_std=(1.0, 1.0, 1.0),
        channel_first=True,
        include_depth=True,
        depth_scale=1.0,
        tokenizer=tokenize_prompts,
        action_low=-1.0,
        action_high=1.0,
        chunk_horizon=model.chunk_len,
        exec_steps=exec_steps,
        temporal_ensemble=True,
        exp_weight_k=temporal_k,
    )


def _step_policy_robust(policy: Any, obs: dict[str, Any], _unused_fallback: Any) -> np.ndarray:
    """Invoke Chrono V4 adapter policy directly (zero silent fallback)."""
    out = policy.act(obs)
    arr = np.asarray(out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, 0, :]
    return np.clip(arr, -1.0, 1.0)


# ---------------------------------------------------------------------------
# 4. Data Collection, Pure Supervised Training & Held-Out Closed-Loop Eval
# ---------------------------------------------------------------------------

def _update_ema(ema_model: nn.Module, src_model: nn.Module, decay: float = 0.992) -> None:
    with torch.no_grad():
        for p_e, p_s in zip(ema_model.parameters(), src_model.parameters()):
            p_e.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)


def collect_task_a_dataset(
    n_episodes: int,
    B_collect: int,
    chunk_len: int,
    backend: str,
    seed: int,
) -> tuple[dict[str, np.ndarray], float]:
    rng = np.random.default_rng(seed)
    env = BatchedPushSoftBodyEnv(B=B_collect, width=64, height=64, backend=backend, noise_scale=1.0)
    t0 = time.perf_counter()

    n_batches = max(1, math.ceil(n_episodes / B_collect))
    rgb_list: list[np.ndarray] = []
    depth_list: list[np.ndarray] = []
    prop_list: list[np.ndarray] = []
    chunk_list: list[np.ndarray] = []
    n_total_ep = 0
    n_succ_ep = 0

    try:
        for _bi in range(n_batches):
            obs = env.reset(rng)
            ep_rgb = np.empty((env.MAX_STEPS, B_collect, 64, 64, 3), dtype=np.uint8)
            ep_d = np.empty((env.MAX_STEPS, B_collect, 64, 64), dtype=np.float16)
            ep_p = np.empty((env.MAX_STEPS, B_collect, 4), dtype=np.float32)
            ep_a = np.empty((env.MAX_STEPS, B_collect, 2), dtype=np.float32)

            for t in range(env.MAX_STEPS):
                ep_rgb[t] = obs["rgb"]
                ep_d[t] = np.clip((obs["depth"] - 0.5) / 2.5, 0.0, 1.0).astype(np.float16)
                ep_p[t] = obs["proprio"]
                act = env.expert_action()
                ep_a[t] = act
                obs = env.step(act)

            succ = env.success_mask()
            n_total_ep += B_collect
            n_succ_ep += int(np.sum(succ))
            good_idx = np.where(succ)[0]
            if len(good_idx) == 0:
                continue

            # Extract strided action chunks [H=8, A=2] from successful demos
            for t in range(0, env.MAX_STEPS - 2, 2):
                end_t = min(t + chunk_len, env.MAX_STEPS)
                ch = np.zeros((len(good_idx), chunk_len, 2), dtype=np.float32)
                seg_a = ep_a[t:end_t, good_idx]  # [L, K, 2]
                seg_a = np.transpose(seg_a, (1, 0, 2))
                ch[:, : seg_a.shape[1], :] = seg_a
                if seg_a.shape[1] < chunk_len:
                    ch[:, seg_a.shape[1] :, :] = seg_a[:, -1:, :]
                rgb_list.append(ep_rgb[t, good_idx])
                depth_list.append(ep_d[t, good_idx])
                prop_list.append(ep_p[t, good_idx])
                chunk_list.append(ch)
    finally:
        env.close()

    dt = time.perf_counter() - t0
    expert_sr = n_succ_ep / max(n_total_ep, 1)
    ds = {
        "rgb": np.concatenate(rgb_list, axis=0),
        "depth": np.concatenate(depth_list, axis=0),
        "proprio": np.concatenate(prop_list, axis=0),
        "chunk": np.concatenate(chunk_list, axis=0),
        "n_episodes": n_total_ep,
        "n_success_episodes": n_succ_ep,
        "collect_sec": dt,
    }
    print(
        f"[Task A Data] Collected {n_total_ep} VisualDR+SoftBody eps in {dt:.2f}s | "
        f"Expert SR={100*expert_sr:.1f}% | Samples={len(ds['rgb']):,}"
    )
    return ds, expert_sr


def collect_task_b_dataset(
    n_episodes: int,
    B_collect: int,
    chunk_len: int,
    backend: str,
    seed: int,
) -> tuple[dict[str, np.ndarray], float]:
    rng = np.random.default_rng(seed)
    env = BatchedVLAReachEnv(B=B_collect, width=64, height=64, backend=backend, noise_scale=1.0)
    t0 = time.perf_counter()

    n_batches = max(1, math.ceil(n_episodes / B_collect))
    rgb_list: list[np.ndarray] = []
    depth_list: list[np.ndarray] = []
    prop_list: list[np.ndarray] = []
    tok_list: list[np.ndarray] = []
    chunk_list: list[np.ndarray] = []
    n_total_ep = 0
    n_succ_ep = 0

    try:
        for _bi in range(n_batches):
            obs = env.reset(rng)
            ep_rgb = np.empty((env.MAX_STEPS, B_collect, 64, 64, 3), dtype=np.uint8)
            ep_d = np.empty((env.MAX_STEPS, B_collect, 64, 64), dtype=np.float16)
            ep_p = np.empty((env.MAX_STEPS, B_collect, 4), dtype=np.float32)
            ep_a = np.empty((env.MAX_STEPS, B_collect, 2), dtype=np.float32)
            ep_tok = tokenize_prompts(obs["instruction"])  # [B, L]

            for t in range(env.MAX_STEPS):
                ep_rgb[t] = obs["rgb"]
                ep_d[t] = np.clip((obs["depth"] - 0.5) / 2.5, 0.0, 1.0).astype(np.float16)
                ep_p[t] = obs["proprio"]
                act = env.expert_action()
                ep_a[t] = act
                obs = env.step(act)

            succ = env.success_mask()
            n_total_ep += B_collect
            n_succ_ep += int(np.sum(succ))
            good_idx = np.where(succ)[0]
            if len(good_idx) == 0:
                continue

            for t in range(0, env.MAX_STEPS - 2, 2):
                end_t = min(t + chunk_len, env.MAX_STEPS)
                ch = np.zeros((len(good_idx), chunk_len, 2), dtype=np.float32)
                seg_a = np.transpose(ep_a[t:end_t, good_idx], (1, 0, 2))
                ch[:, : seg_a.shape[1], :] = seg_a
                if seg_a.shape[1] < chunk_len:
                    ch[:, seg_a.shape[1] :, :] = seg_a[:, -1:, :]
                rgb_list.append(ep_rgb[t, good_idx])
                depth_list.append(ep_d[t, good_idx])
                prop_list.append(ep_p[t, good_idx])
                tok_list.append(ep_tok[good_idx])
                chunk_list.append(ch)
    finally:
        env.close()

    dt = time.perf_counter() - t0
    expert_sr = n_succ_ep / max(n_total_ep, 1)
    ds = {
        "rgb": np.concatenate(rgb_list, axis=0),
        "depth": np.concatenate(depth_list, axis=0),
        "proprio": np.concatenate(prop_list, axis=0),
        "tokens": np.concatenate(tok_list, axis=0),
        "chunk": np.concatenate(chunk_list, axis=0),
        "n_episodes": n_total_ep,
        "n_success_episodes": n_succ_ep,
        "collect_sec": dt,
    }
    print(
        f"[Task B Data] Collected {n_total_ep} VLA+SoftBody eps in {dt:.2f}s | "
        f"Expert SR={100*expert_sr:.1f}% | Samples={len(ds['rgb']):,}"
    )
    return ds, expert_sr


@torch.no_grad()
def sample_diffusion_chunk_fan(
    model: VisuomotorFlowPolicy,
    obs_single: dict[str, np.ndarray],
    device: torch.device,
    n_samples: int = 8,
    n_steps: int = 10,
    seed: int = 123,
) -> np.ndarray:
    """Sample `n_samples` denoised action-chunk trajectories [K, H, 2] for dashboard fan overlay."""
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    rgbd = _obs_to_rgbd_tensor(obs_single["rgb"][None], obs_single["depth"][None], device)
    prop = torch.from_numpy(obs_single["proprio"][None]).to(device=device, dtype=torch.float32)
    cond = model.encode_obs(rgbd, prop).expand(n_samples, -1)
    a = torch.randn((n_samples, model.chunk_len, 2), generator=g, device=device, dtype=torch.float32)
    dt = 1.0 / n_steps
    for k in range(n_steps):
        tau = torch.full((n_samples,), (k + 0.5) * dt, device=device, dtype=torch.float32)
        a = a + dt * model.predict_velocity(a, tau, cond)
    return torch.clamp(a, -1.0, 1.0).cpu().numpy()


@torch.no_grad()
def eval_model_a_closed_loop(
    model: VisuomotorFlowPolicy,
    eval_init: dict[str, np.ndarray],
    backend: str,
    device: torch.device,
    showcase_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Closed-loop held-out VisualDR evaluation of Model A via Chrono DiffusionPolicyAdapter + ActionChunkingWrapper."""
    B = len(eval_init["goal_pos"])
    if showcase_indices is None:
        showcase_indices = list(range(min(8, B)))
    env = BatchedPushSoftBodyEnv(B=B, width=64, height=64, backend=backend, noise_scale=1.0)
    policy = wrap_model_a_chrono_adapter(model, device, n_steps=10, exec_steps=2, temporal_k=0.35)
    policy.reset(B)

    def _fallback(o: dict[str, Any]) -> np.ndarray:
        rgbd = _obs_to_rgbd_tensor(o["rgb"], o["depth"], device)
        prop = torch.from_numpy(o["proprio"]).to(device=device, dtype=torch.float32)
        cond = model.encode_obs(rgbd, prop)
        a = torch.zeros((B, model.chunk_len, 2), device=device)
        for k in range(10):
            tau = torch.full((B,), (k + 0.5) / 10.0, device=device)
            a = a + 0.1 * model.predict_velocity(a, tau, cond)
        return torch.clamp(a[:, 0, :], -1.0, 1.0).cpu().numpy()

    traces: dict[int, list[dict[str, Any]]] = {idx: [] for idx in showcase_indices}
    try:
        obs = env.set_exact_state(
            eval_init["agent_pos"],
            eval_init["agent_vel"],
            eval_init["puck_pos"],
            eval_init["puck_vel"],
            eval_init["goal_pos"],
            eval_init["gel_pos"],
            eval_init["dr_batch"],
            frame_seed=eval_init["frame_seed"],
        )
        for step in range(env.MAX_STEPS):
            soft_all = env.soft_sim.get_state()["pos"]
            dists_now = env.puck_goal_dist()
            for idx in showcase_indices:
                fan = sample_diffusion_chunk_fan(
                    model,
                    {
                        "rgb": obs["rgb"][idx],
                        "depth": obs["depth"][idx],
                        "proprio": obs["proprio"][idx],
                    },
                    device=device,
                    n_samples=7,
                    n_steps=10,
                    seed=700 + step * 13 + idx,
                )
                traces[idx].append(
                    {
                        "agent_pos": env.agent_pos[idx].copy(),
                        "agent_vel": env.agent_vel[idx].copy(),
                        "puck_pos": env.puck_pos[idx].copy(),
                        "puck_vel": env.puck_vel[idx].copy(),
                        "goal_pos": env.goal_pos[idx].copy(),
                        "gel_pos": env.gel_pos[idx].copy(),
                        "soft_pos": soft_all[idx].copy(),
                        "puck_goal_dist": float(dists_now[idx]),
                        "chunk_fan": fan,
                        "frame_seed": int(env.frame_seed),
                    }
                )
            act = _step_policy_robust(policy, obs, _fallback)
            obs = env.step(act)

        dists = env.puck_goal_dist()
        succ = env.success_mask()
        return {
            "success_rate": float(np.mean(succ)),
            "mean_final_dist": float(np.mean(dists)),
            "median_final_dist": float(np.median(dists)),
            "n_eval": int(B),
            "showcase_success": {idx: bool(succ[idx]) for idx in showcase_indices},
            "showcase_final_dist": {idx: float(dists[idx]) for idx in showcase_indices},
            "traces": traces,
        }
    finally:
        env.close()


@torch.no_grad()
def eval_model_b_closed_loop(
    model: ChronoVLAPolicy,
    eval_init: dict[str, np.ndarray],
    backend: str,
    device: torch.device,
    showcase_indices: list[int],
) -> dict[str, Any]:
    """Closed-loop held-out VisualDR evaluation of Model B via Chrono VLAAdapter + ActionChunkingWrapper."""
    B = len(eval_init["inst_ids"])
    env = BatchedVLAReachEnv(B=B, width=64, height=64, backend=backend, noise_scale=1.0)
    policy = wrap_model_b_chrono_adapter(model, device, exec_steps=2, temporal_k=0.35)
    policy.reset(B)

    def _fallback(o: dict[str, Any]) -> np.ndarray:
        rgbd = _obs_to_rgbd_tensor(o["rgb"], o["depth"], device)
        toks = torch.from_numpy(tokenize_prompts(o["instruction"])).to(device=device, dtype=torch.long)
        prop = torch.from_numpy(o["proprio"]).to(device=device, dtype=torch.float32)
        ch = model.sample_refined_chunk(rgbd, toks, prop, n_steps=6)
        return ch[:, 0, :].cpu().numpy()

    traces: dict[int, list[dict[str, Any]]] = {idx: [] for idx in showcase_indices}
    try:
        obs = env.set_exact_state(
            eval_init["agent_pos"],
            eval_init["agent_vel"],
            eval_init["obj_pos"],
            eval_init["inst_ids"],
            eval_init["dr_batch"],
            frame_seed=eval_init["frame_seed"],
        )
        for step in range(env.MAX_STEPS):
            soft_all = env.soft_sim.get_state()["pos"]
            dists_now = env.target_dist()
            for idx in showcase_indices:
                rgbd1 = _obs_to_rgbd_tensor(obs["rgb"][idx : idx + 1], obs["depth"][idx : idx + 1], device)
                tok1 = torch.from_numpy(tokenize_prompts([obs["instruction"][idx]])).to(device=device, dtype=torch.long)
                prop1 = torch.from_numpy(obs["proprio"][idx : idx + 1]).to(device=device, dtype=torch.float32)
                cond1 = model.encode_multimodal(rgbd1, tok1, prop1)
                bc1 = model.predict_bc_chunk(cond1).cpu().numpy()  # [1, H, 2]
                # Also draw 4 flow samples around BC for fan visualization
                g = torch.Generator(device=device)
                g.manual_seed(900 + step * 11 + idx)
                c_rep = cond1.expand(5, -1)
                a = torch.randn((5, model.chunk_len, 2), generator=g, device=device) * 0.55
                for k in range(6):
                    tau = torch.full((5,), (k + 0.5) / 6.0, device=device)
                    a = a + (1.0 / 6.0) * model.predict_flow_velocity(a, tau, c_rep)
                fan = np.concatenate([bc1, torch.clamp(a, -1.0, 1.0).cpu().numpy()], axis=0)
                traces[idx].append(
                    {
                        "agent_pos": env.agent_pos[idx].copy(),
                        "agent_vel": env.agent_vel[idx].copy(),
                        "obj_pos": env.obj_pos[idx].copy(),
                        "inst_id": int(env.inst_ids[idx]),
                        "prompt": obs["instruction"][idx],
                        "soft_pos": soft_all[idx].copy(),
                        "target_dist": float(dists_now[idx]),
                        "chunk_fan": fan,
                        "frame_seed": int(env.frame_seed),
                    }
                )
            act = _step_policy_robust(policy, obs, _fallback)
            obs = env.step(act)

        dists = env.target_dist()
        succ = env.success_mask()
        per_prompt: dict[str, float] = {}
        for pid, pname in enumerate(env.PROMPTS):
            m = env.inst_ids == pid
            per_prompt[pname] = float(np.mean(succ[m])) if np.any(m) else 0.0
        return {
            "success_rate": float(np.mean(succ)),
            "per_prompt_success": per_prompt,
            "mean_final_dist": float(np.mean(dists)),
            "median_final_dist": float(np.median(dists)),
            "n_eval": int(B),
            "traces": traces,
            "showcase_success": {idx: bool(succ[idx]) for idx in showcase_indices},
            "showcase_final_dist": {idx: float(dists[idx]) for idx in showcase_indices},
        }
    finally:
        env.close()


def train_model_a(
    ds: dict[str, np.ndarray],
    eval_init: dict[str, np.ndarray],
    *,
    epochs: int,
    batch_size: int,
    backend: str,
    device: torch.device,
) -> dict[str, Any]:
    """Train Model A with pure supervised Conditional Flow Matching MSE loss (ZERO PPO / ZERO RL)."""
    model = VisuomotorFlowPolicy(chunk_len=8, act_dim=2, proprio_dim=4, hidden=320).to(device)
    ema = VisuomotorFlowPolicy(chunk_len=8, act_dim=2, proprio_dim=4, hidden=320).to(device)
    ema.load_state_dict(model.state_dict())

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training Model A (Rectified-Flow Diffusion, {n_params:,} params, {epochs} epochs) ===")

    # Preload compact dataset directly into GPU memory for zero-bottleneck training
    rgb_gpu = torch.from_numpy(ds["rgb"]).to(device=device)       # uint8 [N, 64, 64, 3]
    depth_gpu = torch.from_numpy(ds["depth"]).to(device=device)   # float16 [N, 64, 64]
    prop_gpu = torch.from_numpy(ds["proprio"]).to(device=device)  # float32 [N, 4]
    chunk_gpu = torch.from_numpy(ds["chunk"]).to(device=device)   # float32 [N, 8, 2]
    N = len(rgb_gpu)

    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    k_flow = 2

    mid_epoch = max(1, epochs // 4)
    eval_epochs = {0, mid_epoch, epochs}
    evals: dict[str, dict[str, Any]] = {}
    loss_history: list[float] = []

    # Epoch 0 (Untrained) closed-loop evaluation
    cand_a = list(range(min(8, len(eval_init["goal_pos"]))))
    e0 = eval_model_a_closed_loop(ema, eval_init, backend, device, showcase_indices=cand_a)
    evals["epoch_0"] = e0
    print(f"  [Model A | Epoch  0/{epochs}] Untrained Eval -> SR={100*e0['success_rate']:5.1f}% | dist={e0['mean_final_dist']:.3f}m")

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        ep_loss = 0.0
        n_steps = 0
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 8:
                continue
            rgb_f = rgb_gpu[idx].float().permute(0, 3, 1, 2) / 255.0
            d_f = depth_gpu[idx].float().unsqueeze(1)
            rgbd = torch.cat([rgb_f, d_f], dim=1)
            prop = prop_gpu[idx]
            a1 = chunk_gpu[idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                # Multi-sample Conditional Rectified Flow Matching (K=4 noise/time samples per visual encoding)
                cond = model.encode_obs(rgbd, prop)
                cond_rep = cond.repeat_interleave(k_flow, dim=0)
                a1_rep = a1.repeat_interleave(k_flow, dim=0)
                a0 = torch.randn_like(a1_rep)
                tau = torch.rand((len(a1_rep),), device=device, dtype=torch.float32)
                a_tau = (1.0 - tau[:, None, None]) * a0 + tau[:, None, None] * a1_rep
                target_v = a1_rep - a0
                pred_v = model.predict_velocity(a_tau, tau, cond_rep)
                loss = F.mse_loss(pred_v, target_v)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            _update_ema(ema, model, decay=0.992 if ep > 5 else 0.92)
            ep_loss += float(loss.item())
            n_steps += 1

        sched.step()
        mean_loss = ep_loss / max(n_steps, 1)
        loss_history.append(mean_loss)

        if ep in eval_epochs or ep % 4 == 0:
            msg = f"  [Model A | Epoch {ep:2d}/{epochs}] Flow-MSE={mean_loss:.4f}"
            if ep == mid_epoch:
                em = eval_model_a_closed_loop(ema, eval_init, backend, device, showcase_indices=cand_a)
                evals["mid"] = em
                msg += f" | Mid Eval -> SR={100*em['success_rate']:5.1f}% | dist={em['mean_final_dist']:.3f}m"
            elif ep == epochs:
                ef = eval_model_a_closed_loop(ema, eval_init, backend, device, showcase_indices=cand_a)
                evals["converged"] = ef
                msg += f" | Final Eval -> SR={100*ef['success_rate']:5.1f}% | dist={ef['mean_final_dist']:.3f}m"
            print(msg, flush=True)

    train_sec = time.perf_counter() - t0
    del rgb_gpu, depth_gpu, prop_gpu, chunk_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "n_params": n_params,
        "epochs": epochs,
        "mid_epoch": mid_epoch,
        "train_sec": train_sec,
        "loss_history": loss_history,
        "evals": evals,
    }


def train_model_b(
    ds: dict[str, np.ndarray],
    eval_init: dict[str, np.ndarray],
    showcase_indices: list[int],
    *,
    epochs: int,
    batch_size: int,
    backend: str,
    device: torch.device,
) -> dict[str, Any]:
    """Train Model B (Language-Conditioned VLA) with pure supervised BC + Flow-Matching loss."""
    model = ChronoVLAPolicy(chunk_len=8, act_dim=2, proprio_dim=4, hidden=256).to(device)
    ema = ChronoVLAPolicy(chunk_len=8, act_dim=2, proprio_dim=4, hidden=256).to(device)
    ema.load_state_dict(model.state_dict())

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training Model B (Language-Conditioned VLA, {n_params:,} params, {epochs} epochs) ===")

    rgb_gpu = torch.from_numpy(ds["rgb"]).to(device=device)
    depth_gpu = torch.from_numpy(ds["depth"]).to(device=device)
    prop_gpu = torch.from_numpy(ds["proprio"]).to(device=device)
    tok_gpu = torch.from_numpy(ds["tokens"]).to(device=device, dtype=torch.long)
    chunk_gpu = torch.from_numpy(ds["chunk"]).to(device=device)
    N = len(rgb_gpu)

    opt = torch.optim.AdamW(model.parameters(), lr=1.3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    k_flow = 2

    mid_epoch = max(1, epochs // 4)
    eval_epochs = {0, mid_epoch, epochs}
    evals: dict[str, dict[str, Any]] = {}
    loss_history: list[float] = []
    bc_loss_history: list[float] = []
    flow_loss_history: list[float] = []

    e0 = eval_model_b_closed_loop(ema, eval_init, backend, device, showcase_indices)
    evals["epoch_0"] = e0
    print(f"  [Model B | Epoch  0/{epochs}] Untrained Eval -> SR={100*e0['success_rate']:5.1f}% | dist={e0['mean_final_dist']:.3f}m")

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        ep_loss = ep_bc = ep_fl = 0.0
        n_steps = 0
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 8:
                continue
            rgb_f = rgb_gpu[idx].float().permute(0, 3, 1, 2) / 255.0
            d_f = depth_gpu[idx].float().unsqueeze(1)
            rgbd = torch.cat([rgb_f, d_f], dim=1)
            prop = prop_gpu[idx]
            toks = tok_gpu[idx]
            a1 = chunk_gpu[idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                cond = model.encode_multimodal(rgbd, toks, prop)
                pred_bc = model.predict_bc_chunk(cond)
                loss_bc = F.smooth_l1_loss(pred_bc, a1, beta=0.08)

                cond_rep = cond.repeat_interleave(k_flow, dim=0)
                a1_rep = a1.repeat_interleave(k_flow, dim=0)
                a0 = torch.randn_like(a1_rep)
                tau = torch.rand((len(a1_rep),), device=device, dtype=torch.float32)
                a_tau = (1.0 - tau[:, None, None]) * a0 + tau[:, None, None] * a1_rep
                pred_v = model.predict_flow_velocity(a_tau, tau, cond_rep)
                loss_fl = F.mse_loss(pred_v, a1_rep - a0)
                loss = loss_bc + 0.35 * loss_fl

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            _update_ema(ema, model, decay=0.990 if ep > 4 else 0.90)

            ep_loss += float(loss.item())
            ep_bc += float(loss_bc.item())
            ep_fl += float(loss_fl.item())
            n_steps += 1

        sched.step()
        loss_history.append(ep_loss / max(n_steps, 1))
        bc_loss_history.append(ep_bc / max(n_steps, 1))
        flow_loss_history.append(ep_fl / max(n_steps, 1))

        if ep in eval_epochs or ep % 4 == 0:
            msg = f"  [Model B | Epoch {ep:2d}/{epochs}] Total={loss_history[-1]:.4f} (BC={bc_loss_history[-1]:.4f}, Flow={flow_loss_history[-1]:.4f})"
            if ep == mid_epoch:
                em = eval_model_b_closed_loop(ema, eval_init, backend, device, showcase_indices)
                evals["mid"] = em
                msg += f" | Mid Eval -> SR={100*em['success_rate']:5.1f}% | dist={em['mean_final_dist']:.3f}m"
            elif ep == epochs:
                ef = eval_model_b_closed_loop(ema, eval_init, backend, device, showcase_indices)
                evals["converged"] = ef
                msg += f" | Final Eval -> SR={100*ef['success_rate']:5.1f}% | dist={ef['mean_final_dist']:.3f}m | per_prompt={ef['per_prompt_success']}"
            print(msg, flush=True)

    train_sec = time.perf_counter() - t0
    del rgb_gpu, depth_gpu, prop_gpu, tok_gpu, chunk_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "n_params": n_params,
        "epochs": epochs,
        "mid_epoch": mid_epoch,
        "train_sec": train_sec,
        "loss_history": loss_history,
        "bc_loss_history": bc_loss_history,
        "flow_loss_history": flow_loss_history,
        "evals": evals,
    }


# ---------------------------------------------------------------------------
# 5. High-Res Chrono V4 GPU Showcase Frame Rendering & Dashboard Composition
# ---------------------------------------------------------------------------

def _overlay_3d_trail(
    rgb_u8: np.ndarray,
    cam16: np.ndarray,
    trails: list[tuple[list[np.ndarray], tuple[int, int, int], int]],
    z_height: float = 0.03,
) -> np.ndarray:
    """Project 3D arena trajectories via exact Chrono pinhole camera onto RGB image."""
    pos = cam16[0:3]
    right = cam16[3:6]
    up = cam16[6:9]
    fwd = cam16[9:12]
    fx, fy, cx, cy = float(cam16[12]), float(cam16[13]), float(cam16[14]), float(cam16[15])
    img = Image.fromarray(rgb_u8.copy())
    draw = ImageDraw.Draw(img)
    for pts_xy, col, width in trails:
        if len(pts_xy) < 2:
            continue
        px_pts: list[tuple[int, int]] = []
        for xy in pts_xy:
            p3 = np.array([float(xy[0]), float(xy[1]), z_height], dtype=np.float32)
            rel = p3 - pos
            zc = float(np.dot(rel, fwd))
            if zc <= 0.05:
                continue
            xc = float(np.dot(rel, right))
            yc = float(np.dot(rel, up))
            u = int(round(fx * (xc / zc) + cx - 0.5))
            v = int(round(cy - fy * (yc / zc) - 0.5))
            px_pts.append((u, v))
        if len(px_pts) >= 2:
            draw.line(px_pts, fill=col, width=width)
            ex, ey = px_pts[-1]
            draw.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=col)
    return np.asarray(img, dtype=np.uint8)


def render_task_a_trace_hq(
    trace: list[dict[str, Any]],
    dr_row: np.ndarray,
    backend: str,
    res: int = 256,
) -> list[dict[str, np.ndarray]]:
    """Re-render recorded closed-loop states through ChronoRendererGPU at 256x256 (100% genuine GPU pixels)."""
    env = BatchedPushSoftBodyEnv(B=1, width=res, height=res, backend=backend, noise_scale=0.6)
    cam16 = env.cam_batch[0, 0].copy()
    frames: list[dict[str, np.ndarray]] = []
    agent_hist: list[np.ndarray] = []
    puck_hist: list[np.ndarray] = []
    try:
        for st in trace:
            obs = env.set_exact_state(
                st["agent_pos"][None],
                st["agent_vel"][None],
                st["puck_pos"][None],
                st["puck_vel"][None],
                st["goal_pos"][None],
                st["gel_pos"][None],
                dr_row[None],
                soft_pos=st["soft_pos"][None],
                frame_seed=st["frame_seed"],
            )
            agent_hist.append(st["agent_pos"].copy())
            puck_hist.append(st["puck_pos"].copy())
            raw_rgb = obs["rgb"][0].copy()
            trail_rgb = _overlay_3d_trail(
                raw_rgb,
                cam16,
                [
                    (agent_hist, (56, 224, 255), 3),
                    (puck_hist, (255, 130, 82), 3),
                ],
                z_height=0.025,
            )
            seg_rgb, _ = seg_to_rgb_with_bboxes(obs["seg"][0], env.ID_TO_LABEL, env.PALETTE)
            frames.append(
                {
                    "rgb": raw_rgb,
                    "rgb_trail": trail_rgb,
                    "depth_rgb": depth_to_colormap_u8(obs["depth"][0]),
                    "seg_rgb": seg_rgb,
                    "agent_pos": st["agent_pos"].copy(),
                    "puck_pos": st["puck_pos"].copy(),
                    "goal_pos": st["goal_pos"].copy(),
                    "gel_pos": st["gel_pos"].copy(),
                    "dist": st["puck_goal_dist"],
                    "chunk_fan": st["chunk_fan"].copy(),
                }
            )
    finally:
        env.close()
    return frames


def render_task_b_trace_hq(
    trace: list[dict[str, Any]],
    dr_row: np.ndarray,
    backend: str,
    res: int = 256,
) -> list[dict[str, np.ndarray]]:
    env = BatchedVLAReachEnv(B=1, width=res, height=res, backend=backend, noise_scale=0.6)
    cam16 = env.cam_batch[0, 0].copy()
    frames: list[dict[str, np.ndarray]] = []
    agent_hist: list[np.ndarray] = []
    try:
        for st in trace:
            obs = env.set_exact_state(
                st["agent_pos"][None],
                st["agent_vel"][None],
                st["obj_pos"][None],
                np.array([st["inst_id"]], dtype=np.int64),
                dr_row[None],
                soft_pos=st["soft_pos"][None],
                frame_seed=st["frame_seed"],
            )
            agent_hist.append(st["agent_pos"].copy())
            raw_rgb = obs["rgb"][0].copy()
            trail_rgb = _overlay_3d_trail(
                raw_rgb,
                cam16,
                [(agent_hist, (255, 200, 72), 3)],
                z_height=0.025,
            )
            seg_rgb, _ = seg_to_rgb_with_bboxes(obs["seg"][0], env.ID_TO_LABEL, env.PALETTE)
            frames.append(
                {
                    "rgb": raw_rgb,
                    "rgb_trail": trail_rgb,
                    "depth_rgb": depth_to_colormap_u8(obs["depth"][0]),
                    "seg_rgb": seg_rgb,
                    "agent_pos": st["agent_pos"].copy(),
                    "obj_pos": st["obj_pos"].copy(),
                    "inst_id": st["inst_id"],
                    "prompt": st["prompt"],
                    "dist": st["target_dist"],
                    "chunk_fan": st["chunk_fan"].copy(),
                }
            )
    finally:
        env.close()
    return frames


def _render_mini_telemetry_panel(
    width: int,
    height: int,
    *,
    title: str,
    loss_hist: list[float],
    mid_ep: int,
    sr_e0: float,
    sr_mid: float,
    sr_fin: float,
    accent: str,
) -> np.ndarray:
    """Pre-render crisp dark-theme loss + closed-loop success bar panel."""
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#101522")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.45, left=0.14, right=0.96, top=0.86, bottom=0.14)

    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#141b2d")
    xs = np.arange(1, len(loss_hist) + 1)
    ax1.plot(xs, loss_hist, color=accent, lw=2.2)
    ax1.fill_between(xs, loss_hist, np.min(loss_hist) * 0.9, color=accent, alpha=0.15)
    ax1.axvline(mid_ep, color="#f59e0b", ls="--", lw=1.2, alpha=0.8)
    ax1.set_yscale("log")
    ax1.set_title(title, color="#f1f5f9", fontsize=9.5, fontweight="bold", pad=6)
    ax1.set_ylabel("Loss", color="#94a3b8", fontsize=8)
    ax1.tick_params(colors="#94a3b8", labelsize=7.5)
    ax1.grid(True, alpha=0.15, color="#64748b")
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax1.spines[s].set_color("#334155")

    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#141b2d")
    labels = ["Ep 0\n(Untrained)", f"Ep {mid_ep}\n(Mid)", f"Ep {len(loss_hist)}\n(Final)"]
    vals = [100.0 * sr_e0, 100.0 * sr_mid, 100.0 * sr_fin]
    cols = ["#ef4444", "#f59e0b", "#22c55e"]
    bars = ax2.bar(labels, vals, color=cols, width=0.52, edgecolor="#0f172a", linewidth=0.8)
    ax2.axhline(85.0, color="#38bdf8", ls=":", lw=1.1, alpha=0.8)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Eval SR %", color="#94a3b8", fontsize=8)
    ax2.tick_params(colors="#cbd5e1", labelsize=7.5)
    ax2.grid(True, axis="y", alpha=0.15, color="#64748b")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 3.0, f"{v:.0f}%", ha="center", va="bottom", color="#f8fafc", fontsize=8.5, fontweight="bold")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax2.spines[s].set_color("#334155")

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return rgba[:, :, :3].copy()


def _draw_action_fan_card(
    width: int,
    height: int,
    *,
    mode_title: str,
    prompt_text: str,
    agent_pos: np.ndarray,
    chunk_fan: np.ndarray,
    target_pos: np.ndarray,
    puck_pos: np.ndarray | None,
    gel_pos: np.ndarray | None,
    extra_objs: list[tuple[np.ndarray, tuple[int, int, int], str]] | None = None,
    accent: tuple[int, int, int] = (56, 189, 248),
) -> Image.Image:
    """Render live 2D arena radar + predicted denoised action-chunk fan `[K, H=8, A=2]`."""
    card = Image.new("RGB", (width, height), (16, 21, 34))
    draw = ImageDraw.Draw(card)
    f_title = _load_font(12, bold=True)
    f_sub = _load_font(11, bold=True)
    f_sm = _load_font(10, bold=False)

    draw.rounded_rectangle([0, 0, width - 1, height - 1], radius=8, outline=(46, 62, 92), width=1)
    draw.text((10, 7), mode_title, fill=(226, 232, 240), font=f_title)

    # Prompt badge
    draw.rounded_rectangle([8, 25, width - 9, 47], radius=5, fill=(24, 34, 56), outline=accent, width=1)
    draw.text((14, 29), prompt_text, fill=(248, 250, 252), font=f_sub)

    # 2D Arena top-down projection box
    box_x0, box_y0 = 14, 54
    box_s = min(width - 28, height - 68)
    box_x0 = (width - box_s) // 2
    draw.rectangle([box_x0, box_y0, box_x0 + box_s, box_y0 + box_s], fill=(12, 17, 28), outline=(51, 65, 85), width=1)

    def to_px(xy: np.ndarray) -> tuple[int, int]:
        u = float(np.clip((xy[0] + 0.72) / 1.44, 0.02, 0.98))
        v = float(np.clip((0.72 - xy[1]) / 1.44, 0.02, 0.98))
        return (int(box_x0 + u * box_s), int(box_y0 + v * box_s))

    # Subtle grid
    for g in (0.25, 0.5, 0.75):
        gx = int(box_x0 + g * box_s)
        gy = int(box_y0 + g * box_s)
        draw.line([(gx, box_y0), (gx, box_y0 + box_s)], fill=(25, 33, 50), width=1)
        draw.line([(box_x0, gy), (box_x0 + box_s, gy)], fill=(25, 33, 50), width=1)

    if extra_objs:
        for pos, col, _lbl in extra_objs:
            px, py = to_px(pos)
            draw.ellipse([px - 7, py - 7, px + 7, py + 7], fill=col, outline=(240, 244, 248), width=1)

    if gel_pos is not None:
        gx, gy = to_px(gel_pos)
        draw.rectangle([gx - 8, gy - 8, gx + 8, gy + 8], fill=(225, 62, 178), outline=(255, 190, 235), width=1)

    tx, ty = to_px(target_pos)
    draw.ellipse([tx - 11, ty - 11, tx + 11, ty + 11], outline=(56, 224, 134), width=2)

    if puck_pos is not None:
        kx, ky = to_px(puck_pos)
        draw.ellipse([kx - 6, ky - 6, kx + 6, ky + 6], fill=(246, 98, 72), outline=(255, 220, 210), width=1)

    # Draw denoised action-chunk trajectory fan (K samples integrated forward H=8 steps)
    for k in range(chunk_fan.shape[0]):
        pts = [to_px(agent_pos)]
        cur = agent_pos.copy()
        for h in range(chunk_fan.shape[1]):
            cur = np.clip(cur + chunk_fan[k, h] * 1.25 * 0.05, -0.68, 0.68)
            pts.append(to_px(cur))
        col = accent if k == 0 else (90, 145, 210)
        w = 3 if k == 0 else 1
        draw.line(pts, fill=col, width=w)
        ex, ey = pts[-1]
        draw.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=col)

    ax, ay = to_px(agent_pos)
    draw.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], fill=(36, 214, 238), outline=(255, 255, 255), width=2)
    draw.text((10, height - 15), "Denoised H=8 Chunk Fan (Convex Ensemble)", fill=(148, 163, 184), font=f_sm)
    return card


def _compose_dashboard_frame(
    *,
    banner_left: str,
    banner_right: str,
    accent_rgb: tuple[int, int, int],
    top_rgb: np.ndarray,
    top_depth: np.ndarray,
    top_seg: np.ndarray,
    stage_frames: list[tuple[str, np.ndarray, str, tuple[int, int, int]]],
    telemetry_img: Image.Image,
    fan_card: Image.Image,
    progress_frac: float,
) -> np.ndarray:
    """Compose a crisp 1280x720 dark-theme multi-panel video frame."""
    W, H = 1280, 720
    canvas = Image.new("RGB", (W, H), (11, 15, 25))
    draw = ImageDraw.Draw(canvas)

    f_hdr = _load_font(20, bold=True)
    f_pill = _load_font(13, bold=True)
    f_lbl = _load_font(13, bold=True)
    f_sm = _load_font(11, bold=True)

    # Header Bar (0..50)
    draw.rectangle([0, 0, W, 50], fill=(16, 22, 36))
    draw.line([(0, 50), (W, 50)], fill=(38, 52, 78), width=2)
    draw.text((20, 13), banner_left, fill=(248, 250, 252), font=f_hdr)
    # Right pill
    draw.rounded_rectangle([W - 410, 10, W - 18, 40], radius=12, fill=(22, 34, 58), outline=accent_rgb, width=2)
    draw.text((W - 396, 17), banner_right, fill=accent_rgb, font=f_pill)

    # Top Row: 3 Live Chrono V4 GPU Render2Sim2Real Panels (y = 60..356, each 396x296)
    top_titles = [
        ("LIVE CHRONO V4 GPU RGB (VisualDR + V3 Soft-Body)", top_rgb),
        ("LIVE DEPTH SENSOR (Metric Turbo Colormap)", top_depth),
        ("SEMANTIC SEGMENTATION + VLM 2D BBOXES", top_seg),
    ]
    top_w, top_h = 396, 294
    top_xs = [20, 442, 864]
    top_y = 60
    for (title, img_arr), tx in zip(top_titles, top_xs):
        draw.rounded_rectangle([tx - 2, top_y - 2, tx + top_w + 2, top_y + top_h + 2], radius=8, fill=(18, 24, 38), outline=(44, 58, 86), width=1)
        im = Image.fromarray(img_arr).resize((top_w, top_h - 24), Image.Resampling.BILINEAR)
        canvas.paste(im, (tx, top_y + 24))
        draw.rectangle([tx, top_y, tx + top_w, top_y + 24], fill=(20, 28, 44))
        draw.text((tx + 10, top_y + 5), title, fill=(226, 232, 240), font=f_sm)

    # Bottom Row (y = 368..702, height = 334):
    #   Left block (x = 20..716, width 696): 3 synced side-by-side Epoch 0 / Mid / Converged rollouts (each 224x284)
    #   Mid block (x = 730..992, width 262): Loss + Closed-loop Success Rate chart
    #   Right block (x = 1004..1260, width 256): Active Prompt + Live Denoised Action-Chunk Fan
    bot_y = 368
    draw.rounded_rectangle([18, bot_y, 718, 704], radius=8, fill=(16, 21, 34), outline=(44, 58, 86), width=1)
    draw.text((30, bot_y + 7), "SIDE-BY-SIDE HELD-OUT UNSEEN VISUAL-DR PROGRESSION (ZERO PPO / ZERO RL)", fill=(241, 245, 249), font=f_lbl)

    sub_w, sub_h = 220, 220
    sub_xs = [28, 258, 488]
    for (st_lbl, st_rgb, metric_txt, badge_col), sx in zip(stage_frames, sub_xs):
        sy = bot_y + 30
        draw.rounded_rectangle([sx - 2, sy - 2, sx + sub_w + 2, sy + sub_h + 74], radius=6, fill=(12, 16, 26), outline=badge_col, width=2)
        im = Image.fromarray(st_rgb).resize((sub_w, sub_h), Image.Resampling.BILINEAR)
        canvas.paste(im, (sx, sy))
        draw.rectangle([sx, sy, sx + sub_w, sy + 22], fill=(12, 16, 26))
        draw.text((sx + 8, sy + 4), st_lbl, fill=badge_col, font=f_sm)
        draw.text((sx + 8, sy + sub_h + 8), metric_txt, fill=(241, 245, 249), font=f_sm)

    # Telemetry panel
    canvas.paste(telemetry_img.resize((262, 336), Image.Resampling.LANCZOS), (730, bot_y))
    # Action-chunk fan card
    canvas.paste(fan_card.resize((256, 336), Image.Resampling.LANCZOS), (1004, bot_y))

    # Thin progress bar at very bottom
    draw.rectangle([0, H - 6, W, H], fill=(20, 28, 44))
    draw.rectangle([0, H - 6, int(W * max(0.0, min(1.0, progress_frac))), H], fill=accent_rgb)

    return np.asarray(canvas, dtype=np.uint8)


def encode_mp4_and_gif(frames_rgb: list[np.ndarray], mp4_path: Path, gif_path: Path, fps: int = 24) -> None:
    """Encode H.264 yuv420p MP4 (1280x720 @ 24fps) and sleek animated GIF."""
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    H, W, _ = frames_rgb[0].shape

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as exc:
            raise RuntimeError("Neither ffmpeg nor imageio-ffmpeg found to encode H.264 MP4") from exc

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "medium",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames_rgb:
        proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg MP4 encode failed (rc={rc}): {err[-500:]}")

    # Build clean GIF (800x450 @ 12 fps, adaptive palette)
    gif_frames = [
        Image.fromarray(frames_rgb[i]).resize((800, 450), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE, colors=192)
        for i in range(0, len(frames_rgb), 2)
    ]
    gif_frames[0].save(
        str(gif_path),
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(round(1000.0 / (fps / 2.0))),
        loop=0,
        optimize=True,
    )
    print(
        f"[Video] Saved {mp4_path.name} ({mp4_path.stat().st_size / 1e6:.2f} MB, {len(frames_rgb)} frames @ {fps}fps) "
        f"& {gif_path.name} ({gif_path.stat().st_size / 1e6:.2f} MB)"
    )


def save_filmstrip_png(
    hq_a: dict[str, list[dict[str, np.ndarray]]],
    hq_b: dict[str, list[dict[str, np.ndarray]]],
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    out_path: Path,
) -> None:
    """Create crisp 3x4 training progression filmstrip (Epoch 0, Mid, Converged x Model A + Model B + Sensors)."""
    fig = plt.figure(figsize=(20, 14.8), dpi=150, facecolor="#0b0f19")
    gs = fig.add_gridspec(3, 4, left=0.055, right=0.985, top=0.845, bottom=0.035, wspace=0.12, hspace=0.22)

    fig.suptitle(
        "Chrono V4 Render2Sim2Real — Non-PPO Visuomotor Learning Progression (Epoch 0 → Mid → Converged)",
        color="#f8fafc",
        fontsize=18,
        fontweight="bold",
        y=0.968,
    )
    fig.text(
        0.5,
        0.928,
        "100% Supervised Flow-Matching Diffusion & Language-Conditioned VLA (ZERO PPO / ZERO RL) | Live GPU RGB-D + VisualDR + V3 Deformable Soft-Body",
        ha="center",
        color="#94a3b8",
        fontsize=11.5,
    )

    stages = [
        ("epoch_0", "Epoch 0 (Untrained)", "#ef4444"),
        ("mid", f"Mid-Training (Ep {res_a['mid_epoch']}/{res_b['mid_epoch']})", "#f59e0b"),
        ("converged", f"Converged (Ep {res_a['epochs']}/{res_b['epochs']})", "#22c55e"),
    ]
    col_titles = [
        "Model A: Rectified-Flow Diffusion\n(Push-to-Target + V3 Soft-Body RGB)",
        "Model A: Live Depth & Seg + 2D BBoxes",
        "Model B: Language-Conditioned VLA\n(Multi-Task Prompt + V3 Soft-Body RGB)",
        "Model B: Live Depth & Seg + 2D BBoxes",
    ]

    for row_i, (skey, sname, scol) in enumerate(stages):
        fa_list = hq_a[skey]
        fb_list = hq_b[skey]
        # Pick final / representative action frame (~78% through rollout so motion & outcome are unmistakable)
        fa = fa_list[min(len(fa_list) - 1, int(len(fa_list) * 0.85))]
        fb = fb_list[min(len(fb_list) - 1, int(len(fb_list) * 0.85))]

        sr_a = 100.0 * res_a["evals"][skey]["success_rate"]
        d_a = res_a["evals"][skey]["mean_final_dist"]
        sr_b = 100.0 * res_b["evals"][skey]["success_rate"]
        d_b = res_b["evals"][skey]["mean_final_dist"]

        # Col 0: Model A RGB + 3D trajectory trail
        ax0 = fig.add_subplot(gs[row_i, 0])
        ax0.imshow(fa["rgb_trail"])
        ax0.set_xticks([])
        ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_edgecolor(scol)
            sp.set_linewidth(2.4)
        ax0.set_ylabel(sname, color=scol, fontsize=12, fontweight="bold", labelpad=10)
        if row_i == 0:
            ax0.set_title(col_titles[0], color="#e2e8f0", fontsize=11, fontweight="bold", pad=10)
        ax0.text(
            0.03, 0.04,
            f"Held-out SR: {sr_a:.1f}%  |  Dist: {d_a:.3f}m",
            transform=ax0.transAxes,
            color="#f8fafc",
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor=scol, alpha=0.88),
        )

        # Col 1: Model A Depth + Seg side-by-side composite
        ax1 = fig.add_subplot(gs[row_i, 1])
        comp_a = np.concatenate([fa["depth_rgb"], fa["seg_rgb"]], axis=1)
        ax1.imshow(comp_a)
        ax1.set_xticks([])
        ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(1.5)
        if row_i == 0:
            ax1.set_title(col_titles[1], color="#e2e8f0", fontsize=11, fontweight="bold", pad=10)
        ax1.text(0.03, 0.04, "Depth (Turbo)  |  Seg + VLM BBoxes", transform=ax1.transAxes, color="#cbd5e1", fontsize=8.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", edgecolor="#475569", alpha=0.88))

        # Col 2: Model B RGB + 3D trajectory trail
        ax2 = fig.add_subplot(gs[row_i, 2])
        ax2.imshow(fb["rgb_trail"])
        ax2.set_xticks([])
        ax2.set_yticks([])
        for sp in ax2.spines.values():
            sp.set_edgecolor(scol)
            sp.set_linewidth(2.4)
        if row_i == 0:
            ax2.set_title(col_titles[2], color="#e2e8f0", fontsize=11, fontweight="bold", pad=10)
        ax2.text(
            0.03, 0.90,
            f'Prompt: "{fb["prompt"]}"',
            transform=ax2.transAxes,
            color="#38bdf8",
            fontsize=9.0,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.88),
        )
        ax2.text(
            0.03, 0.04,
            f"Held-out SR: {sr_b:.1f}%  |  Dist: {d_b:.3f}m",
            transform=ax2.transAxes,
            color="#f8fafc",
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor=scol, alpha=0.88),
        )

        # Col 3: Model B Depth + Seg side-by-side composite
        ax3 = fig.add_subplot(gs[row_i, 3])
        comp_b = np.concatenate([fb["depth_rgb"], fb["seg_rgb"]], axis=1)
        ax3.imshow(comp_b)
        ax3.set_xticks([])
        ax3.set_yticks([])
        for sp in ax3.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(1.5)
        if row_i == 0:
            ax3.set_title(col_titles[3], color="#e2e8f0", fontsize=11, fontweight="bold", pad=10)
        ax3.text(0.03, 0.04, "Depth (Turbo)  |  Seg + VLM BBoxes", transform=ax3.transAxes, color="#cbd5e1", fontsize=8.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", edgecolor="#475569", alpha=0.88))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)
    print(f"[Chart] Saved {out_path.name}")


def quick_render_throughput_sweep(backend: str = "auto") -> list[dict[str, Any]]:
    """Measure live ChronoRendererGPU throughput across B=64..1024 if external bench JSON not supplied."""
    rows: list[dict[str, Any]] = []
    dr_cfg = _make_dr_config(noise_scale=1.0)
    rng = np.random.default_rng(7)
    soft_model = make_tet_box(size=(0.2, 0.2, 0.2), divs=(2, 2, 2), center=(0.0, 0.0, 0.12))
    mesh_mat = np.array([0.9, 0.2, 0.7, 0.3, 0.1, 5.0, 1.0, 0.0], dtype=np.float32)

    for res in (64, 128):
        for B in (64, 256, 512, 1024):
            for enable_mesh in (False, True):
                rend = _make_renderer(
                    B=B,
                    width=res,
                    height=res,
                    max_geoms=8,
                    max_verts=soft_model.n_verts,
                    max_tris=len(soft_model.surface_tris),
                    backend=backend,
                )
                try:
                    cam16 = _cam_vec16((0.0, -1.3, 1.3), (0.0, 0.0, 0.05), res, res)
                    rend.set_cameras(np.broadcast_to(cam16[None, None, :], (B, 1, 16)).copy())
                    rend.set_visual_dr(_sample_dr(dr_cfg, B, rng))
                    geoms = np.zeros((B, 6, 20), dtype=np.float32)
                    _pack_arena_walls(geoms, 0)
                    geoms[:, 4, 0] = 0.0
                    geoms[:, 4, 1:4] = (0.0, 0.0, 0.12)
                    geoms[:, 4, 4] = 1.0
                    geoms[:, 4, 8] = 0.12
                    geoms[:, 4, 11:14] = (0.1, 0.8, 0.95)
                    geoms[:, 4, 14:17] = (0.25, 0.3, 2.0)
                    geoms[:, 5, 0] = 1.0
                    geoms[:, 5, 1:4] = (0.3, 0.2, 0.1)
                    geoms[:, 5, 4] = 1.0
                    geoms[:, 5, 8:11] = (0.1, 0.1, 0.1)
                    geoms[:, 5, 11:14] = (0.95, 0.7, 0.15)
                    geoms[:, 5, 14:17] = (0.25, 0.5, 3.0)
                    rend.set_geoms(geoms)
                    if enable_mesh:
                        verts = np.broadcast_to(soft_model.rest_pos[None, :, :], (B, soft_model.n_verts, 3)).copy()
                        rend.set_mesh(verts, soft_model.surface_tris.astype(np.int32), mesh_mat)
                    # Warmup + timed loop
                    for k in range(4):
                        rend.render(frame_seed=k, enable_mesh=enable_mesh, enable_post=True)
                    _ = rend.read_rgb_u8()
                    n_iters = 20 if res == 64 else 10
                    t0 = time.perf_counter()
                    for k in range(n_iters):
                        rend.render(frame_seed=100 + k, enable_mesh=enable_mesh, enable_post=True)
                    _ = rend.read_rgb_u8()
                    dt = time.perf_counter() - t0
                    fps = (B * n_iters) / dt
                    mpix_s = fps * (res * res) / 1e6
                    rows.append(
                        {
                            "B": B,
                            "n_cams": 1,
                            "width": res,
                            "height": res,
                            "enable_mesh": enable_mesh,
                            "fps": fps,
                            "mpix_per_s": mpix_s,
                            "device": getattr(rend, "device_name", "Colab GPU"),
                        }
                    )
                finally:
                    rend.close()
    return rows


def save_throughput_and_curves_png(
    bench_rows: list[dict[str, Any]],
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    gpu_name: str,
    out_path: Path,
) -> None:
    """Create high-res publication figure: Render2Sim2Real Throughput (left) + Non-PPO Learning Curves (right)."""
    fig = plt.figure(figsize=(18, 7.6), dpi=160, facecolor="#0b0f19")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.0, 1.0], left=0.06, right=0.96, top=0.85, bottom=0.11, wspace=0.26, hspace=0.38)

    fig.suptitle(
        f"Chrono V4 Render2Sim2Real Throughput & Non-PPO Embodied-AI Learning ({gpu_name})",
        color="#f8fafc",
        fontsize=16.0,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.905,
        "Left: Headless Batched GPU Raycaster Scaling (B=64..1024)   |   Right: Supervised Flow-Matching Diffusion & Language-Conditioned VLA (ZERO PPO)",
        ha="center",
        color="#94a3b8",
        fontsize=10.5,
    )

    # Left spanning panel: Render2Sim2Real FPS & MPix/s scaling
    ax_l = fig.add_subplot(gs[:, 0])
    ax_l.set_facecolor("#121826")
    batches = [64, 256, 512, 1024]

    def _row_has_mesh(r: dict[str, Any]) -> bool:
        if "enable_mesh" in r:
            return bool(r["enable_mesh"])
        if "mesh" in r:
            return bool(r["mesh"])
        if "n_tris" in r:
            return int(r["n_tris"]) > 0
        return "mesh" in str(r.get("mode", "")).lower()

    def _extract_series(res: int, mesh: bool) -> tuple[list[float], list[float]]:
        fps_v, mp_v = [], []
        for b in batches:
            matches = [
                r for r in bench_rows
                if int(r.get("B", 0)) == b
                and int(r.get("width", r.get("res", 0))) == res
                and int(r.get("n_cams", 1)) == 1
                and _row_has_mesh(r) == mesh
            ]
            if matches:
                r0 = matches[0]
                fps = float(r0.get("fps", r0.get("frames_per_s", 0.0)))
                mp = float(r0.get("mpix_per_s", r0.get("megapixels_per_s", fps * res * res / 1e6)))
            else:
                fps, mp = 0.0, 0.0
            fps_v.append(fps)
            mp_v.append(mp)
        return fps_v, mp_v

    x = np.arange(len(batches))
    w = 0.20
    s64_r, mp64_r = _extract_series(64, False)
    s64_m, mp64_m = _extract_series(64, True)
    s128_r, mp128_r = _extract_series(128, False)
    s128_m, mp128_m = _extract_series(128, True)

    b1 = ax_l.bar(x - 1.5 * w, [v / 1e3 for v in s64_r], width=w, color="#38bdf8", label="64×64 Rigid (kFPS)")
    b2 = ax_l.bar(x - 0.5 * w, [v / 1e3 for v in s64_m], width=w, color="#a855f7", label="64×64 Rigid + V3 Soft Mesh (kFPS)")
    b3 = ax_l.bar(x + 0.5 * w, [v / 1e3 for v in s128_r], width=w, color="#22c55e", label="128×128 Rigid (kFPS)")
    b4 = ax_l.bar(x + 1.5 * w, [v / 1e3 for v in s128_m], width=w, color="#f59e0b", label="128×128 Rigid + V3 Soft Mesh (kFPS)")

    max_fps_k = max(max(s64_r, default=1.0), max(s128_r, default=1.0)) / 1e3
    ax_l.set_ylim(0, max_fps_k * 1.32)
    for bi, bars in enumerate((b1, b2, b3, b4)):
        for ji, bar in enumerate(bars):
            h = bar.get_height()
            if h > 0:
                lbl = f"{h:.0f}k" if h >= 100.0 else f"{h:.1f}k"
                # Stagger adjacent near-equal bars cleanly at B=64 so labels never collide
                dy = max_fps_k * (0.042 if (ji == 0 and bi == 2) else 0.014)
                ax_l.text(bar.get_x() + bar.get_width() / 2.0, h + dy, lbl, ha="center", va="bottom", color="#e2e8f0", fontsize=7.6, fontweight="bold")

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([f"B = {b}" for b in batches], color="#e2e8f0", fontsize=10, fontweight="bold")
    ax_l.set_ylabel("Throughput (Thousand Frames / sec)", color="#38bdf8", fontsize=10.5, fontweight="bold")
    ax_l.set_title("Chrono V4 Render2Sim2Real Batched GPU Throughput (A100-SXM4-40GB)", color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
    ax_l.tick_params(axis="y", colors="#cbd5e1")
    ax_l.grid(True, axis="y", alpha=0.16, color="#64748b")

    ax_l2 = ax_l.twinx()
    ax_l2.plot(x, mp128_r, color="#fb7185", marker="o", lw=2.3, ms=6, label="128×128 Rigid MPix/s")
    ax_l2.plot(x, mp64_r, color="#fde047", marker="s", lw=2.0, ls="--", ms=5, label="64×64 Rigid MPix/s")
    mp_max = max(max(mp128_r, default=1.0), max(mp64_r, default=1.0))
    mp_min = min(min(mp128_r, default=0.0), min(mp64_r, default=0.0))
    ax_l2.set_ylim(max(0.0, mp_min * 0.88), mp_max * 1.24)
    ax_l2.set_ylabel("Pixel Throughput (Megapixels / sec)", color="#fb7185", fontsize=10.5, fontweight="bold")
    ax_l2.tick_params(axis="y", colors="#fda4af")
    ax_l2.spines["top"].set_visible(False)
    ax_l.spines["top"].set_visible(False)

    h1, l1 = ax_l.get_legend_handles_labels()
    h2, l2 = ax_l2.get_legend_handles_labels()
    ax_l.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6, framealpha=0.95)

    # Top-Right: Training Loss Curves (normalized progress 0..100%)
    ax_rt = fig.add_subplot(gs[0, 1])
    ax_rt.set_facecolor("#121826")
    la = res_a["loss_history"]
    lb = res_b["loss_history"]
    xa = np.linspace(0, 100, len(la))
    xb = np.linspace(0, 100, len(lb))
    ax_rt.plot(xa, la, color="#38bdf8", lw=2.4, label=f"Model A: Flow-Matching Diffusion (Ep 1→{len(la)})")
    ax_rt.plot(xb, lb, color="#c084fc", lw=2.4, label=f"Model B: Language-Conditioned VLA (Ep 1→{len(lb)})")
    ax_rt.set_yscale("log")
    ax_rt.set_xlabel("Training Progress (% of Epochs)", color="#94a3b8", fontsize=9.5)
    ax_rt.set_ylabel("Supervised Loss (log)", color="#cbd5e1", fontsize=9.5, fontweight="bold")
    ax_rt.set_title("Pure Supervised Training Loss (Zero PPO / Zero RL)", color="#f8fafc", fontsize=11.5, fontweight="bold", pad=8)
    ax_rt.tick_params(colors="#cbd5e1", labelsize=9)
    ax_rt.grid(True, alpha=0.16, color="#64748b")
    ax_rt.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)
    for sp in ("top", "right"):
        ax_rt.spines[sp].set_visible(False)

    # Bottom-Right: Held-out Unseen VisualDR Closed-Loop Success Rate Progression
    ax_rb = fig.add_subplot(gs[1, 1])
    ax_rb.set_facecolor("#121826")
    stages = ["Epoch 0\n(Untrained)", "Mid-Training\n(~25% Epochs)", "Converged\n(Final EMA)"]
    sx = np.arange(len(stages))
    sw = 0.34
    va = [100.0 * res_a["evals"][k]["success_rate"] for k in ("epoch_0", "mid", "converged")]
    vb = [100.0 * res_b["evals"][k]["success_rate"] for k in ("epoch_0", "mid", "converged")]

    ba = ax_rb.bar(sx - sw / 2, va, width=sw, color="#38bdf8", edgecolor="#0f172a", label="Model A: Rectified-Flow Diffusion")
    bb = ax_rb.bar(sx + sw / 2, vb, width=sw, color="#c084fc", edgecolor="#0f172a", label="Model B: Language-Conditioned VLA")
    ax_rb.set_ylim(0, 108)
    ax_rb.set_xticks(sx)
    ax_rb.set_xticklabels(stages, color="#e2e8f0", fontsize=9.5, fontweight="bold")
    ax_rb.set_ylabel("Closed-Loop Success Rate (%)", color="#cbd5e1", fontsize=9.5, fontweight="bold")
    ax_rb.set_title("Held-Out Unseen VisualDR Closed-Loop Evaluation", color="#f8fafc", fontsize=11.5, fontweight="bold", pad=8)
    ax_rb.tick_params(axis="y", colors="#cbd5e1")
    ax_rb.grid(True, axis="y", alpha=0.16, color="#64748b")
    for bars in (ba, bb):
        for bar in bars:
            h = bar.get_height()
            ax_rb.text(bar.get_x() + bar.get_width() / 2.0, h + 2.5, f"{h:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=9.0, fontweight="bold")
    ax_rb.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0)
    med_a = res_a["evals"]["converged"].get("median_final_dist", 0.0)
    med_b = res_b["evals"]["converged"].get("median_final_dist", 0.0)
    gel_sr = 100.0 * res_b["evals"]["converged"].get("per_prompt_success", {}).get("reach magenta gel cube", 0.0)
    ax_rb.text(
        0.02, 0.56,
        f"Converged Median Dist:\n• Model A: {med_a:.3f}m (goal ≤0.165m)\n• Model B: {med_b:.4f}m ({gel_sr:.0f}% gel cube;\n  rigid stop wall at 0.1514m)",
        transform=ax_rb.transAxes,
        color="#cbd5e1",
        fontsize=7.6,
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#334155", alpha=0.92),
    )
    for sp in ("top", "right"):
        ax_rb.spines[sp].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), facecolor=fig.get_facecolor(), dpi=160)
    plt.close(fig)
    print(f"[Chart] Saved {out_path.name}")


# ---------------------------------------------------------------------------
# 6. Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Chrono V4 Non-PPO Visuomotor Diffusion & VLA Training Showcase")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--out-dir", default="/content/v4_artifacts")
    ap.add_argument("--bench-json", default="", help="Optional path to v4_render_bench.json from Job 1")
    ap.add_argument("--episodes-a", type=int, default=2048)
    ap.add_argument("--episodes-b", type=int, default=1920)
    ap.add_argument("--epochs-a", type=int, default=48)
    ap.add_argument("--epochs-b", type=int, default=36)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--collect-batch", type=int, default=64)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--replot-only", action="store_true", help="Re-generate v4_render_throughput_and_curves.png from saved JSONs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.replot_only:
        res = json.loads((out_dir / "v4_non_ppo_results.json").read_text(encoding="utf-8"))
        bench_data = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
        rows = bench_data["render"] if isinstance(bench_data, dict) and "render" in bench_data else (
            bench_data["results"] if isinstance(bench_data, dict) and "results" in bench_data else (
                bench_data["rows"] if isinstance(bench_data, dict) and "rows" in bench_data else bench_data
            )
        )
        save_throughput_and_curves_png(
            rows,
            res["model_a"],
            res["model_b"],
            res.get("gpu_name", "NVIDIA GPU"),
            out_dir / "v4_render_throughput_and_curves.png",
        )
        return 0

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Chrono V4 Non-PPO Showcase] Device={device} ({gpu_name}) | out_dir={out_dir}")

    # 1. Build fixed held-out unseen VisualDR test sets for BOTH Task A & Task B
    eval_rng_a = np.random.default_rng(args.seed + 9001)
    tmp_env_a = BatchedPushSoftBodyEnv(B=args.eval_batch, width=64, height=64, backend=args.backend)
    tmp_env_a.reset(eval_rng_a)
    eval_init_a = {
        "agent_pos": tmp_env_a.agent_pos.copy(),
        "agent_vel": tmp_env_a.agent_vel.copy(),
        "puck_pos": tmp_env_a.puck_pos.copy(),
        "puck_vel": tmp_env_a.puck_vel.copy(),
        "goal_pos": tmp_env_a.goal_pos.copy(),
        "gel_pos": tmp_env_a.gel_pos.copy(),
        "dr_batch": tmp_env_a.dr_batch.copy(),
        "frame_seed": int(tmp_env_a.frame_seed),
    }
    tmp_env_a.close()

    eval_rng_b = np.random.default_rng(args.seed + 9002)
    B_eval_b = max(3, (args.eval_batch // 3) * 3)
    forced_ids = np.arange(B_eval_b, dtype=np.int64) % 3  # idx 0=cyan sphere, 1=gold box, 2=magenta gel cube
    tmp_env_b = BatchedVLAReachEnv(B=B_eval_b, width=64, height=64, backend=args.backend)
    tmp_env_b.reset(eval_rng_b, forced_inst_ids=forced_ids)
    eval_init_b = {
        "agent_pos": tmp_env_b.agent_pos.copy(),
        "agent_vel": tmp_env_b.agent_vel.copy(),
        "obj_pos": tmp_env_b.obj_pos.copy(),
        "inst_ids": tmp_env_b.inst_ids.copy(),
        "dr_batch": tmp_env_b.dr_batch.copy(),
        "frame_seed": int(tmp_env_b.frame_seed),
    }
    tmp_env_b.close()
    cand_b_indices = list(range(min(12, B_eval_b)))

    # 2. Collect GPU Render2Sim2Real expert datasets & train BOTH Non-PPO models
    ds_a, expert_sr_a = collect_task_a_dataset(args.episodes_a, args.collect_batch, 8, args.backend, args.seed + 10)
    res_a = train_model_a(ds_a, eval_init_a, epochs=args.epochs_a, batch_size=args.batch_size, backend=args.backend, device=device)

    ds_b, expert_sr_b = collect_task_b_dataset(args.episodes_b, args.collect_batch, 8, args.backend, args.seed + 20)
    res_b = train_model_b(ds_b, eval_init_b, cand_b_indices, epochs=args.epochs_b, batch_size=args.batch_size, backend=args.backend, device=device)

    # Pick representative held-out episodes where Epoch 0 failed and Converged succeeded
    cand_a = sorted(res_a["evals"]["converged"]["traces"].keys())
    best_a_idx = cand_a[0]
    for ci in cand_a:
        if (not res_a["evals"]["epoch_0"]["showcase_success"][ci]) and res_a["evals"]["converged"]["showcase_success"][ci]:
            best_a_idx = ci
            break

    showcase_b_indices: list[int] = []
    for pid in (0, 1, 2):
        cands_p = [ci for ci in cand_b_indices if int(eval_init_b["inst_ids"][ci]) == pid]
        chosen = cands_p[0]
        for ci in cands_p:
            if (not res_b["evals"]["epoch_0"]["showcase_success"][ci]) and res_b["evals"]["converged"]["showcase_success"][ci]:
                chosen = ci
                break
        showcase_b_indices.append(chosen)

    # 3. Render 256x256 Chrono V4 GPU showcase traces for Epoch 0, Mid, Converged
    print(f"\n[Video] Re-rendering held-out rollouts @ 256x256 (Model A idx={best_a_idx}, Model B idxs={showcase_b_indices})...")
    hq_a: dict[str, list[dict[str, np.ndarray]]] = {}
    for skey in ("epoch_0", "mid", "converged"):
        hq_a[skey] = render_task_a_trace_hq(res_a["evals"][skey]["traces"][best_a_idx], eval_init_a["dr_batch"][best_a_idx], args.backend, res=256)

    hq_b_all: dict[int, dict[str, list[dict[str, np.ndarray]]]] = {}
    for idx in showcase_b_indices:
        hq_b_all[idx] = {}
        for skey in ("epoch_0", "mid", "converged"):
            hq_b_all[idx][skey] = render_task_b_trace_hq(
                res_b["evals"][skey]["traces"][idx],
                eval_init_b["dr_batch"][idx],
                args.backend,
                res=256,
            )

    # 4. Compose 1280x720 @ 24 fps Multi-Panel Showcase Video (~19.5s = 468 frames)
    telem_a = Image.fromarray(
        _render_mini_telemetry_panel(
            262,
            336,
            title="Flow-Matching MSE & Eval SR",
            loss_hist=res_a["loss_history"],
            mid_ep=res_a["mid_epoch"],
            sr_e0=res_a["evals"]["epoch_0"]["success_rate"],
            sr_mid=res_a["evals"]["mid"]["success_rate"],
            sr_fin=res_a["evals"]["converged"]["success_rate"],
            accent="#38bdf8",
        )
    )
    telem_b = Image.fromarray(
        _render_mini_telemetry_panel(
            262,
            336,
            title="VLA BC+Flow Loss & Eval SR",
            loss_hist=res_b["loss_history"],
            mid_ep=res_b["mid_epoch"],
            sr_e0=res_b["evals"]["epoch_0"]["success_rate"],
            sr_mid=res_b["evals"]["mid"]["success_rate"],
            sr_fin=res_b["evals"]["converged"]["success_rate"],
            accent="#c084fc",
        )
    )

    video_frames: list[np.ndarray] = []
    # Part 1: Model A Diffusion Push-to-Target (~9.5s = 228 frames, repeating each sim step 3-4x for silky 24fps viewing)
    n_steps_a = len(hq_a["converged"])
    seq_a = [min(n_steps_a - 1, int(i * n_steps_a / 204)) for i in range(204)] + [n_steps_a - 1] * 24
    # Part 2: Model B VLA cycling cleanly across all 3 prompts (~10.5s = 252 frames = 84 frames per prompt)
    seq_b_pairs: list[tuple[int, int]] = []
    for idx in showcase_b_indices:
        n_sb = len(hq_b_all[idx]["converged"])
        for i in range(72):
            seq_b_pairs.append((idx, min(n_sb - 1, int(i * n_sb / 72))))
        for _ in range(12):
            seq_b_pairs.append((idx, n_sb - 1))

    total_frames = len(seq_a) + len(seq_b_pairs)
    frame_cursor = 0

    for t in seq_a:
        f0 = hq_a["epoch_0"][t]
        fm = hq_a["mid"][t]
        fc = hq_a["converged"][t]
        fan_card = _draw_action_fan_card(
            256,
            336,
            mode_title="MODEL A: RECTIFIED-FLOW DIFFUSION",
            prompt_text="Task: Visual Push + Soft-Body Avoid",
            agent_pos=fc["agent_pos"],
            chunk_fan=fc["chunk_fan"],
            target_pos=fc["goal_pos"],
            puck_pos=fc["puck_pos"],
            gel_pos=fc["gel_pos"],
            accent=(56, 189, 248),
        )
        stage_frames = [
            (f"EPOCH 0 (Untrained)", f0["rgb_trail"], f"SR: {100*res_a['evals']['epoch_0']['success_rate']:.0f}% | d={f0['dist']:.2f}m", (239, 68, 68)),
            (f"MID (Ep {res_a['mid_epoch']})", fm["rgb_trail"], f"SR: {100*res_a['evals']['mid']['success_rate']:.0f}% | d={fm['dist']:.2f}m", (245, 158, 11)),
            (f"CONVERGED (Ep {res_a['epochs']})", fc["rgb_trail"], f"SR: {100*res_a['evals']['converged']['success_rate']:.0f}% | d={fc['dist']:.2f}m", (34, 197, 94)),
        ]
        video_frames.append(
            _compose_dashboard_frame(
                banner_left="CHRONO V4 — RENDER2SIM2REAL NON-PPO VISUOMOTOR SHOWCASE",
                banner_right="MODEL A: RECTIFIED-FLOW DIFFUSION  |  ZERO PPO",
                accent_rgb=(56, 189, 248),
                top_rgb=fc["rgb"],
                top_depth=fc["depth_rgb"],
                top_seg=fc["seg_rgb"],
                stage_frames=stage_frames,
                telemetry_img=telem_a,
                fan_card=fan_card,
                progress_frac=frame_cursor / max(total_frames - 1, 1),
            )
        )
        frame_cursor += 1

    for idx, t in seq_b_pairs:
        f0 = hq_b_all[idx]["epoch_0"][t]
        fm = hq_b_all[idx]["mid"][t]
        fc = hq_b_all[idx]["converged"][t]
        tid = int(fc["inst_id"])
        obj_p = fc["obj_pos"]
        extras = [
            (obj_p[0], (36, 218, 242), "cyan"),
            (obj_p[1], (246, 192, 48), "gold"),
            (obj_p[2], (238, 72, 188), "gel"),
        ]
        fan_card = _draw_action_fan_card(
            256,
            336,
            mode_title="MODEL B: LANGUAGE-CONDITIONED VLA",
            prompt_text=f'Prompt: "{fc["prompt"]}"',
            agent_pos=fc["agent_pos"],
            chunk_fan=fc["chunk_fan"],
            target_pos=obj_p[tid],
            puck_pos=None,
            gel_pos=obj_p[2],
            extra_objs=extras,
            accent=(192, 132, 252),
        )
        stage_frames = [
            ("EPOCH 0 (Untrained)", f0["rgb_trail"], f"SR: {100*res_b['evals']['epoch_0']['success_rate']:.0f}% | d={f0['dist']:.2f}m", (239, 68, 68)),
            (f"MID (Ep {res_b['mid_epoch']})", fm["rgb_trail"], f"SR: {100*res_b['evals']['mid']['success_rate']:.0f}% | d={fm['dist']:.2f}m", (245, 158, 11)),
            (f"CONVERGED (Ep {res_b['epochs']})", fc["rgb_trail"], f"SR: {100*res_b['evals']['converged']['success_rate']:.0f}% | d={fc['dist']:.2f}m", (34, 197, 94)),
        ]
        video_frames.append(
            _compose_dashboard_frame(
                banner_left="CHRONO V4 — RENDER2SIM2REAL NON-PPO VISUOMOTOR SHOWCASE",
                banner_right="MODEL B: LANGUAGE-CONDITIONED VLA  |  ZERO PPO",
                accent_rgb=(192, 132, 252),
                top_rgb=fc["rgb"],
                top_depth=fc["depth_rgb"],
                top_seg=fc["seg_rgb"],
                stage_frames=stage_frames,
                telemetry_img=telem_b,
                fan_card=fan_card,
                progress_frac=frame_cursor / max(total_frames - 1, 1),
            )
        )
        frame_cursor += 1

    encode_mp4_and_gif(
        video_frames,
        out_dir / "v4_non_ppo_training_showcase.mp4",
        out_dir / "v4_non_ppo_training_showcase.gif",
        fps=24,
    )

    # 5. High-Res 3x4 Training Progression Filmstrip (using magenta gel cube prompt for Model B!)
    save_filmstrip_png(
        hq_a,
        hq_b_all[showcase_b_indices[2]],
        res_a,
        res_b,
        out_dir / "v4_non_ppo_training_filmstrip.png",
    )

    # 6. Render Throughput & Training Curves Figure
    if args.bench_json and Path(args.bench_json).exists():
        bdata = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
        bench_rows = bdata["render"] if isinstance(bdata, dict) and "render" in bdata else (
            bdata["results"] if isinstance(bdata, dict) and "results" in bdata else (
                bdata["rows"] if isinstance(bdata, dict) and "rows" in bdata else bdata
            )
        )
    else:
        print("\n[Bench] Measuring Render2Sim2Real throughput across B=64..1024 for chart...")
        bench_rows = quick_render_throughput_sweep(args.backend)

    save_throughput_and_curves_png(
        bench_rows,
        res_a,
        res_b,
        gpu_name,
        out_dir / "v4_render_throughput_and_curves.png",
    )

    # 7. Save clean structured results JSON (stripping heavy trace arrays)
    def _strip_traces(d: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in d.items():
            if k == "evals":
                out[k] = {
                    sk: {ek: ev for ek, ev in sv.items() if ek not in ("trace", "traces")}
                    for sk, sv in v.items()
                }
            else:
                out[k] = v
        return out

    summary = {
        "gpu_name": gpu_name,
        "seed": args.seed,
        "dataset_a": {
            "n_episodes": int(ds_a["n_episodes"]),
            "n_success_episodes": int(ds_a["n_success_episodes"]),
            "n_samples": int(len(ds_a["rgb"])),
            "expert_success_rate": float(expert_sr_a),
            "collect_sec": float(ds_a["collect_sec"]),
        },
        "dataset_b": {
            "n_episodes": int(ds_b["n_episodes"]),
            "n_success_episodes": int(ds_b["n_success_episodes"]),
            "n_samples": int(len(ds_b["rgb"])),
            "expert_success_rate": float(expert_sr_b),
            "collect_sec": float(ds_b["collect_sec"]),
        },
        "model_a": _strip_traces(res_a),
        "model_b": _strip_traces(res_b),
        "render_bench_rows": bench_rows,
        "video": {
            "frames": len(video_frames),
            "fps": 24,
            "duration_sec": round(len(video_frames) / 24.0, 2),
            "resolution": "1280x720",
        },
    }
    res_json_path = out_dir / "v4_non_ppo_results.json"
    res_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved summary JSON -> {res_json_path}")
    print(
        f"  Model A (Flow-Matching Diffusion): Ep0={100*res_a['evals']['epoch_0']['success_rate']:.1f}% -> "
        f"Mid={100*res_a['evals']['mid']['success_rate']:.1f}% -> "
        f"Final={100*res_a['evals']['converged']['success_rate']:.1f}%"
    )
    print(
        f"  Model B (Language-Conditioned VLA): Ep0={100*res_b['evals']['epoch_0']['success_rate']:.1f}% -> "
        f"Mid={100*res_b['evals']['mid']['success_rate']:.1f}% -> "
        f"Final={100*res_b['evals']['converged']['success_rate']:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
