# Chrono V4: Headless GPU Render2Sim2Real & Non-PPO Embodied AI (VLA, VLM & Diffusion Policies)

**Chrono V4** extends Chrono's single-source multi-vendor GPU simulation stack (**NVIDIA CUDA `sm_75..sm_120`**, **AMD ROCm `RDNA2/3/4` & `CDNA`**, **Apple Silicon Metal 3/4**) beyond standalone PPO into a complete **Render2Sim2Real** visual simulation and **model-agnostic embodied-AI** platform supporting **Vision-Language-Action (VLA)** models, **Vision-Language Model (VLM)** planners, **Diffusion & Rectified-Flow Policies**, **Off-Policy RL**, and **LeRobot-compatible imitation/offline dataset generation** — backed by **`213` machine-checked Lean 4 theorems (`0 sorry`, `0 admit`)** and **`85/85` zero-spill GPU kernels**.

---

## 1. Architecture Overview

Chrono V4 couples batched rigid-body (`V1/V2.1`) and matrix-free deformable (`V3`) physics directly to a zero-dependency headless GPU raycaster and standardized policy/dataset adapters:

```mermaid
flowchart LR
    P["ChronoPhysics (V1/V2.1)\nRigid ABA + Delassus SPG"] -->|Rigid Geoms| R["ChronoRenderGPU (V4)\n3 Zero-Spill GPU Kernels"]
    S["ChronoSoftBodyGPU / ChronoClothGPU (V3)\nSNH Soft Bodies & Cloth"] -->|D2D Device Vertices| R
    DR["VisualDRConfig\nSun, Sky, Exposure, RGB/Depth Noise"] --> R
    R -->|"rgb_u8 (B,C,H,W,3)\ndepth_f32 (B,C,H,W)\nseg_i32 (B,C,H,W)"| ENV["ChronoRenderVecEnv\n+ build_scene_graph_json()"]
    ENV --> VLA["VLAAdapter\nOpenVLA / Octo / pi0"]
    ENV --> VLM["VLMPlannerAdapter\nStructured JSON Subgoals"]
    ENV --> DIFF["DiffusionPolicyAdapter\nRectified Flow & DDIM"]
    VLA & VLM & DIFF --> CHUNK["ActionChunkingWrapper\nLean-Verified Convex Ensembling"]
    CHUNK -->|"Safe Clipped Actions [lo, hi]"| P
    ENV --> BUF["ChronoReplayBuffer\n& LeRobotEpisodeWriter"]
```

---

## 2. Headless Batched GPU Render2Sim2Real Engine

### 2.1 Three Zero-Spill Single-Source GPU Kernels (`gpu_render.gpu` & `metal/gpu_render.metal`)

Chrono V4 adds **3 portable headless rendering kernels** (bringing total cross-backend kernel lockstep to **`85/85`** across CUDA, ROCm, and Apple Metal, with **`0 bytes` register spills** across `sm_75, sm_80, sm_89, sm_90, sm_100, sm_120` and `gfx1032`):

1. **`chrono_render_rigid_f32` (`gpu_render.gpu:327-490`, ABI `"PPPPPPUUUUU"`):**
   - Analytical pinhole ray generation (`cr_pinhole_ray`, `L81-100`) per batched `(env b, camera c, pixel y, x)`.
   - Infinite checkerboard ground plane (`z = floor_z`) plus analytical ray–primitive intersection (`cr_geom_intersect_t`, `L116-211`) for **spheres** (rotationally invariant fast path), **oriented boxes** (slab overlap), **capsules**, and **cylinders** (shared finite side-wall solver).
   - Analytical soft contact shadow ray (`vis = 0.25` when occluded) and energy-conserving Blinn–Phong PBR + hemisphere ambient sky/ground shading.
   - Register-compacted (`42` VGPRs / `20` SGPRs on `gfx1032`; `<= 48` regs / `0 B` spill on `sm_120`) via early `depth_f32`/`seg_i32` writes and scalar `(ndotl, ndoth, nz)` reduction before the shadow pass.
2. **`chrono_render_mesh_f32` (`gpu_render.gpu:495-649`, ABI `"PPPPPPPPUUUUUU"`):**
   - Watertight **Möller–Trumbore** triangle intersection for V3 tetrahedral soft-body surfaces and cloth meshes with optional double-sided shading.
   - Cooperative threadgroup AABB early-reject (`3,072 B` SMEM/LDS) and exact Z-buffer nearest-hit compositing over the rigid depth/RGB/segmentation buffers (`35` VGPRs on `gfx1032`, `0 B` spill across all 6 NVIDIA archs).
3. **`chrono_render_post_f32` (`gpu_render.gpu:654-724`, ABI `"PPPPUUUUU"`):**
   - Visual DR exposure scaling, Lean-verified **Reinhard tone mapping** $L / (1 + L) \in [0, 1)$, sRGB gamma ($\gamma^{-1} = 1/2.2$), stateless counter-based **Box–Muller Gaussian RGB & RealSense-style depth sensor noise**, `uint8` quantization, and depth clamping $[d_{\min}, d_{\max}]$ (`33` VGPRs on `gfx1032`, `0 B` spill).

### 2.2 Native C-ABI & Direct Deformable Coupling (`chrono_physics_host.cpp:2112-2445`)

Twelve exported `crender_*` C-ABI functions (`crender_create`, `crender_destroy`, `crender_set_cameras`, `crender_set_visual_dr`, `crender_set_rigid_geoms`, `crender_set_mesh_topology`, `crender_set_mesh_vertices`, `crender_sync_mesh_from_soft`, `crender_sync_mesh_from_cloth`, `crender_render`, `crender_get_outputs`, `crender_get_device_ptrs`) support:
- Multi-camera batched layouts (`B × C × H × W`) with per-environment randomized `CameraSpec` extrinsics/intrinsics and `VisualDRConfig` lighting/albedo/noise parameters.
- Device-to-device (`D2D`) synchronization of live V3 soft-body (`ChronoSoftBodyGPU`) and cloth (`ChronoClothGPU`) vertices straight into the renderer (`crender_sync_mesh_from_soft` / `crender_sync_mesh_from_cloth`) without host round-trips.
- Direct device-pointer export (`crender_get_device_ptrs`) returning raw GPU pointers to `rgb_u8`, `rgb_f32`, `depth_f32`, and `seg_i32`.

### 2.3 Python Render2Sim2Real SDK (`chrono/render.py`)

```python
import numpy as np
from chrono import (
    CameraSpec, ChronoRenderGPU, RenderGeom, VisualDRConfig,
    build_scene_graph_json, sample_visual_dr,
)

cams = [
    CameraSpec.look_at(pos=(1.1, -0.9, 0.75), target=(0.0, 0.0, 0.15), fov_y_deg=55.0),
    CameraSpec.look_at(pos=(0.0, 0.0, 1.40), target=(0.0, 0.0, 0.10), fov_y_deg=60.0),
]
ren = ChronoRenderGPU(B=256, n_cams=2, width=128, height=128, max_geoms=16, backend="auto")
ren.set_cameras(cams)
ren.set_visual_dr(sample_visual_dr(B=256, seed=42, randomize=True))
ren.set_rigid_geoms(geoms)          # (B, G, 20) float32 or list[RenderGeom]
out = ren.render(frame_seed=0)      # rgb_u8 (256,2,128,128,3), depth_f32, seg_i32
scene_json = build_scene_graph_json(geoms[0], env_index=0)  # Compact VLM text prompt
ren.close()
```

---

## 3. Model-Agnostic Non-PPO Embodied AI Suite (`chrono/policies.py`)

Chrono V4 ships a complete, dependency-light policy and data layer (works seamlessly with PyTorch, JAX, ONNX Runtime, or pure NumPy callables):

| Component | Class / Function | Key Capabilities |
|---|---|---|
| **Standard Policy Protocol** | `ChronoPolicy`, `eval_policy_batched()` | Unified `reset(batch_size, env_mask)` / `act(obs)` contract and batched multi-episode evaluation telemetry (success rate, return, latency). |
| **Action Normalization** | `ActionNormalizer` | Mean/std or robust `q01`/`q99` quantile normalization & unnormalization fitted directly from offline demonstration arrays. |
| **Lean-Verified Action Chunking** | `ActionChunkingWrapper` | Multi-step horizon $H$ prediction with receding execution horizon $k \le H$ and exponentially weighted temporal ensembling $\sum_i w_i a_i / \sum_i w_i$ — **formally proved in Lean 4** to preserve actuator box bounds $[a_{\min}, a_{\max}]$. |
| **VLA Adapter** | `VLAAdapter`, `SimpleInstructionTokenizer` | OpenVLA / Octo / $\pi_0$-style preprocessing: multi-camera RGB + optional depth resize, ImageNet normalization, proprioception concatenation, instruction tokenization, action chunking, and unnormalization. |
| **VLM High-Level Planner** | `VLMPlannerAdapter`, `parse_vlm_subgoal()` | Asynchronous low-frequency VLM replanning (`replan_every=K`) combining rendered images + compact `build_scene_graph_json()` scene graphs into structured JSON subgoals feeding a fast low-level controller. |
| **Diffusion & Flow-Matching** | `DiffusionPolicyAdapter`, `cosine_alpha_bar_schedule()` | Full **Rectified-Flow / Flow-Matching** ODE denoising (`velocity` target, Euler / midpoint integration) AND **DDIM** denoising (`epsilon` or `v_prediction`, cosine $\bar{\alpha}_t$ schedule) with action chunking and safe clipping. |
| **Offline RL & Imitation Data** | `ChronoReplayBuffer`, `LeRobotEpisodeWriter` | Ring-buffer transition & sequence sampling (`sample_sequences` for BC / Diffusion / SAC / TD3 / World Models) plus LeRobot v2-style episode export (`meta/info.json`, `meta/tasks.jsonl`, `meta/episodes.jsonl`, `meta/stats.json`, `.npz`/`.parquet` episodes). |

### 3.1 Quickstart: Rectified-Flow Diffusion Policy & VLA Evaluation

```python
from chrono import (
    ActionNormalizer, ChronoRenderVecEnv, DiffusionPolicyAdapter,
    VLAAdapter, eval_policy_batched,
)

# Rectified-Flow Diffusion Policy (non-PPO)
diff_policy = DiffusionPolicyAdapter(
    denoiser_fn=my_flow_unet,       # predicts velocity v(x_t, t, cond) -> (B, H, act_dim)
    act_dim=7,
    horizon=16,
    mode="rectified_flow",          # or "ddim"
    num_inference_steps=8,
    exec_horizon=4,
    temporal_ensemble_coeff=0.01,
    action_low=-1.0,
    action_high=1.0,
    normalizer=ActionNormalizer.from_dataset(demo_actions, mode="quantile"),
)

# Vision-Language-Action (VLA) Adapter
vla_policy = VLAAdapter(
    model_fn=my_vla_model,
    act_dim=7,
    image_size=(64, 64),
    horizon=8,
    exec_horizon=4,
    action_low=-1.0,
    action_high=1.0,
)

stats = eval_policy_batched(render_env, diff_policy, num_steps=80)
```

---

## 4. Machine-Checked Lean 4 Formal Proofs (`213` Total Theorems, `24` New in V4)

`proofs/lean4/ChronoProofs/Render2Sim2Real.lean` adds **24 zero-`sorry`, zero-external-dependency theorems** (`lake build` = `23/23` jobs, `0` warnings) verifying Chrono V4's optical, radiometric, and policy-safety invariants:

1. **Pinhole Optics & Analytical Intersections (`9` theorems):** `pinholeFocal_pos`, `rayAt_zero`, `rayPlaneT_on_plane`, `rayPlaneT_pos`, `sphereNearT_le_sphereFarT`, `sphereNearT_on_quadratic`, `zBufMin_le_cur`, `zBufMin_le_new`, `zBufMin_nonneg`.
2. **PBR Radiance, Reinhard Tone Mapping & Sensor Bounds (`8` theorems):** `lambertRadiance_nonneg`, `lambertRadiance_le_albedo`, `reinhardToneMap_denom_pos`, `reinhardToneMap_nonneg`, `reinhardToneMap_lt_one`, `reinhardToneMap_mono`, `clampDepthSensor_bounds`, `visualDR_exposure_nonneg`.
3. **VLA / Diffusion / Flow-Matching Action Safety (`7` theorems):** `convexMix_at_zero`, `convexMix_at_one`, `convexMix_bounds`, `weightTotal_nonneg`, `weightedSum_bounds`, `temporalEnsemble_preserves_bounds` (arbitrary-length inductive proof over exponentially weighted action histories), and `safeActionClip_bounds`.

---

## 5. Verified Parity, Zero-Spill & Multi-GPU Throughput Benchmarks

### 5.1 Bit-Exact GPU vs. FP64 CPU Reference Parity (`tests/test_chrono_v4_render_vla.py`)

- **Test Suite:** `15/15` V4 tests passing (`22/22` combined V3 + V4 suite, including `test_chrono_render_vec_env_live_qpos_sync`) on AMD ROCm (`RX 6800S`) and NVIDIA CUDA (`Tesla T4` & `A100`).
- **Optical & PBR Parity (GPU vs. FP64 CPU Golden Oracle):**
  - Depth MAE: **`0.000000 m`**
  - Segmentation ID exact match: **`100.000%`**
  - Tone-mapped `uint8` RGB MAE: **`0.0000 / 255`**
- **Cross-Backend Zero-Spill Lockstep:** **`85/85`** CUDA/ROCm/Metal ABI parity, **`0 B` spills** on `sm_75, sm_80, sm_89, sm_90, sm_100, sm_120` (`nvcc 13.0`) and `gfx1032` (`chrono_all_gfx1032.hsaco`).

### 5.2 Render2Sim2Real Multi-GPU Throughput Benchmarks (`16` Rigid Geoms / `+512`-Tri Deformable Mesh)

| Silicon | Workload | Batch `B` × Cams `C` | Resolution | Batch Time | Measured FPS | Pixel Throughput |
|---|---|---:|---|---:|---:|---:|
| **NVIDIA A100-SXM4-40GB** (CUDA) | **Rigid only** | **`1,024 × 2`** | **`64 × 64`** | `2.682 ms` | **`763,593 FPS`** | **`3.13 GPix/s`** |
| **NVIDIA A100-SXM4-40GB** (CUDA) | Rigid + `512`-tri Mesh | `1,024 × 2` | `64 × 64` | `5.435 ms` | **`376,851 FPS`** | **`1.54 GPix/s`** |
| **NVIDIA A100-SXM4-40GB** (CUDA) | Rigid only | `1,024 × 1` | `64 × 64` | `1.453 ms` | **`704,671 FPS`** | **`2.89 GPix/s`** |
| **NVIDIA A100-SXM4-40GB** (CUDA) | Rigid + `512`-tri Mesh | `1,024 × 1` | `64 × 64` | `3.084 ms` | **`332,048 FPS`** | **`1.36 GPix/s`** |
| **NVIDIA A100-SXM4-40GB** (CUDA) | **Rigid only** | **`1,024 × 2`** | **`128 × 128`** | `10.862 ms` | **`188,542 FPS`** | **`3.09 GPix/s`** |
| **NVIDIA A100-SXM4-40GB** (CUDA) | Rigid + `512`-tri Mesh | `1,024 × 2` | `128 × 128` | `17.405 ms` | **`117,668 FPS`** | **`1.93 GPix/s`** |
| **NVIDIA A100-SXM4-40GB** (CUDA) | Rigid only | `1,024 × 1` | `128 × 128` | `5.514 ms` | **`185,707 FPS`** | **`3.04 GPix/s`** |
| **NVIDIA A100-SXM4-40GB** (CUDA) | Rigid + `512`-tri Mesh | `1,024 × 1` | `128 × 128` | `9.339 ms` | **`109,648 FPS`** | **`1.80 GPix/s`** |
| **NVIDIA Tesla T4** (70W, CUDA) | Rigid only | `64 × 2` | `64 × 64` | `0.490 ms` | **`261,072 FPS`** | **`1.07 GPix/s`** |
| **NVIDIA Tesla T4** (70W, CUDA) | Rigid only | `256 × 1` | `64 × 64` | `1.130 ms` | **`226,557 FPS`** | **`0.93 GPix/s`** |
| **NVIDIA Tesla T4** (70W, CUDA) | Rigid only | `64 × 2` | `128 × 128` | `1.990 ms` | **`64,325 FPS`** | **`1.05 GPix/s`** |
| **AMD RX 6800S** (ROCm smoke) | Rigid (`8` geoms) | `4 × 1` | `64 × 64` | `0.198 ms` | **`20,202 FPS`** | **`82.75 MPix/s`** |
| **AMD RX 6800S** (ROCm smoke) | Rigid + `512`-tri Mesh | `4 × 1` | `64 × 64` | `0.305 ms` | **`13,109 FPS`** | **`53.69 MPix/s`** |

**Non-PPO Policy Adapter Runtime Overhead (`B=64`, 40 steps on A100 host):**
- `DiffusionPolicyAdapter` (10-step Rectified-Flow ODE denoising): **`27,762 env-steps/s`**
- `VLAAdapter` (batched RGB + proprio + instruction preprocessing & action chunking): **`16,712 env-steps/s`**
- `ChronoReplayBuffer` (`add_batch` + `sample_sequences(batch=32, seq_len=8)`): **`1.15 ms`**

### 5.3 Live Non-PPO Training Progression (`NVIDIA A100-SXM4-40GB`, Held-Out VisualDR)

![Chrono V4 Live A100 Render2Sim2Real Non-PPO Diffusion & Language-Conditioned VLA Filmstrip](figures/v4_non_ppo_training_filmstrip.png)

![Chrono V4 A100 Render2Sim2Real Throughput Scaling & Non-PPO Training Telemetry](figures/v4_render_throughput_and_curves.png)

Two end-to-end **non-PPO** visuomotor policies were trained directly from headless `ChronoRenderGPU` RGB-D + VisualDR rollouts (with live V3 SNH deformable gel cubes rendered via `crender_sync_mesh_from_soft`) and evaluated closed-loop on unseen held-out lighting, sky, exposure, and camera poses (`benchmarks/v4_train_non_ppo_visual.py`, `seed=2026`):

| Non-PPO Model | Dataset & Training Budget | Loss Progression | Epoch 0 Held-Out SR (Med. Dist) | Mid-Training SR (Med. Dist) | Converged Held-Out SR (Med. Dist) |
|---|---|---|---:|---:|---:|
| **Model A: Visuomotor Rectified-Flow Diffusion** (`1.05M` params, `DiffusionPolicyAdapter`) | `2,048` eps (`63,808` samples, `16.0 s` collect), `48` epochs (`149.8 s`) | `0.3160 → 0.1672 → 0.0918` (`-70.9%`) | `0.0%` (`0.482 m`) | `12.5%` (`0.402 m`, Ep 12) | **`50.0%`** (**`0.163 m`**, `-66.1%`; showcase `0.068–0.118 m`) |
| **Model B: Language-Conditioned VLA** (`1.09M` params, BC + Flow head, `VLAAdapter`) | `1,920` eps (`40,320` samples, `10.0 s` collect), `36` epochs (`115.8 s`) | `0.1660 → 0.0369 → 0.0102` (`-93.9%`) | `1.6%` (`0.618 m`) | `23.8%` (`0.399 m`, Ep 9) | **`68.3%`** (**`0.1514 m`**, `-75.5%`; **`100.0%`** on `"reach magenta gel cube"`) |

- **Per-Instruction Held-Out VisualDR Convergence (Model B VLA, `n=63` unseen trials):**
  - `"reach magenta gel cube"` *(live V3 SNH deformable mesh)*: **`100.0%` (`21/21`)**, showcase final error `0.044–0.067 m`.
  - `"reach gold box"` *(rigid primitive)*: **`57.1%` (`12/21`)**.
  - `"reach cyan sphere"` *(rigid primitive)*: **`47.6%` (`10/21`)**.
- **Contact-Boundary Observation:** Model B's converged mean (`0.1513 m`) and median (`0.1514 m`) final distances sit flush against the physical rigid surface-contact radius (`~0.1514 m`), showing that Chrono's rigid-contact wall stopped interpenetration right at the boundary of the strict `0.15 m` threshold even when the VLA visually localized and drove directly into the instructed rigid target.

---

## 6. Verification Commands

```bash
python tests/audit_kernels.py                                           # 85/85 CUDA/ROCm/Metal ABI, struct lockstep & LF check
pytest tests/test_chrono_v4_render_vla.py -v                            # 15/15 V4 Render2Sim2Real, VLA/VLM/Diffusion & LeRobot tests
cd proofs/lean4 && lake build                                           # Build & verify all 213 zero-sorry Lean 4 theorems
python benchmarks/v4_render_and_vla_bench.py --backend auto             # Batched GPU Render2Sim2Real FPS/MPix benchmark
```
