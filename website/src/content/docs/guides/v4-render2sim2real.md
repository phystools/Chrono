---
title: V4 Render2Sim2Real & Non-PPO Embodied AI
description: Headless batched GPU Render2Sim2Real raycasting (RGB-D, segmentation, visual DR, V3 deformable meshes), 213 Lean 4 formal proofs, and model-agnostic VLA, VLM & Diffusion/Flow-Matching policy adapters.
---

**Chrono V4** (`v4.0.0-alpha.1`) expands Chrono's single-source multi-vendor GPU simulation stack (**NVIDIA CUDA `sm_75..sm_120`**, **AMD ROCm `RDNA2/3/4` & `CDNA`**, **Apple Silicon Metal 3/4**) beyond standalone PPO into a full **Render2Sim2Real** visual simulator and **model-agnostic embodied-AI** platform for **VLAs (Vision-Language-Action models)**, **VLM high-level planners**, **Diffusion & Rectified-Flow Policies**, **Off-Policy RL**, and **LeRobot-compatible imitation dataset export**.

## 1. Key Capabilities

1. **Zero-Dependency Headless GPU Render2Sim2Real (`ChronoRenderGPU`, `gpu_render.gpu`, `metal/gpu_render.metal`):**
   - **3 new zero-spill kernels** (`chrono_render_rigid_f32`, `chrono_render_mesh_f32`, `chrono_render_post_f32`), bringing Chrono to **`85/85` 3-way CUDA/ROCm/Metal ABI parity** with **`0 bytes` register spills** across `sm_75, sm_80, sm_89, sm_90, sm_100, sm_120` and `gfx1032`.
   - Analytical pinhole multi-camera (`B × C × H × W`) RGB-D + segmentation raycasting for rigid primitives (sphere, box, capsule, cylinder, infinite checkerboard floor) with soft contact shadows and PBR hemisphere shading.
   - Watertight **Möller–Trumbore** deformable mesh rendering coupled directly via **D2D device sync** (`crender_sync_mesh_from_soft`, `crender_sync_mesh_from_cloth`) to live V3 SNH soft bodies and ISA-aerodynamic cloth.
   - GPU **Visual Domain Randomization (`VisualDRConfig`)**: randomized sun direction/color, sky/ground hemisphere lighting, floor checker albedo, exposure, Lean-verified **Reinhard tone mapping** $L / (1 + L) \in [0, 1)$, sRGB gamma, and counter-based **Box–Muller Gaussian RGB & RealSense-style depth sensor noise**.
2. **Model-Agnostic Non-PPO Embodied AI Suite (`chrono/policies.py`):**
   - **`VLAAdapter` & `SimpleInstructionTokenizer`:** OpenVLA / Octo / $\pi_0$-style batched RGB-D + proprioception + language instruction preprocessing and action-chunk unnormalization.
   - **`VLMPlannerAdapter` & `build_scene_graph_json()`:** Asynchronous low-frequency VLM replanning combining rendered frames + structured 3D scene-graph JSON into verified subgoals for a fast low-level controller.
   - **`DiffusionPolicyAdapter`:** Both **Rectified-Flow / Flow-Matching** ODE denoising (`velocity` target) and **DDIM** denoising (`epsilon` / `v_prediction`, cosine $\bar{\alpha}_t$ schedule).
   - **`ActionChunkingWrapper` & `ActionNormalizer`:** Multi-step receding-horizon execution with Lean-verified exponentially weighted temporal ensembling $\sum_i w_i a_i / \sum_i w_i \in [a_{\min}, a_{\max}]$.
   - **`ChronoReplayBuffer` & `LeRobotEpisodeWriter`:** Sequence ring buffer for off-policy RL / imitation learning plus LeRobot v2-style episode dataset export (`meta/info.json`, `tasks.jsonl`, `episodes.jsonl`, `stats.json`).

## 2. Quickstart: Multi-Camera GPU Render2Sim2Real & Diffusion/VLA Policy

```python
from chrono import (
    ActionNormalizer, CameraSpec, ChronoRenderGPU,
    DiffusionPolicyAdapter, VLAAdapter, sample_visual_dr,
)

# 1. Headless Batched Multi-Camera GPU Rendering (B=256 envs x 2 cameras @ 128x128)
cams = [
    CameraSpec.look_at(pos=(1.1, -0.9, 0.75), target=(0.0, 0.0, 0.15), fov_y_deg=55.0),
    CameraSpec.look_at(pos=(0.0, 0.0, 1.40), target=(0.0, 0.0, 0.10), fov_y_deg=60.0),
]
ren = ChronoRenderGPU(B=256, n_cams=2, width=128, height=128, max_geoms=16, backend="auto")
ren.set_cameras(cams)
ren.set_visual_dr(sample_visual_dr(B=256, seed=42, randomize=True))
ren.set_rigid_geoms(geoms)
out = ren.render(frame_seed=0)  # rgb_u8, depth_f32, seg_i32
ren.close()

# 2. Non-PPO Rectified-Flow Diffusion Policy with Lean-Verified Temporal Ensembling
policy = DiffusionPolicyAdapter(
    denoiser_fn=my_flow_model,
    act_dim=7,
    horizon=16,
    mode="rectified_flow",
    num_inference_steps=8,
    exec_horizon=4,
    temporal_ensemble_coeff=0.01,
    action_low=-1.0,
    action_high=1.0,
    normalizer=ActionNormalizer.from_dataset(demo_actions, mode="quantile"),
)
```

## 3. Machine-Checked Lean 4 Proofs (`213` Total Theorems, `0 sorry`)

| Module | Theorems | Verified Properties |
|---|---:|---|
| **`Render2Sim2Real.lean` (V4)** | **`24`** | Pinhole focal positivity, floor/sphere exact incidence & near $\le$ far ordering, Z-buffer soundness, Lambertian energy bounds, Reinhard tone map $\in [0, 1)$ & monotonicity, depth sensor clamping, inductive convex temporal ensembling & Rectified-Flow hull preservation |
| `Hyperelasticity.lean` + `XPBDConvergence.lean` + `DeformableContact.lean` (V3) | `60` | Coupled 2×2 SNH SPD, IPC barrier, XPBD strict contraction, race-free graph coloring, cloth & exact two-way momentum conservation |
| Rigid & Solver Modules (V1–V2.1) | `129` | Friction cones, Stribeck, Hunt–Crossley, 3D rotational couples, Delassus SPD, ISA air, motors, `bv_decide` packing, concurrent-branch tree elimination |
| **Total (`lake build`)** | **`213`** | **`0 sorry`, `0 admit`, `0 warnings` (`23/23` jobs)** |

## 4. Verified Parity, Zero-Spill & Multi-GPU Benchmarks

- **GPU vs. FP64 CPU Reference Parity (`tests/test_chrono_v4_render_vla.py`, `15/15 PASSED`):**
  - Depth MAE: **`0.000000 m`**
  - Segmentation ID match: **`100.000%`**
  - Tone-mapped `uint8` RGB MAE: **`0.0000 / 255`**
- **Cross-Backend Zero-Spill Lockstep:** **`85/85`** CUDA/ROCm/Metal ABI parity, **`0 B` spills** on `sm_75, sm_80, sm_89, sm_90, sm_100, sm_120` (`nvcc 13.0`) and `gfx1032`.

| Silicon | Workload | Batch `B` × Cams `C` | Resolution | Measured FPS | Pixel Throughput |
|---|---|---:|---|---:|---:|
| **NVIDIA A100-SXM4-40GB** (CUDA) | **Rigid only** (`16` geoms) | **`1,024 × 2`** | **`64 × 64`** | **`763,593 FPS`** | **`3.13 GPix/s`** |
| **NVIDIA A100-SXM4-40GB** (CUDA) | Rigid + `512`-tri Mesh | `1,024 × 2` | `64 × 64` | **`376,851 FPS`** | **`1.54 GPix/s`** |
| **NVIDIA A100-SXM4-40GB** (CUDA) | **Rigid only** (`16` geoms) | **`1,024 × 2`** | **`128 × 128`** | **`188,542 FPS`** | **`3.09 GPix/s`** |
| **NVIDIA A100-SXM4-40GB** (CUDA) | Rigid + `512`-tri Mesh | `1,024 × 2` | `128 × 128` | **`117,668 FPS`** | **`1.93 GPix/s`** |
| **NVIDIA Tesla T4** (70W, CUDA) | Rigid only | `64 × 2` | `64 × 64` | **`261,072 FPS`** | **`1.07 GPix/s`** |
| **NVIDIA Tesla T4** (70W, CUDA) | Rigid only | `64 × 2` | `128 × 128` | **`64,325 FPS`** | **`1.05 GPix/s`** |
| **AMD RX 6800S** (ROCm smoke) | Rigid (`8` geoms) | `4 × 1` | `64 × 64` | **`20,202 FPS`** | **`82.75 MPix/s`** |
| **AMD RX 6800S** (ROCm smoke) | Rigid + `512`-tri Mesh | `4 × 1` | `64 × 64` | **`13,109 FPS`** | **`53.69 MPix/s`** |

- **Non-PPO Runtime Throughput (`B=64`):** `DiffusionPolicyAdapter` (10-step Rectified Flow) **`27,762 env-steps/s`**, `VLAAdapter` **`16,712 env-steps/s`**, `ChronoReplayBuffer` sequence sampling **`1.15 ms`**.

### Live Non-PPO Closed-Loop Training (`NVIDIA A100-SXM4-40GB`, Held-Out VisualDR)

![Chrono V4 Live A100 Render2Sim2Real Non-PPO Diffusion & Language-Conditioned VLA Filmstrip](/Chrono/figures/v4_non_ppo_training_filmstrip.png)

![Chrono V4 A100 Render2Sim2Real Throughput Scaling & Non-PPO Training Telemetry](/Chrono/figures/v4_render_throughput_and_curves.png)

| Model | Training Budget | Loss Drop | Epoch 0 → Mid → Converged Held-Out SR | Median Final Distance |
|---|---|---:|---:|---:|
| **Model A: Rectified-Flow Diffusion** (`1.05M` params) | `2,048` eps (`16.0 s`), `48` ep (`149.8 s`) | `0.3160 → 0.0918` (`-70.9%`) | `0.0% → 12.5% →` **`50.0%`** | `0.482 m →` **`0.163 m`** (`-66.1%`) |
| **Model B: Language-Conditioned VLA** (`1.09M` params) | `1,920` eps (`10.0 s`), `36` ep (`115.8 s`) | `0.1660 → 0.0102` (`-93.9%`) | `1.6% → 23.8% →` **`68.3%`** | `0.618 m →` **`0.1514 m`** (`-75.5%`) |

- **Model B Per-Prompt Converged Held-Out SR (`n=63`):** **`100.0%`** (`21/21`) on `"reach magenta gel cube"` (live V3 SNH deformable mesh), `57.1%` on `"reach gold box"`, `47.6%` on `"reach cyan sphere"` — with both mean (`0.1513 m`) and median (`0.1514 m`) distance resting flush against the physical rigid contact wall (`~0.1514 m`).

:::note[Next Step: Full System Optimization Roadmap]
See the [Architecture Audit & 9-Silicon Optimization Roadmap](/Chrono/guides/architecture-audit/) for exact per-kernel register/SMEM profiling and prioritized optimizations across Blackwell, Hopper, Ada, Ampere, Turing, RDNA2/3/4, CDNA2/3, Apple Metal 3/4, and Edge/iGPUs.
:::
