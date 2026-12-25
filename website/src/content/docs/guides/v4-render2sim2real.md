---
title: V4 & V4.1 Render2Sim2Real, 6-Family Model Zoo & VLM Eval
description: Headless batched GPU PBR Render2Sim2Real (7.46x stackless LBVH, 111.9x GPU 3D bboxes, 2.32M FPS Blackwell), RGB-D RB-SOR depth diffusion, zero-copy PyTorch CUDA bridge, 6-family Non-PPO Model Zoo, 237 Lean 4 proofs, and live Qwen2.5-VL-7B evaluations.
---

**ChronoLogic V4 & V4.1** (`v4.1.0-alpha.1`) expand ChronoLogic's single-source multi-vendor GPU simulation stack (**NVIDIA CUDA `sm_75..sm_120`**, **AMD ROCm `RDNA2/3/4` & `CDNA`**, **Apple Silicon Metal 3/4**) into a full **Render2Sim2Real** visual simulator and **zero-copy GPU-accelerated embodied-AI** platform for **ACT**, **1-Step/2-Step Shortcut Consistency Flow & DDIM Diffusion**, **Vision-Language-Action (VLA)** models, **Latent World Models + GPU-Batched MPPI**, **FastTD3/SAC**, **Flash-SDPA Decision Transformers**, **live open-weights VLMs (`Qwen2.5-VL-7B-Instruct`)**, and **LeRobot** dataset export.

:::tip[Run V4.1 in 1 Click on Google Colab]
- **[V4.1 Non-PPO Fast Training & Render2Sim2Real ↗](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_non_ppo_fast_training.ipynb)** — Compile CUDA, benchmark headless ACES PBR & 1-Step Consistency Flow, and train a visuomotor policy from GPU RGB-D in seconds.
- **[V4.1 Soft Bodies, Cloth & Photorealistic VLM Eval ↗](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_softbody_and_vlm_eval.ipynb)** — Benchmark V3 GPU soft bodies & cloth, render with Mitsuba 3 + Poly Haven HDRI, and query live `Qwen2.5-VL`.
:::

## 1. Key Capabilities (V4 → V4.1)

1. **V4.1 Fast-Path Headless GPU PBR Render2Sim2Real (`ChronoRendererGPU`, `gpu_render.gpu`, `metal/gpu_render.metal`):**
   - **4 zero-spill kernels** (`chrono_render_mesh_aabb_f32`, `chrono_render_rigid_f32`, `chrono_render_mesh_f32`, `chrono_render_post_f32`), bringing ChronoLogic to **`87/87` 3-way CUDA/ROCm/Metal ABI parity** with **`0 bytes` register spills** across `sm_75, sm_80, sm_89, sm_90, sm_100, sm_120` (`nvcc 13.0.88`) and `gfx1032`.
   - Cooperative **`chrono_render_mesh_aabb_f32`** (`1` block/env) eliminates `128×` redundant per-block AABB reduction and drops `chrono_render_mesh_f32` shared memory from **`3,072 B → 0 B`** (`35 → 27` VGPRs on `gfx1032`).
   - **`5,120 B` SMEM geom cache** (`n_geoms <= 64`, `0.0000/255` exact parity vs. global fallback), **2D `(16, 8)` pixel tiles**, **Cook-Torrance GGX PBR + 4 procedural materials** (`wood`, `marble`, `brushed_metal`, `fabric` alongside V4.0 `smooth`), **ACES Filmic (`enable_post=2`)** alongside Lean-verified Reinhard (`enable_post=1`), cached **CUDA/HIP Graph capture** with async 4-byte `d_frame_seed`, and non-blocking GPU-event V3 deformable mesh sync.
2. **Zero-Copy GPU Bridge (`chrono/torch_bridge.py`) & 6-Family Non-PPO Model Zoo (`chrono/model_zoo.py`, `chrono/policies.py`):**
   - **Zero hard `torch` import at module top**; `__cuda_array_interface__` zero-copy CUDA tensor views (`renderer.torch_views()`, `hsim_get_device_ptrs()`), fused GPU RGB-D preprocessing (`gpu_preprocess_rgbd`: **`321.9×`** @ `B=64` / **`170.5×`** @ `B=256` on Blackwell; **`270.0×`** on A100), 100% VRAM `ChronoGPUReplayBuffer`, and `CompiledPolicyAccelerator` (BF16/FP16 AMP + `torch.compile` + CUDA Graphs).
   - **6 Non-PPO Model Families (6/6 CUDA Graphs on Blackwell):**
     1. **`ACTPolicyNet` / `ACTPolicyAdapter`:** CVAE + Transformer Encoder-Decoder + Lean-verified convex `ActionChunkingWrapper`.
     2. **`ShortcutConsistencyFlowNet` / `ConsistencyFlowPolicyAdapter` + `DiffusionPolicyAdapter`:** 1-step & 2-step Shortcut/Consistency Flow (**21.6×–45.6×** faster than 10-step Rectified Flow) plus DDIM & RF-10.
     3. **`VLAAdapter` & `SimpleInstructionTokenizer`:** OpenVLA / Octo / $\pi_0$-style multi-camera RGB-D + proprioception + instruction conditioning (**97.8×–152.8×**).
     4. **`LatentRSSMWorldModel` / `WorldModelMPPIAdapter`:** TD-MPC2 / DreamerV3-style latent dynamics + GPU-batched `K × H` MPPI/CEM trajectory shooting (**4.08×–15.65×**).
     5. **`FastTD3SACAgent` / `OffPolicySACAdapter`:** LayerNorm clipped-double-Q critics + direct `ChronoGPUReplayBuffer` updates (**3.40M env-steps/s** on Blackwell).
     6. **`DecisionTransformerNet` / `DecisionTransformerAdapter`:** Pre-LN causal GPT with `F.scaled_dot_product_attention(..., is_causal=True)` (Flash-SDPA + CUDA-Graph-safe, **629.5K env-steps/s**).
   - **`OpenWeightsVLMClient` & `PhotorealisticVLMEvaluator`:** Real GPU inference via HuggingFace `Qwen2.5-VL` / `Qwen2-VL` / `SmolVLM` or OpenAI HTTP for 2D grounding IoU, Physics State QA, and closed-loop RGB-D planning.

## 2. Quickstart: Zero-Copy PBR Render2Sim2Real & 1-Step Consistency Flow

```python
from chronologic import (
    CameraSpec, ChronoRendererGPU, CompiledPolicyAccelerator,
    ConsistencyFlowPolicyAdapter, ShortcutConsistencyFlowNet,
    VisualDRConfig, gpu_preprocess_rgbd,
)

# 1. Headless Batched GPU PBR Rendering (Cook-Torrance GGX + ACES Filmic, CUDA-Graphed)
cam = CameraSpec.look_at(eye=(1.1, -0.9, 0.75), target=(0.0, 0.0, 0.15), fov_y_deg=55.0, width=128, height=128)
ren = ChronoRendererGPU(B=256, n_cams=1, width=128, height=128, max_geoms=16, backend="cuda")
ren.set_cameras(cam)
ren.set_visual_dr(VisualDRConfig.sim2real_default().sample_batch(256))
ren.set_geoms(geoms)                                 # material_mode: "smooth"|"wood"|"marble"|"brushed_metal"|"fabric"
ren.render(frame_seed=0, enable_post=2)              # enable_post=2 -> ACES Filmic PBR

# 2. Zero-Copy CUDA Views + Fused GPU RGB-D (0 CPU Copies!) + 1-Step Consistency Flow
views = ren.torch_views()                            # rgb_u8, depth_f32, seg_i32, rgb_f32 directly in VRAM
rgbd_bf16 = gpu_preprocess_rgbd(views["rgb_u8"], views["depth_f32"], out_hw=(64, 64))
fast_net = CompiledPolicyAccelerator(
    ShortcutConsistencyFlowNet(cond_dim=64, action_dim=7, chunk_horizon=8).cuda().eval(),
    amp=True,
    use_cuda_graph=True,
)
policy = ConsistencyFlowPolicyAdapter(fast_net, action_dim=7, chunk_horizon=8, n_steps=1)
```

## 3. Verified Render2Sim2Real & 6-Family Model Acceleration Benchmarks

![ChronoLogic V4.1 GPU Render2Sim2Real Speedup & 6-Family Non-PPO Model Acceleration](/ChronoLogic/figures/v41_model_acceleration_bench.png)

- **Parity & Test Suite (`410/410` pytest PASS in `v4.3.0`):** **`136/136`** zero-spill kernels (`441/441` HSACOs = `0 B` spill across `gfx1032/1035/1103`); **`237`** zero-`sorry` Lean 4 theorems; `test_chrono_sdk.py --backend rocm` PASS; prior V3+V4+V4.1 suite (`39/39`) verified on RX 6800S, A100-SXM4-80GB, and RTX PRO 6000 Blackwell (`sm_120`).

### Batched GPU Render2Sim2Real: V4.0 A100 vs. V4.1 A100 & Standalone V4.1 Blackwell (`sm_120`)

| Workload (`Res`, `Cams`, `B`) | V4.0 A100-40GB | V4.1 A100-80GB | Same-Silicon A100 V4.0 → V4.1 | **V4.1 Blackwell RTX PRO 6000 (Standalone)** |
|---|---:|---:|---:|---:|
| `64×64`, `C=1`, `B=1,024` Rigid | `704,671 FPS` | `692,718 FPS` | `-1.7%` *(+GGX)* | **`2,320,899 FPS` (`9.51 GPix/s`)** |
| `64×64`, `C=1`, `B=1,024` **Rigid+Mesh512** | `332,048 FPS` | **`405,151 FPS`** | **`+22.0%`** | **`1,193,445 FPS` (`4.89 GPix/s`)** |
| `64×64`, `C=2`, `B=512` Rigid (Peak) | `747,138 FPS` | `733,838 FPS` | `-1.8%` *(+GGX)* | **`2,322,559 FPS` (`9.51 GPix/s`)** |
| `64×64`, `C=2`, `B=1,024` **Rigid+Mesh512** | `376,851 FPS` | **`443,070 FPS`** | **`+17.6%`** | **`1,350,315 FPS` (`5.53 GPix/s`)** |
| `128×128`, `C=2`, `B=1,024` Rigid | `188,542 FPS` | `184,783 FPS` | `-2.0%` *(+GGX)* | **`607,250 FPS` (`9.95 GPix/s`)** |
| `128×128`, `C=2`, `B=1,024` **Rigid+Mesh512** | `117,668 FPS` | **`131,584 FPS`** | **`+11.8%`** | **`416,218 FPS` (`6.82 GPix/s`)** |

### Six-Family Non-PPO Acceleration (`Blackwell RTX PRO 6000` & `A100-80GB`, `B=256`)

| Model Family / Microbenchmark | Blackwell Baseline | **Blackwell V4.1 Accel** | Blackwell Speedup (`B=256` / `B=64`) | CUDA Graph | A100-80GB Speedup |
|---|---:|---:|---:|:---:|---:|
| **Zero-Copy GPU RGB-D (`128→64`)** | `116.79 ms` | **`0.685 ms`** | **`170.5×`** / **`321.9×`** | N/A | **`270.0×`** |
| **1. VLA (RGB-D + Lang Transformer)** | `2,251 /s` | **`220,067 /s`** | **`97.8×`** / **`82.8×`** | Captured | **`152.8×`** (`116K/s`) |
| **2. ACT (CVAE Action Chunking)** | `2,201 /s` | **`194,709 /s`** | **`88.5×`** / **`118.2×`** | Captured | **`136.6×`** (`106K/s`) |
| **3. Consistency Flow (1-Step vs. RF-10)** | `71,875 /s` | **`1,554,818 /s`** | **`21.6×`** / **`21.0×`** (`11.1×` 2-step) | Captured | **`45.6×`** (`1.06M/s`) |
| **4. World Model + GPU MPPI (`K=64, H=8`)** | `10,003 /s` | **`40,798 /s`** | **`4.08×`** / **`10.29×`** | Captured | **`6.96×`** / **`15.65×`** |
| **5. Decision Transformer (`K=16` Flash-SDPA)** | `282,753 /s` | **`629,519 /s`** | **`2.23×`** / **`2.28×`** | Captured | *(Flash-SDPA verified)* |
| **6. FastTD3 / SAC + VRAM ReplayBuf** | `2,060,615 /s` | **`3,401,170 /s`** | **`1.65×`** / **`1.78×`** (`2.15×` buf) | Captured | **`2.96×`** (`1.72M/s`) |

## 4. Photorealistic Mitsuba 3 + Live `Qwen/Qwen2.5-VL-7B-Instruct` Evaluation (V4.1)

![ChronoLogic V4.1 Photorealistic Mitsuba 3 + Live Qwen2.5-VL-7B-Instruct Evaluation Filmstrip](/ChronoLogic/figures/v41_photorealistic_vlm_filmstrip.png)

Path-traced live on NVIDIA Colab GPUs with **Mitsuba 3 (`cuda_ad_rgb`, `64 spp`, ACES Filmic)** using real **Poly Haven CC0** studio HDRI & oak/linen PBR assets paired 1:1 with ChronoLogic V4.1's real-time GPU PBR twin and live V3 XPBD soft bodies & cloth, evaluated directly by live **`Qwen/Qwen2.5-VL-7B-Instruct`** (`bfloat16`, zero simulated responses):

- **Eval 1 — Photorealistic 2D Grounding & Materials:** **`5/5 (100.0%)` exact material recognition** across both studio domains; **`mIoU = 0.8430`** under high-contrast studio cyclorama (**Silicone Cube `0.9388`**, **Slate Coaster `0.9134`**, **Ceramic Mug `0.8628`**, **Red Apple `0.8624`**, **Gripper `0.6378`**) and **`mIoU = 0.5533`** under bright open Poly Haven studio HDRI (`spp=64`).
- **Eval 2 — Rigid & Deformable Physics State QA:** **`7/8 (87.5%)`** exact accuracy across rest spatial order, hover state, **live V3 soft-body compression** (`min_J = 0.378`, `height_ratio = 0.81`, `0` inverted tets -> VLM `"compressed"`), goal completion, clearance, and **live V3 draped linen cloth** (`512` tris, `z_span = 16.7 cm`, `53` contacts -> VLM `"draped"`).
- **Eval 3 — Closed-Loop RGB-D VLM Planning (`2/2` Physics Success via Live `depth_f32`):** Zero privileged object coordinates — `Qwen2.5-VL-7B` lifts 2D predictions into 3D via ChronoLogic V4.1 live metric depth:
  - **Episode 1 (Push Mug → Slate Coaster):** `0.380 m → 0.094 m` onto coaster with `0.290 m` silicone-cube clearance (`5` VLM calls) — **`physics_success = True`, `vlm_confirmed_done = True`**.
  - **Episode 2 (Compress Silicone Cube):** Live V3 XPBD compression `min_J = 0.889 → 0.235` with **`0` inverted tets** (`6` VLM calls) — **`physics_success = True`**.

## 5. Live A100 Non-PPO Training Progression (V4.0 Held-Out VisualDR)

![ChronoLogic V4 Live A100 Render2Sim2Real Non-PPO Diffusion & Language-Conditioned VLA Filmstrip](/ChronoLogic/figures/v4_non_ppo_training_filmstrip.png)

| Model | Training Budget | Loss Drop | Epoch 0 → Mid → Converged Held-Out SR | Median Final Distance |
|---|---|---:|---:|---:|
| **Model A: Rectified-Flow Diffusion** (`1.05M` params) | `2,048` eps (`16.0 s`), `48` ep (`149.8 s`) | `0.3160 → 0.0918` (`-70.9%`) | `0.0% → 12.5% →` **`50.0%`** | `0.482 m →` **`0.163 m`** (`-66.1%`) |
| **Model B: Language-Conditioned VLA** (`1.09M` params) | `1,920` eps (`10.0 s`), `36` ep (`115.8 s`) | `0.1660 → 0.0102` (`-93.9%`) | `1.6% → 23.8% →` **`68.3%`** | `0.618 m →` **`0.1514 m`** (`-75.5%`) |

- **Model B Per-Prompt Converged Held-Out SR (`n=63`):** **`100.0%`** (`21/21`) on `"reach magenta gel cube"` (live V3 SNH deformable mesh), `57.1%` on `"reach gold box"`, `47.6%` on `"reach cyan sphere"`.

:::note[Next Step: V4.1 Shipped P0 Optimizations & 9-Silicon Roadmap]
See the [Architecture Audit & 9-Silicon Optimization Roadmap](/ChronoLogic/guides/architecture-audit/) for all `87/87` zero-spill kernel measurements, the shipped V4.1 P0 optimization wave, and P1/P2 plans across all 9 silicon families.
:::
