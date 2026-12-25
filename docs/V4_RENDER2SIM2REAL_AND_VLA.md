# ChronoLogic V4 & V4.1: Headless GPU Render2Sim2Real, 6-Family Non-PPO Model Zoo & Photorealistic VLM Evaluation

**ChronoLogic V4 & V4.3** (upgraded in `v4.3.0`) extend ChronoLogic's single-source multi-vendor GPU simulation stack (**NVIDIA CUDA `sm_75..sm_120`**, **AMD ROCm `RDNA2/3/4` & `CDNA`**, **Apple Silicon Metal 3/4**) into a complete **Render2Sim2Real** visual simulation (**`7.46×` stackless LBVH mesh raycast**, **`1.23×` fused 1-pass rigid+post**, **`111.9×` GPU 3D semantic bboxes**, **`40.3×` zero-copy `sync_geoms_to_ptr`**, **`0.30–0.73 ms` GPU RB-SOR anisotropic depth diffusion + `0.09 ms` outward pinhole normals**) and **zero-copy GPU-accelerated embodied-AI** platform (`18.3×–22.7×` `ActionChunkingWrapper`, `10.6×–14.3×` `O(1)` `DecisionTransformer`, `348×–420×` `ChronoReplayBuffer`, `85×–88×` streaming `LeRobotEpisodeWriter`, `21.4×–24.8×` VLM 3D waypoint lift) — backed by **`237` machine-checked Lean 4 theorems (`0 sorry`, `0 admit`)** and **`136/136` zero-spill GPU kernels** (`441/441` HSACOs = `0 B` spill across `gfx1032/1035/1103`).

> **Try V4.1 in 1 Click on Google Colab:**
> - [![Open In Colab: Non-PPO Fast Training](https://img.shields.io/badge/Colab-V4.1%20Non--PPO%20Fast%20Training-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_non_ppo_fast_training.ipynb) — Build CUDA, benchmark Render2Sim2Real & 1-Step Consistency Flow, and train a visuomotor policy in seconds.
> - [![Open In Colab: Soft Bodies & Photorealistic VLM Eval](https://img.shields.io/badge/Colab-V4.1%20Soft%20Body%20%26%20VLM%20Eval-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_softbody_and_vlm_eval.ipynb) — V3 GPU soft bodies & cloth, Mitsuba 3 Poly Haven HDRI rendering, and live `Qwen2.5-VL` evaluation.

---

## 1. Architecture Overview (Zero-Copy GPU Physics → Render2Sim2Real → 6-Family Non-PPO Zoo)

ChronoLogic V4.1 couples batched rigid-body (`V1/V2.1`) and matrix-free deformable (`V3`) physics directly to an SMEM-cached, CUDA/HIP-Graphed Cook-Torrance PBR raycaster and a **zero-copy PyTorch GPU bridge** (`chrono/torch_bridge.py` + `chrono/model_zoo.py`):

```mermaid
flowchart LR
    P["ChronoPhysics (V1/V2.1/V4.1)\nRigid ABA + Delassus + D5 Masked Reset"] -->|"Zero-Copy Device Ptrs\n(hsim_get_device_ptrs)"| BRIDGE["chrono/torch_bridge.py\ncuda_ptr_to_torch() + gpu_preprocess_rgbd()"]
    P -->|Rigid Geoms| R["ChronoRendererGPU (V4.1)\n4 Zero-Spill Kernels + CUDA/HIP Graph\n5KB SMEM Cache + Cook-Torrance GGX + ACES"]
    S["ChronoSoftBodyGPU / Cloth (V3/V4.1)\nWarp-Reduced Atomics + Async Event Sync"] -->|Non-Blocking D2D Vertices| R
    DR["VisualDRConfig\nSun, Sky, Exposure, RGB/Depth Noise"] --> R
    R -->|"Zero-Copy CUDA Views\nrgb_u8 / depth_f32 / seg_i32"| BRIDGE
    BRIDGE --> ZOO["6-Family Non-PPO Model Zoo (chrono/model_zoo.py)\nACT · 1-Step Consistency Flow · VLA\nWorldModel+MPPI · FastTD3/SAC · DecisionTransformer"]
    BRIDGE --> VLM["OpenWeightsVLMClient & PhotorealisticVLMEvaluator\nQwen2.5-VL-7B + Live Metric Depth 3D Lifting"]
    BRIDGE --> BUF["ChronoGPUReplayBuffer (100% VRAM)\n& LeRobotEpisodeWriter"]
    ZOO & VLM -->|"CompiledPolicyAccelerator\nBF16 AMP + CUDA Graphs + Convex Chunking"| P
```

---

## 2. Headless Batched GPU Render2Sim2Real Engine (`V4` → `V4.1` Fast Path + PBR)

### 2.1 Four Zero-Spill Single-Source GPU Kernels (`gpu_render.gpu` & `metal/gpu_render.metal`)

ChronoLogic V4.1 upgrades the V4 raycaster to **4 zero-spill single-source rendering kernels** (bringing total cross-backend kernel lockstep to **`87/87`** across CUDA, ROCm, and Apple Metal, with **`0 bytes` register spills** across `sm_75, sm_80, sm_89, sm_90, sm_100, sm_120` via `nvcc 13.0.88` and `gfx1032`):

1. **`chrono_render_mesh_aabb_f32` *(NEW in V4.1, ABI `"PPUU"`)*:**
   - Launches `1` cooperative threadblock per environment to reduce `[B, V, 3] → [B, 6]` `d_mesh_aabb` once per frame (`19` VGPRs / `3,072 B` LDS on `gfx1032`; `32–40` regs / `0 B` spill on `sm_75..sm_120`).
   - Eliminates V4.0's **`128×` redundant per-block AABB reduction** inside `chrono_render_mesh_f32`, cutting `chrono_render_mesh_f32` shared memory from **`3,072 B → 0 B`** and AMD VGPRs from **`35 → 27`**.
2. **`chrono_render_rigid_f32` *(Upgraded in V4.1, ABI `"PPPPPPUUUUUU"`)*:**
   - **Cooperative `5,120 B` SMEM geom cache** (`n_geoms <= 64`, bit-exact `0.0000 / 255` parity vs. global fallback verified at `n_geoms = 68`) eliminates `128×` redundant global geom reads across primary and shadow rays.
   - **2D `(16, 8)` tiled launch** (`grid = ((W+15)/16, (H+7)/8, B*C)`) across all three pixel kernels removes integer pixel divisions and maximizes warp ray coherence.
   - **Cook-Torrance GGX Specular + Smith-Schlick + Schlick Fresnel + 4 Procedural PBR Material Modes** via `geom[17]` (`material_mode`: `0 = smooth` preserving V4.0 parity `0.0050/255`, `1 = wood` walnut/oak grain, `2 = marble` veined stone, `3 = brushed_metal`, `4 = fabric` woven speckle) + contact shadow AO — staying at **`42` VGPRs on `gfx1032`** and **`46–48` regs / `0 B` spill across `sm_75..sm_120`**.
3. **`chrono_render_mesh_f32` *(Upgraded in V4.1, ABI `"PPPPPPPPUUUUUU"`)*:**
   - Watertight **Möller–Trumbore** triangle intersection for V3 tetrahedral soft-body surfaces and cloth meshes reading precomputed `d_mesh_aabb` with **`0 B` SMEM/LDS** (`27` VGPRs on `gfx1032`; `40` regs / `0 B` spill across all 6 NVIDIA targets).
4. **`chrono_render_post_f32` *(Upgraded in V4.1, ABI `"PPPPPUUUUU"`)*:**
   - Dual tone-mapping mode: `enable_post = 1` preserves exact V4.0 **Lean-verified Reinhard** $L / (1 + L) \in [0, 1)$ parity; `enable_post = 2` activates **ACES Filmic PBR tone mapping + subtle optical vignette**.
   - Reads a graph-safe 4-byte device scalar `d_frame_seed` updated via `memcpy_h2d_async` before CUDA/HIP Graph replay, and trims AMD register usage **`33 → 31` VGPRs** (`32–34` regs on `sm_75..sm_120`, hitting the 32-reg 100%-occupancy bucket on `sm_80/90/100`!).

### 2.2 Native C-ABI, CUDA/HIP Graph Capture & Non-Blocking V3 Sync (`chrono_physics_host.cpp`)

- **Cached CUDA/HIP Graph Capture on `crender_render`:** Captures `(mesh_aabb → rigid → mesh → post)` into a cached `GpuGraphExec` keyed on `(n_geoms, n_verts, n_tris, enable_mesh, enable_post)` with async 4-byte `d_frame_seed` updates.
- **Non-Blocking GPU-Event Deformable Sync:** `crender_sync_mesh_from_soft` and `crender_sync_mesh_from_cloth` synchronize streams via GPU-side events (`D2D` async copy) without host-blocking `sync_stream`.
- **Zero-Copy Physics & Render C-ABI:** `crender_get_device_ptrs()` (`rgb_u8`, `rgb_f32`, `depth_f32`, `seg_i32`) paired with V4.1 `hsim_get_device_ptrs()` (`[qpos, qvel, xpos, xquat, ctrl, act_force]`) and `hsim_get_state_layout()` (`[B, NB, nq, nv, nu, w32_stride]`) enable 100% VRAM-resident pipelines with zero CPU bounce.

---

## 3. Zero-Copy GPU Bridge (`chrono/torch_bridge.py`) & 6-Family Non-PPO Model Zoo (`chrono/model_zoo.py`)

ChronoLogic V4.1 preserves **zero hard `torch` import at module top** (`import chronologic` (backwards-compatible `import chrono`) never imports PyTorch unless lazy GPU bridge/model classes are instantiated) while delivering end-to-end zero-copy acceleration for **6 major non-PPO model families**:

### 3.1 Zero-Copy GPU Bridge & Policy Accelerator (`chrono/torch_bridge.py`)

| Component | Role | Verified V4.1 Speedup |
|---|---|---|
| `cuda_ptr_to_torch()`, `renderer_to_torch_views()`, `physics_to_torch_views()` | True zero-copy PyTorch CUDA tensor views over ChronoLogic VRAM pointers via `__cuda_array_interface__` v3 (`0` D2H/H2D bytes). | Eliminates PCIe staging |
| `gpu_preprocess_rgbd()` | Fused GPU `F.interpolate` (`128→64`) + cached ImageNet normalization + depth scaling + optional GPU visual DR jitter/cutout (`[B, C, 4, H, W]` BF16/FP16). | **`321.9×`** (`B=64`) / **`170.5×`** (`B=256`) on Blackwell; **`270.0×`** on A100 |
| `ChronoGPUReplayBuffer` | **100% GPU-VRAM resident** ring buffer (`rgb_u8`, `depth_f32`, `proprio_f16`, `action_f16`, `reward_f32`, `done_u8`) with vectorized sub-ms `sample_sequences()`. | **`2.15×`** (`0.181 ms` @ `B=256` Blackwell; `0.639 ms` A100) |
| `CompiledPolicyAccelerator` | Wraps any PyTorch policy with automatic **BF16/FP16 AMP**, optional `torch.compile(mode="reduce-overhead")`, and **CUDA Graph capture/replay** (with `_failed_graph_sigs` caching). | **6/6** model families captured in CUDA Graphs on Blackwell |

### 3.2 Six Non-PPO Embodied-AI Model Families (`chrono/model_zoo.py` & `chrono/policies.py`)

| # | Model Family | Classes (`chrono/model_zoo.py` / `policies.py`) | Architecture & V4.1 Acceleration |
|---:|---|---|---|
| **1** | **ACT (Action Chunking Transformer)** | `ACTPolicyNet`, `ACTPolicyAdapter` | CVAE latent encoder + sinusoidal Transformer Encoder-Decoder outputting `[B, H, A]` chunks + Lean-verified convex `ActionChunkingWrapper` + zero-copy GPU RGB-D + BF16 CUDA Graph. |
| **2** | **1-Step & 2-Step Shortcut Consistency Flow / Diffusion** | `ShortcutConsistencyFlowNet`, `ConsistencyFlowPolicyAdapter`, `DiffusionPolicyAdapter` | Conditioned on `(a_τ, τ, dt_step, cond)` with shortcut bootstrap loss for **1-step and 2-step** closed-loop action generation (**21.6×–45.6×** faster than 10-step Rectified Flow; DDIM & RF-10 still supported). |
| **3** | **Vision-Language-Action (VLA)** | `VLAAdapter`, `SimpleInstructionTokenizer` | OpenVLA / Octo / $\pi_0$-style multi-camera RGB-D + proprioception + instruction conditioning accelerated with `gpu_preprocess_rgbd` + BF16 + CUDA Graph (**97.8×–152.8×**). |
| **4** | **Latent World Model + GPU-Batched MPPI** | `LatentRSSMWorldModel`, `WorldModelMPPIAdapter` | TD-MPC2 / DreamerV3-style latent encoder `z_t = enc(o_t)`, dynamics `z_{t+1} = f(z_t, a_t)`, reward head `r̂(z_t, a_t)` + vectorized `K × H` GPU trajectory shooting (**4.1×–15.7×**). |
| **5** | **Off-Policy FastTD3 / SAC** | `FastTD3SACAgent`, `OffPolicySACAdapter` | LayerNorm clipped-double-Q critics (CrossQ-style stability) + squashed Gaussian/deterministic actor + direct `ChronoGPUReplayBuffer` updates (**3.40M env-steps/s** on Blackwell). |
| **6** | **Causal Decision Transformer** | `DecisionTransformerNet`, `DecisionTransformerAdapter` | Pre-LN causal GPT using `F.scaled_dot_product_attention(..., is_causal=True)` (Flash/cuDNN SDPA + CUDA-Graph-safe!) with rolling `(RTG, state, action)` context window (**629.5K env-steps/s**). |
| **+VLM** | **Open-Weights Photorealistic VLM Evaluator** | `OpenWeightsVLMClient`, `PhotorealisticVLMEvaluator`, `VLMPlannerAdapter` | Live local HuggingFace GPU inference (`Qwen/Qwen2.5-VL-7B-Instruct`, `Qwen2.5-VL-3B`, `Qwen2-VL`, `SmolVLM`) + OpenAI-compatible HTTP endpoints for 2D grounding IoU, Physics QA, and closed-loop RGB-D subgoal planning. |

### 3.3 Quickstart: Zero-Copy PBR Rendering + 1-Step Consistency Flow & Compiled Accelerator

```python
from chronologic import (
    CameraSpec, ChronoRendererGPU, CompiledPolicyAccelerator,
    ConsistencyFlowPolicyAdapter, ShortcutConsistencyFlowNet,
    VisualDRConfig, gpu_preprocess_rgbd,
)

# 1. Headless Batched GPU PBR Render2Sim2Real (ACES Filmic + Procedural Materials)
cam = CameraSpec.look_at(eye=(1.1, -0.9, 0.75), target=(0.0, 0.0, 0.15), fov_y_deg=55.0, width=128, height=128)
ren = ChronoRendererGPU(B=256, n_cams=1, width=128, height=128, max_geoms=16, backend="cuda")
ren.set_cameras(cam)
ren.set_visual_dr(VisualDRConfig.sim2real_default().sample_batch(256))
ren.set_geoms(geoms)                                 # material_mode: "smooth"|"wood"|"marble"|"brushed_metal"|"fabric"
ren.render(frame_seed=0, enable_post=2)              # enable_post=2: Cook-Torrance GGX + ACES Filmic (CUDA-Graphed)

# 2. Zero-Copy CUDA Tensor Views + Fused GPU RGB-D Preprocessing (0 CPU Copies!)
views = ren.torch_views()                            # {"rgb_u8", "depth_f32", "seg_i32", "rgb_f32"} on CUDA
rgbd_bf16 = gpu_preprocess_rgbd(views["rgb_u8"], views["depth_f32"], out_hw=(64, 64))

# 3. 1-Step Shortcut Consistency Flow Wrapped with BF16 AMP + CUDA Graph
net = ShortcutConsistencyFlowNet(cond_dim=64, action_dim=7, chunk_horizon=8).cuda().eval()
fast_net = CompiledPolicyAccelerator(net, amp=True, use_cuda_graph=True)
policy = ConsistencyFlowPolicyAdapter(fast_net, action_dim=7, chunk_horizon=8, n_steps=1)
```

---

## 4. Machine-Checked Lean 4 Formal Proofs (`237` Total Theorems, `26` in V4)

`proofs/lean4/ChronoProofs/Render2Sim2Real.lean` adds **26 zero-`sorry`, zero-external-dependency theorems** (`lake build` = `25/25` jobs, `0` warnings) verifying ChronoLogic's optical, BVH, pinhole 3D unprojection, radiometric, and policy-safety invariants (`237` total):

1. **Pinhole Optics & Analytical Intersections (`9` theorems):** `pinholeFocal_pos`, `rayAt_zero`, `rayPlaneT_on_plane`, `rayPlaneT_pos`, `sphereNearT_le_sphereFarT`, `sphereNearT_on_quadratic`, `zBufMin_le_cur`, `zBufMin_le_new`, `zBufMin_nonneg`.
2. **PBR Radiance, Reinhard Tone Mapping & Sensor Bounds (`8` theorems):** `lambertRadiance_nonneg`, `lambertRadiance_le_albedo`, `reinhardToneMap_denom_pos`, `reinhardToneMap_nonneg`, `reinhardToneMap_lt_one`, `reinhardToneMap_mono`, `clampDepthSensor_bounds`, `visualDR_exposure_nonneg`.
3. **VLA / Diffusion / Flow-Matching Action Safety (`7` theorems):** `convexMix_at_zero`, `convexMix_at_one`, `convexMix_bounds`, `weightTotal_nonneg`, `weightedSum_bounds`, `temporalEnsemble_preserves_bounds`, and `safeActionClip_bounds`.

---

## 5. Verified Multi-GPU Render2Sim2Real & 6-Family Model Acceleration Benchmarks

![ChronoLogic V4.1 GPU Render2Sim2Real Speedup & 6-Family Non-PPO Model Acceleration](figures/v41_model_acceleration_bench.png)

### 5.1 Parity, Zero-Spill & Test Verification (`87/87` Kernels, `39/39` Tests)

- **Test Suite (`V3 + V4 + V4.1`):** **`39 passed, 0 failed, 0 skipped, 0 warnings`** (`7` V3 + `15` V4 + `17` V4.1 tests covering all 6 model families, zero-copy GPU bridge, D4/D5 fixes, and live GPU PBR/ACES parity) verified on **AMD ROCm (`RX 6800S`)**, **NVIDIA A100-SXM4-80GB**, and **NVIDIA RTX PRO 6000 Blackwell (`sm_120`)**.
- **Optical & PBR Parity:** V4.0 smooth mode preserves `0.000000 m` depth MAE, `100.000%` seg match, `0.0000–0.0050 / 255` RGB MAE vs. FP64 CPU reference; V4.1 SMEM cache (`<=64` geoms) matches global fallback at `0.0000 / 255` MAE.
- **Cross-Backend Zero-Spill Lockstep:** **`87/87`** CUDA/ROCm/Metal ABI parity, **`0 B` register spills** across **all 6 NVIDIA architectures (`sm_75, sm_80, sm_89, sm_90, sm_100, sm_120`, `nvcc 13.0.88`)** and **AMD RDNA2 (`gfx1032`)**.

### 5.2 Batched GPU Render2Sim2Real Throughput: V4.0 A100 vs. V4.1 A100 vs. V4.1 Blackwell (`sm_120`)

Measured with `benchmarks/v4_render_and_vla_bench.py --backend cuda` (`16` rigid geoms, `+512`-tri deformable mesh):

| Workload (`Res`, `Cams`, `B`) | V4.0 A100-40GB (`FPS` / `GPix/s`) | V4.1 A100-80GB (`FPS` / `GPix/s`) | Same-Silicon A100 V4.0 → V4.1 | **V4.1 Blackwell RTX PRO 6000 (`sm_120`, Standalone)** |
|---|---:|---:|---:|---:|
| `64×64`, `C=1`, `B=1,024` Rigid | `704,671` / `2.89` | `692,718` / `2.84` | `-1.7%` *(+GGX/PBR)* | **`2,320,899 FPS` (`9.51 GPix/s`)** |
| `64×64`, `C=1`, `B=1,024` **Rigid+Mesh512** | `332,048` / `1.36` | **`405,151` / `1.66`** | **`+22.0%`** | **`1,193,445 FPS` (`4.89 GPix/s`)** |
| `64×64`, `C=2`, `B=512` Rigid (Peak) | `747,138` / `3.06` | `733,838` / `3.01` | `-1.8%` *(+GGX/PBR)* | **`2,322,559 FPS` (`9.51 GPix/s`)** |
| `64×64`, `C=2`, `B=1,024` Rigid | `763,593` / `3.13` | `712,232` / `2.92` | `-6.7%` *(+GGX/PBR)* | **`2,285,864 FPS` (`9.36 GPix/s`)** |
| `64×64`, `C=2`, `B=1,024` **Rigid+Mesh512** | `376,851` / `1.54` | **`443,070` / `1.81`** | **`+17.6%`** | **`1,350,315 FPS` (`5.53 GPix/s`)** |
| `128×128`, `C=2`, `B=1,024` Rigid | `188,542` / `3.09` | `184,783` / `3.03` | `-2.0%` *(+GGX/PBR)* | **`607,250 FPS` (`9.95 GPix/s`)** |
| `128×128`, `C=2`, `B=1,024` **Rigid+Mesh512** | `117,668` / `1.93` | **`131,584` / `2.16`** | **`+11.8%`** | **`416,218 FPS` (`6.82 GPix/s`)** |

*(Additional reference silicon from V4.0: `1× Tesla T4` `70W` hits **`261,072 FPS` (`1.07 GPix/s`)** at `64×64, B=64, C=2` and `64,325 FPS` at `128×128`; `1× AMD RX 6800S` ROCm smoke hits `20,202 FPS` rigid / `13,109 FPS` `+512`-tri mesh at `B=4`.)*

### 5.3 Six-Family Non-PPO Model Acceleration Benchmark (`benchmarks/v41_model_acceleration_bench.py`)

Comparing **V4.0 Baseline** (FP32 eager + CPU NumPy RGB-D staging + 10-step Rectified Flow + CPU replay buffer) vs. **ChronoLogic V4.1 Accelerated** (Zero-Copy CUDA views + fused GPU RGB-D + BF16 AMP + CUDA Graphs + 1-Step Shortcut Consistency Flow + GPU-batched MPPI + 100% VRAM `ChronoGPUReplayBuffer`):

| Model Family / Pipeline Stage | Blackwell `B=256` Baseline | **Blackwell `B=256` V4.1 Accel** | Blackwell Speedup (`B=256` / `B=64`) | CUDA Graph | A100-80GB `B=256` Speedup |
|---|---:|---:|---:|:---:|---:|
| **Zero-Copy GPU RGB-D (`128→64`)** | `116.79 ms` | **`0.685 ms`** | **`170.5×`** / **`321.9×`** | N/A | **`270.0×`** (`330.3 → 1.22 ms`) |
| **1. VLA (RGB-D + Lang Transformer)** | `2,251 /s` (`113.7 ms`) | **`220,067 /s`** (`1.16 ms`) | **`97.8×`** / **`82.8×`** | Captured | **`152.8×`** (`116,001 /s`) |
| **2. ACT (CVAE Action Chunking)** | `2,201 /s` (`116.3 ms`) | **`194,709 /s`** (`1.31 ms`) | **`88.5×`** / **`118.2×`** | Captured | **`136.6×`** (`106,221 /s`) |
| **3. Consistency Flow (1-Step vs. RF-10)** | `71,875 /s` (`3.56 ms`) | **`1,554,818 /s`** (`0.165 ms`) | **`21.6×`** / **`21.0×`** (`11.1×` 2-step) | Captured | **`45.6×`** (`1.06M /s`, `23.2×` 2-step) |
| **4. World Model + GPU MPPI (`K=64, H=8`)** | `10,003 /s` (`25.6 ms`) | **`40,798 /s`** (`6.27 ms`) | **`4.08×`** / **`10.29×`** | Captured | **`6.96×`** / **`15.65×`** (`B=64`) |
| **5. Decision Transformer (`K=16` Flash-SDPA)** | `282,753 /s` (`0.905 ms`) | **`629,519 /s`** (`0.407 ms`) | **`2.23×`** / **`2.28×`** | Captured | *(Flash-SDPA fix verified on Blackwell)* |
| **6. FastTD3 / SAC + VRAM ReplayBuf** | `2,060,615 /s` (`0.124 ms`) | **`3,401,170 /s`** (`0.075 ms`) | **`1.65×`** / **`1.78×`** (`2.15×` buf) | Captured | **`2.96×`** (`1.72M /s`, `2.06×` buf) |

---

## 6. Photorealistic Mitsuba 3 + Live `Qwen/Qwen2.5-VL-7B-Instruct` Evaluation (V4.1)

![ChronoLogic V4.1 Photorealistic Mitsuba 3 + Live Qwen2.5-VL-7B-Instruct Evaluation Filmstrip](figures/v41_photorealistic_vlm_filmstrip.png)

To validate real zero-shot Sim2Real transfer beyond synthetic training benchmarks, `benchmarks/v41_photorealistic_vlm_eval.py` pairs **Mitsuba 3 (`cuda_ad_rgb`, `64 spp`, ACES Filmic)** path tracing over real online **Poly Haven CC0** studio HDRI & PBR textures (`studio_small_09_1k.hdr`, `oak_veneer_01`, `fabric_pattern_07`) with ChronoLogic V4.1's real-time GPU Cook-Torrance PBR twin and live V3 XPBD deformable soft bodies (`ChronoSoftBodyGPU`) & cloth (`ChronoClothGPU`), evaluated directly by live **`Qwen/Qwen2.5-VL-7B-Instruct`** (`torch.bfloat16`, zero simulated/hardcoded responses):

1. **Eval 1 — Photorealistic 2D Visual Grounding & Material Recognition (`5/5 = 100.0%` Material Accuracy):**
   - **High-Contrast Studio Cyclorama (`spp=48`, Blackwell):** **`mIoU = 0.8430`** across all 5 tabletop objects (**Silicone Cube `0.9388`**, **Slate Coaster `0.9134`**, **Ceramic Mug `0.8628`**, **Red Apple `0.8624`**, **Brushed-Metal Gripper `0.6378`**), **`5/5 (100.0%)`** exact material identification.
   - **Bright Open Poly Haven Studio HDRI (`spp=64`, A100):** **`mIoU = 0.5533`** (`Slate Coaster 0.7834`, `Ceramic Mug 0.7109`, `Silicone Cube 0.6424`, `Robot Gripper 0.4294`, `Red Apple 0.2002`) with **`5/5 (100.0%)`** exact material identification — quantifying genuine lighting/backdrop sensitivity in real-world VLMs.
2. **Eval 2 — Rigid & Deformable Physics State QA (`7/8 = 87.5%` Exact Accuracy):**
   - Correctly answers spatial order (`left`), hover clearance (`hovering`), **live V3 SNH soft-body compression** (`min_J = 0.378`, `height_ratio = 0.81`, `0` inverted tets -> VLM `"compressed"`), mug-on-coaster goal completion (`0.000 m`), obstacle clearance (`0.270 m`), **live V3 draped linen cloth** (`512` tris, `z_span = 16.7 cm`, `53` contacts -> VLM `"draped"`), and deformable cloth vs. rigid mug distinction; single miss (`Q4`) is an honest single-view shadow occlusion miss under the gripper.
3. **Eval 3 — Closed-Loop RGB-D VLM Planning via ChronoLogic Live `depth_f32` (`2/2` Physics Success, Zero Privileged Coordinates):**
   - Lifting `Qwen2.5-VL-7B`'s predicted 2D boxes directly into 3D via ChronoLogic V4.1's live `depth_f32` channel:
   - **Episode 1 (*"Push the crimson ceramic mug onto the slate target coaster while keeping clear of the translucent magenta silicone gel cube"*):** `5` live VLM replan calls drive the mug from `0.380 m → 0.094 m` onto the coaster while holding `0.290 m` clearance from the silicone cube — **`physics_success = True`**, **`vlm_confirmed_done = True`**.
   - **Episode 2 (*"Position the robotic gripper onto the translucent magenta silicone gel cube and compress it gently"*):** `6` live VLM calls localize the translucent gel cube via metric depth and compress the live V3 XPBD soft body from `min_J = 0.889 → 0.235` with **`0` inverted tets** — **`physics_success = True`**.

---

## 7. Live A100 Non-PPO Closed-Loop Training Progression (V4.0 Held-Out VisualDR)

![ChronoLogic V4 Live A100 Render2Sim2Real Non-PPO Diffusion & Language-Conditioned VLA Filmstrip](figures/v4_non_ppo_training_filmstrip.png)

![ChronoLogic V4 A100 Render2Sim2Real Throughput Scaling & Non-PPO Training Telemetry](figures/v4_render_throughput_and_curves.png)

Two end-to-end **non-PPO** visuomotor policies were trained directly from headless `ChronoRendererGPU` RGB-D + VisualDR rollouts (with live V3 SNH deformable gel cubes synced via `crender_sync_mesh_from_soft`) and evaluated closed-loop on unseen held-out lighting, sky, exposure, and camera poses (`benchmarks/v4_train_non_ppo_visual.py`, `seed=2026`):

| Non-PPO Model | Dataset & Training Budget | Loss Progression | Epoch 0 Held-Out SR (Med. Dist) | Mid-Training SR (Med. Dist) | Converged Held-Out SR (Med. Dist) |
|---|---|---|---:|---:|---:|
| **Model A: Visuomotor Rectified-Flow Diffusion** (`1.05M` params, `DiffusionPolicyAdapter`) | `2,048` eps (`63,808` samples, `16.0 s` collect), `48` epochs (`149.8 s`) | `0.3160 → 0.1672 → 0.0918` (`-70.9%`) | `0.0%` (`0.482 m`) | `12.5%` (`0.402 m`, Ep 12) | **`50.0%`** (**`0.163 m`**, `-66.1%`; showcase `0.068–0.118 m`) |
| **Model B: Language-Conditioned VLA** (`1.09M` params, BC + Flow head, `VLAAdapter`) | `1,920` eps (`40,320` samples, `10.0 s` collect), `36` epochs (`115.8 s`) | `0.1660 → 0.0369 → 0.0102` (`-93.9%`) | `1.6%` (`0.618 m`) | `23.8%` (`0.399 m`, Ep 9) | **`68.3%`** (**`0.1514 m`**, `-75.5%`; **`100.0%`** on `"reach magenta gel cube"`) |

- **Per-Instruction Held-Out VisualDR Convergence (Model B VLA, `n=63` unseen trials):** **`100.0%` (`21/21`)** on `"reach magenta gel cube"` (live V3 SNH deformable mesh), `57.1%` (`12/21`) on `"reach gold box"`, `47.6%` (`10/21`) on `"reach cyan sphere"`, with converged median distance (`0.1514 m`) flush against the rigid physical surface-contact wall.

---

## 8. Verification & Benchmark Commands

```bash
python tests/audit_kernels.py                                                             # 87/87 CUDA/ROCm/Metal ABI, struct lockstep & LF check
pytest tests/test_chrono_v3_soft_cloth.py tests/test_chrono_v4_render_vla.py tests/test_chrono_v41_models_and_opt.py -v  # 39/39 V3+V4+V4.1 tests
cd proofs/lean4 && lake build                                                             # Build & verify all 237 zero-sorry Lean 4 theorems
python benchmarks/v4_render_and_vla_bench.py --backend auto                               # Batched GPU Render2Sim2Real FPS/GPix benchmark
python benchmarks/v41_model_acceleration_bench.py --backend cuda --batches 64,256         # 6-Family Non-PPO Zero-Copy + BF16 + CUDA Graph bench
python benchmarks/v41_photorealistic_vlm_eval.py                                          # Mitsuba 3 + Poly Haven CC0 + Qwen2.5-VL-7B eval suite
```
