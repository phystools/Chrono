```text
 _________
|_________|
 \:::::::/     C H R O N O L O G I C
  \:::::/      Hardware-Roofline Multi-Vendor GPU
   \:::/       Physics Simulator & Embodied-AI SDK
    ):(
   / . \       CUDA (sm_75..sm_120) · ROCm · Metal 3/4 · iGPUs
  / .:. \      MuJoCo 4.1 MJCF Compatible · MITNC-1.0
 /:::::::\
|_________|
```

# ChronoLogic

**Hardware-Roofline Multi-Vendor GPU Rigid, Soft-Body, Cloth & Render2Sim2Real Physics Simulator & Model-Agnostic Embodied-AI SDK**

[![Open In Colab: Isaac Lab & Blackwell Showcase](https://img.shields.io/badge/Colab-Isaac%20Lab%20%26%20Blackwell%20Showcase-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_isaac_lab_benchmark_showcase.ipynb)
[![Open In Colab: ChronoLogic Engine Bare-Metal ML](https://img.shields.io/badge/Colab-ChronoLogic%20Engine%20Bare--Metal%20ML-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_engine_baremetal_ml_showcase.ipynb)
[![Open In Colab: RL Speedrun](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v2_quickstart.ipynb)
[![Open In Colab: V4.1 Non-PPO Fast Training](https://img.shields.io/badge/Colab-V4.1%20Non--PPO%20Fast%20Training-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_non_ppo_fast_training.ipynb)
[![Open In Colab: Soft Body & VLM Eval](https://img.shields.io/badge/Colab-V4.1%20Soft%20Body%20%26%20VLM%20Eval-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_softbody_and_vlm_eval.ipynb)
[![Docs: Starlight](https://img.shields.io/badge/Docs-phystools.github.io%2FChronoLogic-4f46e5.svg)](https://phystools.github.io/ChronoLogic/)
[![Compute Engine: phystools/ChronoLogicEngine](https://img.shields.io/badge/Compute%20Engine-phystools%2FChronoLogicEngine-f59e0b.svg)](https://github.com/phystools/ChronoLogicEngine)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Backends: CUDA | ROCm | Metal](https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20Apple%20Metal-10b981.svg)](#multi-vendor-hardware-matrix)
[![Lean 4 Proofs: 237 Verified](https://img.shields.io/badge/Lean%204%20Proofs-237%20Verified%20(0%20sorry)-6366f1.svg)](proofs/lean4/)
[![Kernels: 136/136 Zero-Spill](https://img.shields.io/badge/Kernels-136%2F136%20Zero--Spill-ec4899.svg)](#whats-new-in-v430--chronologic-engine-v020)
[![Formats: MJCF | PhysX USD | Newton | URDF | SDF](https://img.shields.io/badge/Formats-MJCF%20%7C%20PhysX%20USD%20%7C%20Newton%20%7C%20URDF%20%7C%20SDF-0ea5e9.svg)](#dual-fidelity-physics-domain-randomization--lean-4-proofs-v20)

**ChronoLogic** (`v4.3.0`, `pip install chronologic`, `import chronologic` — with 100% backwards-compatible `import chrono`, and unaffiliated with Project Chrono) is a zero-dependency, single-source GPU rigid-body, soft-body, cloth, and headless Render2Sim2Real physics engine + **`ChronoBLAS`** + standalone PPO/DDP & zero-copy 6-family Non-PPO embodied-AI SDK designed from first principles around modern GPU memory hierarchies (`136/136` 3-way CUDA/ROCm/Metal ABI parity, `441/441` HSACO builds at `0 B` spills across `gfx1032/1035/1103`, `237` zero-`sorry` Lean 4 proofs, `410/410` pytest PASS, zero eager `torch`). It runs **drop-in MuJoCo MJCF (including multi-free-body scenes like Humanoid + Ball, full `contype`/`conaffinity`, `<contact><pair>`, `<contact><exclude>`, per-geom `friction`, exact `solref`/`solimp`, and explicit `on_mesh="warn"|"error"|"bbox"|"ignore"` handling), PhysX USD, and Newton/Warp models** across **NVIDIA CUDA (`sm_75..sm_120`)**, **AMD ROCm (`RDNA2/3/4`, `CDNA`, and AMD iGPUs)**, and **Apple Silicon Metal 3/4 (`M1–M5+`)** — scaling from **256 MiB CPU integrated GPUs** to **multi-node H100/Blackwell clusters**.

> **Looking for the standalone bare-metal GPU compute engine without the physics simulator?** See our companion repo **[`phystools/ChronoLogicEngine`](https://github.com/phystools/ChronoLogicEngine)** (`v0.2.0`, `pip install chronologic-engine`, `import chronologic_engine`) — the pure general-purpose zero-copy ML/AI compute core (`40/40` zero-spill kernels, `120/120` HSACOs, `317/317` pytest PASS) with **`ChronoBLAS`** (`9` kernels + PTX 8.x `nvidia_isa.py` + `bench_vs_cublas.py`), `fused_rgbd_patch_norm`, multi-CTA `prefix_scan_u32`, `O(N)` `radix_topk`, 8-warp `attention_pool`, GPU RB-SOR depth diffusion + `depth_normals`, **`ChronoVM` ops 9/10**, and **`O(L log L)` + `O(1)` bitmask `ptx_to_rdna2.py`**.

> **Headline Verified Results (Strict Same-GPU, Same-Batch Speedups + Separate Peak Wall-Clock Throughput):**
> - **Same-GPU, Same-Batch Raw Physics vs. CUDA-Graphed `mujoco-warp 4.1.0`:** **`25.04×` faster** on a 78-body humanoid (`1× Tesla T4`, `B=4,096`: `386,121` vs. `15,419` env-steps/s), **`4.49×` faster** on a 13-body quadruped (`1× Tesla T4`, `B=8,192`: `2,471,780` vs. `550,717`), and **`9.84×` faster** on a 78-body humanoid (`1× H100 80GB`, `B=4,096`: `807,996` vs. `82,114`).
> - **Same-GPU Physics Accuracy vs. MuJoCo 4.1.0 (`v4.2.4`, `benchmarks/mujoco_accuracy_table.py`):** **`0.0006–0.0447 mm`** ball-drop trajectory RMSE, **`0.0005–0.0703 mm`** (`0.000%–0.013%`) bounce height error, and **`0.000%–0.006%`** peak contact force error across all `solref`/`solimp` regimes; **`0.3240 mm`** quadruped locomotion RMSE; **`1.5758 mrad`** fixed-base arm RMSE; **`3.20 mm`** dynamic-vs-dynamic free-ball collision RMSE.
> - **Peak Single-GPU & Multi-GPU Wall-Clock Throughput (Larger Batches & DDP — reported separately from same-batch ratios):** **`46.48M` env-steps/s (`232.41M` substeps/s)** quadruped on `1× NVIDIA RTX PRO 6000 Blackwell` (`B=32,768`, `93.5%` `--accurate` retention); **`14.29M` env-steps/s** quadruped on `1× NVIDIA L4` (`B=16,384`, `2.05×` vs. `v2.0-dev` on the same L4 & batch); **`2.91M` E2E RL env-steps/s** (`100M` steps in **`34.4 s`**) on `1× H100` (`B=65,536`, FP8), weak-scaling **`3.76×`** to **`10.94M` env-steps/s (`100M` steps in `9.1 s`)** on `4× H100` DDP (`B=262,144`).
> - **V4.1 Headless GPU PBR Render2Sim2Real & `6/6` CUDA-Graphed Non-PPO Model Zoo:** Same-silicon A100 V4.0 → V4.1 deformable mesh render speedup **`+11.8%` to `+22.0%`**; peak Blackwell (`sm_120`) render throughput **`2,322,559 FPS` (`9.51 GPix/s`)** rigid (`64×64, C=2, B=512`), **`1,350,315 FPS` (`5.53 GPix/s`)** `+512`-tri deformable mesh, and **`607,250 FPS` (`9.95 GPix/s`)** at `128×128`; same-GPU zero-copy RGB-D preprocessing up to **`321.9×`** (`B=64`) and **6/6 CUDA-Graphed Non-PPO families** (**VLA `97.8×`**, **ACT `88.5×`**, **1-Step Consistency Flow `21.6×`**, **WorldModel+MPPI `4.08×–15.65×`**, **Decision Transformer `2.23×`**, **FastTD3/SAC `3.40M/s`**) + live **`Qwen/Qwen2.5-VL-7B-Instruct`** photorealistic Mitsuba 3 evaluation (`mIoU 0.8430`, `100%` materials, `87.5%` Physics QA, `2/2` closed-loop RGB-D success).
> - **136/136 Zero-Spill Multi-Vendor Kernels & 237 Lean 4 Proofs (`v4.3.0` / `ChronoLogic Engine v0.2.0`):** **`441/441`** HSACO kernel-arch builds at **`0 B` spills** (`gfx1032/1035/1103`), **`410/410` pytest PASS** (`test_chrono_sdk.py --backend rocm` PASS), zero eager `torch`, **`ChronoBLAS`** (`9` kernels: Split-K skinny **`9.42×`**, ViT **`3.72×`**, `4096³` **`10.00 TF` FP16 / `5.27 TF` FP32** on RX 6800S, fused **`SwiGLU` `7.79 TF`**, zero-HBM **`MLP2` `0.272 ms`**; plus zero-`nvcc` PTX 8.x `nvidia_isa.py` & `bench_vs_cublas.py` ready for CUDA GPUs), **`7.46×` stackless LBVH**, **`111.9×` GPU 3D bboxes**, **`40.3×` zero-copy `sync_geoms_to_ptr`**, **`434.8×` batched `radix_topk`**, and **`0.30–0.73 ms` GPU RB-SOR depth diffusion** + `0.09 ms` normals.

---

## What's New in `v4.3.0` / `ChronoLogic Engine v0.2.0`

**Release Gates (Live Verified on AMD Radeon RX 6800S `gfx1032`, `amdhip64_6.dll`):**
- **`ChronoLogic v4.3.0`:** **`136/136`** 3-way CUDA/ROCm/Metal ABI parity · **`441/441`** HSACO builds = **`0 B` spill** (`gfx1032/1035/1103`) · **`237`** zero-`sorry` Lean 4 proofs (`25/25` `lake build` jobs) · **`410 passed, 11 skipped, 0 failed`** pytest (`test_chrono_sdk.py --backend rocm` PASS) · zero eager `torch`.
- **`ChronoLogic Engine v0.2.0`:** **`40/40`** 3-way CUDA/ROCm/Metal ABI parity · **`120/120`** HSACO builds = **`0 B` spill** · **`317 passed, 2 skipped, 0 failed`** pytest · zero eager `torch`.
- **NVIDIA CUDA Status:** `bench_vs_cublas.py` + zero-`nvcc` PTX 8.x `nvidia_isa.py` (`96/96` structural/semantics tests PASS) are ready for CUDA GPUs; **zero NVIDIA Colab runtime numbers are fabricated for `v4.3.0`/`v0.2.0`** (live Colab `cuBLAS`/`cuBLASLt` sweep pending account GPU slot).

### Verified `O(1)/O(log n)` & E2E Sim2Real / VLM Speedups (`v4.3.0`, RX 6800S `gfx1032` & CPU)

| Optimization / Subsystem | Workload | Before / Baseline | After (`v4.3.0`) | Verified Speedup / Metric |
|---|---|---:|---:|---:|
| **Stackless LBVH Mesh Raycast** | `B=16, 128×128, T=2048` (RX 6800S) | `2.218 ms` (brute-force) | **`0.297 ms`** | **`7.46×`** |
| **Fused 1-Pass Rigid+Post** | `B=32, 256×256, G=16` (RX 6800S) | `0.860 ms` (2-pass HDR) | **`0.698 ms`** (`write_hdr=False`) | **`1.23×`** |
| **Single-Pass GPU 3D Semantic BBoxes** | `B=32, 128×128, K=64` (RX 6800S) | `80.776 ms` (CPU) | **`0.722 ms`** (raw) / `27.29 ms` (dicts) | **`111.9×`** / **`2.96×`** |
| **SMEM Soft-Contact AABB Cull** | `B=64, V=216`, `R=8 → 256` (RX 6800S) | `R=8: 1.608 ms` | `R=64: 1.782 ms` / **`R=256: 2.523 ms`** | **`32× R → 1.57×` time** |
| **Deterministic Cloth Aero Gather** | `B=64, V=1089, Tr=2048` (RX 6800S) | `2.249 ms` (atomic scatter) | **`1.965 ms`** (`0.0f` det) | **`1.14×`** |
| **Zero-Copy `sync_geoms_to_ptr`** | `B=256, G=13` (RX 6800S) | `10.277 ms` (D2H+FK+H2D) | **`0.255 ms`** (`max_px_diff=0`) | **`40.3×`** |
| **`fused_rgbd_patch_norm`** | `B=16, 224², P=16, D=768` (RX 6800S) | `13.59 ms` (v1) / `176.25 ms` (CPU) | **`4.711 ms`** (`0` NCHW VRAM) | **`2.88×` GPU / `37.4×` CPU** |
| **Multi-CTA `prefix_scan_u32`** | `N=2,000,000` (RX 6800S) | Capped `N <= 1024` | **`0.2392 ms`** (`66.9 GB/s`, `0` diff) | Unlocked (`2000×` cap) |
| **Batched `O(N)` `radix_topk`** | `B=64, N=65,536, K=64` (RX 6800S) | `246.30 ms` (`np.argsort`) | **`0.5665 ms`** (`0.0f` diff) | **`434.8×`** |
| **8-Warp `attention_pool`** | `B=16, T=4096, C=64` (RX 6800S) | `2.499 ms` | **`0.424 ms`** (`1` barrier) | **`5.90×`** (`2.72×–4.07×` @ `C=128`) |
| **GPU RB-SOR Depth Diffusion + Normals** | `240×320, C=8` / `480×640, C=3/8` (RX 6800S) | Iterative CPU | **`0.30–0.73 ms`** + **`0.07–0.10 ms`** normals | `1,369–3,357 FPS` (FP64 `<=2.38e-6`) |
| **`ActionChunkingWrapper`** | `B=512, A=12, H=64` (ring buf) | `139.7–142.6 ms` | **`6.30–7.65 ms`** | **`18.3×–22.7×`** |
| **`O(1)` `DecisionTransformer`** | `B=8, K=384` (`ChronoLinearScanBlock`) | `48.1–52.0 ms` | **`3.63–4.55 ms`** (LinearScan) | **`10.6×–14.3×`** (`O(1)`) |
| **`ChronoReplayBuffer` Seq Sample** | `T=16,384, B=16, L=16` | `225.6–230.5 ms` | **`0.549–0.649 ms`** | **`348×–420×`** |
| **Streaming `LeRobotEpisodeWriter`** | `N=200k, D=12` stats finalize | `173.9–183.2 ms` | **`2.04–2.08 ms`** | **`85×–88×`** |
| **VLM 3D Waypoint Lift** | GPU 3D stats vs depth unproject | `0.537–0.650 ms` | **`0.025–0.026 ms`** | **`21.4×–24.8×`** |
| **`ChronoVM` Ops 9/10 & `ptx_to_rdna2.py`** | 5-op SSM+GEMV / `_compute_last_use` `L=40` | `0.136 ms` / `4.787 ms` | **`0.101 ms`** / **`1.475 ms`** | **`1.34×`** / **`3.2×`** |

### `ChronoBLAS` — 9 Zero-Spill GEMM & Fused-MLP Kernels (RX 6800S `gfx1032` Verified)

Mirroring `ChronoLogic Engine v0.2.0` (`chrono_blas_{gfx1032,1035,1103}.hsaco`, `0 B` spill, `127/127` BLAS parity tests + `96/96` PTX 8.x tests PASS):
- **Skinny Split-K FP32 `(M, 2048, 6144)` vs `wave32_gemv`:** `M=1` **`0.432 ms` (`1.27×`)**, `M=8` **`0.379 ms` (`5.24×`, `133.6 GB/s`)**, `M=16` **`0.396 ms` (`9.42×`, `128.6 GB/s`)**.
- **Non-Pow2 ViT `(197, 768, 3072)`:** cold-L2 FP32 **`0.610 ms` (`3.72×` vs `wave32_gemv`)**; warm FP16 **`0.371 ms` (`2.50 TF`)**.
- **Dense `4096³`:** FP32 **`26.09 ms` (`5.27 TF`, `44.6%` peak)**; FP16 **`13.74 ms` (`10.00 TF`, `42.4%` peak)**.
- **Single-`X`-Load Fused `SwiGLU` `(2048, 2048, 5632)`:** FP32 **`23.38 ms` (`4.04 TF`)**; FP16 **`12.13 ms` (`7.79 TF`, `33.0%` peak)**.
- **Zero-HBM Persistent 2-Layer MLP `(4096 × 128→256→64)`:** **`0.272 ms` (`1.48 TF`, `0 B` mid-layer HBM)** (`12.61×` @ `M=512` cold-L2 vs CPU PyTorch).
- **Also Exported:** `DtInvariantSmoother`, lazy `ConvShift2d`, `ref_aniso_depth_cond`, `ref_aniso_depth_rbsor_step`, `ref_anisotropic_depth_diffuse`, `ref_depth_normals`, zero-`nvcc` PTX 8.x `chronologic.isa.nvidia_isa` (`chrono/isa/nvidia_isa.py`), and L2-flushed `benchmarks/bench_vs_cublas.py`.

```python
import numpy as np
from chronologic import ChronoBLAS, ChronoMLOps  # `from chrono import ...` stays 100% compatible

# 1. ChronoBLAS: Skinny Split-K, Fused SwiGLU & Zero-HBM Persistent MLP2
with ChronoBLAS(backend="auto") as blas:
    x = np.random.randn(16, 2048).astype(np.float32)
    w = np.random.randn(6144, 2048).astype(np.float32)
    y = blas.linear(x, w, act="gelu", dtype="fp32")           # 9.42x vs wave32_gemv on RX 6800S

    x_mlp = np.random.randn(2048, 2048).astype(np.float32)
    wg = np.random.randn(5632, 2048).astype(np.float32)
    wu = np.random.randn(5632, 2048).astype(np.float32)
    h = blas.fused_swiglu(x_mlp, wg, wu, dtype="fp16")        # Single X load, 0 mid-layer HBM

# 2. GPU Red-Black SOR Anisotropic Depth Diffusion + Outward Pinhole Normals
with ChronoMLOps(backend="auto") as ops:
    z_clean = ops.anisotropic_depth_diffuse(depth_hw, rgb_chw, iters=16, omega=1.65)
    normals = ops.depth_normals(z_clean, fx=525.0, fy=525.0)  # (+gx*fx/z, -gy*fy/z, -1)
```

---

## Performance & Hardware Roofline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart9_chrono_v2_roofline_progression_dark.png">
  <img alt="ChronoLogic v2.0.0 Hardware-Roofline Optimization Sprint on NVIDIA L4" src="docs/figures/chart9_chrono_v2_roofline_progression.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart7_chrono_vs_mujoco_warp_dark.png">
  <img alt="ChronoLogic v1.0 vs. MuJoCo-Warp 4.1.0" src="docs/figures/chart7_chrono_vs_mujoco_warp.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart6_chrono_roofline_analysis_dark.png">
  <img alt="ChronoLogic Hardware Roofline &amp; Microarchitectural Ablations" src="docs/figures/chart6_chrono_roofline_analysis.png">
</picture>

### 1. Same-GPU, Same-Batch Raw Physics vs. `mujoco-warp 4.1.0` (`decimation=5`, `dt=0.004 s`, CUDA Graphs ON on Both)

| Robot Model | Hardware | Batch `B` | `mujoco-warp 4.1.0` (Graph ON) | **ChronoLogic** | **Same-GPU, Same-Batch Speedup** | ChronoLogic Substeps/s |
|---|---|---:|---:|---:|---:|---:|
| **78-Body / 79-DoF Humanoid + Dual Hands** (21 contacts/env) | `1× Tesla T4` (70W) | `1,024` | `14,964` | **`204,706`** | **`13.68×`** | `1.02M / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** (21 contacts/env) | `1× Tesla T4` (70W) | `2,048` | `15,429` | **`306,743`** | **`19.88×`** | `1.53M / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** (21 contacts/env) | `1× Tesla T4` (70W) | `4,096` | `15,419` | **`386,121`** | **`25.04×`** | `1.93M / s` |
| **13-Body / 18-DoF Quadruped** (4 contacts/env) | `1× Tesla T4` (70W) | `8,192` | `550,717` | **`2,471,780`** | **`4.49×`** | `12.36M / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× H100 80GB` | `4,096` | `82,114` | **`807,996`** | **`9.84×`** | `4.04M / s` |
| **13-Body / 18-DoF Quadruped** (`v2.0` vs. `v2.0-dev` ChronoLogic) | `1× NVIDIA L4` (72W) | `16,384` | `6,962,439` *(v2.0-dev)* | **`14,285,304`** (`13.45M` acc.) | **`2.05×`** *(same GPU & batch)* | `71.43M / s` |

### 2. Peak Single-GPU & Multi-GPU Wall-Clock Throughput (Larger Batches & DDP)

*(Reported separately from same-batch ratios above — shows how ChronoLogic scales when filling high-VRAM GPUs or multi-GPU nodes.)*

| Workload & Stack | Silicon | Batch `B` | Throughput (`env-steps/s`) | Substeps/s or Time for `100M` RL Steps | Scaling / Notes |
|---|---|---:|---:|---:|---|
| **13-Body Quadruped Raw Physics** (`--light` / `--accurate`) | `1× RTX PRO 6000` (Blackwell) | `32,768` | **`46,481,150`** (`43.46M` acc.) | **`232.41M` substeps/s** | `93.5%` `--accurate` retention, CUDA Graph ON |
| **78-Body Humanoid Raw Physics** (`--light` / `--accurate`) | `1× NVIDIA L4` (72W) | `8,192` | **`1,456,014`** (`1.32M` acc.) | **`7.28M` substeps/s** | `k_aba` sustains `~368 GB/s` (`123%` GDDR6 via L2) |
| **78-Body Humanoid Raw Physics** | `1× H100 80GB` | `65,536` | **`4,810,000`** | **`24.05M` substeps/s** | `5.95×` batch-scaling vs. `B=4,096` on same H100 |
| **78-Body Humanoid E2E RL** (`mujoco-warp 4.1.0 + rsl_rl` ref.) | `1× H100 80GB` | `4,096` | `28,627` | `58.2 min` (`100M` steps) | Standard `rsl_rl` reference batch |
| **78-Body Humanoid E2E RL** (ChronoLogic Laptop ROCm, 80W) | `1× AMD RX 6800S` | `4,096` | **`201,553`** | `8.3 min` (`100M` steps) | Laptop GPU, `0 B` spills |
| **78-Body Humanoid E2E RL** (ChronoLogic Colab CUDA, `RELU_BIAS`) | `1× Tesla T4` (70W) | `8,192` | **`252,452`** | `6.6 min` (`100M` steps) | Free Colab T4 (`ppo 15.7 TF/s`) |
| **78-Body Humanoid E2E RL** (ChronoLogic BF16 / Native FP8) | `1× H100 80GB` | `65,536` | **`2,799,436`** / **`2,905,617`** | **`35.7 s`** / **`34.4 s`** (`100M` steps) | Single-GPU high-batch peak |
| **78-Body Humanoid E2E RL** (ChronoLogic DDP Native FP8) | `4× H100 80GB` | `262,144` | **`10,935,090`** | **`9.1 s`** (`100M` steps) | **`3.76×` 4-GPU weak scaling** vs. `1× H100` (`94%` eff.) |

### 3. Physics Accuracy vs. MuJoCo 4.1.0 (`v4.2.4` — Reproducible Suite: `python benchmarks/mujoco_accuracy_table.py`)

Measured step-by-step on GPU (`dt = 0.002 s`, semi-implicit Euler, isotropic 3D elliptic friction cone, `pg_iters = 30–35`) against live `mujoco==4.1.0`:

| Scenario | Steps | Trajectory RMSE | Max Pos/Joint Error | Bounce Height Error | Peak Contact Force Error |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Ball Drop — Damped** (`solref="0.02 1.0"`) | 450 | **`0.0006 mm`** | `0.0016 mm` | **`0.0014 mm` (`0.001%`)** | **`0.005%`** (`218.0` vs. `218.0 N`) |
| **Ball Drop — High Bounce** (`solref="0.02 0.1"`) | 450 | **`0.0447 mm`** | `0.1079 mm` | **`0.0703 mm` (`0.013%`)** | **`0.006%`** (`944.8` vs. `944.7 N`) |
| **Ball Drop — Direct Elastic** (`solref="-5000 -10"`) | 450 | **`0.0007 mm`** | `0.0016 mm` | **`0.0005 mm` (`0.000%`)** | **`0.000%`** (`139.8` vs. `139.8 N`) |
| **Sliding Blocks — Ice (`mu=0.05`) vs. Rubber (`mu=0.95`)**\* | 350 | `14.8055 mm` | `28.1284 mm` | — | *See note\** (`5.1` vs. `51.6 N`) |
| **Two Free Balls — Dynamic-vs-Dynamic Collision** | 250 | **`3.2037 mm`** | `8.8077 mm` | — | **`2.122%`** (`236.5` vs. `241.7 N`) |
| **Multi-Free-Body Humanoid + Free Ball (Kick Impact)** | 150 | **`13.4034 mm`** | `39.0216 mm` | — | `16.862%` (`908.6` vs. `777.5 N`) |
| **Quadruped (8-DoF) Locomotion + Floor Contact** | 200 | **`0.3240 mm`** | `0.5462 mm` | — | **`6.009%`** (`167.4` vs. `157.9 N`) |
| **Fixed-Base 4-DoF Arm Trajectory** | 250 | **`1.5758 mrad`** | `6.0788 mrad` | — | — |

> \* **Sliding Blocks Note:** Exact Newtonian Coulomb friction for the `1 kg` rubber block (`mu=0.95`, `v0=2.0 m/s`) gives stopping distance `v0²/(2μg) = 0.2146 m` and steady normal load `mg = 9.81 N` (`~4.9 N`/front corner). ChronoLogic's non-associative 3D elliptic-cone SPG achieves **`0.213 m`** (**`1.6 mm`** vs. analytical) with `5.08 N` peak corner load (`9.82 N` total, zero bounce), whereas MuJoCo's convex QCQP relaxation exhibits Todorov's tangential-to-normal lift-off coupling (`51.6 N` spike on a `1 kg` cube, stopping short at `0.187 m`). On the `mu=0.05` ice block (`analytical = 1.2798 m`), ChronoLogic (`1.280 m`) and MuJoCo (`1.2795 m`) agree to `< 0.5 mm`.

---

## Dual-Fidelity Physics, Domain Randomization & Lean 4 Proofs (v2.0)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart8_chrono_v2_light_vs_accurate_dark.png">
  <img alt="ChronoLogic v2.0 --light vs --accurate Throughput & Verified Physics Fidelity" src="docs/figures/chart8_chrono_v2_light_vs_accurate.png">
</picture>

- **`--light` vs. `--accurate` Modes (`chrono/physics_config.py`):** Toggle between maximum roofline speed (`--light`) and ultra-realistic real-world physics (`--accurate`) at **91–96% of `--light` throughput** (`0 bytes` register spills across **all 136 kernels** on `sm_75..sm_120` & `gfx1032`):
  - **Contacts & Friction:** Smooth $C^1$ Stribeck static-to-kinetic stick-slip friction, non-adhesive Hunt–Crossley viscoelastic damping, and discrete-time contractive 3D torsional spin + rolling resistance contact couples.
  - **Electromechanical Motors:** Back-EMF torque–speed ceiling ($\omega_{\max}$), thermal derating ($s_T \in [0, 1]$), gearbox backlash deadzone, and smooth Coulomb + viscous joint friction.
  - **ISA Atmosphere & Aerodynamics:** Defaults to **sea-level ground (`elevation = 0 m`, `ρ = 1.225 kg/m³`, zero wind `[0, 0, 0] m/s`)**; configurable elevation and 3D wind fields (`--elevation`, `--wind`).
- **Built-In GPU-Native Domain Randomization (`ChronoDR`):** Zero-recompilation per-env GPU randomization of mass, friction, stiffness, PD gains, motor strength, gravity, air density, Ornstein–Uhlenbeck wind gusts, encoder offsets, control latency ring buffers, and sensor noise with curriculum strength ramping (`0.0 → 1.0`).
- **1-Line Multi-Simulator Importers (`chrono/importers.py` & `chronologic-convert`):** Convert existing scenes and live models from **NVIDIA PhysX / Isaac Sim / Isaac Lab USD**, **Newton / NVIDIA Warp**, **MuJoCo-Warp / MJX**, **Brax**, **PyBullet URDF**, and **Gazebo SDF** directly into ChronoLogic with zero hard dependency on Omniverse/Warp/Brax (`from_physx_usd`, `from_newton`, `convert_from`, or `chronologic-convert`).
- **Machine-Checked Lean 4 Formal Proofs ([`proofs/lean4/`](proofs/lean4/)):** **`237` verified theorems (`0 sorry`, `0 admit`, zero external dependencies)** (CI-gated via `lake build`) verifying rigid contact cones, Stribeck, Hunt–Crossley, Delassus SPD, **MuJoCo 4.1 `solref`/`solimp` impedance & two-body Newton's 3rd Law momentum conservation (`MuJoCoContactLaw.lean`)**, ISA air, motors, `bv_decide` packing, concurrent-branch tree elimination, **V3 Stable Neo-Hookean hyperelasticity, XPBD convergence, cloth & two-way momentum conservation**, and **V4 optical raycasting, PBR/Reinhard tone mapping & convex VLA/Diffusion temporal-ensembling bounds**.

---

## ChronoLogic V3: Lean-Verified GPU Soft Bodies & Cloth ([Guide & Benchmarks](docs/V3_SOFT_BODY_AND_CLOTH.md))

![ChronoLogic V3 Live GPU Soft-Body & Cloth Complexity / Contact Stress Filmstrip](docs/figures/v3_soft_body_stress_filmstrip.png)

- **Matrix-Free Batched GPU Soft Bodies (`ChronoSoftBodyGPU`) & Cloth (`ChronoClothGPU`):** Single-source CUDA / ROCm / Apple Metal kernels (`0 bytes` register spills across `sm_75..sm_120` & `gfx1032`) with CUDA/HIP Graph capture, **interleaved per-iteration XPBD contact projection**, **V4.1 warp-reduced two-way rigid atomics**, and **`0.0057 mm–0.0296 mm` live GPU vs. FP64 CPU golden-oracle parity**:
  - **Coupled 2×2 Stable Neo-Hookean XPBD** (`1.64e-8 m` zero rest drift, **`0/8,640` residual inverted tets & `99.4%` volume retained** on 64 rigid obstacles): **`21.82M` tet-steps/s (`10.34M` vert-steps/s, `162K` env-steps/s)** at `B=2,048` on `1× Tesla T4` (70W).
  - **ISA-Aerodynamic Isometric Dihedral Cloth** (1-ring CSR self-collision, `17.66%` peak edge strain on 9-peg drape): **`25.90M` tri-steps/s (`15.67M` vert-steps/s, `129K` env-steps/s)** at `B=512` on `1× Tesla T4`.
  - **Two-Way Rigid-Deformable Coupling & Importers:** Analytical sphere/box/capsule primitives conserving exact linear & angular momentum (`|Δp|/|p₀| = 4.9×10⁻⁵` on GPU) + `from_physx_deformable_usd()` & `from_newton_soft_body()`.
- **V2.1 Many-Contact Tier & Overflow Hardening:** O(1) lazy-rescan `HsConAcc` fast-reject + zero-atomic `reg21`/`reg32` Delassus SPG sustain **`4.18M → 367K` env-steps/s** across `4..44→32 (overflow)` contacts/env at `B=32,768` on Tesla T4.

---

## ChronoLogic V4 & V4.1: Headless PBR Render2Sim2Real, 6-Family Non-PPO Model Zoo, Photorealistic `Qwen2.5-VL` Eval & P0 Optimization Wave ([Guide](docs/V4_RENDER2SIM2REAL_AND_VLA.md) · [Architecture Audit](docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md))

![ChronoLogic V4.1 Photorealistic Mitsuba 3 + Live Qwen2.5-VL-7B-Instruct Evaluation Filmstrip](docs/figures/v41_photorealistic_vlm_filmstrip.png)

![ChronoLogic V4.1 GPU Render2Sim2Real Speedup & 6-Family Non-PPO Model Acceleration](docs/figures/v41_model_acceleration_bench.png)

- **V4.1 Fast-Path Headless GPU Render2Sim2Real (`ChronoRendererGPU`, `gpu_render.gpu` / `metal/gpu_render.metal`):** Runs in exact 3-way CUDA/ROCm/Metal ABI lockstep (`136/136` total ChronoLogic kernels in `v4.3.0`, `0 bytes` register spills across `sm_75..sm_120` & `gfx1032`), featuring cooperative `chrono_render_mesh_aabb_f32` (`mesh_f32` SMEM **`3,072 → 0 B`**, VGPR **`35 → 27`**), **`5,120 B` SMEM geom cache** (`<=64` geoms), 2D `(16, 8)` tiled launches, **Cook-Torrance GGX PBR + 4 procedural materials** (`wood`, `marble`, `brushed_metal`, `fabric`), **ACES Filmic (`enable_post=2`)**, cached CUDA/HIP Graph capture, and non-blocking GPU-event V3 deformable mesh sync:
- **1-Click Google Colab Showcases:** [Isaac Lab & Blackwell Roofline Showcase](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_isaac_lab_benchmark_showcase.ipynb) · [ChronoLogic Engine Bare-Metal ML, VM & ISA Showcase](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_engine_baremetal_ml_showcase.ipynb) · [V4.1 Non-PPO Fast Training & Render2Sim2Real](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_non_ppo_fast_training.ipynb) · [V4.1 Soft Bodies, Cloth & Photorealistic VLM Eval](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_softbody_and_vlm_eval.ipynb) · [RL Locomotion Speedrun + MuJoCo 4.1 Video](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v2_quickstart.ipynb)
  - **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB):** **`2,322,559 FPS` (`9.51 GPix/s`)** rigid (`64×64, C=2, B=512`), **`1,350,315 FPS` (`5.53 GPix/s`)** `+512`-tri deformable mesh (`B=1,024`), and **`607,250 FPS` (`9.95 GPix/s`)** at `128×128`.
  - **Same-Silicon NVIDIA A100 V4.0 → V4.1 Speedup (`rigid+mesh512`):** **`+22.0%`** (`332K → 405K FPS`, `64×64 C=1`), **`+17.6%`** (`377K → 443K FPS`, `64×64 C=2`), **`+11.8%`** (`118K → 132K FPS`, `128×128 C=2`); bit-exact `0.000000 m` depth MAE vs. FP64 CPU reference.
- **Zero-Copy GPU Bridge (`chrono/torch_bridge.py`) & 6-Family Non-PPO Model Zoo (`chrono/model_zoo.py`, `chrono/policies.py`):** Zero hard `torch` import at module top; exposes `__cuda_array_interface__` zero-copy CUDA views (`renderer.torch_views()`, `hsim_get_device_ptrs()`), fused GPU RGB-D preprocessing (**`321.9×`** @ `B=64` / **`170.5×`** @ `B=256` on Blackwell; **`270.0×`** on A100), 100% VRAM `ChronoGPUReplayBuffer`, and `CompiledPolicyAccelerator` (BF16 AMP + CUDA Graphs) achieving **6/6 CUDA Graphs captured on Blackwell**:
  - **VLA:** **`97.8×`** (`220,067 /s`, A100 `152.8×`) · **ACT (CVAE Transformer):** **`88.5×`** (`194,709 /s`, A100 `136.6×`) · **1-Step Shortcut Consistency Flow:** **`21.6×`** vs RF-10 (**`1,554,818 /s`**, A100 **`45.6×`**) · **Latent World Model + GPU-MPPI:** **`4.08×–15.65×`** · **Flash-SDPA Decision Transformer:** **`2.23×`** (`629,519 /s`) · **FastTD3/SAC:** **`3,401,170 /s`** (`1.65×–2.96×`).
- **Live Photorealistic Mitsuba 3 (Poly Haven CC0 HDRI + Oak + Linen PBR) + `Qwen/Qwen2.5-VL-7B-Instruct` Evaluation:** Verified **`5/5 (100.0%)` exact material identification** & **`mIoU = 0.8430`** (dark studio cyclorama; `0.5533` open HDRI), **`87.5% (7/8)`** Rigid & Deformable Physics State QA (live V3 soft-body compression `min_J=0.378`, `0` inv tets + draped linen cloth), and **`2/2` closed-loop RGB-D planning physics success** via ChronoLogic live `depth_f32` 3D lifting with zero privileged coordinates (Ep 1 Mug→Coaster `phys_ok=True, vlm_confirm=True, 0.094 m`; Ep 2 Compress Silicone Cube `phys_ok=True, min_J=0.235, 0 inv`).
- **V4.1 P0 Architecture Optimization Wave SHIPPED ([`docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md`](docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md)):** All **`6/6`** audit defects fixed (`D1–D6`, including **D4** Apple9/10 family-tagged `.metallib` & **D5** selective `hypersim_reset_ws_mask_f32` warm-start preservation), **`-34.4%`** humanoid physics VRAM via deferred `S.IA`/`S.acc`, explicit CUDA L2 persistence (`S.qpos`/`d_geom_data`), V3 warp-reduced atomics, and 9-silicon roadmap.

- **V4.2.4 Multi-Free-Body Scenes, Full MuJoCo Contacts, `on_mesh`, Single-Pass ML/AI Compute Core & Pure-ISA Stack (standalone compute core in [`phystools/ChronoLogicEngine`](https://github.com/phystools/ChronoLogicEngine) `v0.1.4`):** Maintained **`113/113` zero-spill CUDA/ROCm/Metal kernels** (`24/24` in `ChronoLogic Engine`, `100%` explicit `GPU_LAUNCH_BOUNDS`, `0 B` spills across CUDA 12.9 `sm_75..sm_120` & AMD `gfx1032..gfx1103`, **`222` Lean 4 proofs**) while adding:
  - **Multi-Free-Body MJCF & Full MuJoCo Contact Semantics (`gpu_physics.gpu` / `metal/gpu_physics.metal` / `model_extractor.py`):** Arbitrary number of free-floating bodies in one scene (e.g., articulated `G1` humanoid + free soccer ball + free crate), dynamic-vs-dynamic narrowphase (`sphere`/`capsule`/`cylinder`/`box`) + exact two-body Delassus SPG coupling (Newton's 3rd Law pre-scatter), real `contype`/`conaffinity` bitmasks, `<contact><pair>`, `<contact><exclude>`, per-geom `friction`, exact MuJoCo 4.1 `solref`/`solimp` bounce laws (`0.0006–0.0447 mm` RMSE, `0.000%–0.006%` peak force error), `sim.get_contacts()` GPU contact-manifold readback, and explicit `on_mesh="warn"|"error"|"bbox"|"ignore"` handling for collision meshes (never silently skipped!).
  - **General-Purpose Training & Kinematics Helpers (`ml_ops.py`, `torch_bridge.py`, `kinematics.py`, `build_rocm.ps1`):** Streaming-parity `eval_linear_scan_sequence()`, fused `foreach_lerp_ema()` & `fp32_loss_outside_autocast()`, stateful `ValidManifoldReachabilityGate` (velocity bound + N-frame relock + $C^1$ hysteresis slew + manifold projection + joint clamp), and in-process Python `hiprtc` `.gpu → .hsaco` Windows ROCm fallback when `clang++.exe` is missing or ACL-restricted.
  - **23 Single-Pass & Linearized ML/AI Kernels (`ChronoMLOps`):** Small-`D <= 128` 8-row/CTA zero-barrier Wave32 fast paths (**`dwconv1d_ln` `2.87×` at `148.4 GB/s`**, **`residual_layernorm` `2.11×` at `211.9 GB/s`**, `residual_rmsnorm` `213.3 GB/s`), `O(1)` `linear_scan_stateful` (`79.6 us`) & 2-pass multi-CTA `O(log T)` `linear_scan` (**`2.57×`** at `T=65,536`, `118.0 GB/s`), native GPU `O(N+K)` `radix_bucket` (**`276.3×`** vs `np.argsort` at `N=1M`, `2.96 Gelem/s`) + `O(log N)` Blelloch `prefix_scan_u32` (`62.8 us`), zero-BLAS `wave32_gemv` (`0.1206 ms`, `139.3 GB/s`), true Gauss-Seidel cross-block HCD (`bit_diff = 0`, `BH_err = 0.0`), fused 1-pass `unpack_bitplane_fwht64_bf16` (**`2.13×`**, `0` BF16 bit diffs), and up to **`13.82×` vs PyTorch** on RTX PRO 6000 Blackwell (`sm_120`).
  - **Exact Linear-Scaling Complexity Upgrades (`0` Quality Loss):** **$O(V^2) \to O(V)$ 27-neighbor spatial-hash GPU cloth self-collision** (`1.603 ms/step` at `64×64` `V=4,225` `B=4`), **$O(V^2) \to O(V)$ exact CPU clearance (`129.9×`, `abs_err = 0.0`)**, **$O(M \cdot K \cdot \Delta^2) \to O(M \cdot K)$ bitmask graph coloring (`3.64×`, exact)**, and **`O(N)` per-loop-interval PTX->RDNA2 VGPR liveness (`80 -> 32` VGPRs, `-60%`, `0 B` spills, `797.25 GFLOPS`)**.
  - **`ChronoVM` v2, CUDA 12.9 SASS/PTX Probing & Lock-Free CUDA/ROCm Drop-In:** **`ChronoVM` v2** LDS-hoisted (`4,096 B` LDS) mega-kernel (**`1.61×` faster** than v1 at `0.0839 ms` GPU; `1.63×` wall on 16-op chains), **`nvidia_sass_probe`** + 5 silicon-tuned PTX 8.x emitters (`0 B` spills across `sm_75..sm_120`, verifying `ATOMS.POPC.INC.32`, `REDG.E.ADD`, `PRMT+LOP3.LUT`, and Blackwell `sm_120` `IADD.64`/`LDCU`), clean-room **`ptx_to_rdna2`** with 2D/3D grids, backward conditional loops, lazy `lgkmcnt`, `sin/cos`, and `dot2.f32.f16`, plus UAF-safe lock-free `chrono_dropin_shim` (`4.25 us/launch`).

---

## Core Architectural Innovations

1. **Branch-Slot Compressed Multi-Free-Body Featherstone ABA (`gpu_physics.gpu` / `metal/gpu_physics.metal`):** Serial kinematic chains stay 100% in thread registers; deferred `S.IA`/`S.acc` allocation materializes only `M.n_br_slots` branch & free-root slots — supporting arbitrary multi-free-body scenes (`n_free_roots >= 1`) while compressing active inertia working set by **up to `19.5×`** and cutting total humanoid physics VRAM by **`34.4%`** with **zero numerical approximation**.
2. **Coalesced Wave32 AoSoA32 State & 16-Float Cache-Line-Aligned Contacts (`64 B/contact`):** Coalesces `S.vel`, `S.xpos`/`S.xquat`, `S.U_aba[15]`, `S.con_f` (packing `pos, depth, normal, mu, b1/g1/etag, lam3, b2/g2, K_eff, B_eff, imp_d`), and warm-start buffers (`ws_key`/`ws_lam`) to Wave32-aligned tiles with `0 bytes` register spills across **all 136 kernels (`sm_75..sm_120` & `gfx1032..gfx1103`)**.
3. **4-Tier Level-Synchronous Register-Resident Delassus SPG Contact Solver:** Solves up to 32 simultaneous frictional contacts per environment inside GPU registers and warp/wave shuffles (`reg5_pack2`, `reg10_blk32`, `reg10`, `reg21`, `reg32`) with Lean-proved `__match_any_sync` concurrent-branch tree elimination, D5 selective masked warm-start preservation, and multi-stream CUDA/HIP Graphs.
4. **Occupancy-Aware Per-Silicon Auto-Tuner (`gpu_runtime.hpp` & `autotune.py`):** Queries SM/CU count, L2 cache size (enabling explicit L2 persistence when `L2 >= 16 MB`), Apple Metal GPU family (`Apple7/9/10`), and unified-memory flags across Blackwell, Hopper, Ada, Ampere, Turing, AMD RDNA2/3/4 + CDNA, Apple M1–M5+, and CPU iGPUs.
5. **Standalone Zero-Copy GPU PPO/DDP + 6-Family Non-PPO Model Zoo:** Drop-in `rsl_rl`-compatible `.pt` checkpoints, Dynamic Scaled FP8 (`fp8_l0bf16`), plus zero-copy PyTorch CUDA views (`chrono/torch_bridge.py`) accelerating ACT, 1-Step Consistency Flow, VLA, WorldModel+MPPI, FastTD3/SAC, and Flash-SDPA Decision Transformers.
6. **ChronoLogic Studio (`chronologic-studio`) & `chronologic-convert`:** Zero-dependency local web GUI + CLI to inspect and convert PhysX USD / Newton / URDF / SDF / MJCF robots, auto-translate training pipelines, convert checkpoints (`.pt ↔ ONNX / TorchScript`), and run live Sim2Sim parity checks against MuJoCo.

---

## Quickstart

### 1. Install & Build Native Backend

```bash
pip install chronologic
# Or clone from source:
git clone https://github.com/phystools/ChronoLogic.git
cd ChronoLogic
pip install -e .
```

> **Backwards-Compatible Namespace:** `import chronologic` (and `chronologic.*`) is the primary first-class package namespace. Legacy `import chrono` (and `chrono-*` CLI commands) remain 100% supported and resolve to the exact same module objects and native handles.

Build the native GPU backend automatically with `chronologic-build --backend auto`, or run your platform's build script directly (zero compile-time CUDA/HIP SDK lock-in — dynamic driver loading at runtime):

| Platform / Silicon | Build Command |
|---|---|
| **Auto-Detect (Any Platform)** | `chronologic-build --backend auto` |
| **Linux NVIDIA CUDA** (`sm_75..sm_120`) | `bash chrono/native/build_cuda.sh` |
| **Linux AMD ROCm** (`RDNA2/3/4`, `CDNA`, APUs) | `bash chrono/native/build_rocm.sh` |
| **Windows AMD ROCm** (`RX 6000/7000`, Ryzen iGPUs) | `powershell -ExecutionPolicy Bypass -File chrono/native/build_rocm.ps1` |
| **macOS Apple Silicon** (`M1–M5+`, Metal 3/4) | `bash chrono/native/build_metal.sh` |

Or try ChronoLogic in 60 seconds with **zero local install** using the **[1-Click Google Colab Quickstart Notebook](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v2_quickstart.ipynb)**!

### 2. Drop-In MuJoCo GPU Physics (5 Lines)

```python
import mujoco, numpy as np
from chronologic import ChronoPhysics, extract_mujoco_model

mj_model = mujoco.MjModel.from_xml_path("your_robot.xml")
sim = ChronoPhysics(extract_mujoco_model(mj_model), B=4096, backend="auto")
sim.set_state(qpos, qvel, ctrl)                 # (B, nq), (B, nv), (B, nu) float32
sim.step(num_steps=1, decimation=5, pg_iters=16)
state = sim.get_state()                         # qpos, qvel, com, ee, act_force, max_pen, ncon
sim.close()
```

### 3. Standalone GPU PPO & ChronoLogic Studio

```python
from chronologic import ChronoPPO

ppo = ChronoPPO(obs_dim=48, act_dim=12, hidden_dims=(256, 256, 128), num_envs=4096, steps_per_env=24)
out = ppo.act(obs)                              # Accepts NumPy arrays OR zero-copy PyTorch GPU tensors
metrics = ppo.update(obs_b, act_b, lp_b, mean_b, std_b, val_b, rew_b, done_b, last_obs)
ppo.save_checkpoint("model_100.pt", iteration=100)
```

Launch **ChronoLogic Studio** or convert assets directly from PhysX USD / Newton / URDF / SDF via `chronologic-convert`:

```bash
chronologic-convert unitree_go2.usda --from physx --out go2_chrono.xml --gen-script train_chrono.py --gpu l4
chronologic-studio --port 8765
# or: python -m chronologic.studio --inspect path/to/robot.xml
```

### 4. Verify & Benchmark

```bash
python tests/audit_kernels.py                                                             # Static 136/136 CUDA/ROCm/Metal ABI, GPU_LAUNCH_BOUNDS, struct lockstep & LF check
python tests/audit_hsaco_spills.py --all                                                  # Static AMDGPU Code Object V5 spill check (441/441 = 0 B spills)
python tests/test_chrono_v2_features.py --gpu --backend auto                              # Live GPU --light/--accurate, ChronoDR, URDF/SDF/USD & Sys-ID
pytest tests/test_chronologic_alias.py tests/test_chrono_v424_mjcf_and_contacts.py tests/test_chrono_v3_soft_cloth.py tests/test_chrono_v4_render_vla.py tests/test_chrono_v41_models_and_opt.py tests/test_v42_ml_ops.py tests/test_chrono_vm.py tests/test_chrono_isa.py tests/test_ptx_to_rdna2.py tests/test_nvidia_isa.py tests/test_dropin_and_queues.py -v
python tests/test_chrono_sdk.py --backend auto                                            # Live GPU MuJoCo parity, PPO & DDP verification
python benchmarks/mujoco_accuracy_table.py                                                # Reproducible step-by-step physics accuracy table vs. MuJoCo 4.1.0
cd proofs/lean4 && lake build                                                             # Build & verify all 237 zero-sorry Lean 4 proofs
python benchmarks/v4_render_and_vla_bench.py --backend auto                               # Batched GPU Render2Sim2Real FPS/GPix benchmark
python benchmarks/v41_model_acceleration_bench.py --backend cuda --batches 64,256         # 6-Family Non-PPO Zero-Copy + BF16 + CUDA Graph bench
python benchmarks/v3_soft_cloth_bench.py --backend auto                                   # Batched GPU soft-body & cloth roofline benchmark
python benchmarks/run_roofline_suite.py --accurate --backend auto                         # Reproducible roofline benchmark (--light or --accurate)
```

> Benchmark your own GPU and submit a 1-line PR to the **[Community GPU Roofline Leaderboard](docs/LEADERBOARD.md)**!

---

## Documentation

Full searchable documentation (Astro Starlight): **[https://phystools.github.io/ChronoLogic/](https://phystools.github.io/ChronoLogic/)**

ChronoLogic ships with tailored documentation for three audiences:

- **[Beginner's Guide & Tutorial (`docs/BEGINNER_GUIDE.md`)](docs/BEGINNER_GUIDE.md)** — Plain-English concepts plus a step-by-step zero-to-sim2sim tutorial (1-click Colab, `make_env`, `--accurate`, `ChronoDR`, and Leaderboard submission).
- **[ChronoLogic V3 Soft Bodies & Cloth (`docs/V3_SOFT_BODY_AND_CLOTH.md`)](docs/V3_SOFT_BODY_AND_CLOTH.md)** — Lean-verified coupled 2×2 SNH soft bodies, ISA-aerodynamic cloth, two-way rigid coupling, PhysX/Newton importers, and verified GPU benchmarks.
- **[ChronoLogic V4 & V4.1 Render2Sim2Real, 6-Family Model Zoo & VLM Eval (`docs/V4_RENDER2SIM2REAL_AND_VLA.md`)](docs/V4_RENDER2SIM2REAL_AND_VLA.md)** — Fast-path PBR GPU raycasting (`2.32M FPS` Blackwell), zero-copy GPU bridge, 6-family Non-PPO Model Zoo (`ACT`, `1-Step Consistency Flow`, `VLA`, `WorldModel+MPPI`, `FastTD3/SAC`, `DecisionTransformer`), and live `Qwen2.5-VL-7B` Mitsuba 3 evaluation.
- **[Architecture Audit & 9-Silicon Optimization Roadmap (`docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md`)](docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md)** — Primary-source audit of all `136` zero-spill kernels across `sm_75..sm_120` & `gfx1032..1103`, V4.1 P0 + V4.2.4 multi-free-body, full MuJoCo contacts, pure-compute, CUDA 12.9 SASS & linear-scaling waves shipped, and P1/P2 roadmap for all 9 silicon families.
- **[Community GPU Leaderboard (`docs/LEADERBOARD.md`)](docs/LEADERBOARD.md)** — Multi-vendor silicon throughput table and 3-command PR submission instructions.
- **[Advanced Engineering & Porting Guide (`docs/ADVANCED_GUIDE.md`)](docs/ADVANCED_GUIDE.md)** — Compression layouts, per-GPU microarchitecture matrix, environment variables, and step-by-step migration from MuJoCo, `rsl_rl`, `mjlab`, and Isaac Lab.
- **[AI Agent Reference (`docs/AGENT_GUIDE.md`)](docs/AGENT_GUIDE.md)** & **[`AGENTS.md`](AGENTS.md)** — Concise C-ABI, Python SDK signatures, and mandatory cross-backend lockstep invariants for AI coding assistants.

---

## Multi-Vendor Hardware Matrix

| Silicon Family | Backend | Key Optimizations |
|---|---|---|
| **NVIDIA B100/B200/B300, RTX PRO 6000, RTX 5090** | CUDA (`sm_100/103/120`) | `128 MB` L2 persistence, `2.32M FPS` Render2Sim2Real, 6/6 CUDA-Graphed Non-PPO Zoo, Dynamic Scaled FP8 |
| **NVIDIA H100, RTX 4090, L4** | CUDA (`sm_89/90`) | Native FP8 / BF16 Tensor Cores, `48–96 MB` L2 persistence, `32`-reg Render post/aabb, 0-spill ABA/PPO |
| **NVIDIA A100, Tesla T4** | CUDA (`sm_75/80`) | BF16/FP16 Tensor Cores, `+22%` V4.1 mesh render, `270×` Zero-Copy RGB-D, `152.8×` VLA, 0-spill `136/136` *(PTX 8.x ready)* |
| **AMD RX 6800S / RDNA2 / RDNA3 / RDNA4 / CDNA** | ROCm (`gfx1032..gfx1200`, `gfx942`, `gfx950`) | `136/136` (`441/441` HSACOs `0 B` spill), `ChronoBLAS`, `O(L log L)` PTX->RDNA2 compiler, lock-free `cu*`/`cuda*`/`cuGraph*` shim, dynamic `amdhip64_6.dll` / `libamdhip64.so` |
| **Apple Silicon M1–M5+** | Metal 3/4 (`Apple7..Apple10+`) | `136/136` MSL lockstep, family-tagged `apple7/9/10` `.metallib` (D4), `MTLMathModeSafe`, UMA zero-copy |
| **CPU Integrated GPUs (Ryzen 680M/780M/890M, Apple UMA)** | ROCm / Metal / CUDA (`CHRONO_IGPU_MODE=1`) | Deferred `S.IA`/`S.acc` (`-34.4%` VRAM), `256 MiB` total footprint, 1-Step Consistency Flow edge rollout |

---

## License

Copyright (c) 2026 **phystools**.

ChronoLogic is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). See [`LICENSE`](LICENSE) for the full verbatim license text.
