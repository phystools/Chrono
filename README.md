```text
 _________
|_________|
 \:::::::/     C H R O N O
  \:::::/      Hardware-Roofline Multi-Vendor GPU
   \:::/       Physics Simulator & Embodied-AI SDK
    ):(
   / . \       CUDA (sm_75..sm_120) · ROCm · Metal 3/4 · iGPUs
  / .:. \      MuJoCo 4.1 MJCF Compatible · MITNC-1.0
 /:::::::\
|_________|
```

# Chrono

**Hardware-Roofline Multi-Vendor GPU Rigid, Soft-Body, Cloth & Render2Sim2Real Physics Simulator & Model-Agnostic Embodied-AI SDK**

[![Open In Colab: Isaac Lab & Blackwell Showcase](https://img.shields.io/badge/Colab-Isaac%20Lab%20%26%20Blackwell%20Showcase-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_isaac_lab_benchmark_showcase.ipynb)
[![Open In Colab: ChronoEngine Bare-Metal ML](https://img.shields.io/badge/Colab-ChronoEngine%20Bare--Metal%20ML-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_engine_baremetal_ml_showcase.ipynb)
[![Open In Colab: RL Speedrun](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_v2_quickstart.ipynb)
[![Open In Colab: V4.1 Non-PPO Fast Training](https://img.shields.io/badge/Colab-V4.1%20Non--PPO%20Fast%20Training-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_v4_non_ppo_fast_training.ipynb)
[![Open In Colab: Soft Body & VLM Eval](https://img.shields.io/badge/Colab-V4.1%20Soft%20Body%20%26%20VLM%20Eval-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_v4_softbody_and_vlm_eval.ipynb)
[![Docs: Starlight](https://img.shields.io/badge/Docs-phystools.github.io%2FChrono-4f46e5.svg)](https://phystools.github.io/Chrono/)
[![Compute Engine: phystools/ChronoEngine](https://img.shields.io/badge/Compute%20Engine-phystools%2FChronoEngine-f59e0b.svg)](https://github.com/phystools/ChronoEngine)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Backends: CUDA | ROCm | Metal](https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20Apple%20Metal-10b981.svg)](#multi-vendor-hardware-matrix)
[![Lean 4 Proofs: 213 Verified](https://img.shields.io/badge/Lean%204%20Proofs-213%20Verified%20(0%20sorry)-6366f1.svg)](proofs/lean4/)
[![Formats: MJCF | PhysX USD | Newton | URDF | SDF](https://img.shields.io/badge/Formats-MJCF%20%7C%20PhysX%20USD%20%7C%20Newton%20%7C%20URDF%20%7C%20SDF-0ea5e9.svg)](#dual-fidelity-physics-domain-randomization--lean-4-proofs-v20)

**Chrono** (`v4.2.3`) is a zero-dependency, single-source GPU rigid-body, soft-body, cloth, and headless Render2Sim2Real physics engine + standalone PPO/DDP & zero-copy 6-family Non-PPO embodied-AI SDK designed from first principles around modern GPU memory hierarchies (L2 residency, Wave32/Warp coalescing, register-resident contact solvers, and lossless kinematic state compression). It runs **drop-in MuJoCo MJCF, PhysX USD, and Newton/Warp models** across **NVIDIA CUDA (`sm_75..sm_120`)**, **AMD ROCm (`RDNA2/3/4`, `CDNA`, and AMD iGPUs)**, and **Apple Silicon Metal 3/4 (`M1–M5+`)** — scaling from **256 MiB CPU integrated GPUs** to **multi-node H100/Blackwell clusters**.

> **Looking for the standalone bare-metal GPU compute engine without the physics simulator?** See our companion repo **[`phystools/ChronoEngine`](https://github.com/phystools/ChronoEngine)** — the pure general-purpose zero-copy ML/AI compute core (`ChronoMLOps` with exact $O(T)$ `linear_scan`, `ChronoVM` persistent mega-kernel, `Chrono-ASM` 6-kernel RDNA2 binary encoder & clean-room NVIDIA PTX -> RDNA2 Wave32 compiler, pure-compute CUDA Driver/Runtime/Graphs/HIP drop-in shim, and zero-dependency C++ ELF64 `.hsaco` KFD loader).

> **Headline Verified Results (V1–V4.1 Hardware Roofline, Render2Sim2Real & 6-Family Non-PPO Acceleration):**
> - **`46.48M` env-steps/s (`232.41M` physics substeps/s)** on a 13-body / 18-DoF quadruped (`1× NVIDIA RTX PRO 6000 Blackwell sm_120`, `B=32,768`, `--light`; **`43.46M` env-steps/s** in `--accurate` mode = **`93.5%` retention**).
> - **`2,322,559 FPS` (`9.51 GPix/s`)** V4.1 headless GPU Render2Sim2Real rigid raycasting (`64×64, C=2, B=512`), **`1,350,315 FPS` (`5.53 GPix/s`, `3.58×` vs V4.0 A100)** `+512`-tri deformable mesh, and **`607,250 FPS` (`9.95 GPix/s`)** at `128×128` on `1× RTX PRO 6000 Blackwell` (`+22.0%` same-silicon A100 deformable mesh speedup).
> - **Up to `321.9×` Zero-Copy GPU RGB-D & `6/6` CUDA-Graphed Non-PPO Model Zoo (`v4.1`):** **VLA `97.8×` (`220K/s`, A100 `152.8×`)**, **ACT `88.5×` (`195K/s`, A100 `136.6×`)**, **1-Step Consistency Flow `21.6×` (`1.55M/s`, A100 `45.6×`)**, **WorldModel+MPPI `4.08×–15.65×`**, **Decision Transformer `2.23×` (`630K/s`)**, **FastTD3/SAC `3.40M/s`** — plus live **`Qwen/Qwen2.5-VL-7B-Instruct`** photorealistic Mitsuba 3 evaluation (`mIoU 0.8430`, `100%` materials, `87.5%` Physics QA, `2/2` closed-loop RGB-D success).
> - **`14.29M` env-steps/s (`71.43M` physics substeps/s)** on a 13-body / 18-DoF quadruped (`1× NVIDIA L4`, `B=16,384`, **`13.45M`** in `--accurate` = `94.1%` retention) and **`1.46M` env-steps/s** on a 78-body humanoid (`k_aba` sustains **`~368 GB/s` = `123%` of L4 GDDR6 peak**).
> - **26.9× faster raw physics** on a 78-body / 79-DoF humanoid (`414,802` vs. `15,429` env-steps/s on `70W` Tesla T4) and **97.8×–101.5× faster end-to-end RL** on `1× H100` (`2.80M` BF16 / `2.91M` FP8), scaling to **`10.94M` env-steps/s (`382×`, 100M steps in `9.1 s`)** on `4× H100` DDP.
> - **113/113 Zero-Spill Multi-Vendor Kernels & 213 Lean 4 Proofs (`v4.2.3` / `ChronoEngine v0.1.3`):** `0 B` spills across all 7 NVIDIA CUDA 12.9 targets (`sm_75..sm_120`) & AMD `gfx1032..gfx1103` with 100% explicit `GPU_LAUNCH_BOUNDS`; **24 bare-metal ML/VM compute kernels** featuring small-`D <= 128` 8-row/CTA zero-barrier Wave32 fast paths (**`dwconv1d_ln` `2.87×`**, **`residual_layernorm` `2.11×` at `211.9 GB/s`**), `O(1)` `linear_scan_stateful` (`79.6 us`) & 2-pass multi-CTA `O(log T)` `linear_scan` (**`2.57×`** at `T=65,536`), native GPU `O(N+K)` `radix_bucket` (**`276.3×`** vs `np.argsort` at `N=1M`, `2.96 Gelem/s`) + `O(log N)` Blelloch `prefix_scan_u32`, zero-BLAS `wave32_gemv` (`0.1206 ms`, `139.3 GB/s`), **`ChronoVM` v2** LDS-hoisted mega-kernel (**`1.61×`** over v1), CUDA 12.9 **`nvidia_sass_probe`** + 5 silicon-tuned PTX 8.x emitters, clean-room **`ptx_to_rdna2`** `O(N)` loop-interval liveness (**`-60%` VGPRs `80 -> 32`**, `797.25 GFLOPS`), and lock-free UAF-safe `ChronoDropInShim` (`4.25 us/launch`).

---

## Performance & Hardware Roofline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart9_chrono_v2_roofline_progression_dark.png">
  <img alt="Chrono v2.0.0 Hardware-Roofline Optimization Sprint on NVIDIA L4" src="docs/figures/chart9_chrono_v2_roofline_progression.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart7_chrono_vs_mujoco_warp_dark.png">
  <img alt="Chrono v1.0 vs. MuJoCo-Warp 4.1.0" src="docs/figures/chart7_chrono_vs_mujoco_warp.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart6_chrono_roofline_analysis_dark.png">
  <img alt="Chrono Hardware Roofline &amp; Microarchitectural Ablations" src="docs/figures/chart6_chrono_roofline_analysis.png">
</picture>

### Raw Physics Benchmarks (`decimation=5`, `dt=0.004 s`, CUDA Graphs Enabled on Both)

| Robot Model | Hardware | Batch `B` | `mujoco-warp 4.1.0` (Graph ON) | **Chrono** | **Speedup** | Substeps/s |
|---|---|---:|---:|---:|---:|---:|
| **13-Body / 18-DoF Quadruped** (`--light` / `--accurate`) | `1× RTX PRO 6000` (Blackwell) | `32,768` | *(v2.0/v2.1 Blackwell)* | **`46,481,150`** (`43.46M` acc.) | **`3.25×`** *(vs L4)* | **`232.41M / s`** |
| **13-Body / 18-DoF Quadruped** (`--light` / `--accurate`) | `1× NVIDIA L4` (72W) | `16,384` | *(v2.0.0 Roofline)* | **`14,285,304`** (`13.45M` acc.) | **`2.05×`** *(vs v2.0-dev)* | **`71.43M / s`** |
| **78-Body / 83-DoF Humanoid** (`--light` / `--accurate`) | `1× NVIDIA L4` (72W) | `8,192` | *(v2.0.0 Roofline)* | **`1,456,014`** (`1.32M` acc.) | **`+15.5%`** *(vs v2.0-dev)* | **`7.28M / s`** |
| **78-Body / 79-DoF Humanoid + Dual Hands** (21 contacts/env) | `1× Tesla T4` (70W) | `4,096` / `8,192` | `15,429` *(peak @ B=2048)* | **`414,802`** | **`26.9×`** | **`2.07M / s`** |
| **13-Body / 18-DoF Quadruped** (4 contacts/env) | `1× Tesla T4` (70W) | `8,192` | `550,717` | **`2,471,780`** | **`4.49×`** | **`12.36M / s`** |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× H100 80GB` | `4,096` / `65,536` | `82,114` *(89.7K @ B=8K)* | **`807,996`** *(4.81M @ B=64K)* | **`9.84×`** *(53.6× peak)* | **`24.05M / s`** |

### End-to-End RL Training Benchmarks (`T=24`, 5 Epochs × 4 Minibatches, `[512, 256, 128]` Policy)

| Stack | Silicon | Batch `B` | Throughput (`env-steps/s`) | Speedup vs. `1× H100` `mujoco-warp` | Time for `100M` Steps |
|---|---|---:|---:|---:|---:|
| Standard MuJoCo 4.1 CPU (C++ 16t) | Ryzen 9 6900HS | `64` | `4,853` | `0.17×` | `5.7 hr` |
| Standard `mujoco-warp 4.1.0 + rsl_rl` | `1× H100 80GB` | `4,096` | `28,627` | `1.0×` (Base) | `58.2 min` |
| **Chrono** (Laptop ROCm, 80W) | `1× AMD RX 6800S` | `4,096` | **`201,553`** | **`7.0×`** | `8.3 min` |
| **Chrono** (Colab CUDA, 70W, `RELU_BIAS`) | `1× Tesla T4` | `8,192` | **`252,452`** *(ppo `15.7 TF/s`)* | **`8.8×`** | `6.6 min` |
| **Chrono** (Default BF16) | `1× H100 80GB` | `65,536` | **`2,799,436`** | **`97.8×`** | **`35.7 s`** |
| **Chrono** (Native FP8) | `1× H100 80GB` | `65,536` | **`2,905,617`** | **`101.5×`** | **`34.4 s`** |
| **Chrono DDP** (Native FP8) | `4× H100 80GB` | `262,144` | **`10,935,090`** | **`382.0×`** | **`9.1 s`** |

---

## Dual-Fidelity Physics, Domain Randomization & Lean 4 Proofs (v2.0)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart8_chrono_v2_light_vs_accurate_dark.png">
  <img alt="Chrono v2.0 --light vs --accurate Throughput & Verified Physics Fidelity" src="docs/figures/chart8_chrono_v2_light_vs_accurate.png">
</picture>

- **`--light` vs. `--accurate` Modes (`chrono/physics_config.py`):** Toggle between maximum roofline speed (`--light`) and ultra-realistic real-world physics (`--accurate`) at **91–96% of `--light` throughput** (`0 bytes` register spills across **all 113 kernels** on `sm_75..sm_120` & `gfx1032`):
  - **Contacts & Friction:** Smooth $C^1$ Stribeck static-to-kinetic stick-slip friction, non-adhesive Hunt–Crossley viscoelastic damping, and discrete-time contractive 3D torsional spin + rolling resistance contact couples.
  - **Electromechanical Motors:** Back-EMF torque–speed ceiling ($\omega_{\max}$), thermal derating ($s_T \in [0, 1]$), gearbox backlash deadzone, and smooth Coulomb + viscous joint friction.
  - **ISA Atmosphere & Aerodynamics:** Defaults to **sea-level ground (`elevation = 0 m`, `ρ = 1.225 kg/m³`, zero wind `[0, 0, 0] m/s`)**; configurable elevation and 3D wind fields (`--elevation`, `--wind`).
- **Built-In GPU-Native Domain Randomization (`ChronoDR`):** Zero-recompilation per-env GPU randomization of mass, friction, stiffness, PD gains, motor strength, gravity, air density, Ornstein–Uhlenbeck wind gusts, encoder offsets, control latency ring buffers, and sensor noise with curriculum strength ramping (`0.0 → 1.0`).
- **1-Line Multi-Simulator Importers (`chrono/importers.py` & `chrono-convert`):** Convert existing scenes and live models from **NVIDIA PhysX / Isaac Sim / Isaac Lab USD**, **Newton / NVIDIA Warp**, **MuJoCo-Warp / MJX**, **Brax**, **PyBullet URDF**, and **Gazebo SDF** directly into Chrono with zero hard dependency on Omniverse/Warp/Brax (`from_physx_usd`, `from_newton`, `convert_from`, or `chrono-convert`).
- **Machine-Checked Lean 4 Formal Proofs ([`proofs/lean4/`](proofs/lean4/)):** **`213` verified theorems (`0 sorry`, `0 admit`, zero external dependencies)** (CI-gated via `lake build`) verifying rigid contact cones, Stribeck, Hunt–Crossley, Delassus SPD, ISA air, motors, `bv_decide` packing, concurrent-branch tree elimination, **V3 Stable Neo-Hookean hyperelasticity, XPBD convergence, cloth & two-way momentum conservation**, and **V4 optical raycasting, PBR/Reinhard tone mapping & convex VLA/Diffusion temporal-ensembling bounds**.

---

## Chrono V3: Lean-Verified GPU Soft Bodies & Cloth ([Guide & Benchmarks](docs/V3_SOFT_BODY_AND_CLOTH.md))

![Chrono V3 Live GPU Soft-Body & Cloth Complexity / Contact Stress Filmstrip](docs/figures/v3_soft_body_stress_filmstrip.png)

- **Matrix-Free Batched GPU Soft Bodies (`ChronoSoftBodyGPU`) & Cloth (`ChronoClothGPU`):** Single-source CUDA / ROCm / Apple Metal kernels (`0 bytes` register spills across `sm_75..sm_120` & `gfx1032`) with CUDA/HIP Graph capture, **interleaved per-iteration XPBD contact projection**, **V4.1 warp-reduced two-way rigid atomics**, and **`0.0057 mm–0.0296 mm` live GPU vs. FP64 CPU golden-oracle parity**:
  - **Coupled 2×2 Stable Neo-Hookean XPBD** (`1.64e-8 m` zero rest drift, **`0/8,640` residual inverted tets & `99.4%` volume retained** on 64 rigid obstacles): **`21.82M` tet-steps/s (`10.34M` vert-steps/s, `162K` env-steps/s)** at `B=2,048` on `1× Tesla T4` (70W).
  - **ISA-Aerodynamic Isometric Dihedral Cloth** (1-ring CSR self-collision, `17.66%` peak edge strain on 9-peg drape): **`25.90M` tri-steps/s (`15.67M` vert-steps/s, `129K` env-steps/s)** at `B=512` on `1× Tesla T4`.
  - **Two-Way Rigid-Deformable Coupling & Importers:** Analytical sphere/box/capsule primitives conserving exact linear & angular momentum (`|Δp|/|p₀| = 4.9×10⁻⁵` on GPU) + `from_physx_deformable_usd()` & `from_newton_soft_body()`.
- **V2.1 Many-Contact Tier & Overflow Hardening:** O(1) lazy-rescan `HsConAcc` fast-reject + zero-atomic `reg21`/`reg32` Delassus SPG sustain **`4.18M → 367K` env-steps/s** across `4..44→32 (overflow)` contacts/env at `B=32,768` on Tesla T4.

---

## Chrono V4 & V4.1: Headless PBR Render2Sim2Real, 6-Family Non-PPO Model Zoo, Photorealistic `Qwen2.5-VL` Eval & P0 Optimization Wave ([Guide](docs/V4_RENDER2SIM2REAL_AND_VLA.md) · [Architecture Audit](docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md))

![Chrono V4.1 Photorealistic Mitsuba 3 + Live Qwen2.5-VL-7B-Instruct Evaluation Filmstrip](docs/figures/v41_photorealistic_vlm_filmstrip.png)

![Chrono V4.1 GPU Render2Sim2Real Speedup & 6-Family Non-PPO Model Acceleration](docs/figures/v41_model_acceleration_bench.png)

- **V4.1 Fast-Path Headless GPU Render2Sim2Real (`ChronoRendererGPU`, `gpu_render.gpu` / `metal/gpu_render.metal`):** Runs in exact 3-way CUDA/ROCm/Metal ABI lockstep (`113/113` total Chrono kernels, `0 bytes` register spills across `sm_75..sm_120` & `gfx1032`), featuring cooperative `chrono_render_mesh_aabb_f32` (`mesh_f32` SMEM **`3,072 → 0 B`**, VGPR **`35 → 27`**), **`5,120 B` SMEM geom cache** (`<=64` geoms), 2D `(16, 8)` tiled launches, **Cook-Torrance GGX PBR + 4 procedural materials** (`wood`, `marble`, `brushed_metal`, `fabric`), **ACES Filmic (`enable_post=2`)**, cached CUDA/HIP Graph capture, and non-blocking GPU-event V3 deformable mesh sync:
- **1-Click Google Colab Showcases:** [Isaac Lab & Blackwell Roofline Showcase](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_isaac_lab_benchmark_showcase.ipynb) · [ChronoEngine Bare-Metal ML, VM & ISA Showcase](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_engine_baremetal_ml_showcase.ipynb) · [V4.1 Non-PPO Fast Training & Render2Sim2Real](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_v4_non_ppo_fast_training.ipynb) · [V4.1 Soft Bodies, Cloth & Photorealistic VLM Eval](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_v4_softbody_and_vlm_eval.ipynb) · [RL Locomotion Speedrun + MuJoCo 4.1 Video](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_v2_quickstart.ipynb)
  - **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB):** **`2,322,559 FPS` (`9.51 GPix/s`)** rigid (`64×64, C=2, B=512`), **`1,350,315 FPS` (`5.53 GPix/s`, `3.58×` vs V4.0 A100)** `+512`-tri deformable mesh (`B=1,024`), and **`607,250 FPS` (`9.95 GPix/s`)** at `128×128`.
  - **Same-Silicon NVIDIA A100 V4.0 → V4.1 Speedup (`rigid+mesh512`):** **`+22.0%`** (`332K → 405K FPS`, `64×64 C=1`), **`+17.6%`** (`377K → 443K FPS`, `64×64 C=2`), **`+11.8%`** (`118K → 132K FPS`, `128×128 C=2`); bit-exact `0.000000 m` depth MAE vs. FP64 CPU reference.
- **Zero-Copy GPU Bridge (`chrono/torch_bridge.py`) & 6-Family Non-PPO Model Zoo (`chrono/model_zoo.py`, `chrono/policies.py`):** Zero hard `torch` import at module top; exposes `__cuda_array_interface__` zero-copy CUDA views (`renderer.torch_views()`, `hsim_get_device_ptrs()`), fused GPU RGB-D preprocessing (**`321.9×`** @ `B=64` / **`170.5×`** @ `B=256` on Blackwell; **`270.0×`** on A100), 100% VRAM `ChronoGPUReplayBuffer`, and `CompiledPolicyAccelerator` (BF16 AMP + CUDA Graphs) achieving **6/6 CUDA Graphs captured on Blackwell**:
  - **VLA:** **`97.8×`** (`220,067 /s`, A100 `152.8×`) · **ACT (CVAE Transformer):** **`88.5×`** (`194,709 /s`, A100 `136.6×`) · **1-Step Shortcut Consistency Flow:** **`21.6×`** vs RF-10 (**`1,554,818 /s`**, A100 **`45.6×`**) · **Latent World Model + GPU-MPPI:** **`4.08×–15.65×`** · **Flash-SDPA Decision Transformer:** **`2.23×`** (`629,519 /s`) · **FastTD3/SAC:** **`3,401,170 /s`** (`1.65×–2.96×`).
- **Live Photorealistic Mitsuba 3 (Poly Haven CC0 HDRI + Oak + Linen PBR) + `Qwen/Qwen2.5-VL-7B-Instruct` Evaluation:** Verified **`5/5 (100.0%)` exact material identification** & **`mIoU = 0.8430`** (dark studio cyclorama; `0.5533` open HDRI), **`87.5% (7/8)`** Rigid & Deformable Physics State QA (live V3 soft-body compression `min_J=0.378`, `0` inv tets + draped linen cloth), and **`2/2` closed-loop RGB-D planning physics success** via Chrono live `depth_f32` 3D lifting with zero privileged coordinates (Ep 1 Mug→Coaster `phys_ok=True, vlm_confirm=True, 0.094 m`; Ep 2 Compress Silicone Cube `phys_ok=True, min_J=0.235, 0 inv`).
- **V4.1 P0 Architecture Optimization Wave SHIPPED ([`docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md`](docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md)):** All **`6/6`** audit defects fixed (`D1–D6`, including **D4** Apple9/10 family-tagged `.metallib` & **D5** selective `hypersim_reset_ws_mask_f32` warm-start preservation), **`-34.4%`** humanoid physics VRAM via deferred `S.IA`/`S.acc`, explicit CUDA L2 persistence (`S.qpos`/`d_geom_data`), V3 warp-reduced atomics, and 9-silicon roadmap.

- **V4.2.3 Single-Pass Zero-Copy ML/AI Compute Core, O(1)/O(log T)/O(N+K) Linearizations, `ChronoVM` v2 & Pure-ISA Stack (standalone in [`phystools/ChronoEngine`](https://github.com/phystools/ChronoEngine) `v0.1.3`):** Expands Chrono to **`113/113` zero-spill CUDA/ROCm/Metal kernels** (`24/24` in `ChronoEngine`, `100%` explicit `GPU_LAUNCH_BOUNDS`, `0 B` spills across CUDA 12.9 `sm_75..sm_120` & AMD `gfx1032..gfx1103`) with:
  - **23 Single-Pass & Linearized ML/AI Kernels (`ChronoMLOps`):** Small-`D <= 128` 8-row/CTA zero-barrier Wave32 fast paths (**`dwconv1d_ln` `2.87×` at `148.4 GB/s`**, **`residual_layernorm` `2.11×` at `211.9 GB/s`**, `residual_rmsnorm` `213.3 GB/s`), `O(1)` `linear_scan_stateful` (`79.6 us`) & 2-pass multi-CTA `O(log T)` `linear_scan` (**`2.57×`** at `T=65,536`, `118.0 GB/s`), native GPU `O(N+K)` `radix_bucket` (**`276.3×`** vs `np.argsort` at `N=1M`, `2.96 Gelem/s`) + `O(log N)` Blelloch `prefix_scan_u32` (`62.8 us`), zero-BLAS `wave32_gemv` (`0.1206 ms`, `139.3 GB/s`), true Gauss-Seidel cross-block HCD (`bit_diff = 0`, `BH_err = 0.0`), fused 1-pass `unpack_bitplane_fwht64_bf16` (**`2.13×`**, `0` BF16 bit diffs), and up to **`13.82×` vs PyTorch** on RTX PRO 6000 Blackwell (`sm_120`).
  - **Exact Linear-Scaling Complexity Upgrades (`0` Quality Loss):** **$O(V^2) \to O(V)$ 27-neighbor spatial-hash GPU cloth self-collision** (`1.603 ms/step` at `64×64` `V=4,225` `B=4`), **$O(V^2) \to O(V)$ exact CPU clearance (`129.9×`, `abs_err = 0.0`)**, **$O(M \cdot K \cdot \Delta^2) \to O(M \cdot K)$ bitmask graph coloring (`3.64×`, exact)**, and **`O(N)` per-loop-interval PTX->RDNA2 VGPR liveness (`80 -> 32` VGPRs, `-60%`, `0 B` spills, `797.25 GFLOPS`)**.
  - **`ChronoVM` v2, CUDA 12.9 SASS/PTX Probing & Lock-Free CUDA/ROCm Drop-In:** **`ChronoVM` v2** LDS-hoisted (`4,096 B` LDS) mega-kernel (**`1.61×` faster** than v1 at `0.0839 ms` GPU; `1.63×` wall on 16-op chains), **`nvidia_sass_probe`** + 5 silicon-tuned PTX 8.x emitters (`0 B` spills across `sm_75..sm_120`, verifying `ATOMS.POPC.INC.32`, `REDG.E.ADD`, `PRMT+LOP3.LUT`, and Blackwell `sm_120` `IADD.64`/`LDCU`), clean-room **`ptx_to_rdna2`** with 2D/3D grids, backward conditional loops, lazy `lgkmcnt`, `sin/cos`, and `dot2.f32.f16`, plus UAF-safe lock-free `chrono_dropin_shim` (`4.25 us/launch`).

---

## Core Architectural Innovations

1. **Branch-Slot Compressed Featherstone ABA (`gpu_physics.gpu` / `metal/gpu_physics.metal`):** Serial kinematic chains stay 100% in thread registers; deferred `S.IA`/`S.acc` allocation materializes only `M.n_br_slots` branch slots — compressing active inertia working set by **up to `19.5×`** and cutting total humanoid physics VRAM by **`34.4%`** with **zero numerical approximation**.
2. **Coalesced Wave32 AoSoA32 State & 12-Float Packed Contacts (`48 B/contact`):** Coalesces `S.vel`, `S.xpos`/`S.xquat`, `S.U_aba[15]`, `S.con_f`, and warm-start buffers (`ws_key`/`ws_lam`) to Wave32-aligned tiles with `0 bytes` register spills across **all 113 kernels (`sm_75..sm_120` & `gfx1032`)**.
3. **4-Tier Level-Synchronous Register-Resident Delassus SPG Contact Solver:** Solves up to 32 simultaneous frictional contacts per environment inside GPU registers and warp/wave shuffles (`reg5_pack2`, `reg10_blk32`, `reg10`, `reg21`, `reg32`) with Lean-proved `__match_any_sync` concurrent-branch tree elimination, D5 selective masked warm-start preservation, and multi-stream CUDA/HIP Graphs.
4. **Occupancy-Aware Per-Silicon Auto-Tuner (`gpu_runtime.hpp` & `autotune.py`):** Queries SM/CU count, L2 cache size (enabling explicit L2 persistence when `L2 >= 16 MB`), Apple Metal GPU family (`Apple7/9/10`), and unified-memory flags across Blackwell, Hopper, Ada, Ampere, Turing, AMD RDNA2/3/4 + CDNA, Apple M1–M5+, and CPU iGPUs.
5. **Standalone Zero-Copy GPU PPO/DDP + 6-Family Non-PPO Model Zoo:** Drop-in `rsl_rl`-compatible `.pt` checkpoints, Dynamic Scaled FP8 (`fp8_l0bf16`), plus zero-copy PyTorch CUDA views (`chrono/torch_bridge.py`) accelerating ACT, 1-Step Consistency Flow, VLA, WorldModel+MPPI, FastTD3/SAC, and Flash-SDPA Decision Transformers.
6. **Chrono Studio (`chrono-studio`) & `chrono-convert`:** Zero-dependency local web GUI + CLI to inspect and convert PhysX USD / Newton / URDF / SDF / MJCF robots, auto-translate training pipelines, convert checkpoints (`.pt ↔ ONNX / TorchScript`), and run live Sim2Sim parity checks against MuJoCo.

---

## Quickstart

### 1. Clone & Build Native Backend

```bash
git clone https://github.com/phystools/Chrono.git
cd Chrono
pip install -e .
```

Build the native GPU backend automatically with `chrono-build --backend auto`, or run your platform's build script directly (zero compile-time CUDA/HIP SDK lock-in — dynamic driver loading at runtime):

| Platform / Silicon | Build Command |
|---|---|
| **Auto-Detect (Any Platform)** | `chrono-build --backend auto` |
| **Linux NVIDIA CUDA** (`sm_75..sm_120`) | `bash chrono/native/build_cuda.sh` |
| **Linux AMD ROCm** (`RDNA2/3/4`, `CDNA`, APUs) | `bash chrono/native/build_rocm.sh` |
| **Windows AMD ROCm** (`RX 6000/7000`, Ryzen iGPUs) | `powershell -ExecutionPolicy Bypass -File chrono/native/build_rocm.ps1` |
| **macOS Apple Silicon** (`M1–M5+`, Metal 3/4) | `bash chrono/native/build_metal.sh` |

Or try Chrono in 60 seconds with **zero local install** using the **[1-Click Google Colab Quickstart Notebook](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_v2_quickstart.ipynb)**!

### 2. Drop-In MuJoCo GPU Physics (5 Lines)

```python
import mujoco, numpy as np
from chrono import ChronoPhysics, extract_mujoco_model

mj_model = mujoco.MjModel.from_xml_path("your_robot.xml")
sim = ChronoPhysics(extract_mujoco_model(mj_model), B=4096, backend="auto")
sim.set_state(qpos, qvel, ctrl)                 # (B, nq), (B, nv), (B, nu) float32
sim.step(num_steps=1, decimation=5, pg_iters=16)
state = sim.get_state()                         # qpos, qvel, com, ee, act_force, max_pen, ncon
sim.close()
```

### 3. Standalone GPU PPO & Chrono Studio

```python
from chrono import ChronoPPO

ppo = ChronoPPO(obs_dim=48, act_dim=12, hidden_dims=(256, 256, 128), num_envs=4096, steps_per_env=24)
out = ppo.act(obs)                              # Accepts NumPy arrays OR zero-copy PyTorch GPU tensors
metrics = ppo.update(obs_b, act_b, lp_b, mean_b, std_b, val_b, rew_b, done_b, last_obs)
ppo.save_checkpoint("model_100.pt", iteration=100)
```

Launch **Chrono Studio** or convert assets directly from PhysX USD / Newton / URDF / SDF via `chrono-convert`:

```bash
chrono-convert unitree_go2.usda --from physx --out go2_chrono.xml --gen-script train_chrono.py --gpu l4
chrono-studio --port 8765
# or: python -m chrono.studio --inspect path/to/robot.xml
```

### 4. Verify & Benchmark

```bash
python tests/audit_kernels.py                                                             # Static 113/113 CUDA/ROCm/Metal ABI, GPU_LAUNCH_BOUNDS, struct lockstep & LF check
python tests/audit_hsaco_spills.py                                                        # Static AMDGPU Code Object V5 spill check (113/113 = 0 B spills)
python tests/test_chrono_v2_features.py --gpu --backend auto                              # Live GPU --light/--accurate, ChronoDR, URDF/SDF/USD & Sys-ID
pytest tests/test_chrono_v3_soft_cloth.py tests/test_chrono_v4_render_vla.py tests/test_chrono_v41_models_and_opt.py tests/test_v42_ml_ops.py tests/test_chrono_vm.py tests/test_chrono_isa.py tests/test_ptx_to_rdna2.py tests/test_nvidia_isa.py tests/test_dropin_and_queues.py -v  # 113/113 GPU tests
python tests/test_chrono_sdk.py --backend auto                                            # Live GPU MuJoCo parity, PPO & DDP verification
cd proofs/lean4 && lake build                                                             # Build & verify all 213 zero-sorry Lean 4 proofs
python benchmarks/v4_render_and_vla_bench.py --backend auto                               # Batched GPU Render2Sim2Real FPS/GPix benchmark
python benchmarks/v41_model_acceleration_bench.py --backend cuda --batches 64,256         # 6-Family Non-PPO Zero-Copy + BF16 + CUDA Graph bench
python benchmarks/v3_soft_cloth_bench.py --backend auto                                   # Batched GPU soft-body & cloth roofline benchmark
python benchmarks/run_roofline_suite.py --accurate --backend auto                         # Reproducible roofline benchmark (--light or --accurate)
```

> Benchmark your own GPU and submit a 1-line PR to the **[Community GPU Roofline Leaderboard](docs/LEADERBOARD.md)**!

---

## Documentation

Full searchable documentation (Astro Starlight): **[https://phystools.github.io/Chrono/](https://phystools.github.io/Chrono/)**

Chrono ships with tailored documentation for three audiences:

- **[Beginner's Guide & Tutorial (`docs/BEGINNER_GUIDE.md`)](docs/BEGINNER_GUIDE.md)** — Plain-English concepts plus a step-by-step zero-to-sim2sim tutorial (1-click Colab, `make_env`, `--accurate`, `ChronoDR`, and Leaderboard submission).
- **[Chrono V3 Soft Bodies & Cloth (`docs/V3_SOFT_BODY_AND_CLOTH.md`)](docs/V3_SOFT_BODY_AND_CLOTH.md)** — Lean-verified coupled 2×2 SNH soft bodies, ISA-aerodynamic cloth, two-way rigid coupling, PhysX/Newton importers, and verified GPU benchmarks.
- **[Chrono V4 & V4.1 Render2Sim2Real, 6-Family Model Zoo & VLM Eval (`docs/V4_RENDER2SIM2REAL_AND_VLA.md`)](docs/V4_RENDER2SIM2REAL_AND_VLA.md)** — Fast-path PBR GPU raycasting (`2.32M FPS` Blackwell), zero-copy GPU bridge, 6-family Non-PPO Model Zoo (`ACT`, `1-Step Consistency Flow`, `VLA`, `WorldModel+MPPI`, `FastTD3/SAC`, `DecisionTransformer`), and live `Qwen2.5-VL-7B` Mitsuba 3 evaluation.
- **[Architecture Audit & 9-Silicon Optimization Roadmap (`docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md`)](docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md)** — Primary-source audit of all `113` zero-spill kernels across `sm_75..sm_120` & `gfx1032`, V4.1 P0 + V4.2.3 pure-compute, CUDA 12.9 SASS & linear-scaling waves shipped, and P1/P2 roadmap for all 9 silicon families.
- **[Community GPU Leaderboard (`docs/LEADERBOARD.md`)](docs/LEADERBOARD.md)** — Multi-vendor silicon throughput table and 3-command PR submission instructions.
- **[Advanced Engineering & Porting Guide (`docs/ADVANCED_GUIDE.md`)](docs/ADVANCED_GUIDE.md)** — Compression layouts, per-GPU microarchitecture matrix, environment variables, and step-by-step migration from MuJoCo, `rsl_rl`, `mjlab`, and Isaac Lab.
- **[AI Agent Reference (`docs/AGENT_GUIDE.md`)](docs/AGENT_GUIDE.md)** & **[`AGENTS.md`](AGENTS.md)** — Concise C-ABI, Python SDK signatures, and mandatory cross-backend lockstep invariants for AI coding assistants.

---

## Multi-Vendor Hardware Matrix

| Silicon Family | Backend | Key Optimizations |
|---|---|---|
| **NVIDIA B100/B200/B300, RTX PRO 6000, RTX 5090** | CUDA (`sm_100/103/120`) | `128 MB` L2 persistence, `2.32M FPS` Render2Sim2Real, 6/6 CUDA-Graphed Non-PPO Zoo, Dynamic Scaled FP8 |
| **NVIDIA H100, RTX 4090, L4** | CUDA (`sm_89/90`) | Native FP8 / BF16 Tensor Cores, `48–96 MB` L2 persistence, `32`-reg Render post/aabb, 0-spill ABA/PPO |
| **NVIDIA A100, Tesla T4** | CUDA (`sm_75/80`) | BF16/FP16 Tensor Cores, `+22%` V4.1 mesh render, `270×` Zero-Copy RGB-D, `152.8×` VLA, 0-spill `113/113` |
| **AMD RX 6800S / RDNA2 / RDNA3 / RDNA4 / CDNA** | ROCm (`gfx1032..gfx1200`, `gfx942`, `gfx950`) | `113/113` `0 B` spill, clean-room PTX->RDNA2 compiler (`-60%` VGPRs), lock-free `cu*`/`cuda*`/`cuGraph*` shim, dynamic `amdhip64_6.dll` / `libamdhip64.so` |
| **Apple Silicon M1–M5+** | Metal 3/4 (`Apple7..Apple10+`) | `113/113` MSL lockstep, family-tagged `apple7/9/10` `.metallib` (D4), `MTLMathModeSafe`, UMA zero-copy |
| **CPU Integrated GPUs (Ryzen 680M/780M/890M, Apple UMA)** | ROCm / Metal / CUDA (`CHRONO_IGPU_MODE=1`) | Deferred `S.IA`/`S.acc` (`-34.4%` VRAM), `256 MiB` total footprint, 1-Step Consistency Flow edge rollout |

---

## License

Copyright (c) 2026 **phystools**.

Chrono is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). See [`LICENSE`](LICENSE) for the full verbatim license text.
