```text
 _________
|_________|
 \:::::::/     C H R O N O
  \:::::/      Hardware-Roofline Multi-Vendor GPU
   \:::/       Physics Simulator & Standalone RL SDK
    ):(
   / . \       CUDA (sm_75..sm_120) · ROCm · Metal 3/4 · iGPUs
  / .:. \      MuJoCo 4.1 MJCF Compatible · MITNC-1.0
 /:::::::\
|_________|
```

# Chrono

**Hardware-Roofline Multi-Vendor GPU Articulated Physics Simulator & Standalone RL SDK**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_v2_quickstart.ipynb)
[![Docs: Starlight](https://img.shields.io/badge/Docs-phystools.github.io%2FChrono-4f46e5.svg)](https://phystools.github.io/Chrono/)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Backends: CUDA | ROCm | Metal](https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20Apple%20Metal-10b981.svg)](#multi-vendor-hardware-matrix)
[![Lean 4 Proofs: 213 Verified](https://img.shields.io/badge/Lean%204%20Proofs-213%20Verified%20(0%20sorry)-6366f1.svg)](proofs/lean4/)
[![Formats: MJCF | PhysX USD | Newton | URDF | SDF](https://img.shields.io/badge/Formats-MJCF%20%7C%20PhysX%20USD%20%7C%20Newton%20%7C%20URDF%20%7C%20SDF-0ea5e9.svg)](#dual-fidelity-physics-domain-randomization--lean-4-proofs-v20)

**Chrono** is a zero-dependency, single-source GPU rigid-body, soft-body, and cloth physics engine + standalone PPO/DDP RL runtime designed from first principles around modern GPU memory hierarchies (L2 residency, Wave32/Warp coalescing, register-resident contact solvers, and lossless kinematic state compression). It runs **drop-in MuJoCo MJCF, PhysX USD, and Newton/Warp models** across **NVIDIA CUDA (`sm_75..sm_120`)**, **AMD ROCm (`RDNA2/3/4`, `CDNA`, and AMD iGPUs)**, and **Apple Silicon Metal 3/4 (`M1–M5+`)** — scaling from **256 MiB CPU integrated GPUs** to **multi-node H100/Blackwell clusters**.

> **Headline Verified Results (v2.1/v3.0 Hardware Roofline & Apples-to-Apples vs. CUDA-Graphed `mujoco-warp 4.1.0`):**
> - **`46.48M` env-steps/s (`232.41M` physics substeps/s)** on a 13-body / 18-DoF quadruped (`1× NVIDIA RTX PRO 6000 Blackwell sm_120`, `B=32,768`, `--light`; **`43.46M` env-steps/s** in `--accurate` mode = **`93.5%` retention**; peak **`47.41M` env-steps/s** / `237.04M` substeps/s).
> - **`14.29M` env-steps/s (`71.43M` physics substeps/s)** on a 13-body / 18-DoF quadruped (`1× NVIDIA L4`, `B=16,384`, `decimation=5`, `pg_iters=16`, CUDA Graph ON — **`2.05×` wall-clock / `2.24×` kernel speedup** over initial v2.0 baseline; **`13.45M` env-steps/s** in `--accurate` mode = **`94.1%` retention**).
> - **`1.46M` env-steps/s (`7.28M` physics substeps/s)** on a 78-body / 83-DoF humanoid (`1× NVIDIA L4`, `B=8,192`, `tile=4096`; `k_aba` sustains **`~368 GB/s` = `123%` of L4 `300 GB/s` GDDR6 peak** via L2 residency; **`1.32M` env-steps/s** in `--accurate` mode = **`90.6%` retention**).
> - **26.9× faster raw physics** on a 78-body / 79-DoF articulated humanoid + dexterous hands (`414,802` vs. `15,429` env-steps/s on a `70W` Tesla T4; **`2.07M` physics substeps/s**).
> - **4.49× faster raw physics** on a 13-body / 18-DoF quadruped (`2,471,780` vs. `550,717` env-steps/s on Tesla T4; **`12.36M` physics substeps/s**).
> - **97.8×–101.5× faster end-to-end humanoid RL training** on `1× NVIDIA H100` (`2.80M` BF16 / `2.91M` FP8 vs. `28.6K` env-steps/s `mujoco-warp 4.1.0 + rsl_rl`), and **`10.94M` env-steps/s (`382×`)** on `4× H100` DDP (`94.1%–95.6%` weak-scaling efficiency).
> - **iGPU Turbo Mode (`CHRONO_IGPU_MODE=1`):** Runs 1,024–2,048 parallel 78-body articulated worlds + GPU PPO in just **`256–407 MiB` total memory** (`93K–132K` env-steps/s).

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
| **Chrono v1.0** (Laptop ROCm, 80W) | `1× AMD RX 6800S` | `4,096` | **`201,553`** | **`7.0×`** | `8.3 min` |
| **Chrono v1.0** (Colab CUDA, 70W, `RELU_BIAS`) | `1× Tesla T4` | `8,192` | **`252,452`** *(ppo `15.7 TF/s`)* | **`8.8×`** | `6.6 min` |
| **Chrono v1.0** (Default BF16) | `1× H100 80GB` | `65,536` | **`2,799,436`** | **`97.8×`** | **`35.7 s`** |
| **Chrono v1.0** (Native FP8) | `1× H100 80GB` | `65,536` | **`2,905,617`** | **`101.5×`** | **`34.4 s`** |
| **Chrono v1.0 DDP** (Native FP8) | `4× H100 80GB` | `262,144` | **`10,935,090`** | **`382.0×`** | **`9.1 s`** |

---

## Dual-Fidelity Physics, Domain Randomization & Lean 4 Proofs (v2.0)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart8_chrono_v2_light_vs_accurate_dark.png">
  <img alt="Chrono v2.0 --light vs --accurate Throughput & Verified Physics Fidelity" src="docs/figures/chart8_chrono_v2_light_vs_accurate.png">
</picture>

- **`--light` vs. `--accurate` Modes (`chrono/physics_config.py`):** Toggle between maximum roofline speed (`--light`) and ultra-realistic real-world physics (`--accurate`) at **91–96% of `--light` throughput** (`0 bytes` register spills across **all 73 kernels** on `sm_75..sm_120` and all 9 physics kernels on AMD RDNA2 `gfx1032`):
  - **Contacts & Friction:** Smooth $C^1$ Stribeck static-to-kinetic stick-slip friction, non-adhesive Hunt–Crossley viscoelastic damping, and discrete-time contractive 3D torsional spin + rolling resistance contact couples.
  - **Electromechanical Motors:** Back-EMF torque–speed ceiling ($\omega_{\max}$), thermal derating ($s_T \in [0, 1]$), gearbox backlash deadzone, and smooth Coulomb + viscous joint friction.
  - **ISA Atmosphere & Aerodynamics:** Defaults to **sea-level ground (`elevation = 0 m`, `ρ = 1.225 kg/m³`, zero wind `[0, 0, 0] m/s`)**; configurable elevation and 3D wind fields (`--elevation`, `--wind`).
- **Built-In GPU-Native Domain Randomization (`ChronoDR`):** Zero-recompilation per-env GPU randomization of mass, friction, stiffness, PD gains, motor strength, gravity, air density, Ornstein–Uhlenbeck wind gusts, encoder offsets, control latency ring buffers, and sensor noise with curriculum strength ramping (`0.0 → 1.0`).
- **1-Line Multi-Simulator Importers (`chrono/importers.py` & `chrono-convert`):** Convert existing scenes and live models from **NVIDIA PhysX / Isaac Sim / Isaac Lab USD** (`.usda`/`.usd`/`.usdc`, mapping `DriveAPI`, `PhysxJointAPI`, `PhysicsMaterialAPI`, and deg→rad limits), **Newton / NVIDIA Warp** (`newton.Model`, `ModelBuilder`, `warp.sim.Model`, or JSON), **MuJoCo-Warp / MJX**, **Brax**, **PyBullet URDF**, and **Gazebo SDF** directly into Chrono with zero hard dependency on Omniverse/Warp/Brax (`from_physx_usd`, `from_newton`, `convert_from`, or `chrono-convert robot.usda --out robot_chrono.xml --gen-script train.py`). Includes built-in hardware presets (Unitree, Dynamixel, ODrive, MIT QDD) and real-world bench CSV Sys-ID (`chrono-studio --fit-motor-data bench.csv`).
- **Machine-Checked Lean 4 Formal Proofs ([`proofs/lean4/`](proofs/lean4/)):** **`213` verified theorems (`0 sorry`, `0 admit`, zero external dependencies)** (CI-gated via `lake build`) verifying `condim=3/6` friction cones, Stribeck bounds, 3D rotational couple passivity & discrete contractivity, Hunt–Crossley non-adhesion, Delassus QP strict positive-definiteness, ISA ground-level atmosphere & drag passivity, motor torque/back-EMF/backlash bounds, `bv_decide` lossless 32-bit GPU contact packing, concurrent-branch Delassus tree elimination (`TreeElimination.lean`), **Chrono V3 Stable Neo-Hookean hyperelasticity (`Hyperelasticity.lean`), race-free XPBD convergence (`XPBDConvergence.lean`), cloth / two-way momentum conservation (`DeformableContact.lean`)**, and **Chrono V4 optical raycasting, PBR/Reinhard tone-mapping, and convex VLA/Diffusion temporal-ensembling bounds (`Render2Sim2Real.lean`)**.

---

## Chrono V3: Lean-Verified GPU Soft Bodies & Cloth ([Guide & Benchmarks](docs/V3_SOFT_BODY_AND_CLOTH.md))

![Chrono V3 Live GPU Soft-Body & Cloth Complexity / Contact Stress Filmstrip](docs/figures/v3_soft_body_stress_filmstrip.png)

- **Matrix-Free Batched GPU Soft Bodies (`ChronoSoftBodyGPU`) & Cloth (`ChronoClothGPU`):** Single-source CUDA / ROCm / Apple Metal kernels (`82/82` kernel ABI parity, **`0 bytes` register spills** across `sm_75, sm_80, sm_89, sm_90, sm_100, sm_120` & `gfx1032`) with CUDA/HIP Graph capture, **interleaved per-iteration XPBD contact projection**, and **`0.0057 mm–0.0296 mm` live GPU vs. FP64 CPU golden-oracle parity**:
  - **Coupled 2×2 Stable Neo-Hookean XPBD** (`1.64e-8 m` zero rest drift, **`0/8,640` residual inverted tets & `99.4%` volume retained** on 64 rigid obstacles, 80% hydraulic press rebound, IPC floor barrier, $C^1$ Stribeck friction): **`21.82M` tet-steps/s (`10.34M` vert-steps/s, `162K` env-steps/s)** at `B=2,048` on `1× Tesla T4` (70W).
  - **ISA-Aerodynamic Isometric Dihedral Cloth** (sea-level vs. altitude wind drag/lift, 1-ring CSR self-collision, `17.66%` peak edge strain on 9-peg drape): **`25.90M` tri-steps/s (`15.67M` vert-steps/s, `129K` env-steps/s)** at `B=512` on `1× Tesla T4`.
  - **Two-Way Rigid-Deformable Coupling & Importers:** Analytical sphere/box/capsule primitives conserving exact linear & angular momentum (`|Δp|/|p₀| = 4.9×10⁻⁵` on GPU) + `from_physx_deformable_usd()` & `from_newton_soft_body()`.
- **V2.1 Many-Contact Tier & Overflow Hardening:** O(1) lazy-rescan `HsConAcc` fast-reject + zero-atomic grid-stride `reg21`/`reg32` Delassus SPG sustain **`4.18M → 367K` env-steps/s** across `4, 8, 16, 24, 32, and 44→32 (overflow)` contacts/env at `B=32,768` on Tesla T4 with `0.07–0.52 mm` penetration and `90.6%–96.8%` `--accurate` retention.

---

## Chrono V4: Headless GPU Render2Sim2Real, Non-PPO VLA / Diffusion & 9-Silicon Audit ([Guide](docs/V4_RENDER2SIM2REAL_AND_VLA.md) · [Architecture Audit](docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md))

![Chrono V4 Live A100 Render2Sim2Real Non-PPO Diffusion & Language-Conditioned VLA Filmstrip](docs/figures/v4_non_ppo_training_filmstrip.png)

- **Zero-Dependency Batched GPU Render2Sim2Real (`ChronoRenderGPU`, `gpu_render.gpu` / `metal/gpu_render.metal`):** Adds 3 zero-spill single-source kernels (`85/85` CUDA/ROCm/Metal ABI parity, **`0 bytes` register spills across `sm_75, sm_80, sm_89, sm_90, sm_100, sm_120` & `gfx1032`**) for multi-camera (`B × C × H × W`) RGB-D + segmentation raycasting, analytical soft shadows, watertight Möller–Trumbore V3 deformable mesh compositing (via zero-host-bounce D2D vertex sync), GPU Visual Domain Randomization, Lean-verified Reinhard tone mapping, and Box–Muller RGB/depth sensor noise:
  - **Bit-Exact GPU vs. FP64 CPU Reference Parity (`15/15` V4 tests passing):** `0.000000 m` depth MAE, `100.000%` segmentation match, `0.0000 / 255` RGB MAE.
  - **NVIDIA A100-SXM4-40GB Throughput (`B=1,024, C=2`, `16` geoms):** **`763,593 FPS` (`3.13 GPix/s`)** rigid / **`376,851 FPS` (`1.54 GPix/s`)** `+512`-tri deformable mesh at `64×64`; **`188,542 FPS` (`3.09 GPix/s`)** rigid / **`117,668 FPS` (`1.93 GPix/s`)** `+512`-tri mesh at `128×128`.
  - **NVIDIA Tesla T4 (`70W`) Throughput:** **`261,072 FPS` (`1.07 GPix/s`)** at `64×64` (`B=64, C=2`) and **`64,325 FPS` (`1.05 GPix/s`)** at `128×128`.
- **Model-Agnostic Non-PPO Embodied AI Suite (`chrono/policies.py`):** First-class `VLAAdapter` (OpenVLA / Octo / $\pi_0$-style RGB-D + language + proprio), `VLMPlannerAdapter` + `build_scene_graph_json()`, `DiffusionPolicyAdapter` (**Rectified-Flow / Flow-Matching** & **DDIM**), Lean-verified convex `ActionChunkingWrapper`, `ActionNormalizer`, `ChronoReplayBuffer`, and `LeRobotEpisodeWriter` (`27,762 env-steps/s` 10-step Rectified-Flow runtime, `16,712 env-steps/s` VLA adapter runtime at `B=64`):
  - **Verified Live A100 Closed-Loop Non-PPO Training (Held-Out VisualDR):** **Visuomotor Rectified-Flow Diffusion** (`1.05M` params, `48` epochs in `149.8 s`) improves `0.0% → 12.5% → 50.0%` held-out SR (`0.482 m → 0.163 m` median error, `-66.1%`); **Language-Conditioned VLA** (`1.09M` params, `36` epochs in `115.8 s`) improves `1.6% → 23.8% → 68.3%` overall held-out SR (**`100.0%`** on `"reach magenta gel cube"` live V3 SNH soft body, `0.618 m → 0.1514 m` median distance flush at the rigid contact wall).
- **Full-System Architecture Audit & 9-Silicon Roadmap ([`docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md`](docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md)):** Primary-source microarchitectural audit across all `85` kernels, `6` concrete cross-backend/runtime fixes, and prioritized P0/P1/P2 optimizations spanning **Blackwell (`sm_120`/`sm_100`), Hopper, Ada, Ampere, Turing, AMD RDNA2/3/4, AMD CDNA2/3, Apple Silicon Metal 3/4, and Edge/iGPUs (`256 MiB` / Jetson Orin & Thor)**.

---

## Core Architectural Innovations

1. **Branch-Slot Compressed Featherstone ABA (`gpu_physics.gpu` / `metal/gpu_physics.metal`):** Serial kinematic chains stay 100% in thread registers; only true kinematic branch nodes materialize articulated inertia `S.IA` and bias wrench `S.pA` in VRAM — compressing a 78-body humanoid's active inertia working set by **up to `19.5×`** (`53.7 MB → 2.75 MB` @ `B=8192`) with **zero numerical approximation**.
2. **Coalesced Wave32 AoSoA32 State & 12-Float Packed Contacts (`48 B/contact`):** Coalesces `S.vel`, `S.xpos`/`S.xquat`, `S.U_aba[15]`, `S.con_f`, and warm-start buffers (`ws_key`/`ws_lam`) to Wave32-aligned `[w32][...][lane32]` tiles with a 4-arg `GPU_NOINLINE` pose loader that keeps `0 bytes` register spills across all 73 kernels (`sm_75..sm_120`).
3. **4-Tier Level-Synchronous Register-Resident Delassus SPG Contact Solver:** Solves up to 32 simultaneous frictional contacts per environment inside GPU registers and warp/wave shuffles (`reg5_pack2` at 2 envs/warp & 80 regs, `reg10_blk32`, `reg10`, `reg21`, `reg32`) with `__match_any_sync` concurrent-branch tree elimination (formally proved in Lean 4), single-barrier register-shuffle cone projection, O(1) warm-start, fused impulse+Euler epilogue, and multi-stream tier DAG captured into CUDA/HIP Graphs — hitting **`14.29M` env-steps/s (`71.43M` substeps/s)** on a single L4 while maintaining `0.33 mm` MuJoCo 4.1.0 quadruped contact parity.
4. **Occupancy-Aware Per-Silicon Auto-Tuner (`gpu_runtime.hpp`):** Queries SM/CU count, L2 cache size, and unified-memory flags at runtime to tune physics tiling, micro-batching, and Tensor Core precision across Blackwell (`B100/B200/B300`, `RTX PRO 6000`, `RTX 5090`), Hopper (`H100`), Ada (`RTX 4090`, `L4`), Ampere (`A100`), Turing (`T4`), AMD RDNA2/3/4 + CDNA, Apple M1–M5+, and CPU iGPUs.
5. **Standalone Zero-Copy GPU PPO + DDP (`ChronoPPO` + `chrono.ddp`):** Drop-in `rsl_rl`-compatible `.pt` checkpoint schema, fused `cuBLASLt RELU_BIAS` / Dynamic Scaled FP8 (`fp8_l0bf16`) / 2-byte FP16 hidden pyramid, CUDA/HIP Graph capture (`CHRONO_USE_GRAPH=1`), and exact `float64` incremental Chan variance merging across distributed workers.
6. **Chrono Studio (`chrono-studio`) & `chrono-convert`:** Zero-dependency local web GUI + CLI to inspect and convert PhysX USD / Newton / URDF / SDF / MJCF robots, auto-translate `rsl_rl` / `mjlab` / PhysX / Newton / Isaac Lab / Gym configs into hardware-tuned Chrono training scripts, convert checkpoints (`.pt ↔ ONNX / TorchScript`), and run live Sim2Sim parity checks against MuJoCo.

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
python tests/audit_kernels.py                                           # Static 85/85 CUDA/ROCm/Metal ABI, struct lockstep & LF check
python tests/test_chrono_v2_features.py --gpu --backend auto            # Live GPU --light/--accurate, ChronoDR, URDF/SDF/USD, Sys-ID & Lean 4
python tests/test_chrono_v3_soft_cloth.py --gpu --backend auto          # Live GPU V3 SNH soft-body, cloth, 2-way coupling & USD/Newton tests
pytest tests/test_chrono_v4_render_vla.py -v                            # Live GPU V4 Render2Sim2Real, VLA/VLM/Diffusion & LeRobot tests
python tests/test_chrono_sdk.py --backend auto                          # Live GPU MuJoCo parity, PPO & DDP verification
cd proofs/lean4 && lake build                                           # Build & verify all 213 zero-sorry Lean 4 proofs
python benchmarks/v4_render_and_vla_bench.py --backend auto             # Batched GPU Render2Sim2Real FPS/GPix & Non-PPO adapter benchmark
python benchmarks/v3_soft_cloth_bench.py --backend auto                 # Batched GPU soft-body & cloth roofline benchmark
python benchmarks/many_contact_stress.py --backend auto                 # Fixed-NB 4..44 contact tier & overflow stress test
python benchmarks/run_roofline_suite.py --accurate --backend auto       # Reproducible roofline benchmark (--light or --accurate)
```

> Benchmark your own GPU and submit a 1-line PR to the **[Community GPU Roofline Leaderboard](docs/LEADERBOARD.md)**!

---

## Documentation

Full searchable documentation (Astro Starlight): **[https://phystools.github.io/Chrono/](https://phystools.github.io/Chrono/)**

Chrono ships with tailored documentation for three audiences:

- **[Beginner's Guide & Tutorial (`docs/BEGINNER_GUIDE.md`)](docs/BEGINNER_GUIDE.md)** — Plain-English concepts plus a step-by-step zero-to-sim2sim tutorial (1-click Colab, `make_env`, `--accurate`, `ChronoDR`, and Leaderboard submission).
- **[Chrono V3 Soft Bodies & Cloth (`docs/V3_SOFT_BODY_AND_CLOTH.md`)](docs/V3_SOFT_BODY_AND_CLOTH.md)** — Lean-verified coupled 2×2 SNH soft bodies, ISA-aerodynamic cloth, two-way rigid coupling, PhysX/Newton importers, and verified GPU benchmarks.
- **[Chrono V4 Render2Sim2Real & Non-PPO Embodied AI (`docs/V4_RENDER2SIM2REAL_AND_VLA.md`)](docs/V4_RENDER2SIM2REAL_AND_VLA.md)** — Headless batched GPU RGB-D/segmentation/deformable raycasting, GPU Visual DR, `213` Lean 4 proofs, and model-agnostic VLA, VLM, Diffusion/Rectified-Flow, and LeRobot pipelines.
- **[Architecture Audit & 9-Silicon Optimization Roadmap (`docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md`)](docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md)** — Full primary-source audit of all `85` kernels across `sm_75..sm_120` & `gfx1032`, concrete runtime fixes, and P0/P1/P2 optimizations for all 9 GPU & accelerator silicon families.
- **[Community GPU Leaderboard (`docs/LEADERBOARD.md`)](docs/LEADERBOARD.md)** — Multi-vendor silicon throughput table and 3-command PR submission instructions.
- **[Advanced Engineering & Porting Guide (`docs/ADVANCED_GUIDE.md`)](docs/ADVANCED_GUIDE.md)** — Compression layouts, per-GPU microarchitecture matrix, environment variables, and step-by-step migration from MuJoCo, `rsl_rl`, `mjlab`, and Isaac Lab.
- **[AI Agent Reference (`docs/AGENT_GUIDE.md`)](docs/AGENT_GUIDE.md)** & **[`AGENTS.md`](AGENTS.md)** — Concise C-ABI, Python SDK signatures, and mandatory cross-backend lockstep invariants for AI coding assistants.

---

## Multi-Vendor Hardware Matrix

| Silicon Family | Backend | Key Optimizations |
|---|---|---|
| **NVIDIA B100/B200/B300, RTX PRO 6000, RTX 5090** | CUDA (`sm_100/103/120`) | 2nd-gen Dynamic Scaled FP8 (`fp8_l0bf16`), `cuBLASLt RELU_BIAS`, Static CUDA Graphs |
| **NVIDIA H100, RTX 4090, L4** | CUDA (`sm_89/90`) | Native FP8 / BF16 Tensor Cores, L2-aware tiling, 0-spill ABA/PPO |
| **NVIDIA A100, Tesla T4** | CUDA (`sm_75/80`) | BF16/FP16 Tensor Cores, Occupancy-guarded full-MB PPO, 2-byte FP16 hidden pyramid |
| **AMD RX 6800S / RDNA2 / RDNA3 / RDNA4 / CDNA** | ROCm (`gfx1032..gfx1200`, `gfx942`) | Native RDNA `v_dot2c_f32_f16` GEMMs, dynamic `amdhip64_6.dll` / `libamdhip64.so` |
| **Apple Silicon M1–M5+** | Metal 3/4 (`Apple7..Apple10+`) | 85/85 MSL lockstep kernels, `MTLBinaryArchive` disk cache, MPS matrix ops, UMA zero-copy |
| **CPU Integrated GPUs (Ryzen 680M/780M/890M, Apple UMA)** | ROCm / Metal / CUDA (`CHRONO_IGPU_MODE=1`) | Tight L2-resident tiling (`256 MiB` total footprint), zero FP32 hidden pyramid |

---

## License

Copyright (c) 2026 **phystools**.

Chrono is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). See [`LICENSE`](LICENSE) for the full verbatim license text.
