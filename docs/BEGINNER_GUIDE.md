# ChronoLogic — Beginner's Guide

Welcome to **ChronoLogic**! This guide explains everything you need to understand and use ChronoLogic — even if you have never built a robotics simulator, trained a reinforcement learning policy, or programmed a GPU before. Nothing is hand-waved: every concept is explained in plain English while preserving real engineering depth.

---

## 1. What Problem Does ChronoLogic Solve?

Imagine teaching a humanoid robot to walk, balance, or climb a rock wall. In the real world, a robot falls, breaks hardware, and moves in real time (1 second of experience takes 1 second). To learn a difficult skill from scratch via trial and error, an AI policy often needs **tens of millions to billions of simulated steps** — equivalent to months or years of real-world practice.

Traditionally, robotics training splits into two separate pieces:
1. A **physics simulator** (like MuJoCo) that computes how gravity, motors, and contacts move the robot.
2. A **machine learning trainer** (like PyTorch + `rsl_rl`) that updates the robot's neural network brain.

Every step, traditional pipelines shuttle data back and forth between the CPU, Python, PyTorch, and the simulator. Even on GPU-accelerated simulators, copying buffers, launching thousands of tiny Python-triggered operations, and moving uncompressed 32-bit arrays to and from video memory (VRAM) wastes 70–95% of the graphics card's capability.

**ChronoLogic (`v4.3.0`, powered by [`ChronoLogic Engine v0.2.0`](https://github.com/phystools/ChronoLogicEngine)) fuses rigid-body physics, linear-scaling deformable soft bodies & cloth, stackless LBVH GPU Render2Sim2Real raycasting, `ChronoBLAS`, PPO/DDP RL, a zero-copy 6-family Non-PPO embodied-AI runtime, and a standalone bare-metal GPU compute core into one 100%-GPU-resident stack** with:
- **Exact MuJoCo 4.1.0 physics compatibility** — including **multi-free-body scenes (`G1 + ball + crate`)**, full `<contact><pair>`/`<exclude>`/`contype`/`conaffinity`/`friction`/`solref`/`solimp` (`0.0006–0.0447 mm` ball-bounce RMSE vs. MuJoCo 4.1.0), and explicit `on_mesh="warn"|"error"|"bbox"|"ignore"` — plus **1-line importers** for **PhysX / Isaac Lab USD**, **Newton / Warp**, **MuJoCo-Warp / MJX**, **Brax**, **URDF**, and **SDF**.
- **Cross-vendor GPU support** out of the box: **NVIDIA CUDA (`sm_75..sm_120`)**, **AMD ROCm/HIP**, **Apple Silicon Metal 3/4 (`M1–M5+`)**, **256 MiB CPU Integrated GPUs (iGPUs)**, **zero-`nvcc` PTX 8.x `nvidia_isa.py`**, and a **lock-free pure-compute CUDA/HIP drop-in shim + clean-room `O(L log L)` PTX → RDNA2 binary compiler** (`136/136` zero-spill kernels, `441/441` HSACOs, `237` Lean 4 proofs, `410/410` pytest PASS).
- **Model-agnostic policy training & standard export:** Train standalone GPU PPO/DDP (`rsl_rl` `.pt` / `.onnx` compatible) **or** zero-copy PyTorch **ACT**, **1-Step Consistency Flow / Diffusion**, **VLA**, **World Models + GPU-MPPI**, **FastTD3/SAC**, **Decision Transformers**, and live **open-weights VLMs (`Qwen2.5-VL`)**.

---

## 2. Core Concepts Explained Simply

### 2.1 How a Physics Simulator Works

A robot is modeled as a **tree of rigid bodies** (pelvis, torso, upper arms, forearms, hands, fingers, thighs, shins, feet) connected by **joints** (hinges that rotate around an axis, plus an optional 6-DoF "free joint" for a floating base like a humanoid or quadruped).

Every tiny slice of simulated time (called a **substep**, typically `dt = 0.004 seconds` = 250 Hz), ChronoLogic runs four stages:

1. **Kinematics & Articulated Body Algorithm (ABA):**
   - Given the robot's current joint angles (`qpos`), joint velocities (`qvel`), and motor targets (`ctrl`), compute where every body part sits in 3D space.
   - Compute gravity, Coriolis/centrifugal forces, motor PD torques (`kp * (target - q) - kd * qd`), and joint damping.
   - Solve for each joint's free acceleration using **Featherstone's Articulated Body Algorithm (ABA)**. Why ABA? Naive physics builds a giant `nv × nv` mass matrix (`79 × 79 = 6,241` numbers) and inverts it in $O(nv^3)$ time. Featherstone ABA walks the robot tree in **linear $O(nv)$ time** — dramatically faster and exact to floating-point precision!

2. **Collision Detection (Narrowphase):**
   - Check every robot collision shape (spheres, capsules, cylinders, boxes) against the floor, walls, and obstacles (such as terrain features or grasp targets).
   - Instead of checking every shape against every wall piece in the scene, ChronoLogic stores static obstacles in a **3D spatial voxel grid**, so each limb checks only the 1–4 objects immediately near it in $O(1)$ time.
   - Whenever two shapes overlap by a positive penetration `depth`, ChronoLogic records a **contact point**, surface normal, and friction coefficient `mu`.

3. **Contact Constraint Solver (Delassus SPG):**
   - Without contact forces, the robot's feet would pass right through the floor.
   - ChronoLogic builds the **Delassus matrix** — a small matrix describing how pushing at contact $i$ moves contact $j$ through the robot's connected joints — and runs a **Projected Gauss-Seidel (SPG)** solver to find exact non-penetrating normal forces and Coulomb friction cone forces (`|f_tangent| <= mu * f_normal`).
   - ChronoLogic automatically sorts environments into **4 warp-coherent tiers** (`1–5`, `6–10`, `11–21`, `22–32` contacts) and eliminates independent kinematic tree branches in parallel so every GPU thread group solves its entire contact matrix inside ultra-fast **on-chip registers** with **zero register spills**.

4. **Integration (Epilogue):**
   - Apply the solved contact impulses to the joint velocities (`qvel`) and advance the joint positions (`qpos`) forward by `dt`.
   - Usually the AI policy chooses a new action once every **control step** = `decimation` physics substeps (e.g., `5 × 0.004 s = 0.02 s`, i.e., 50 Hz control).

---

### 2.2 How Reinforcement Learning (PPO) Works

**Reinforcement Learning (RL)** teaches a robot by trial and error:
- **Parallel Environments (`B`):** Instead of simulating 1 robot, ChronoLogic simulates **1,024 to 65,536 copies of the robot simultaneously** on the GPU.
- **Rollout (`T` steps):** Each robot observes its state (**observation**, e.g., joint angles, velocities, orientation, goal) and feeds it into a neural network called the **Actor**, which outputs a mean action plus exploration noise. The simulator steps forward and returns a **reward** (a single score measuring how well the robot performed) and a **done** flag (did the robot fall or finish?).
- **Critic & GAE (Generalized Advantage Estimation):** A second neural network called the **Critic** predicts how much future reward the robot should expect from its current state. Comparing actual rewards against the Critic's prediction gives the **Advantage** — positive if an action worked better than expected, negative if worse.
- **PPO Update (Proximal Policy Optimization):** Using the collected batch of `T × B` experiences, ChronoLogic runs several **epochs** of mini-batch gradient updates (`AdamW`) on both networks:
  - The **Actor** nudges its weights to make positive-advantage actions more likely, while **clipping** (`clip_param = 0.2`) prevents destructive giant leaps in a single step.
  - The **Critic** trains to predict future returns more accurately.
  - **Adaptive KL Scheduling** automatically raises or lowers the learning rate if the policy changes too slowly or too aggressively.
  - **Observation Normalization** tracks the running mean and standard deviation of every sensor channel so neural networks always see well-scaled inputs around `0 ± 1`.

---

### 2.3 Why GPUs, Compression, and Cache Tiling Matter So Much

Modern GPUs are astonishingly fast at arithmetic — a modern GPU can do **tens to thousands of trillions of math operations per second (TFLOP/s)** — **but reading and writing main GPU memory (VRAM) is much slower**. Engineers call this the **Hardware Roofline**:

- Think of a GPU's math cores like a team of 10,000 chefs chopping vegetables at superhuman speed.
- Main VRAM (GDDR6 / HBM3 / system DDR5 on an integrated GPU) is a narrow hallway to the pantry.
- **Registers** and **L1 / L2 Cache** are the cutting boards right in front of each chef — 10× to 100× faster than walking down the hallway!

If your simulator constantly walks back to VRAM for uncompressed data, 90% of your chefs sit idle waiting for ingredients. **ChronoLogic v4.3.0 attacks this bottleneck with lossless compression, zero-copy GPU bridges, `ChronoBLAS`, linear-scaling algorithms, and hardware-aware tiling:**

| Technique | Plain-English Explanation | Real Impact |
|---|---|---|
| **Branch-Slot Compression** | In a 78-body robot tree, 72 bodies are simple single-parent chains; only ~6 bodies are junctions where limbs branch off (pelvis, chest, palms). ChronoLogic stores chain bodies in registers and only writes the ~6 branch junctions to scratch memory. | **~13× smaller** physics inertia working set (`53.7 MB → ~4 MB`) — **100% mathematically lossless!** |
| **AoSoA32 Warp Layout** | Groups 32 robots (one GPU warp) side-by-side in 128-byte aligned cache lines so every memory read grabs all 32 robots in a single hardware transaction. | Zero wasted cache lines; near-peak memory bus efficiency. |
| **12-Float Packed Contacts** | Packs body ID, geom ID, and hold tag into a single 32-bit integer inside a 48-byte `float4`-aligned contact record, eliminating a separate integer array completely. | **-37% contact VRAM**, **-53% active substep contact traffic**. |
| **Direct 2-Byte FP16 / BF16 & Scaled FP8** | Hidden neural network activations are stored directly in 2-byte FP16/BF16 (or 1-byte FP8 on Ada/Hopper/Blackwell) instead of converting through 4-byte FP32 buffers, while keeping weights, gradients, and AdamW optimizer moments in exact FP32. | **-40% to -60% neural memory traffic**, **-235 MB VRAM** saved. |
| **Fused Pre-Norm + ObsNorm Stats** | Normalizes observations and accumulates running mean/variance statistics in the exact same memory pass. | Eliminates an entire **~664 MB/iter** redundant VRAM scan. |
| **L2 / Infinity-Cache Tiling** | Processes physics in tiles (`512` to `32,768` envs) and PPO in micro-batches sized specifically to your exact GPU's L2 cache (from a **2 MB CPU iGPU** up to a **128 MB RTX PRO 6000 / B300**). | Keeps hot physics & neural tensors on-chip instead of spilling to RAM! |
| **Static GPU Graphs** | Captures the entire rollout and multi-epoch PPO loop into reusable GPU command graphs so the CPU launches hundreds of kernels in 1 single call. | Eliminates CPU launch stalls completely. |

#### Can ChronoLogic Really Train on a CPU's Integrated GPU (iGPU)?
**Yes!** Normally, CPU integrated GPUs (like AMD Radeon 680M/780M/890M or Apple M1–M4 base chips) choke on RL training because system DDR5 RAM has only ~50–100 GB/s of bandwidth (6×–30× slower than a discrete GPU). Because ChronoLogic compresses the physics working set by ~13×–19.5×, removes FP32 hidden buffers, and tiles both physics (`512–1024` envs) and PPO (`micro_mb = 1024`) to fit inside the iGPU's on-chip L2/System Level Cache, **you can train real continuous-control RL policies directly on a laptop's built-in CPU graphics** with `CHRONO_IGPU_MODE=1`!

---

### 2.4 What Is Sim2Sim Transfer?

Even if you train in ChronoLogic at 250,000+ steps per second, you often want to **verify your trained policy in standard MuJoCo 4.1.0** (or transfer an existing `rsl_rl` / `mjlab` / Isaac Lab policy into ChronoLogic to continue training faster). That cross-simulator handoff is called **Sim2Sim Transfer**.

ChronoLogic makes Sim2Sim effortless because:
1. It reads standard MuJoCo `.xml` (MJCF) robot definitions directly (`extract_mujoco_model`).
2. Its physics matches MuJoCo 4.1.0 to **sub-millimeter accuracy** (`≤ 0.5 mm` single-step, `~6 mm` over 50 contact-rich steps on a 78-body humanoid).
3. Its checkpoints use the exact `rsl_rl` PyTorch `.pt` dictionary schema (plus one-click ONNX export in ChronoLogic Studio).

### 2.5 Beyond PPO: Render2Sim2Real, VLAs, Diffusion & Non-PPO Models (ChronoLogic V4.1)

Modern robotics doesn't stop at blind-state PPO locomotion. **ChronoLogic V4.1** adds:
- **Headless GPU Render2Sim2Real (`ChronoRendererGPU`):** Generates batched RGB, metric depth, and semantic segmentation directly on the GPU (**up to `2.32M FPS` on RTX PRO 6000 Blackwell** — zero OpenGL/EGL/display server needed) with Cook-Torrance GGX materials, ACES Filmic tone-mapping, visual domain randomization (`VisualDRConfig`), and live deformable V3 soft-body/cloth rendering.
- **Zero-Copy GPU Bridge (`chrono/torch_bridge.py`):** Exposes ChronoLogic's rendered camera tensors and physics buffers directly to PyTorch via `__cuda_array_interface__` (`0` CPU copies, up to **`322×`** faster RGB-D preprocessing) plus a 100% VRAM-resident `ChronoGPUReplayBuffer` and `CompiledPolicyAccelerator` (BF16 AMP + CUDA Graphs).
- **6 Accelerated Non-PPO Model Families (`chrono/model_zoo.py` & `chrono/policies.py`):**
  1. **ACT** (Action Chunking with Transformers — CVAE + Transformer)
  2. **1-Step & 2-Step Consistency / Shortcut Flow & DDIM Diffusion** (`1.55M` action-chunks/s)
  3. **VLA** (Vision-Language-Action — OpenVLA / Octo / $\pi_0$ style, `220K/s`)
  4. **Latent World Models + GPU-Batched MPPI** (DreamerV3 / TD-MPC2 planning)
  5. **Off-Policy FastTD3 / SAC** (`3.40M/s` directly on GPU replay)
  6. **Causal Flash-SDPA Decision Transformer** (`630K/s`)
  - Plus **Photorealistic Open-Weights VLM Evaluation** (`OpenWeightsVLMClient`, `PhotorealisticVLMEvaluator` with live `Qwen2.5-VL` grounding, deformable-physics QA, and closed-loop RGB-D planning).

### 2.6 `ChronoBLAS` & Standalone Bare-Metal GPU Compute (`ChronoLogic Engine v0.2.0`)

If you want ChronoLogic's fast matrix-multiply and GPU compute primitives for general-purpose AI/ML workloads **without** the physics simulator, our companion repository **[`phystools/ChronoLogicEngine`](https://github.com/phystools/ChronoLogicEngine)** (`v0.2.0`, `40/40` zero-spill kernels, `120/120` HSACOs, `317/317` pytest PASS, mirrored identically inside `chrono/`) provides:
- **`ChronoBLAS` (9 Zero-Spill GEMM & Fused-MLP Kernels):** Skinny Split-K GEMV/GEMM (`9.42×` vs `wave32_gemv` at `M=16`), non-pow2 ViT `197×768×3072` (`3.72×`), dense `4096³` (`10.00 TF` FP16 / `5.27 TF` FP32 on RX 6800S), single-`X`-load fused `SwiGLU` (`7.79 TF` FP16), and zero-HBM persistent 2-layer MLP (`0.272 ms`, `D_hid <= 256` resident in LDS/SMEM). Also ships zero-`nvcc` PTX 8.x `nvidia_isa.py` and L2-flushed `bench_vs_cublas.py` for NVIDIA CUDA GPUs.
- **`ChronoMLOps` (30 Zero-Spill ML & RGB-D Kernels):** Adds `fused_rgbd_patch_norm` (**`2.88×` GPU / `37.4×` CPU**), arbitrary-length multi-CTA `prefix_scan_u32` (`0.239 ms` @ `N=2M`), batched `O(N)` `radix_topk` (**`434.8×`**), 8-warp `attention_pool` (**`5.90×`**), GPU Red-Black SOR **anisotropic depth diffusion (`0.30–0.73 ms`)** + outward pinhole `depth_normals` (`0.09 ms`), `DtInvariantSmoother`, and lazy `ConvShift2d`.
- **`ChronoVM` v2 (Ops 9/10) & Clean-Room `O(L log L)` PTX → RDNA2 Compiler:** Executes chained row-local ML + SSM + LDS-staged `WAVE32_GEMV` ops in **one GPU kernel launch** (`1.34×–1.61×`), and compiles raw NVIDIA PTX directly to native AMD RDNA2 machine code (`O(L log L)` liveness + `O(1)` 128-bit VGPR mask, zero `nvcc`/`clang`/`llvm`).

```python
import numpy as np
from chronologic import ChronoBLAS, ChronoMLOps

# Fast zero-dependency matrix multiply & fused SwiGLU (no PyTorch or cuBLAS/rocBLAS required!)
with ChronoBLAS(backend="auto") as blas:
    x = np.random.randn(16, 2048).astype(np.float32)
    w = np.random.randn(6144, 2048).astype(np.float32)
    y = blas.linear(x, w, act="gelu", dtype="fp32")

# Edge-preserving depth smoothing & surface normals directly on GPU
with ChronoMLOps(backend="auto") as ops:
    z_smooth = ops.anisotropic_depth_diffuse(depth_hw, rgb_chw, iters=16, omega=1.65)
    normals = ops.depth_normals(z_smooth, fx=525.0, fy=525.0)
```

---

## 3. Hands-On Tutorial: Zero to Sim2Sim & Non-PPO in 5 Minutes

Follow these four short steps to go from zero setup to training a real quadruped policy on a GPU, checking its accuracy against MuJoCo 4.1, and benchmarking your own hardware.

### Step 1 — Try in 1 Click (Google Colab) or Build Locally in 1 Command

**Option A — Zero Local Setup (1-Click Google Colab Demos — press `▶` or `Ctrl+F9`):**

| 1-Click Colab Notebook | What It Runs Automatically | Launch |
|---|---|---|
| **Isaac Lab & Blackwell Roofline Showcase** | 1-line `from_physx_usd` import → `0 B` spill CUDA check → many-contact stress → V3 soft bodies/cloth → V4.1 PBR Render2Sim2Real & Non-PPO | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_isaac_lab_benchmark_showcase.ipynb) |
| **ChronoLogic Engine Bare-Metal ML, VM & ISA Showcase** | Single-pass ML ops vs PyTorch → `O(1)`/`O(log T)` linear scan → `O(N+K)` radix bucket vs `torch.sort` → zero-BLAS GEMV → `ChronoVM` v2 → CUDA/RDNA2 ISA | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_engine_baremetal_ml_showcase.ipynb) |
| **RL Locomotion Speedrun + MuJoCo 4.1 Video** | Parallel CUDA build → sub-mm parity → `--light`/`--accurate` roofline → ~1M steps in seconds → Before/After MuJoCo video | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v2_quickstart.ipynb) |
| **V4.1 Non-PPO Fast Training & Render2Sim2Real** | Parallel CUDA build → headless ACES PBR FPS → 1-Step Consistency Flow CUDA Graph → trains a visuomotor Flow-Matching policy from GPU RGB-D in seconds + video | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_non_ppo_fast_training.ipynb) |
| **V4.1 Soft Bodies, Cloth & Photorealistic VLM Eval** | Parallel CUDA build → V3 GPU soft-body & cloth benchmark → Mitsuba 3 Poly Haven HDRI render → live `Qwen2.5-VL` evaluation + video | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_softbody_and_vlm_eval.ipynb) |

**Option B — Local Machine (NVIDIA CUDA, AMD ROCm, Apple Silicon Metal, or Laptop iGPU):**
```bash
pip install "chronologic[mujoco]"
# Or from source:
git clone https://github.com/phystools/ChronoLogic.git
cd ChronoLogic
pip install -e ".[mujoco]"
chronologic-build --backend auto        # Automatically compiles CUDA, ROCm, or Apple Metal
```

*(Prefer a visual no-code workflow? Run `chronologic-studio` to open `http://127.0.0.1:8765`, inspect any MJCF/URDF/SDF/USDA robot, fit motor CSV data, and generate ready-to-run training scripts.)*

---

### Step 2 — Run a 3-Line GPU RL Environment (`make_env` + `--accurate` + `ChronoDR`)

ChronoLogic ships with built-in starter robots (`"quadruped"`, `"fixed_arm"`) and a Gymnasium-compatible vectorized wrapper (`make_env`) so you can run thousands of parallel worlds in three lines — no boilerplate required:

```python
import numpy as np
from chronologic import ChronoPPO, make_env

# 1. Spin up 2,048 parallel quadrupeds with --accurate physics & GPU Domain Randomization
env = make_env("quadruped", num_envs=2048, mode="accurate", dr=True, dr_strength=0.5)
ppo = ChronoPPO(obs_dim=env.obs_dim, act_dim=env.act_dim, num_envs=2048, steps_per_env=16)

# 2. Reset all 2,048 worlds on GPU and take one 50 Hz control step (5 x 4 ms substeps)
obs, info = env.reset(seed=42)
out = ppo.act(obs)
next_obs, reward, terminated, truncated, step_info = env.step(out["actions"])

print(f"Device: {info['device']} ({info['backend']}) | Mean reward: {reward.mean():+.3f} | Contacts: {step_info['ncon'].mean():.1f}")
env.close()
ppo.close()
```

Run the full ready-made training demo (15 PPO iterations in seconds):

```bash
python examples/05_gymnasium_quadruped.py --accurate --dr --backend auto
```

---

### Step 3 — Verify Sim2Sim Parity & Convert Any Simulator (PhysX USD, Newton, MuJoCo-Warp, Brax, URDF, SDF)

Before trusting any simulator for real hardware, always verify that its physics matches reference MuJoCo 4.1.0:

```bash
python examples/01_quadruped_parity.py --backend auto --steps 50
```

You should see sub-millimeter position agreement (`|dz| ≈ 0.33 mm` at step 25) and matching contact counts (`ncon = 4`).

When you are ready to bring **your own robot or scene**, ChronoLogic converts assets in **1 line** from **NVIDIA PhysX / Isaac Sim / Isaac Lab OpenUSD (`.usda`/`.usd`/`.usdc`)**, **Newton / NVIDIA Warp (`newton.Model`, `ModelBuilder`, `warp.sim`, `.json`)**, **MuJoCo-Warp / MJX**, **Brax**, **PyBullet URDF (`.urdf`)**, **Gazebo SDF (`.sdf`)**, and **MuJoCo MJCF (`.xml`, including multi-free-body scenes like a humanoid + ball + crate, explicit `on_mesh="warn"|"error"|"bbox"|"ignore"`, and full `solref`/`solimp`/`friction`/`<pair>`/`<exclude>`/`contype`/`conaffinity`)** — with zero hard dependency on Omniverse/Warp/Brax — and automatically maps joint limits (deg → rad), `DriveAPI` PD gains, `PhysicsMaterialAPI` Stribeck friction, and `--accurate` configs (backed by **237 zero-`sorry` Lean 4 proofs** in [`proofs/lean4/`](../proofs/lean4/)):

```python
from chronologic import ChronoDR, ChronoPhysics, DRConfig, convert_from, from_newton, from_physx_usd

# Universal 1-line converter (auto-detects .usda, .xml, .urdf, .sdf, Newton/Warp, or Brax)
md, accurate_cfg, report = convert_from("unitree_go2.usda")   # or from_physx_usd(...) / from_newton(builder)
sim = ChronoPhysics(md, B=2048, mode="accurate", physics_config=accurate_cfg)
sim.apply_domain_randomization(ChronoDR(DRConfig.sim2real_default(), B=2048, nu=md.nu), strength=0.5)
```

Or convert from the command line and auto-generate a tuned GPU training script:

```bash
chronologic-convert unitree_go2.usda --from physx --out go2_chrono.xml --gen-script train_chrono.py --gpu l4
chronologic-convert hopper_newton.json --from newton --out hopper_chrono.xml
```

*(Training on a laptop CPU integrated GPU? Prefix any command with `CHRONO_IGPU_MODE=1` on Linux/macOS or `$env:CHRONO_IGPU_MODE = "1"` in Windows PowerShell to automatically keep memory around ~256–407 MiB inside your iGPU's on-chip L2 cache.)*

---

### Step 4 — Simulate GPU Soft Bodies & Cloth (ChronoLogic V3)

ChronoLogic V3 runs **Lean-verified matrix-free GPU tetrahedral soft bodies** (coupled 2×2 Stable Neo-Hookean XPBD with interleaved contact projection) and **ISA-aerodynamic dihedral cloth** with exact two-way rigid coupling and PhysX Deformable USD / Newton soft-body importers:

```python
from chronologic import (
    AtmosphereConfig, ChronoClothGPU, ChronoSoftBodyGPU,
    SoftBodyMaterial, from_physx_deformable_usd, make_cloth_grid, make_tet_box,
)

# Batched GPU Soft Body (or load via from_physx_deformable_usd("gel.usda") / from_newton_soft_body(d))
box = make_tet_box(size=(0.2, 0.2, 0.2), divs=(3, 3, 3), center=(0.0, 0.0, 0.25),
                   material=SoftBodyMaterial(youngs_modulus=3.0e4, poissons_ratio=0.35))
sb = ChronoSoftBodyGPU(box, B=512, backend="auto", floor_z=0.0)
sb.step(50, dt=0.01, substeps=4, iters=4)
pos = sb.get_state()["pos"]   # (512, 64, 3) float32
sb.close()

# Batched GPU Cloth with ISA sea-level wind & 1-ring self-collision
cloth = make_cloth_grid(width=0.6, height=0.6, nx=10, ny=10, origin=(-0.3, -0.3, 0.50))
cl = ChronoClothGPU(cloth, B=256, backend="auto", floor_z=0.0,
                    atmosphere=AtmosphereConfig(enabled=True, elevation_m=0.0, wind_vel=(2.0, 0.0, 0.0)))
cl.step(50, dt=0.01, substeps=4, iters=4)
cl.close()
```

See the full **[ChronoLogic V3 Soft Bodies & Cloth Guide](V3_SOFT_BODY_AND_CLOTH.md)** for hydraulic-press crush, two-way dynamic rigid coupling, and 8,640-tet stress benchmarks.

---

### Step 5 — Render2Sim2Real & Non-PPO Policies (Diffusion, VLA, ACT, World Models, SAC & VLM — ChronoLogic V4.1)

Render batched RGB-D + segmentation directly on GPU, read zero-copy PyTorch views without touching CPU RAM, and wrap any non-PPO model with BF16 + CUDA Graphs:

```python
from chronologic import (
    CameraSpec, ChronoRendererGPU, CompiledPolicyAccelerator,
    ConsistencyFlowPolicyAdapter, GeomVisualSpec, ShortcutConsistencyFlowNet,
    VisualDRConfig, gpu_preprocess_rgbd, pack_geoms_for_render,
)

# 1. Headless Batched GPU PBR Render2Sim2Real (Cook-Torrance GGX + ACES Filmic, CUDA-Graphed)
cam = CameraSpec.look_at(eye=(0.0, -1.4, 1.1), target=(0.0, 0.0, 0.08), fov_y_deg=48.0, width=128, height=128)
ren = ChronoRendererGPU(B=64, n_cams=1, width=128, height=128, max_geoms=8, backend="auto")
ren.set_cameras(cam)
ren.set_visual_dr(VisualDRConfig.sim2real_default().sample_batch(64))
geoms = [GeomVisualSpec(kind="sphere", pos=(0.0, 0.0, 0.10), size=(0.10, 0.0, 0.0),
                        albedo=(0.72, 0.36, 0.30), roughness=0.35, material_mode="smooth", seg_id=1)]
ren.set_geoms(pack_geoms_for_render(geoms, B=64))
ren.render(frame_seed=0, enable_post=2)              # enable_post=2 -> ACES Filmic PBR

# 2. Zero-Copy CUDA Tensor Views -> 1-Step Consistency Flow Policy (BF16 + CUDA Graph)
views = ren.torch_views()                            # rgb_u8, depth_f32, seg_i32 directly in VRAM
rgbd_bf16 = gpu_preprocess_rgbd(views["rgb_u8"], views["depth_f32"], out_hw=(64, 64))
fast_net = CompiledPolicyAccelerator(
    ShortcutConsistencyFlowNet(cond_dim=64, action_dim=7, chunk_horizon=8).cuda().eval(),
    amp=True, use_cuda_graph=True,
)
policy = ConsistencyFlowPolicyAdapter(fast_net, action_dim=7, chunk_horizon=8, n_steps=1)
ren.close()
```

Or try it immediately in **1 click on Google Colab**:
- [V4.1 Non-PPO Fast Training & Render2Sim2Real Notebook](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_non_ppo_fast_training.ipynb)
- [V4.1 Soft Bodies, Cloth & Photorealistic VLM Eval Notebook](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_v4_softbody_and_vlm_eval.ipynb)

See the full **[ChronoLogic V4 & V4.1 Render2Sim2Real, Model Zoo & VLM Guide](V4_RENDER2SIM2REAL_AND_VLA.md)** for ACT, VLA, World Model + GPU-MPPI, FastTD3/SAC, Decision Transformer, LeRobot export, and photorealistic `Qwen2.5-VL-7B` benchmarks.

---

### Step 6 — Use Single-Pass ML Kernels, `O(1)`/`O(log T)` Linear Scan, `O(N+K)` Radix Bucketing & Pure-ISA Compute (`ChronoLogic Engine v0.1.4`)

You can call ChronoLogic's single-pass & linearized ML kernels and clean-room PTX → RDNA2 compiler directly from Python (accepting NumPy arrays OR zero-copy PyTorch GPU tensors):

```python
import numpy as np
from chronologic import ChronoMLOps

# 1. Single-pass & linearized zero-copy ML/AI kernels (23 kernels, 0 B spills)
with ChronoMLOps() as ops:
    x = np.random.randn(64, 96).astype(np.float32)
    y = ops.residual_layernorm(x)                    # 8-row/CTA zero-barrier Wave32 fast path!

    a = np.full((1, 64, 16384), 0.99, dtype=np.float32)
    b = np.random.randn(1, 64, 16384).astype(np.float32)
    h = ops.linear_scan(a, b)                        # Auto 2-pass multi-CTA O(log T) scan!

    keys = np.random.randint(0, 256, size=65536, dtype=np.uint32)
    bucketed = ops.radix_bucket(keys, num_buckets=256)  # Exact O(N+K) GPU counting-radix bucketing!

# 2. Or use standalone without physics: `pip install chronologic-engine` -> `import chronologic_engine`
```

---

### Step 7 — Benchmark Your GPU & Join the Community Leaderboard

Measure how fast **your** NVIDIA, AMD, or Apple Silicon GPU runs ChronoLogic in both `--light` and `--accurate` modes:

```bash
CHRONO_USE_GRAPH=1 chronologic-bench --light --batch-sizes 1024,4096,8192,16384 --out my_gpu_light.json
CHRONO_USE_GRAPH=1 chronologic-bench --accurate --batch-sizes 1024,4096,8192,16384 --out my_gpu_accurate.json
```

Compare your numbers against **NVIDIA RTX PRO 6000 Blackwell (`46.48M env/s`)**, **NVIDIA L4 (`14.29M env/s`)**, **AMD RX 6800S (`3.65M env/s`)**, and **Tesla T4 (`2.60M env/s`)** — and open a 1-line PR to add your GPU to the **[Community GPU Roofline Leaderboard](LEADERBOARD.md)**!

---

## 4. Glossary of Key Terms

- **MJCF (`.xml`):** MuJoCo's XML file format describing a robot's bodies, joints, masses, collision shapes, and motors.
- **DoF (Degrees of Freedom):** Independent directions a robot can move (`nq` = position coordinates including 4D root quaternion; `nv` = velocity coordinates; `nu` = actuated motors).
- **Decimation:** Number of inner physics substeps executed per single AI control action (e.g., `decimation=5` with `dt=0.004 s` = `0.02 s` control period = 50 Hz).
- **TFLOP/s:** Trillions of floating-point operations per second (measure of raw compute speed).
- **GB/s & TB/s:** Gigabytes / Terabytes per second (measure of memory bandwidth — how fast data moves between VRAM and compute cores).
- **FP32 / BF16 / FP16 / FP8:** Floating-point number sizes (32, 16, or 8 bits). Smaller numbers move 2×–4× faster over memory and unlock specialized hardware Tensor Cores while FP32 master weights preserve accuracy.
- **L2 Cache / Infinity Cache / SLC:** Ultra-fast memory built directly onto the GPU chip (2 MB – 128 MB) that bridges compute cores and slower main VRAM.
- **CUDA / HIP Graph:** A pre-recorded blueprint of hundreds of GPU kernels replayed in a single CPU call, eliminating host launch latency.
- **Sim2Sim Transfer:** Moving a robot policy between two simulators (e.g., ChronoLogic ↔ MuJoCo 4.1.0) to validate accuracy or combine fast GPU training with reference CPU/GPU evaluation.
- **Render2Sim2Real:** Generating batched domain-randomized visual observations (RGB, metric depth, semantic segmentation) directly on GPU so visuomotor policies (Diffusion, ACT, VLA, VLM) transfer cleanly to real cameras.
- **Action Chunking & Temporal Ensembling:** Predicting a short horizon of future actions `[H, A]` at once and blending overlapping predictions with convex weights (formally proven bound-preserving in ChronoLogic's Lean 4 proofs).
- **Zero-Copy CUDA View (`__cuda_array_interface__`):** Sharing raw GPU memory pointers directly between ChronoLogic's C++/CUDA kernels and PyTorch tensors so images and physics states never copy across PCIe to CPU RAM.
- **`ChronoVM` (Persistent Mega-Kernel):** A single GPU kernel that executes a sequence of row-local ML operations from a compact L2-resident bytecode buffer in one launch, eliminating intermediate VRAM writes and host launch latency.
- **Linear Scan $O(T)$ (`linear_scan`):** A parallel associative prefix-scan recurrence (`h_t = a_t * h_{t-1} + b_t`) that scales linearly with sequence length $T$ instead of quadratically ($O(T^2)$).
- **Spatial Hash $O(V)$:** Mapping 3D mesh vertices into uniform grid cells so each cloth vertex only checks its 27 neighboring cells instead of all $V$ vertices ($O(V^2)$), preserving 100% exact collision parity.
- **Clean-Room PTX → RDNA2 Compiler (`ptx_to_rdna2`):** Translates NVIDIA PTX compute assembly directly into native AMD RDNA2 machine code (`.hsaco`) in pure Python with zero external compilers and zero graphics APIs.

---

Ready to port a real MuJoCo / `rsl_rl` / `mjlab` / Isaac Lab training pipeline into ChronoLogic and tune it for your exact GPU? Continue to the **[Advanced Guide](ADVANCED_GUIDE.md)**!
