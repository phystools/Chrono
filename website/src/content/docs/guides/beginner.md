---
title: "Beginner's Guide"
description: "Plain-English guide to Chrono GPU physics, RL training, compression, and Sim2Sim transfer."
---

Welcome to **Chrono**! This guide explains everything you need to understand and use Chrono — even if you have never built a robotics simulator, trained a reinforcement learning policy, or programmed a GPU before. Nothing is hand-waved: every concept is explained in plain English while preserving real engineering depth.

---

## 1. What Problem Does Chrono Solve?

Imagine teaching a humanoid robot to walk, balance, or climb a rock wall. In the real world, a robot falls, breaks hardware, and moves in real time (1 second of experience takes 1 second). To learn a difficult skill from scratch via trial and error, an AI policy often needs **tens of millions to billions of simulated steps** — equivalent to months or years of real-world practice.

Traditionally, robotics training splits into two separate pieces:
1. A **physics simulator** (like MuJoCo) that computes how gravity, motors, and contacts move the robot.
2. A **machine learning trainer** (like PyTorch + `rsl_rl`) that updates the robot's neural network brain.

Every step, traditional pipelines shuttle data back and forth between the CPU, Python, PyTorch, and the simulator. Even on GPU-accelerated simulators, copying buffers, launching thousands of tiny Python-triggered operations, and moving uncompressed 32-bit arrays to and from video memory (VRAM) wastes 70–95% of the graphics card's capability.

**Chrono fuses the physics engine, environment logic, and PPO neural-network trainer into a single, 100%-GPU-resident runtime** with:
- **Exact MuJoCo 4.1.0 physics compatibility** (reads standard MuJoCo `.xml` / MJCF robot files directly).
- **Cross-vendor GPU support** out of the box: **NVIDIA CUDA**, **AMD ROCm/HIP**, **Apple Silicon Metal**, and even **CPU Integrated GPUs (iGPUs)**.
- **Standard checkpoint compatibility**: policies trained in Chrono export directly to `rsl_rl` PyTorch `.pt` and `.onnx` formats so you can evaluate them in standard MuJoCo or deploy them to a real robot with zero code changes.

---

## 2. Core Concepts Explained Simply

### 2.1 How a Physics Simulator Works

A robot is modeled as a **tree of rigid bodies** (pelvis, torso, upper arms, forearms, hands, fingers, thighs, shins, feet) connected by **joints** (hinges that rotate around an axis, plus an optional 6-DoF "free joint" for a floating base like a humanoid or quadruped).

Every tiny slice of simulated time (called a **substep**, typically `dt = 0.004 seconds` = 250 Hz), Chrono runs four stages:

1. **Kinematics & Articulated Body Algorithm (ABA):**
   - Given the robot's current joint angles (`qpos`), joint velocities (`qvel`), and motor targets (`ctrl`), compute where every body part sits in 3D space.
   - Compute gravity, Coriolis/centrifugal forces, motor PD torques (`kp * (target - q) - kd * qd`), and joint damping.
   - Solve for each joint's free acceleration using **Featherstone's Articulated Body Algorithm (ABA)**. Why ABA? Naive physics builds a giant `nv × nv` mass matrix (`79 × 79 = 6,241` numbers) and inverts it in $O(nv^3)$ time. Featherstone ABA walks the robot tree in **linear $O(nv)$ time** — dramatically faster and exact to floating-point precision!

2. **Collision Detection (Narrowphase):**
   - Check every robot collision shape (spheres, capsules, cylinders, boxes) against the floor, walls, and obstacles (such as terrain features or grasp targets).
   - Instead of checking every shape against every wall piece in the scene, Chrono stores static obstacles in a **3D spatial voxel grid**, so each limb checks only the 1–4 objects immediately near it in $O(1)$ time.
   - Whenever two shapes overlap by a positive penetration `depth`, Chrono records a **contact point**, surface normal, and friction coefficient `mu`.

3. **Contact Constraint Solver (Delassus SPG):**
   - Without contact forces, the robot's feet would pass right through the floor.
   - Chrono builds the **Delassus matrix** — a small matrix describing how pushing at contact $i$ moves contact $j$ through the robot's connected joints — and runs a **Projected Gauss-Seidel (SPG)** solver to find exact non-penetrating normal forces and Coulomb friction cone forces (`|f_tangent| <= mu * f_normal`).
   - Chrono automatically sorts environments into 3 warp-coherent tiers (`1–10`, `11–21`, `22–32` contacts) so every GPU thread group solves its entire contact matrix inside ultra-fast **on-chip registers** with zero slow memory spills.

4. **Integration (Epilogue):**
   - Apply the solved contact impulses to the joint velocities (`qvel`) and advance the joint positions (`qpos`) forward by `dt`.
   - Usually the AI policy chooses a new action once every **control step** = `decimation` physics substeps (e.g., `5 × 0.004 s = 0.02 s`, i.e., 50 Hz control).

---

### 2.2 How Reinforcement Learning (PPO) Works

**Reinforcement Learning (RL)** teaches a robot by trial and error:
- **Parallel Environments (`B`):** Instead of simulating 1 robot, Chrono simulates **1,024 to 65,536 copies of the robot simultaneously** on the GPU.
- **Rollout (`T` steps):** Each robot observes its state (**observation**, e.g., joint angles, velocities, orientation, goal) and feeds it into a neural network called the **Actor**, which outputs a mean action plus exploration noise. The simulator steps forward and returns a **reward** (a single score measuring how well the robot performed) and a **done** flag (did the robot fall or finish?).
- **Critic & GAE (Generalized Advantage Estimation):** A second neural network called the **Critic** predicts how much future reward the robot should expect from its current state. Comparing actual rewards against the Critic's prediction gives the **Advantage** — positive if an action worked better than expected, negative if worse.
- **PPO Update (Proximal Policy Optimization):** Using the collected batch of `T × B` experiences, Chrono runs several **epochs** of mini-batch gradient updates (`AdamW`) on both networks:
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

If your simulator constantly walks back to VRAM for uncompressed data, 90% of your chefs sit idle waiting for ingredients. **Chrono v1.0 attacks this bottleneck with lossless compression and hardware-aware tiling:**

| Technique | Plain-English Explanation | Real Impact |
|---|---|---|
| **Branch-Slot Compression** | In a 78-body robot tree, 72 bodies are simple single-parent chains; only ~6 bodies are junctions where limbs branch off (pelvis, chest, palms). Chrono stores chain bodies in registers and only writes the ~6 branch junctions to scratch memory. | **~13× smaller** physics inertia working set (`53.7 MB → ~4 MB`) — **100% mathematically lossless!** |
| **AoSoA32 Warp Layout** | Groups 32 robots (one GPU warp) side-by-side in 128-byte aligned cache lines so every memory read grabs all 32 robots in a single hardware transaction. | Zero wasted cache lines; near-peak memory bus efficiency. |
| **12-Float Packed Contacts** | Packs body ID, geom ID, and hold tag into a single 32-bit integer inside a 48-byte `float4`-aligned contact record, eliminating a separate integer array completely. | **-37% contact VRAM**, **-53% active substep contact traffic**. |
| **Direct 2-Byte FP16 / BF16 & Scaled FP8** | Hidden neural network activations are stored directly in 2-byte FP16/BF16 (or 1-byte FP8 on Ada/Hopper/Blackwell) instead of converting through 4-byte FP32 buffers, while keeping weights, gradients, and AdamW optimizer moments in exact FP32. | **-40% to -60% neural memory traffic**, **-235 MB VRAM** saved. |
| **Fused Pre-Norm + ObsNorm Stats** | Normalizes observations and accumulates running mean/variance statistics in the exact same memory pass. | Eliminates an entire **~664 MB/iter** redundant VRAM scan. |
| **L2 / Infinity-Cache Tiling** | Processes physics in tiles (`512` to `32,768` envs) and PPO in micro-batches sized specifically to your exact GPU's L2 cache (from a **2 MB CPU iGPU** up to a **128 MB RTX PRO 6000 / B300**). | Keeps hot physics & neural tensors on-chip instead of spilling to RAM! |
| **Static GPU Graphs** | Captures the entire rollout and multi-epoch PPO loop into reusable GPU command graphs so the CPU launches hundreds of kernels in 1 single call. | Eliminates CPU launch stalls completely. |

#### Can Chrono Really Train on a CPU's Integrated GPU (iGPU)?
**Yes!** Normally, CPU integrated GPUs (like AMD Radeon 680M/780M/890M or Apple M1–M4 base chips) choke on RL training because system DDR5 RAM has only ~50–100 GB/s of bandwidth (6×–30× slower than a discrete GPU). Because Chrono v1.0 compresses the physics working set by ~13×, removes FP32 hidden buffers, and tiles both physics (`512–1024` envs) and PPO (`micro_mb = 1024`) to fit inside the iGPU's on-chip L2/System Level Cache, **you can train real continuous-control RL policies directly on a laptop's built-in CPU graphics** with `CHRONO_IGPU_MODE=1`!

---

### 2.4 What Is Sim2Sim Transfer?

Even if you train in Chrono at 250,000+ steps per second, you often want to **verify your trained policy in standard MuJoCo 4.1.0** (or transfer an existing `rsl_rl` / `mjlab` / Isaac Lab policy into Chrono to continue training faster). That cross-simulator handoff is called **Sim2Sim Transfer**.

Chrono makes Sim2Sim effortless because:
1. It reads standard MuJoCo `.xml` (MJCF) robot definitions directly (`extract_mujoco_model`).
2. Its physics matches MuJoCo 4.1.0 to **sub-millimeter accuracy** (`≤ 0.5 mm` single-step, `~6 mm` over 50 contact-rich steps on a 78-body humanoid).
3. Its checkpoints use the exact `rsl_rl` PyTorch `.pt` dictionary schema (plus one-click ONNX export in Chrono Studio).

---

## 3. Quickstart: Two Ways to Start in 5 Minutes

### Option A — No-Code Visual Way: **Chrono Studio GUI**

Launch the built-in local web studio (requires only standard Python 3 — zero extra web packages!):

```bash
chrono-studio
```

Your browser opens `http://127.0.0.1:8765` with three guided tabs:
1. **MJCF Inspector:** Drop in any MuJoCo `.xml` robot file to inspect its bodies, joints, actuators, compatibility, and estimated VRAM & speed across every GPU (including CPU iGPUs).
2. **Pipeline Translator:** Pick your source framework (`rsl_rl`, `mjlab`, Isaac Lab, Gymnasium/SB3) and your GPU hardware — Chrono Studio generates a ready-to-run, hardware-tuned Chrono training script with exact environment variables.
3. **Sim2Sim Transfer Staging:** Convert checkpoints (`Chrono ↔ PyTorch/rsl_rl ↔ ONNX`) and run automated one-click physics parity verification between Chrono and MuJoCo 4.1.0.

### Option B — 15 Lines of Python (Any MuJoCo Robot)

First, compile the native runtime once for your platform:
- **Linux NVIDIA CUDA:** `bash chrono/native/build_cuda.sh`
- **Windows AMD ROCm:** `powershell -ExecutionPolicy Bypass -File chrono/native/build_rocm.ps1`
- **macOS Apple Silicon Metal:** `bash chrono/native/build_metal.sh`

Then step any MuJoCo MJCF model on your GPU and train with standalone `ChronoPPO`:

```python
import mujoco
import numpy as np
from chrono import extract_mujoco_model
from chrono import ChronoPhysics
from chrono import ChronoPPO

# 1. Load any MuJoCo MJCF robot (humanoid, quadruped, robotic arm, etc.)
mj_model = mujoco.MjModel.from_xml_path("path/to/your_robot.xml")
hs_model = extract_mujoco_model(mj_model)

# 2. Create 2,048 parallel GPU physics worlds (auto-detects CUDA / ROCm / Metal / iGPU!)
B = 2048
sim = ChronoPhysics(hs_model, B=B, backend="auto")
ppo = ChronoPPO(obs_dim=hs_model.nq + hs_model.nv, act_dim=hs_model.nu, num_envs=B, steps_per_env=24)

# 3. Reset all worlds and step 50 Hz control (5 x 4ms physics substeps)
qpos = np.broadcast_to(mj_model.qpos0.astype(np.float32), (B, hs_model.nq)).copy()
qvel = np.zeros((B, hs_model.nv), dtype=np.float32)
ctrl = np.zeros((B, hs_model.nu), dtype=np.float32)
sim.set_state(qpos, qvel, ctrl)
sim.step(num_steps=1, decimation=5, pg_iters=16)

state = sim.get_state()
print("Backend:", sim.backend_name, "| Device:", sim.device_name, "| Mean contacts:", state["ncon"].mean())
sim.close()
ppo.close()
```

### Running on a Laptop CPU Integrated GPU (iGPU)

Just set one environment variable before running your script:

```bash
# Linux / macOS
CHRONO_IGPU_MODE=1 python your_train_script.py

# Windows PowerShell
$env:CHRONO_IGPU_MODE = "1"; python your_train_script.py
```

Chrono automatically shrinks tile sizes (`512–1024` envs), caps PPO micro-batches to `1024`, drops FP32 hidden buffers, and keeps the working set inside your iGPU's on-chip L2 cache.

### Choosing `--light` vs. `--accurate` Physics Modes

Chrono includes two built-in physics fidelity modes:

- **`--light` (default):** Maximum roofline throughput for fast early exploration and large-batch training.
- **`--accurate`:** Adds real-world **Stribeck stick-slip friction**, **non-adhesive Hunt–Crossley viscoelastic compliance**, **3D torsional spin & rolling contact resistance**, **electromechanical motor envelopes** (back-EMF, thermal derating, backlash, dry friction), and **ground-level ISA aerodynamics** (defaults to `0 m` elevation, `1.225 kg/m³` air density, zero wind — customizable with `--elevation` and `--wind`). Every law is formally verified in **Lean 4** (`proofs/lean4/`, `29` zero-`sorry` theorems).

```python
from chrono import ChronoDR, ChronoPhysics, DRConfig, load_robot_model

# Load MJCF (.xml), URDF (.urdf), Gazebo SDF (.sdf), or OpenUSD (.usda)
md, _ = load_robot_model("your_robot.urdf")
sim = ChronoPhysics(md, B=2048, mode="accurate")
sim.apply_domain_randomization(ChronoDR(DRConfig.sim2real_default(), B=2048, nu=md.nu), strength=0.5)
```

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
- **Sim2Sim Transfer:** Moving a robot policy between two simulators (e.g., Chrono ↔ MuJoCo 4.1.0) to validate accuracy or combine fast GPU training with reference CPU/GPU evaluation.

---

Ready to port a real MuJoCo / `rsl_rl` / `mjlab` / Isaac Lab training pipeline into Chrono and tune it for your exact GPU? Continue to the **[Advanced Guide](/Chrono/guides/advanced/)**!
