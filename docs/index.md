<div class="chrono-hero" markdown>
<pre class="chrono-ascii-logo" aria-label="Chrono ASCII Hourglass Logo"> _________
|_________|
 \:::::::/
  \:::::/
   \:::/
    ):(
   / . \
  / .:. \
 /:::::::\
|_________|</pre>
<div class="chrono-hero-body" markdown>

# Chrono

<p class="chrono-hero-lead">
<strong>Hardware-Roofline Multi-Vendor GPU Articulated Physics Simulator &amp; Standalone RL SDK.</strong><br>
Drop-in MuJoCo MJCF compatibility running natively on <strong>NVIDIA CUDA</strong>, <strong>AMD ROCm</strong>, <strong>Apple Silicon Metal 3/4</strong>, and <strong>CPU Integrated GPUs</strong> &mdash; scaling from 256&nbsp;MiB laptop iGPUs to multi-node H100/Blackwell clusters.
</p>

<div class="chrono-cta-row" markdown>
[Get Started (Beginner's Guide)](BEGINNER_GUIDE.md){ .md-button .md-button--primary }
[Benchmarks & Roofline](BENCHMARKS.md){ .md-button }
[Port Your Pipeline](ADVANCED_GUIDE.md){ .md-button }
[Chrono Studio](STUDIO.md){ .md-button }
</div>

</div>
</div>

---

<div class="grid cards" markdown>

-   :material-speedometer:{ .lg .middle } **Hardware-Roofline Physics**

    ---

    Branch-slot compressed World-Origin Featherstone ABA (`19.5×` smaller active inertia working set), Wave32 AoSoA32 velocities, 12-float packed contacts (`48 B/contact`), and a 3-tier register-resident Delassus SPG contact solver.

    [:octicons-arrow-right-24: Explore Benchmarks](BENCHMARKS.md)

-   :material-chip:{ .lg .middle } **Single-Source Multi-Vendor Silicon**

    ---

    `72/72` kernel ABI lockstep across **NVIDIA CUDA (`sm_75..sm_120`)**, **AMD ROCm (`RDNA2/3/4`, `CDNA`, APUs)**, and **Apple Silicon Metal 3/4 (`M1–M5+`)** with zero compile-time CUDA/HIP SDK lock-in.

    [:octicons-arrow-right-24: Hardware Matrix](ADVANCED_GUIDE.md#2-per-gpu-microarchitectural-optimization-matrix)

-   :material-brain:{ .lg .middle } **Standalone Zero-Copy GPU PPO & DDP**

    ---

    Task-agnostic `ChronoPPO` accepting NumPy arrays or zero-copy PyTorch GPU tensors, with `rsl_rl`-compatible `.pt` checkpoints, fused `cuBLASLt RELU_BIAS`, Dynamic Scaled FP8 (`fp8_l0bf16`), and exact `float64` incremental Chan DDP merging.

    [:octicons-arrow-right-24: Python & C-ABI API](AGENT_GUIDE.md)

-   :material-application-brackets:{ .lg .middle } **Chrono Studio & Sim2Sim Transfer**

    ---

    Zero-dependency local web GUI + CLI (`chrono-studio`) to inspect any MJCF robot, translate `rsl_rl` / `mjlab` / Isaac Lab / Gym configs, export fused ONNX / TorchScript policies, and verify sub-millimeter MuJoCo parity.

    [:octicons-arrow-right-24: Open Studio Guide](STUDIO.md)

</div>

---

## Verified Performance at a Glance

![Chrono v1.0 vs. Standard GPU-Accelerated MuJoCo-Warp 4.1.0](figures/chart7_chrono_vs_mujoco_warp.png)

!!! success "Headline Verified Speedups vs. CUDA-Graphed, Warning-Free `mujoco-warp 4.1.0`"
    - **26.9× faster raw physics** on a 78-body / 79-DoF articulated humanoid + dual hands (`414,802` vs. `15,429` env-steps/s on a `70W` Tesla T4; **`2.07M` substeps/s**).
    - **4.49×–4.94× faster raw physics** on a 13-body / 18-DoF quadruped (`2.47M–2.72M` vs. `550.7K` env-steps/s on Tesla T4; **`12.36M–13.61M` substeps/s**).
    - **97.8×–101.5× faster end-to-end humanoid RL training** on `1× NVIDIA H100` (`2.80M` BF16 / `2.91M` FP8 vs. `28.6K` env-steps/s), scaling to **`10.94M` env-steps/s (`382×`)** on `4× H100` DDP.
    - **iGPU Turbo Mode (`CHRONO_IGPU_MODE=1`):** Runs 1,024–2,048 parallel 78-body worlds + GPU PPO in just **`256–407 MiB`** of total memory.

---

## Quickstart

### 1. Install & Build Native Backend

```bash
git clone https://github.com/phystools/Chrono.git
cd Chrono
pip install -e .
```

=== "Linux NVIDIA CUDA"

    ```bash
    bash chrono/native/build_cuda.sh
    ```

=== "Linux AMD ROCm"

    ```bash
    bash chrono/native/build_rocm.sh
    ```

=== "Windows AMD ROCm"

    ```powershell
    powershell -ExecutionPolicy Bypass -File chrono/native/build_rocm.ps1
    ```

=== "macOS Apple Silicon (Metal 3/4)"

    ```bash
    bash chrono/native/build_metal.sh
    ```

### 2. Run Drop-In MuJoCo GPU Physics

```python
import mujoco
import numpy as np
from chrono import ChronoPhysics, extract_mujoco_model

mj_model = mujoco.MjModel.from_xml_path("your_robot.xml")
sim = ChronoPhysics(extract_mujoco_model(mj_model), B=4096, backend="auto")
sim.set_state(qpos, qvel, ctrl)                 # (B, nq), (B, nv), (B, nu) float32
sim.step(num_steps=1, decimation=5, pg_iters=16)
state = sim.get_state()                         # qpos, qvel, com, ee, act_force, max_pen, ncon
sim.close()
```

---

## Execution Pipeline Architecture

```mermaid
flowchart LR
    MJCF["MuJoCo MJCF (.xml)"] --> EXT["extract_mujoco_model()"]
    EXT --> PHYS["ChronoPhysics (100% VRAM)"]
    subgraph GPU["Single-Stream GPU Execution (CUDA / ROCm / Metal)"]
        direction TB
        PHYS --> ABA["1. Branch-Slot Featherstone ABA"]
        ABA --> NP["2. O(1) Spatial-Grid Narrowphase"]
        NP --> SPG["3. 3-Tier Register Delassus SPG"]
        SPG --> EPI["4. Semi-Implicit Epilogue"]
        EPI --> PPO["ChronoPPO (cuBLASLt / RDNA fdot2 / MPS)"]
    end
    PPO --> CKPT["rsl_rl .pt / Fused ONNX"]
    CKPT --> SIM2SIM["MuJoCo 4.1 / Real Robot Deployment"]
```
