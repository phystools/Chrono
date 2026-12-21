# Chrono — Advanced Engineering & Porting Guide

This guide is for robotics engineers, RL researchers, and GPU performance engineers porting existing **MuJoCo**, **NVIDIA PhysX / Isaac Sim / Isaac Lab**, **Newton / NVIDIA Warp**, **`rsl_rl`**, **`mjlab` / `mujoco-warp`**, **Brax**, or **PyBullet / Gazebo** environments and training pipelines into **Chrono (`v2.0.0`)**.

---

## 1. Execution Model & Zero-Spill Compression Architecture

Chrono eliminates the Python/PyTorch/simulator boundary by running physics, environment logic, and PPO on **one GPU stream** and **one contiguous VRAM pool** across **CUDA (`sm_75..sm_120`)**, **ROCm (`gfx1032..gfx1200`, CDNA)**, and **Apple Metal 3/4 (`Apple7..Apple10+`)**.

### 1.1 Lossless Physics Compression (`gpu_physics.gpu` / `metal/gpu_physics.metal`)
| Buffer | Traditional SoA | Chrono v2.0.0 Layout | Savings / Impact |
|---|---|---|---|
| `S.IA` (6×6 sym inertia) | `NB × 21 × B` (`53.7 MB` @ 78b, B=8192) | **Branch-Slot Compressed** `N_BR × 21 × B_pad` (`N_BR = 4` for a 78-body dexterous humanoid) | **~19.5× smaller** active working set (`2.75 MB`), 100% lossless! |
| `S.pA` & `S.acc` | `NB × 6 × B` | **Branch-Slot Compressed** `N_BR × 6 × B_pad` (single-parent chain bodies stay in registers!) | **~13× lower** pass-2/pass-3 DRAM traffic |
| `S.vel`, `S.xpos`/`S.xquat`, `S.U_aba[15]` | Plain SoA (`32 KB` channel stride) | **Wave32 AoSoA32** `[w32][b][...][lane32]` + 4-arg `GPU_NOINLINE` pose loader | 100% coalesced 128B warp loads, L2-hot per tile (`~368 GB/s` = `123%` L4 DRAM peak) |
| `S.con_f` + `S.con_i` + `ws` | `16` floats + `3` ints (`76 B`/contact) | **Coalesced AoSoA32 12-float `float4`** `S.con_f` (`48 B`/contact), `S.con_i = nullptr` (`pack_ci(b:10, g:10, etag+4:12)`) | **-37% contact VRAM**, **-44% narrowphase time**, `0B` spill all 6 CUDA archs |
| Contact Solver | Dense global PGS / Newton | **4-Tier Level-Synchronous Register-Resident Delassus SPG** (`reg5_pack2` / `reg10_blk32` / `reg10` / `reg21` / `reg32`) | 2 envs/warp Tier-0 (`80` regs), `__match_any_sync` concurrent-branch elimination (`4×` fewer barriers), register-shuffle cone projection, multi-stream DAG |

### 1.2 PPO Memory Compression & Graph Capture (`ppo_kernels.gpu` / `chrono_ppo_host.cpp`)
- **Direct 2-Byte FP16/BF16 Hidden Pyramid:** `need_f32_hidden = !use_tc`. Forward writes `Y_tc` directly from cuBLAS/MPS (`2 B/elem`); backward keeps FP16 `dX` `1024×`-scaled (`alpha_dx = 1.0f`) so gradients stay dead-center in FP16's normal range while `elu_bwd_mul_tc_f32` unscales `prev_db_out` by `1/1024` once per block. Saves **~235 MB VRAM** and **~40% hidden-layer DRAM traffic** on FP16 GPUs & iGPUs.
- **Fused Pre-Norm + Chan ObsNorm (`prenorm_cobs_tc_and_stats_f32`):** Normalizes `r_cobs → r_cobs_tc` once before epochs while simultaneously accumulating 2D Split-M Chan mean/M2 partials into dedicated `d_onorm_scratch`. Eliminates an entire **~664 MB/iter** DRAM scan (`B=8192, T=24, Dc=844`).
- **Dynamic Scaled FP8 (`CHRONO_PPO_PRECISION=fp8_l0bf16`):** Keeps Layer-0 (raw heterogeneous observations) in exact BF16 and runs Hidden Layers 1–3 in 1-byte E4M3 FP8 Tensor Cores with 8-step delayed amax scaling, fused 128×128 SMEM gather+transpose (`fp8_gather_u8_dual_t_f32`), and cuBLASLt `BIAS` epilogue on Actor L3.
- **Optional Fused ReLU Epilogue (`CHRONO_PPO_ACTIVATION=relu`):** Uses `CUBLASLT_EPILOGUE_RELU_BIAS` directly inside cuBLASLt GEMMs, eliminating separate activation epilogue launches.
- **Static Rollout + PPO CUDA/HIP Graphs (`CHRONO_USE_GRAPH=1`):** Device-resident state stepper (`ppo_step_state_f32`) advances coprime permutation RNG, double-precision AdamW bias corrections (`bc1/bc2`), and ObsNorm sample counts on-GPU so all epochs replay in **1 driver launch**.

---

## 2. Per-GPU Microarchitectural Optimization Matrix

`gpu_sim::query_arch_tuning(profile, l2_bytes)` in [gpu_runtime.hpp](https://github.com/phystools/Chrono/blob/main/chrono/native/gpu_runtime.hpp) automatically detects silicon family and hardware L2 cache size:

| Target Silicon | Arch / ISA | L2 / Cache | Auto `phys_tile` | Auto `ppo_micro_mb` | Recommended Precision | Notes |
|---|---|---:|---:|---:|---|---|
| **NVIDIA B100 / B200 / B300** | `sm_100` / `sm_103` | 126 MB L2 | `65536` | `32768` | `fp8_l0bf16` | Native 2nd-gen FP8 TC + 8 TB/s HBM3e; `CHRONO_USE_GRAPH=1` |
| **NVIDIA RTX PRO 6000 / RTX 5090** | `sm_120` | 96–128 MB L2 | `32768` | `16384–32768` | `fp8_l0bf16` | 99 KB SMEM/SM, ≥2.7 blks/SM across 170–188 SMs, full L2 tile residency |
| **NVIDIA H100 / H200** | `sm_90` | 50 MB L2 | `32768` | `16384` | `fp8_l0bf16` | 3.35 TB/s HBM3 + 3.9 blks/SM across 132 SMs + Hopper FP8 TN GEMM |
| **NVIDIA RTX 4090** | `sm_89` | 72 MB L2 | `16384` | `16384` | `fp8_l0bf16` | 2.0 blks/SM across 128 SMs + 72 MB L2 residency |
| **NVIDIA L4** | `sm_89` | 48 MB L2 | `8192` | `8192` | `fp8_l0bf16` | 2.2 blks/SM across 58 SMs while staying inside 48 MB L2 |
| **NVIDIA A100** | `sm_80` | 40 MB L2 | `32768` | `16384` | `bf16` | 1.56–2.04 TB/s HBM2e + BF16 Tensor Cores |
| **NVIDIA T4** | `sm_75` | 4 MB L2 | `16384` (unsplit) | Full MB (`0`) | `bf16` (auto FP16 TC) | Unsplit `B=8192` (≥3.2 blks/SM) + full-MB FP16 TC (**14.0 TFLOPS**, 1.40 GB VRAM) |
| **AMD RX 6800S** | `gfx1032` | 32 MB Infinity Cache | `4096` | `8192` | Native FP16 `v_dot2c` | Wave32 DPP + `delspg_grid_mult=2` + 32 MB IC residency |
| **AMD Radeon 680M / 780M / 890M (iGPU)** | `gfx1035` / `gfx1103` / `gfx115x` | 2–4 MB L2 (DDR5 UMA) | `1024–2048` | `1024` | Native FP16 `v_dot2c` | Auto-enabled `iGPU Turbo Mode` (`CHRONO_IGPU_MODE=1`, **256 MB VRAM** @ B=1024!) |
| **Apple Silicon M1–M5** | `Apple7–Apple10+` | 16–96 MB SLC (UMA) | `1024–8192` | `2048–4096` | MPS FP16 + `simdgroup_half8x8` | Zero-copy shared buffers + `MTLBinaryArchive` disk cache |

Override any knob at runtime without recompiling:
```bash
CHRONO_USE_GRAPH=1 CHRONO_PPO_PRECISION=fp8_l0bf16 CHRONO_PHYS_TILE=8192 CHRONO_PPO_MICRO_MB=8192 python train.py
```

---

## 3. Porting Any MuJoCo MJCF Environment into Chrono

### 3.1 Supported MJCF Primitives & Checks
Use the built-in analyzer first (CLI or GUI):
```bash
chrono-studio --inspect path/to/robot.xml
```
Chrono's `extract_mujoco_model(mj_model)` supports:
- **Bodies & Topology:** Up to `128` articulated bodies (`nb <= 128`) in topological parent-before-child order.
- **Joint Types:** Floating root `free` joint (`body 0`), 1-DoF `hinge` joints (`axis`, `range`, `damping`, `armature`), and 0-DoF `weld` bodies. *(Tip: replace 3-DoF `ball` joints with 3 orthogonal `hinge` joints for identical kinematics.)*
- **Actuators:** `position` (`kp`, `kv`) and `motor` (`forcerange` / `ctrlrange` + joint-level `actuatorfrcrange`).
- **Collision Geoms:** Analytical `sphere`, `capsule`, `cylinder`, `box`, and static `plane` (`floor`).
  - *Gotcha:* If your robot MJCF uses high-poly `mesh` geoms for collision (`contype != 0`), approximate collision links with primitive `capsule`/`box`/`sphere` geoms (`group="0"`) and keep meshes visual-only (`contype="0" conaffinity="0"`). This is also best practice in MuJoCo/MJX/Isaac Lab.
- **Integrator:** Designed to match MuJoCo 4.1.0 `integrator="implicitfast"` with compliant contact `solref` and `dt=0.004s` (or `0.002s–0.005s`).

### 3.2 Verifying Open-Loop Physics Parity Before Training
Always run a 50-step open-loop comparison between `mujoco.mj_step` and `ChronoPhysics`:
```python
import mujoco, numpy as np
from chrono import extract_mujoco_model
from chrono import ChronoPhysics

m = mujoco.MjModel.from_xml_path("robot.xml")
d = mujoco.MjData(m)
hm = extract_mujoco_model(m)
sim = ChronoPhysics(hm, B=1, backend="auto")

q0, v0, u0 = m.qpos0.astype(np.float32), np.zeros(m.nv, np.float32), np.zeros(m.nu, np.float32)
d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, u0
sim.set_state(q0[None], v0[None], u0[None])

for step in range(50):
    for _ in range(5):
        mujoco.mj_step(m, d)
    sim.step(1, decimation=5, pg_iters=16)
    st = sim.get_state()
    if step in (0, 9, 49):
        pos_err_mm = np.linalg.norm(st["qpos"][0, :3] - d.qpos[:3]) * 1000.0
        q_err = np.max(np.abs(st["qpos"][0] - d.qpos))
        print(f"step={step+1:2d} | root_pos_err={pos_err_mm:.3f} mm | max_qpos_err={q_err:.5f}")
sim.close()
```

---

## 4. Porting Existing RL Training Pipelines

### 4.1 From `rsl_rl` (`OnPolicyRunner`) → `ChronoPPO`
`ChronoPPO` uses the **exact `rsl_rl==5.5.2` algorithm, observation normalizer (`eps=1e-2`), adaptive KL schedule, and checkpoint dictionary keys** (`actor_state_dict`, `critic_state_dict`, `obs_normalizer.*`, `distribution.std_param`).

```python
# Before (PyTorch + rsl_rl):
#   runner = OnPolicyRunner(env, train_cfg, log_dir, device="cuda:0")
#   runner.learn(num_learning_iterations=2000)

# After (ChronoPPO with zero-copy CUDA tensors — works with ANY GPU env!):
import torch
from chrono import ChronoPPO

ppo = ChronoPPO(
    obs_dim=env.num_obs,
    critic_dim=env.num_privileged_obs,
    act_dim=env.num_actions,
    hidden_dims=(512, 256, 128),
    num_envs=env.num_envs,
    steps_per_env=24,
    obs_normalization=True,
    learning_rate=1e-3,
    desired_kl=0.01,
    num_learning_epochs=5,
    num_mini_batches=4,
    backend="cuda",
)

# Pre-allocate rollout buffers on GPU (zero host copies!)
T, B, Dc, A = 24, env.num_envs, env.num_privileged_obs, env.num_actions
buf_obs  = torch.empty((T, B, Dc), device="cuda", dtype=torch.float32)
buf_act  = torch.empty((T, B, A),  device="cuda", dtype=torch.float32)
buf_logp = torch.empty((T, B),     device="cuda", dtype=torch.float32)
buf_mean = torch.empty((T, B, A),  device="cuda", dtype=torch.float32)
buf_std  = torch.empty((T, B, A),  device="cuda", dtype=torch.float32)
buf_val  = torch.empty((T, B),     device="cuda", dtype=torch.float32)
buf_rew  = torch.empty((T, B),     device="cuda", dtype=torch.float32)
buf_done = torch.empty((T, B),     device="cuda", dtype=torch.float32)

obs = env.reset()  # (B, Dc) CUDA tensor (first obs_dim cols = actor obs)
for it in range(2000):
    for t in range(T):
        buf_obs[t] = obs
        out = ppo.act(obs)  # ZERO-COPY CUDA tensor in -> CUDA tensors out!
        buf_act[t], buf_logp[t] = out["actions"], out["log_prob"]
        buf_mean[t], buf_std[t], buf_val[t] = out["mean"], out["std"], out["values"]
        obs, rew, done, _ = env.step(out["actions"])
        buf_rew[t], buf_done[t] = rew, done.float()
    metrics = ppo.update(buf_obs, buf_act, buf_logp, buf_mean, buf_std, buf_val, buf_rew, buf_done, obs)
    if it % 100 == 0:
        ppo.save_checkpoint(f"logs/model_{it}.pt", iteration=it)
```

### 4.2 From `mjlab` / `mujoco-warp` → Chrono
| `mjlab` / `mujoco-warp` Concept | Chrono Equivalent |
|---|---|
| `mjw.put_model(mj_model)` | `hm = extract_mujoco_model(mj_model)` |
| `mjw.make_data(mj_model, nworld=B)` | `sim = ChronoPhysics(hm, B=B, backend="auto")` |
| `for _ in range(decim): mjw.step(m, d)` | `sim.step(1, decimation=decim, pg_iters=16)` |
| `rsl_rl` `PPO` + `EmpiricalNormalization` | `ChronoPPO(..., obs_normalization=True)` |
| `torch.cuda.CUDAGraph` manual capture | `CHRONO_USE_GRAPH=1` (captures both rollout + multi-epoch PPO!) |

### 4.3 From NVIDIA PhysX / Isaac Sim / Isaac Lab USD → Chrono
Chrono provides a native zero-dependency PhysX USD importer (`from_physx_usd` / `chrono-convert`) that parses OpenUSD PhysicsSchema directly — translating `PhysicsRigidBodyAPI`, `PhysicsMassAPI`, `PhysicsRevoluteJoint`/`PhysicsFixedJoint`, **PhysX degrees → Chrono radians** joint limits, `DriveAPI` (`stiffness` → `kp`, `damping` → `kv`, `maxForce` → `forcerange`), `PhysxJointAPI` (`armature`, `jointFriction` → `coulomb_fric`, `maxJointVelocity` → `omega_max`), and `PhysicsMaterialAPI` (`staticFriction`/`dynamicFriction` → Stribeck ratio, `restitution` → Hunt–Crossley damping) into a matched `--accurate` `PhysicsConfig`:

```python
from chrono import ChronoPhysics, from_physx_usd

md, pcfg, report = from_physx_usd("unitree_go2.usda")  # binary .usd/.usdc supported via optional `usd-core`
print(report.summary())
sim = ChronoPhysics(md, B=8192, backend="auto", physics_config=pcfg)
```

Or convert from the terminal and generate a GPU-tuned training script in one command:
```bash
chrono-convert unitree_go2.usda --from physx --out go2_chrono.xml --gen-script train_chrono.py --gpu l4
```

### 4.4 From Newton / NVIDIA Warp (`newton.Model`, `ModelBuilder`, `warp.sim`) → Chrono
Drop an in-memory `newton.Model`, `newton.ModelBuilder`, `warp.sim.Model`, or JSON scene export straight into Chrono (Warp/Torch tensors are converted automatically with zero hard dependency on `warp`/`newton`):

```python
from chrono import ChronoPhysics, from_newton

# Works on live `newton.ModelBuilder`, `newton.Model`, `warp.sim.Model`, or JSON export
md, pcfg, report = from_newton(builder)
print(report.summary())
sim = ChronoPhysics(md, B=8192, backend="auto", physics_config=pcfg)
```

### 4.5 Universal 1-Line Multi-Simulator Matrix (`convert_from`)

| Source Simulator | Input Format / Object | Python 1-Liner | CLI Command |
|---|---|---|---|
| **NVIDIA PhysX / Isaac Sim / Isaac Lab** | `.usda`, `.usd`/`.usdc` (`pxr`) | `from_physx_usd("robot.usda")` | `chrono-convert robot.usda --from physx` |
| **Newton / NVIDIA Warp** | `newton.Model`, `ModelBuilder`, `warp.sim.Model`, `.json` | `from_newton(builder)` | `chrono-convert scene.json --from newton` |
| **MuJoCo-Warp / MJX** | `mujoco.MjModel`, `mjw.Model` | `from_mujoco_warp(mjw_model)` | `chrono-studio --inspect robot.xml` |
| **Brax** | `brax.System` or MJCF XML | `from_brax(sys)` | `chrono-convert brax_bot.xml --from mjcf` |
| **PyBullet / ROS** | `.urdf` | `convert_from("robot.urdf")` | `chrono-convert robot.urdf --from urdf` |
| **Gazebo** | `.sdf` | `convert_from("robot.sdf")` | `chrono-convert robot.sdf --from sdf` |

### 4.6 Maximum Performance: 100%-VRAM-Resident Fused Env Kernels
For the absolute hardware ceiling (zero Python loop between physics steps), keep your observation/reward buffers on GPU (zero-copy PyTorch CUDA/HIP tensors passed via `.data_ptr()` to `ChronoPPO.act()` and `ChronoPPO.update()`) or fuse your task's `prestep`, `poststep_rew`, `reset_envs`, and `build_obs` directly as custom CUDA/HIP/Metal kernels alongside `gpu_physics.gpu`.

---

## 5. Sim2Sim Transfer & Deployment

1. **Direct PyTorch (`rsl_rl`) Deployment:** Any `.pt` saved by `ChronoPPO.save_checkpoint()` loads directly into standard `rsl_rl` pipelines on MuJoCo 4.1.0 with zero conversion.
2. **ONNX Export (For C++ / Real-Robot Deployment):** Use **Chrono Studio → Sim2Sim Transfer** tab (or `chrono-studio --convert-ckpt model.pt --to onnx --out out.onnx`) to fuse the running observation normalizer (`(x - mean) / (std + 1e-2)`) and the 4-layer Actor MLP into a single self-contained ONNX / TorchScript graph!
3. **Multi-GPU Scaling (DDP):** Combine `chrono/ddp.py` (`fedavg_state_dicts` + `chan_merge_normalizers`) across ranks for exact synchronous parameter & `ObsNorm` averaging with zero sample-count drift.
4. **Dual-Fidelity `--light` / `--accurate`, GPU-Native `ChronoDR` & Real Motor Sys-ID:** Toggle `ChronoPhysics(..., mode="accurate")` (or `--accurate --elevation 0 --wind 0 0 0`) for Stribeck stick-slip friction, Hunt–Crossley non-adhesive viscoelastic damping, 3D torsional/rolling contact couples, back-EMF/thermal/backlash motor envelopes, and sea-level ISA aerodynamics. Fit real motor bench logs via `chrono-studio --fit-motor-data bench.csv --out char.json` and load URDF/SDF/USDA/MJCF robots directly via `load_robot_model(...)`. All contact, viscoelastic, atmospheric, motor, bit-packing, and level-synchronous tree-elimination laws are formally verified in Lean 4 (`proofs/lean4/`, `35` headline / `129` total zero-`sorry` theorems).

---

## 6. Hardware Roofline Profiling

Run the reproducible roofline benchmark suite on your target GPU:
```bash
python benchmarks/run_roofline_suite.py --backend auto --out benchmarks/roofline_out.json
```
Use the bottleneck stage to tune:
- **`PHYS` high:** Sweep `CHRONO_PHYS_TILE` (`1024..16384`) to fit `S.IA`/`S.vel`/`S.con_f` inside L2; check `pg_iters` (`8..16`).
- **`PPO` high:** Enable `CHRONO_USE_GRAPH=1`, set `CHRONO_PPO_PRECISION=fp8_l0bf16` on Ada/Hopper/Blackwell, or sweep `CHRONO_PPO_MICRO_MB` (`2048..16384`).
- **Low VRAM / iGPU:** Set `CHRONO_IGPU_MODE=1` and reduce `B` to `512–2048`.
