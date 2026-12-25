# ChronoLogic — Advanced Engineering & Porting Guide

This guide is for robotics engineers, embodied-AI researchers, and GPU performance engineers porting existing **MuJoCo**, **NVIDIA PhysX / Isaac Sim / Isaac Lab**, **Newton / NVIDIA Warp**, **`rsl_rl`**, **`mjlab` / `mujoco-warp`**, **Brax**, **LeRobot / OpenVLA / Diffusion Policy**, or **PyBullet / Gazebo** environments and training pipelines into **ChronoLogic (`v4.3.0`)** and its standalone compute core **[`ChronoLogic Engine v0.2.0`](https://github.com/phystools/ChronoLogicEngine)**.

---

## 1. Execution Model & Zero-Spill Compression Architecture

ChronoLogic eliminates the Python/PyTorch/simulator boundary by running rigid physics, V3/V4.3 soft bodies & cloth, V4.3 stackless LBVH PBR rendering, `ChronoBLAS`, PPO/DDP, zero-copy PyTorch non-PPO policies, and `ChronoLogic Engine v0.2.0` linearized ML/RGB-D/VM/ISA compute kernels on **one GPU stream** and **one contiguous VRAM pool** across **CUDA (`sm_75..sm_120`)**, **ROCm (`gfx1032..gfx1200`, CDNA)**, and **Apple Metal 3/4 (`Apple7..Apple10+`)** — with **`136/136` 3-way CUDA/ROCm/Metal ABI parity**, **`441/441` HSACO builds at `0 B` spills** (`gfx1032/1035/1103`), **100% explicit `GPU_LAUNCH_BOUNDS`**, **`237` zero-`sorry` Lean 4 proofs**, and **`410/410` pytest PASS**.

### 1.1 Lossless Physics Compression & V4.1 P0 Optimizations (`gpu_physics.gpu` / `metal/gpu_physics.metal`)
| Buffer / Stage | Traditional SoA | ChronoLogic v4.1 Layout & Shipped P0 Optimizations | Savings / Impact |
|---|---|---|---|
| `S.IA` & `S.acc` (Deferred Branch-Slot Alloc) | `NB × (21+6) × B` (`53.7 MB` @ 78b, B=8192) | **Deferred Branch-Slot Allocation** (`hsim_upload_model` sizes to `max(1, M.n_br_slots)`, `N_BR = 4` for 78b humanoid) | **-34.4% total humanoid physics VRAM** (`65–524 MB` reclaimed) + **~19.5× smaller** active working set, 100% lossless! |
| `S.vel`, `S.xpos`/`S.xquat`, `S.U_aba[15]` | Plain SoA (`32 KB` channel stride) | **Wave32 AoSoA32** `[w32][b][...][lane32]` + 4-arg `GPU_NOINLINE` pose loader + **CUDA L2 Persistence Window** (`L2 >= 16 MB`) | 100% coalesced 128B warp loads, L2-hot per tile (`~368 GB/s` = `123%` L4 DRAM peak) |
| `S.con_f` + `S.con_i` + `ws` | `16` floats + `3` ints (`76 B`/contact) | **Coalesced AoSoA32 12-float `float4`** `S.con_f` (`48 B`/contact), `S.con_i = nullptr` (`pack_ci(b:10, g:10, etag+4:12)`) | **-37% contact VRAM**, **-44% narrowphase time**, `0B` spill all 6 CUDA archs |
| Contact Solver & D5 Masked Partial Reset | Dense global PGS / full-batch `ws` wipe | **4-Tier Level-Synchronous Register-Resident Delassus SPG** (`reg5_pack2`..`reg32`) + **`hypersim_reset_ws_mask_f32`** (`hsim_set_state_ex(..., clear_ws=0)` + `hsim_reset_ws_masked`) | **`46.48M` env-steps/s** on RTX PRO 6000 Blackwell; partial env resets preserve warm-starts across all `B-1` active envs! |
| V3/V4.2 Soft Bodies & Cloth (`gpu_soft_cloth.gpu`) | Global per-vert atomics + $O(V^2)$ self-collision | **Coupled 2×2 SNH XPBD + Interleaved Contact + Warp-Reduced Atomics + Exact $O(V)$ 27-Neighbor GPU Spatial Hash (`chrono_cloth_shash_build/contact`)** | **`21.82M` tet-steps/s**, **`25.90M` tri-steps/s**, folded `64×64` (`V=4,225`) in **`1.603 ms/step`** (`2.56×` wall across `213.7×` quadratic pairs!), `129.9×` CPU clearance, `3.64×` bitmask coloring |
| V4.1 Headless PBR Render2Sim2Real (`gpu_render.gpu`) | OpenGL/EGL rasterizer + per-block AABB | **`chrono_render_mesh_aabb_f32`** (`mesh_f32` SMEM `3,072→0 B`, VGPR `35→27`) + **`5,120 B` SMEM geom cache** + **2D `(16,8)` tiles** + **Cook-Torrance GGX & ACES (`enable_post=2`)** + **CUDA/HIP Graph** | **`2,322,559 FPS` (`9.51 GPix/s`)** rigid & **`1,350,315 FPS`** `+512`-tri mesh on Blackwell (`+22.0%` same-silicon A100 soft-mesh) |

### 1.2 PPO Memory Compression & Graph Capture (`ppo_kernels.gpu` / `chrono_ppo_host.cpp`)
- **Direct 2-Byte FP16/BF16 Hidden Pyramid:** `need_f32_hidden = !use_tc`. Forward writes `Y_tc` directly from cuBLAS/MPS (`2 B/elem`); backward keeps FP16 `dX` `1024×`-scaled (`alpha_dx = 1.0f`) so gradients stay dead-center in FP16's normal range while `elu_bwd_mul_tc_f32` unscales `prev_db_out` by `1/1024` once per block. Saves **~235 MB VRAM** and **~40% hidden-layer DRAM traffic** on FP16 GPUs & iGPUs.
- **Fused Pre-Norm + Chan ObsNorm (`prenorm_cobs_tc_and_stats_f32`):** Normalizes `r_cobs → r_cobs_tc` once before epochs while simultaneously accumulating 2D Split-M Chan mean/M2 partials into dedicated `d_onorm_scratch`. Eliminates an entire **~664 MB/iter** DRAM scan (`B=8192, T=24, Dc=844`).
- **Dynamic Scaled FP8 (`CHRONO_PPO_PRECISION=fp8_l0bf16`):** Keeps Layer-0 (raw heterogeneous observations) in exact BF16 and runs Hidden Layers 1–3 in 1-byte E4M3 FP8 Tensor Cores with 8-step delayed amax scaling, fused 128×128 SMEM gather+transpose (`fp8_gather_u8_dual_t_f32`), and cuBLASLt `BIAS` epilogue on Actor L3.
- **Optional Fused ReLU Epilogue (`CHRONO_PPO_ACTIVATION=relu`):** Uses `CUBLASLT_EPILOGUE_RELU_BIAS` directly inside cuBLASLt GEMMs, eliminating separate activation epilogue launches.
- **Static Rollout + PPO CUDA/HIP Graphs (`CHRONO_USE_GRAPH=1`):** Device-resident state stepper (`ppo_step_state_f32`) advances coprime permutation RNG, double-precision AdamW bias corrections (`bc1/bc2`), and ObsNorm sample counts on-GPU so all epochs replay in **1 driver launch**.

### 1.3 V4.3.0 `ChronoBLAS`, Linearized ML/RGB-D Core, `ChronoVM` Ops 9/10 & `O(L log L)` PTX→RDNA2 (`ChronoLogic Engine v0.2.0`)
All general-purpose bare-metal compute primitives ship identically in `chrono/` and standalone in **[`phystools/ChronoLogicEngine`](https://github.com/phystools/ChronoLogicEngine)** (`40/40` zero-spill kernels, `120/120` HSACOs = `0 B` spill, `317/317` pytest PASS, `0` eager `torch` imports):
- **`ChronoBLAS` (9 Zero-Spill GEMM & Fused-MLP Kernels, `chrono/blas.py` / `gpu_blas.gpu`):** Deterministic zero-atomic `float4`/`ushort4` Split-K reduction (`CBLAS_FLAG_RES_TC`, alignment-safe `CBLAS_FLAG_SCALAR_EPI`), skinny Split-K (`M=1..64`), tiled `64×64` / `128×64` FP32/TF32 & TC FP16/BF16, single-`X`-load fused `SwiGLU`, and zero-HBM persistent `MLP2` (`D_hid <= 256`). RX 6800S (`gfx1032`) verified: skinny `M=16` **`9.42×`** vs `wave32_gemv`, ViT `197×768×3072` **`3.72×`**, `4096³` **`10.00 TF` FP16 / `5.27 TF` FP32**, `SwiGLU` **`7.79 TF` FP16**, `MLP2` **`0.272 ms`**. Includes zero-`nvcc` PTX 8.x `chrono/isa/nvidia_isa.py` (`cp.async`/`ldmatrix.x4`/`mma.sync`, `96/96` structural tests PASS) and L2-flushed `benchmarks/bench_vs_cublas.py` (`cuBLAS`/`cuBLASLt`/`rocBLAS` ready; live CUDA Colab numbers not yet run — zero fabricated metrics).
- **30 Zero-Spill ML & RGB-D Kernels (`ChronoMLOps`, `gpu_ml_ops.gpu` / `metal/gpu_ml_ops.metal`):**
  - `fused_rgbd_patch_norm` (`B=16, 224², P=16, D=768`: **`4.711 ms`**, **`2.88×` GPU / `37.4×` CPU**, `0` NCHW VRAM).
  - Multi-CTA `O(log N)` `prefix_scan_u32` (`N=2,000,000`: **`0.2392 ms`**, `66.9 GB/s`, `0` uint32 diff vs `np.cumsum`).
  - Batched `O(N)` `radix_topk` (`B=64, N=65,536, K=64`: **`0.5665 ms`**, **`434.8×` vs `np.argsort`**, `0.0f` diff, `0` DRAM scratch).
  - 8-warp `attention_pool` (`B=16, T=4096, C=64`: **`0.4239 ms`**, **`5.90×`**, `1` barrier).
  - GPU RB-SOR **anisotropic depth diffusion (`0.298–0.731 ms`, `1,369–3,357 FPS`)** + outward pinhole **`depth_normals` (`0.070–0.099 ms`)**, `NaN`/`Inf` guarded, FP64 err `<= 2.38e-6`.
  - Plus `DtInvariantSmoother`, lazy `ConvShift2d`, 8-row Wave32 small-`D` norms/`dwconv1d_ln`, `O(1)`/`O(log T)` `linear_scan`, `radix_bucket`, `wave32_gemv`, and `unpack_bitplane_fwht64_bf16`.
- **`ChronoVM` v2 Ops 9/10 (`chrono/vm.py`):** 1-warp ballot+`ctz` header pre-scan, `CVM_OP_LINEAR_SCAN_STEP = 9u`, and LDS-staged `float4` `CVM_OP_WAVE32_GEMV = 10u` (**`1.34×`** on 5-op SSM+GEMV, **`1.61×` vs v1** on 8-op chains).
- **`O(L log L)` + `O(1)` Bitmask `ptx_to_rdna2.py`:** Laminar loop-interval merge + binary lifting (`4.787 → 1.475 ms` = **`3.2×`** at `L=40`) + 128-bit `_free_v_mask` aligned 1/2/4-VGPR allocator (`80 → 32` VGPRs, `797.25 GFLOPS`).

```python
import numpy as np
from chronologic import ChronoBLAS, ChronoMLOps

# Zero-copy PyTorch CUDA/ROCm tensors (.data_ptr()) OR NumPy arrays work seamlessly
with ChronoBLAS(backend="auto") as blas:
    y = blas.gemm(x, w, dtype="fp16", act="silu")                    # Auto-selects Split-K / 128x64 TC
    h = blas.fused_swiglu(x, w_gate, w_up, dtype="fp16")             # Single X load, 0 mid-layer HBM
    z = blas.persistent_mlp2_f32(x_mlp, w1, b1, w2, b2, act="gelu")  # D_hid <= 256 resident in LDS/SMEM

with ChronoMLOps(backend="auto") as ops:
    z_clean = ops.anisotropic_depth_diffuse(depth_hw, rgb_chw, iters=16, omega=1.65)
    normals = ops.depth_normals(z_clean, fx=525.0, fy=525.0)
```

Head-to-head cuBLAS/cuBLASLt/rocBLAS benchmark harness (L2-flushed cold & warm timings):
```bash
python benchmarks/bench_vs_cublas.py --cold-l2 --warm-l2 --json-out cublas_results.json
```

---

## 2. Per-GPU Microarchitectural Optimization Matrix

`gpu_sim::query_arch_tuning(profile, l2_bytes)` in [gpu_runtime.hpp](https://github.com/phystools/ChronoLogic/blob/main/chrono/native/gpu_runtime.hpp) automatically detects silicon family and hardware L2 cache size:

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
| **Apple Silicon M1–M5** | `Apple7–Apple10+` | 16–96 MB SLC (UMA) | `1024–8192` | `2048–4096` | MPS FP16/BF16 + `simdgroup_half8x8` | Zero-copy shared buffers + **V4.1 D4 family-tagged `.metallib`** (`CHRONO_APPLE_FAMILY=9/10` unlocks BF16 & Metal 4; IEEE-safe V3/V4 dispatch) |

Override any knob at runtime without recompiling:
```bash
CHRONO_USE_GRAPH=1 CHRONO_PPO_PRECISION=fp8_l0bf16 CHRONO_PHYS_TILE=8192 CHRONO_PPO_MICRO_MB=8192 python train.py
```

---

## 3. Porting Any MuJoCo MJCF Environment into ChronoLogic

### 3.1 Supported MJCF Primitives & Checks
Use the built-in analyzer first (CLI or GUI):
```bash
chronologic-studio --inspect path/to/robot.xml
```
ChronoLogic's `extract_mujoco_model(mj_model, on_mesh="warn")` supports:
- **Bodies & Topology:** Up to `128` articulated bodies (`nb <= 128`) in topological parent-before-child order, including **multiple independent free bodies (`n_free_roots >= 1`)** such as `Humanoid + Ball + Crate` with dynamic-vs-dynamic collisions and exact two-body Delassus Schur-complement coupling.
- **Joint Types:** Multiple 6-DoF `free` roots, 1-DoF `hinge` joints (`axis`, `range`, `damping`, `armature`), and 0-DoF `weld` bodies. *(Tip: replace 3-DoF `ball` joints with 3 orthogonal `hinge` joints for identical kinematics.)*
- **Actuators:** `position` (`kp`, `kv`) and `motor` (`forcerange` / `ctrlrange` + joint-level `actuatorfrcrange`).
- **Full MuJoCo 4.1 Contact Semantics:** Imports real `contype`/`conaffinity` bitmasks, `<contact><pair>` overrides (friction, `solref`, `solimp`, `margin`), `<contact><exclude>` body-pair filters, per-geom `friction`/`priority`/`solmix`/`margin`, and exact MuJoCo 4.1 `solref`/`solimp` bounce laws (both standard `(timeconst, dampratio)` and direct `(-stiffness, -damping)`), plus runtime inspection via `sim.get_contacts(env_idx=...)`.
- **Collision Geoms & Explicit `on_mesh` Handling:** Analytical `sphere`, `capsule`, `cylinder`, `box`, and static `plane` (`floor`). Collidable `mesh` geoms are never silently dropped: pass `on_mesh="warn"` (default warning + `md.skipped_geoms`), `on_mesh="error"` (raise `ValueError`), `on_mesh="bbox"` (oriented bounding-box proxy logged in `md.proxy_geoms`), or `on_mesh="ignore"`; visual-only geoms (`contype=0, conaffinity=0`) are ignored cleanly.
- **Integrator:** Designed to match MuJoCo 4.1.0 semi-implicit Euler (`0.0006–0.0447 mm` ball-bounce RMSE across damped/bouncy/direct `solref`, reproducible via `python benchmarks/mujoco_accuracy_table.py`).

### 3.2 Verifying Open-Loop Physics Parity Before Training
Always run a 50-step open-loop comparison between `mujoco.mj_step` and `ChronoPhysics`:
```python
import mujoco, numpy as np
from chronologic import extract_mujoco_model
from chronologic import ChronoPhysics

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
from chronologic import ChronoPPO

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

### 4.2 From `mjlab` / `mujoco-warp` → ChronoLogic
| `mjlab` / `mujoco-warp` Concept | ChronoLogic Equivalent |
|---|---|
| `mjw.put_model(mj_model)` | `hm = extract_mujoco_model(mj_model)` |
| `mjw.make_data(mj_model, nworld=B)` | `sim = ChronoPhysics(hm, B=B, backend="auto")` |
| `for _ in range(decim): mjw.step(m, d)` | `sim.step(1, decimation=decim, pg_iters=16)` |
| `rsl_rl` `PPO` + `EmpiricalNormalization` | `ChronoPPO(..., obs_normalization=True)` |
| `torch.cuda.CUDAGraph` manual capture | `CHRONO_USE_GRAPH=1` (captures both rollout + multi-epoch PPO!) |

### 4.3 From NVIDIA PhysX / Isaac Sim / Isaac Lab USD → ChronoLogic
ChronoLogic provides a native zero-dependency PhysX USD importer (`from_physx_usd` / `chronologic-convert`) that parses OpenUSD PhysicsSchema directly — translating `PhysicsRigidBodyAPI`, `PhysicsMassAPI`, `PhysicsRevoluteJoint`/`PhysicsFixedJoint`, **PhysX degrees → ChronoLogic radians** joint limits, `DriveAPI` (`stiffness` → `kp`, `damping` → `kv`, `maxForce` → `forcerange`), `PhysxJointAPI` (`armature`, `jointFriction` → `coulomb_fric`, `maxJointVelocity` → `omega_max`), and `PhysicsMaterialAPI` (`staticFriction`/`dynamicFriction` → Stribeck ratio, `restitution` → Hunt–Crossley damping) into a matched `--accurate` `PhysicsConfig`:

```python
from chronologic import ChronoPhysics, from_physx_usd

md, pcfg, report = from_physx_usd("unitree_go2.usda")  # binary .usd/.usdc supported via optional `usd-core`
print(report.summary())
sim = ChronoPhysics(md, B=8192, backend="auto", physics_config=pcfg)
```

Or convert from the terminal and generate a GPU-tuned training script in one command:
```bash
chronologic-convert unitree_go2.usda --from physx --out go2_chrono.xml --gen-script train_chrono.py --gpu l4
```

### 4.4 From Newton / NVIDIA Warp (`newton.Model`, `ModelBuilder`, `warp.sim`) → ChronoLogic
Drop an in-memory `newton.Model`, `newton.ModelBuilder`, `warp.sim.Model`, or JSON scene export straight into ChronoLogic (Warp/Torch tensors are converted automatically with zero hard dependency on `warp`/`newton`):

```python
from chronologic import ChronoPhysics, from_newton

# Works on live `newton.ModelBuilder`, `newton.Model`, `warp.sim.Model`, or JSON export
md, pcfg, report = from_newton(builder)
print(report.summary())
sim = ChronoPhysics(md, B=8192, backend="auto", physics_config=pcfg)
```

### 4.5 Universal 1-Line Multi-Simulator Matrix (`convert_from`)

| Source Simulator | Input Format / Object | Python 1-Liner | CLI Command |
|---|---|---|---|
| **NVIDIA PhysX / Isaac Sim / Isaac Lab** | `.usda`, `.usd`/`.usdc` (`pxr`) | `from_physx_usd("robot.usda")` | `chronologic-convert robot.usda --from physx` |
| **Newton / NVIDIA Warp** | `newton.Model`, `ModelBuilder`, `warp.sim.Model`, `.json` | `from_newton(builder)` | `chronologic-convert scene.json --from newton` |
| **MuJoCo-Warp / MJX** | `mujoco.MjModel`, `mjw.Model` | `from_mujoco_warp(mjw_model)` | `chronologic-studio --inspect robot.xml` |
| **Brax** | `brax.System` or MJCF XML | `from_brax(sys)` | `chronologic-convert brax_bot.xml --from mjcf` |
| **PyBullet / ROS** | `.urdf` | `convert_from("robot.urdf")` | `chronologic-convert robot.urdf --from urdf` |
| **Gazebo** | `.sdf` | `convert_from("robot.sdf")` | `chronologic-convert robot.sdf --from sdf` |

### 4.6 Zero-Copy GPU Bridge & 6-Family Non-PPO Pipelines (`chrono/torch_bridge.py` & `chrono/model_zoo.py`)
Beyond PPO, ChronoLogic V4.1 exposes direct zero-copy device pointers from **both** rigid physics (`hsim_get_device_ptrs()` → `[qpos, qvel, xpos, xquat, ctrl, act_force]`, `hsim_get_state_layout()`) and the headless PBR renderer (`crender_get_device_ptrs()` → `[rgb_u8, depth_f32, seg_i32, rgb_f32]`) as `__cuda_array_interface__` PyTorch CUDA tensor views — eliminating PCIe staging completely:

```python
import torch
from chronologic import (
    ACTPolicyAdapter, ACTPolicyNet, ChronoGPUReplayBuffer,
    ChronoPhysics, ChronoRendererGPU, CompiledPolicyAccelerator,
    ConsistencyFlowPolicyAdapter, DecisionTransformerAdapter, DecisionTransformerNet,
    FastTD3SACAgent, LatentRSSMWorldModel, OffPolicySACAdapter,
    ShortcutConsistencyFlowNet, WorldModelMPPIAdapter,
    gpu_preprocess_rgbd, physics_to_torch_views, renderer_to_torch_views,
)

# 1. Zero-copy GPU views directly over ChronoLogic physics & renderer VRAM (0 D2H/H2D copies)
phys_views = physics_to_torch_views(sim)              # qpos, qvel, xpos, xquat, ctrl on CUDA
ren_views = renderer_to_torch_views(ren)              # rgb_u8, depth_f32, seg_i32, rgb_f32 on CUDA
rgbd = gpu_preprocess_rgbd(ren_views["rgb_u8"], ren_views["depth_f32"], out_hw=(64, 64))

# 2. Wrap ANY PyTorch policy (ACT, 1-Step Consistency Flow, VLA, WorldModel+MPPI, FastTD3/SAC, DecisionTransformer)
#    with BF16 AMP + CUDA Graph capture (6/6 families capture cleanly on Blackwell & A100!)
fast_flow = CompiledPolicyAccelerator(
    ShortcutConsistencyFlowNet(cond_dim=128, action_dim=7, chunk_horizon=8).cuda().eval(),
    amp=True, use_cuda_graph=True,
)
policy = ConsistencyFlowPolicyAdapter(fast_flow, action_dim=7, chunk_horizon=8, n_steps=1)

# 3. 100% GPU-VRAM resident multimodal replay buffer for off-policy SAC/TD3, World Models, or Offline VLA
buf = ChronoGPUReplayBuffer(capacity=100_000, proprio_dim=24, action_dim=7, num_envs=64, rgb_shape=(64, 64, 3))
```

For full benchmarks (`321.9×` GPU RGB-D, `97.8×–152.8×` VLA, `88.5×–136.6×` ACT, `1.55M/s` 1-Step Consistency Flow, `3.40M/s` FastTD3/SAC, `630K/s` Flash-SDPA Decision Transformer) and live **`Qwen/Qwen2.5-VL-7B-Instruct`** photorealistic evaluation recipes, see **[V4 & V4.1 Render2Sim2Real & Model Zoo](V4_RENDER2SIM2REAL_AND_VLA.md)** and **[9-Silicon Architecture Audit](ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md)**.

### 4.7 Maximum Performance: 100%-VRAM-Resident Fused Env Kernels
For the absolute hardware ceiling (zero Python loop between physics steps), keep your observation/reward buffers on GPU (zero-copy PyTorch CUDA/HIP tensors passed via `.data_ptr()` to `ChronoPPO.act()` / `ChronoPPO.update()` or `physics_to_torch_views(sim)`) or fuse your task's `prestep`, `poststep_rew`, `reset_envs`, and `build_obs` directly as custom CUDA/HIP/Metal kernels alongside `gpu_physics.gpu`.

---

## 5. Sim2Sim Transfer & Deployment

1. **Direct PyTorch (`rsl_rl`) Deployment:** Any `.pt` saved by `ChronoPPO.save_checkpoint()` loads directly into standard `rsl_rl` pipelines on MuJoCo 4.1.0 with zero conversion.
2. **ONNX Export (For C++ / Real-Robot Deployment):** Use **ChronoLogic Studio → Sim2Sim Transfer** tab (or `chronologic-studio --convert-ckpt model.pt --to onnx --out out.onnx`) to fuse the running observation normalizer (`(x - mean) / (std + 1e-2)`) and the 4-layer Actor MLP into a single self-contained ONNX / TorchScript graph!
3. **Multi-GPU Scaling (DDP):** Combine `chrono/ddp.py` (`fedavg_state_dicts` + `chan_merge_normalizers`) across ranks for exact synchronous parameter & `ObsNorm` averaging with zero sample-count drift.
4. **Dual-Fidelity `--light` / `--accurate`, GPU-Native `ChronoDR`, Soft Bodies, Render2Sim2Real & 237 Lean 4 Proofs:** Toggle `ChronoPhysics(..., mode="accurate")` (or `--accurate --elevation 0 --wind 0 0 0`) for Stribeck stick-slip friction, Hunt–Crossley non-adhesive viscoelastic damping, 3D torsional/rolling contact couples, back-EMF/thermal/backlash motor envelopes, and sea-level ISA aerodynamics. Fit real motor bench logs via `chronologic-studio --fit-motor-data bench.csv --out char.json`, import rigid & deformable assets via `load_robot_model(...)` / `from_physx_deformable_usd(...)` / `from_newton_soft_body(...)`, and export multimodal trajectories via `LeRobotEpisodeWriter`. All rigid contact, MuJoCo `solref`/`solimp` & two-body Delassus Schur-complement PSD, viscoelastic, atmospheric, motor, bit-packing, level-synchronous tree-elimination, V3 Stable Neo-Hookean hyperelasticity/XPBD/deformable-contact/aero-gather, and V4 pinhole optics/BVH/Reinhard/convex action-chunking laws are formally verified in Lean 4 (`proofs/lean4/`, **`237` zero-`sorry` theorems** across 10 modules).

---

## 6. Hardware Roofline Profiling

Run the reproducible accuracy, roofline, V3/V4.3 soft-body/cloth, V4.3 render, 6-family non-PPO, `ChronoBLAS`, and E2E robotics/VLM benchmark suites on your target GPU:
```bash
python benchmarks/mujoco_accuracy_table.py
python benchmarks/run_roofline_suite.py --backend auto --out benchmarks/roofline_out.json
python benchmarks/v3_soft_cloth_bench.py --backend auto --out benchmarks/v3_out.json
python benchmarks/v4_render_and_vla_bench.py --backend auto --out benchmarks/v4_render_out.json
python benchmarks/v41_model_acceleration_bench.py --backend cuda --out benchmarks/v41_accel_out.json
python benchmarks/bench_vs_cublas.py --cold-l2 --warm-l2 --json-out benchmarks/cublas_out.json
python benchmarks/bench_e2e_robotics_vlm.py
python tests/audit_kernels.py && python tests/audit_hsaco_spills.py --all
```
Use the bottleneck stage to tune (see the full **[9-Silicon Architecture Audit & Optimization Roadmap](ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md)** for P0/P1/P2 silicon-specific blueprints):
- **`PHYS` high:** Sweep `CHRONO_PHYS_TILE` (`1024..32768`) to fit `S.IA`/`S.vel`/`S.con_f` inside L2; use `hsim_set_state_ex(..., clear_ws=0)` + `hsim_reset_ws_masked()` on partial resets; check `pg_iters` (`8..16`).
- **`RENDER` / `VLA` high:** Use `renderer.torch_views()` + `gpu_preprocess_rgbd()`, keep `n_geoms <= 64` for SMEM caching, enable CUDA Graphs via `CompiledPolicyAccelerator(..., use_amp=True, use_cuda_graph=True)`, and prefer 1-step/2-step `ConsistencyFlowPolicyAdapter`.
- **`PPO` high:** Enable `CHRONO_USE_GRAPH=1`, set `CHRONO_PPO_PRECISION=fp8_l0bf16` on Ada/Hopper/Blackwell, or sweep `CHRONO_PPO_MICRO_MB` (`2048..16384`).
- **Low VRAM / iGPU:** Set `CHRONO_IGPU_MODE=1` and reduce `B` to `512–2048`.
