# Chrono V1–V4 Full-System Architecture Audit & 9-Silicon Optimization Roadmap

**Scope:** Primary-source microarchitectural, memory-hierarchy, ABI, and runtime audit of **Chrono V1–V4** (`chrono` v4.0.0-alpha.1) across all **85 single-source GPU kernels** (`CUDA`, `ROCm/HIP`, `Apple Metal 3/4`), zero-OpenMP dynamic C++ hosts (`chrono_physics_host.cpp`, `chrono_ppo_host.cpp`, `gpu_runtime.hpp`, `metal_backend.mm`), **213 machine-checked Lean 4 theorems**, Python SDK (`physics.py`, `ppo.py`, `soft_gpu.py`, `gym_env.py`, `render.py`, `policies.py`), and a concrete **P0 / P1 / P2 optimization roadmap across all 9 GPU/accelerator silicon families**.

---

## 1. Executive Summary & System Inventory

Chrono is structured as a single-source multi-vendor GPU engine with **strict 3-way ABI and struct lockstep** verified statically by `tests/audit_kernels.py` (`85/85` kernel parity, `0` Metal C++ lambdas, `0` unsupported `double` types in `.metal`, pure LF line endings, `0` repository hygiene leaks, and exact field-by-field `HsModelDev`/`HsStateDev` parity across `gpu_physics.gpu`, `chrono_physics_host.cpp`, and `metal/chrono_metal_common.h`).

### 1.1 Kernel & Proof Inventory (Primary-Source Verified)

| Subsystem | Source File (CUDA/HIP) | Metal Mirror | Unique Kernels | Role |
|---|---|---|---:|---|
| **V1/V2.1 Rigid Physics** | `chrono/native/gpu_physics.gpu` | `metal/gpu_physics.metal` | **9** | Branch-compressed ABA, `HsConAcc` narrowphase, 4-tier register Delassus SPG (`reg5_pack2`, `reg10_blk32`, `reg10`, `reg21`, `reg32`), fused epilogue, contact telemetry |
| **RNG & Permutations** | `chrono/native/chrono_rng_utils.gpu` | `metal/chrono_rng_utils.metal` | **2** | Counter-based Philox normal RNG, deterministic mini-batch permutation |
| **V1/V2 Standalone PPO** | `chrono/native/ppo_kernels.gpu` | `metal/ppo_kernels.metal` | **62** | FP32 SGEMM, FP16/BF16 Tensor Core / `v_dot2c` HGEMM, Dynamic Scaled FP8 E4M3/E5M2, GAE, AdamW, multi-tensor grad-norm & update, obs normalization |
| **V3 Soft Bodies & Cloth** | `chrono/native/gpu_soft_cloth.gpu` | `metal/gpu_soft_cloth.metal` | **9** | Coupled 2×2 SNH XPBD, graph-colored cloth stretch & isometric dihedral bending, ISA aerodynamics, 1-ring CSR self-collision, analytical rigid two-way coupling |
| **V4 Render2Sim2Real** | `chrono/native/gpu_render.gpu` | `metal/gpu_render.metal` | **3** | Headless batched pinhole rigid raycaster + soft shadow, watertight Möller–Trumbore deformable mesh pass, Reinhard + sRGB + Box–Muller sensor post-process |
| **Total GPU Kernels** | `chrono/native/chrono_all.gpu` | `metal/chrono_all.metal` | **85** | **100% 3-way ABI lockstep (`85/85`)** |

**Lean 4 Formal Verification (`proofs/lean4/ChronoProofs/`, `lake build`, 0 `sorry`, 0 `admit`, 0 external dependencies):**

| Module | Theorems | Verified Invariants |
|---|---:|---|
| `Algebra.lean` | `80` | Ordered-field / real arithmetic, vector & quaternion identities |
| `ContactCone.lean` | `19` | `condim=3/6` Coulomb friction cones, Stribeck bounds, Delassus SPD, `bv_decide` 32-bit contact packing |
| `AtmosphereAndMotor.lean` | `11` | ISA ground-level atmosphere, drag passivity, back-EMF torque ceiling, gearbox backlash |
| `ViscoelasticPassivity.lean` | `6` | Hunt–Crossley non-adhesion, 3D rotational couple passivity & discrete-time contractivity |
| `TreeElimination.lean` | `13` | Concurrent-branch Delassus tree elimination soundness |
| `Hyperelasticity.lean` | `25` | Lamé positivity, Stable Neo-Hookean zero rest drift, coupled 2×2 SPD Gram matrix, IPC barrier repulsion |
| `XPBDConvergence.lean` | `13` | Strict XPBD denominator positivity, singular-Jacobian boundedness, strict contraction, race-free graph coloring |
| `DeformableContact.lean` | `22` | Cloth stretch/bending potentials, $C^1$ Stribeck feasibility, exact two-way linear & angular momentum conservation |
| `Render2Sim2Real.lean` | `24` | Pinhole focal positivity, floor/sphere exact incidence & near $\le$ far ordering, Z-buffer soundness, Lambertian energy bounds, Reinhard tone mapping $\in [0, 1)$ & monotonicity, depth sensor clamping, inductive convex temporal ensembling & Rectified-Flow hull safety |
| **Total Verified Theorems** | **`213`** | **CI-gated `lake build` (`0 sorry`, `0 admit`, `0 warnings`)** |

### 1.2 Cross-Architecture Register, Shared-Memory & Zero-Spill Compilation Audit

Every one of the **85 kernels** compiles with **`0 bytes` register spills** across **all 6 NVIDIA CUDA architectures (`sm_75` through `sm_120`, `nvcc 13.0`)** and **AMD RDNA2 (`gfx1032`, AMDHSA ELF msgpack audit of `chrono_all_gfx1032.hsaco`)**:

| Architecture Target | Silicon Family | Toolchain | Kernels Audited | Max Regs / VGPRs | Max SMEM / LDS | Spill / Scratch Bytes |
|---|---|---|---:|---:|---:|---:|
| `sm_75` | NVIDIA Turing (`T4`, `RTX 20`) | `nvcc 13.0` | `85 / 85` | `165` | `16,896 B` | **`0 B`** |
| `sm_80` | NVIDIA Ampere (`A100`) | `nvcc 13.0` | `85 / 85` | `165` | `16,896 B` | **`0 B`** |
| `sm_89` | NVIDIA Ada (`L4`, `L40S`, `RTX 4090`) | `nvcc 13.0` | `85 / 85` | `167` | `16,896 B` | **`0 B`** |
| `sm_90` | NVIDIA Hopper (`H100`, `H200`) | `nvcc 13.0` | `85 / 85` | `165` | `16,896 B` | **`0 B`** |
| `sm_100` | NVIDIA Blackwell DC (`B200`, `GB200`) | `nvcc 13.0` | `85 / 85` | `167` | `16,896 B` | **`0 B`** |
| `sm_120` | NVIDIA Blackwell WS (`RTX PRO 6000`, `5090`) | `nvcc 13.0` | `85 / 85` | `165` | `16,896 B` | **`0 B`** |
| `gfx1032` | AMD RDNA2 (`RX 6800S`, `RX 6600`) | `hipcc / clang` | `85 / 85` | `150 VGPR / 102 SGPR` | `25,600 B` | **`0 B`** |

> **Audit Highlight — `sm_120` Zero-Spill Verification Catch:** During V4 bring-up, `nvcc 13.0` initially compiled `chrono_render_rigid_f32` cleanly at `54–56` registers on `sm_75..sm_100`, while `sm_120` hit its tighter register-allocation granule under `GPU_LAUNCH_BOUNDS(128)` (`48` regs, `16 B` stack frame, `28 B` spill stores, `12 B` spill loads). Collapsing `n_w(3) + d(3)` into scalar `(ndotl, ndoth, nz)` before the shadow pass, storing `depth_f32`/`seg_i32` early, fast-pathing rotationally invariant spheres, and merging cylinder/capsule side-wall intersections (`gpu_render.gpu:149-266, 402-490`) slashed register pressure (`53 → 42` VGPRs on `gfx1032`, `-21%`) and restored **`85/85 = 0 B` spill across all 6 NVIDIA targets including `sm_120`**.

#### Measured AMD RDNA2 (`gfx1032`) Hot-Kernel Register & Allocation-Cliff Audit (`chrono_all_gfx1032.hsaco`)

| Kernel | VGPR | SGPR | LDS (B) | RDNA2 Waves/SIMD (256 VGPR / 8-granule) | Microarchitectural Note |
|---|---:|---:|---:|---:|---|
| `hypersim_delassus_reg32_w32_f32` | `150` | `102` | `4,224` | `6` (`37.5%`) | `102` SGPRs sits just 4 below RDNA2's `106`-SGPR physical limit |
| `hypersim_aba_substep_f32` | `128` | `90` | `0` | `8` (`50.0%`) | Exact `128`-VGPR boundary on RDNA2; **4 VGPRs over RDNA3's `120`-VGPR 12-wave cliff** |
| `hypersim_narrowphase_f32` | `119` | `84` | `0` | `8` (`50.0%`) | Under `120`-VGPR cliff on RDNA3 |
| `hypersim_delassus_reg21_w32_f32` | `117` | `94` | `2,912` | `8` (`50.0%`) | Multi-warp `BLK_T=64` (3 barriers/level) |
| `hgemm_nt_bias_act_tc_f16` / `bwd_dx` | `101` | `40` | `25,600` | `8` (`50.0%`) | Uses `v_dot2c_f32_f16`, not RDNA3/4 WMMA |
| `hypersim_delassus_reg10_w32_f32` | `100` | `68` | `3,040` | `10` (`62.5%`) | 2 envs/block (`RegSmem<32>[2]`) |
| `hypersim_delassus_reg5_pack2_w32_f32` | `90` | `58` | `2,880` | `10` (`62.5%`) | **2 VGPRs over `88`-VGPR RDNA2 cliff** (`11 → 10` waves/SIMD) |
| `hypersim_delassus_reg10_blk32_w32_f32` | `86` | `80` | `1,520` | `11` (`68.8%`) | 1 env/warp single-warp Delassus |
| `chrono_soft_snh_color_f32` | `84` | `18` | `0` | `11` (`68.8%`) | **4 VGPRs over `80`-VGPR cliff** (`12 → 11` waves/SIMD) |
| `hypersim_epilogue_euler_f32` | `75` | `54` | `0` | `13` (`81.3%`) | Fused impulse + semi-implicit Euler |
| `hypersim_record_contacts_f32` | `70` | `46` | `0` | `14` (`87.5%`) | Contact telemetry gather |
| `chrono_cloth_bend_color_f32` | `61` | `16` | `0` | `16` (`100%`) | Dihedral bending XPBD |
| `chrono_soft_contact_f32` | `48` | `28` | `0` | `16` (`100%`) | Analytical rigid + floor contact |
| `chrono_render_rigid_f32` | `42` | `20` | `0` | `16` (`100%`) | Post-`sm_120` register compaction (`53 → 42` VGPRs) |
| `chrono_cloth_self_contact_f32` | `39` | `26` | `0` | `16` (`100%`) | `O(V^2)` self-collision |
| `chrono_soft_update_vel_f32` | `36` | `16` | `0` | `16` (`100%`) | Velocity update + rigid wrench apply |
| `chrono_render_mesh_f32` | `35` | `22` | `3,072` | `16` (`100%`) | 3 VGPRs over 32-VGPR bucket on CUDA Turing/Ampere |
| `chrono_render_post_f32` | `33` | `18` | `0` | `16` (`100%`) | **1 VGPR over 32-reg bucket** |
| `chrono_cloth_stretch_color_f32` | `31` | `18` | `0` | `16` (`100%`) | Distance stretch XPBD |
| `chrono_soft_predict_f32` / `cloth_predict` / `aero` | `21–24` | `18–30` | `0` | `16` (`100%`) | Memory-bandwidth bound |

#### Measured 6-Architecture NVIDIA `nvcc 13.0.88` Per-Kernel Register, SMEM & Spill Audit (`v4_nvcc_arch_audit.json`, `85/85 = 0 B` Spill)

| Kernel (Top 30 Physics / Soft / Render / PPO Hot Kernels) | `sm_75` | `sm_80` | `sm_89` | `sm_90` | `sm_100` | `sm_120` | SMEM (B) | Spill (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hypersim_delassus_reg32_w32_f32` | `165` | `165` | `167` | `165` | `167` | `165` | `4,224` | **`0`** |
| `hypersim_delassus_reg21_w32_f32` | `126` | `128` | `128` | `128` | `128` | `128` | `2,912` | **`0`** |
| `hypersim_aba_substep_f32` | `128` | `128` | `128` | `128` | `128` | `128` | `0` | **`0`** |
| `hypersim_narrowphase_f32` | `126` | `126` | `126` | `126` | `127` | `127` | `0` | **`0`** |
| `hypersim_delassus_reg10_w32_f32` | `96` | `96` | `96` | `96` | **`126`** | **`118`** | `3,040` | **`0`** |
| `hypersim_delassus_reg10_blk32_w32_f32` | `104` | `96` | `96` | `96` | **`123`** | **`124`** | `1,520` | **`0`** |
| `hypersim_epilogue_euler_f32` | `104` | `106` | `108` | `106` | `96` | `101` | `0` | **`0`** |
| `hgemm_nt_bias_act_tc_f16` | `64` | `64` | `64` | `73` | **`91`** | **`91`** | `12,800` | **`0`** |
| `hypersim_record_contacts_f32` | `80` | `85` | `85` | `85` | `72` | `72` | `0` | **`0`** |
| `sgemm_nt_bias_act_f32` | `64` | `70` | `64` | `64` | `80` | `80` | `12,800` | **`0`** |
| `hypersim_delassus_reg5_pack2_w32_f32` | `80` | `80` | `80` | `80` | `78` | `80` | `2,880` | **`0`** |
| `chrono_soft_snh_color_f32` | `72` | `72` | `72` | `72` | **`80`** | **`80`** | `0` | **`0`** |
| `hgemm_nn_bwd_dx_tc_f16` | `68` | `66` | `64` | `75` | `72` | `72` | `12,800` | **`0`** |
| `chrono_cloth_bend_color_f32` | `63` | `56` | `55` | `55` | `56` | `56` | `0` | **`0`** |
| `chrono_soft_contact_f32` | `50` | `47` | `48` | `48` | `56` | `56` | `0` | **`0`** |
| `fp8_bias_act_bf16_to_e4m3_f32` | `54` | `48` | `48` | `43` | `48` | `53` | `16,896` | **`0`** |
| `fp8_elu_bwd_bf16_to_e5m2_f32` | `52` | `40` | `48` | `40` | `40` | `48` | `16,896` | **`0`** |
| `chrono_render_rigid_f32` | `45` | `43` | `46` | `46` | **`40`** | **`40`** | `0` | **`0`** |
| `chrono_render_mesh_f32` | `38` | `40` | `40` | `40` | `40` | `40` | `3,072` | **`0`** |
| `chrono_cloth_self_contact_f32` | `40` | `39` | `39` | `39` | `39` | `39` | `0` | **`0`** |
| `chrono_soft_update_vel_f32` | `37` | `32` | `37` | `32` | `32` | `40` | `0` | **`0`** |
| `chrono_cloth_stretch_color_f32` | `36` | `32` | `37` | `34` | `34` | `36` | `0` | **`0`** |
| `chrono_render_post_f32` | `35` | `35` | `35` | **`32`** | **`32`** | `34` | `0` | **`0`** |
| `chrono_cloth_aero_f32` | `30` | `28` | `29` | `32` | `30` | `30` | `0` | **`0`** |

> **Key Blackwell (`sm_100`/`sm_120`) Empirical Finding:** Notice that `hypersim_delassus_reg10_w32_f32` (`96 → 126/118` regs), `hypersim_delassus_reg10_blk32_w32_f32` (`96 → 123/124` regs), `hgemm_nt_bias_act_tc_f16` (`64 → 91` regs), and `chrono_soft_snh_color_f32` (`72 → 80` regs) exhibit a **+11% to +42% register jump specifically on Blackwell `ptxas`** (`nvcc 13.0.88`). Adding Blackwell-aware `__launch_bounds__` / register-lifetime tightening on `reg10` recovers an entire occupancy tier on `sm_100`/`sm_120`, while trimming just 2–3 registers from `chrono_render_post_f32` (`35 → 32` regs on `sm_75/80/89`, `34 → 32` on `sm_120`) hits the 32-register 100%-occupancy bucket universally!

---

## 2. Critical Primary-Source Defects & Correctness Gaps Found During Audit

Six concrete cross-backend/runtime defects were identified directly from primary sources during this audit. The **4 surgical zero-`.gpu`-impact defects (`D1`, `D2`, `D3`, `D6`) were patched immediately in Chrono V4** (preserving our `85/85 = 0 B` spill `sm_75..sm_120` compilation audit bit-for-bit), while `D4` and `D5` are queued alongside the V4.1/V5 optimization sprint:

| # | Status | Severity | File & Exact Line Range | Defect & Observed Consequence | Resolution |
|---:|---|---|---|---|---|
| **D1** | **FIXED in V4** | **P0 (macOS Blocker)** | `chrono/native/metal/ppo_kernels.metal:11` | Wrote stale `#include "hypersim_metal_common.h"` instead of `"chrono_metal_common.h"`, causing `metal_backend.mm:214-220` (`preprocess_metal_source`) to fail opening the header at runtime. | Patched to `#include "chrono_metal_common.h"`. |
| **D2** | **FIXED in V4** | **P0 (Metal Precision)** | `chrono/native/metal_backend.mm:259-270` | `is_physics_or_env_kernel()` matched only `"hypersim_"`, routing all 9 V3 deformable kernels and 3 V4 render kernels to `MTLMathModeFast` instead of `MTLMathModeSafe` and dropping SIMD-multiple dispatch flags. | Added `chrono_soft_`, `chrono_cloth_`, `chrono_render_` prefixes to IEEE-safe & SIMD-multiple classification. |
| **D3** | **FIXED in V4** | **P1 (Env-Var Bug)** | `chrono/native/gpu_runtime.hpp:110` | `hs_is_igpu_mode_env()` ignored `CHRONO_IGPU_MODE=1`. | Updated to check `CHRONO_IGPU_MODE`. |
| **D4** | **Planned (V4.1)** | **P1 (Metal M3–M5 Perf)** | `chrono/native/build_metal.sh:36` & `chrono/autotune.py:154-162` | Offline `build_metal.sh` hardcodes `-DHS_APPLE_FAMILY=7 -DHS_HAS_BF16=0 -DHS_HAS_METAL4=0 -DHS_HAS_MPP_MATMUL=0` into `chrono_all.metallib`, and `autotune.py` prefers `.metallib` over runtime `.metal` compilation whenever newer — silently disabling Apple9/Apple10 BF16, Metal 4, and MPP matmul on M3/M4/M5 Macs. | Build arch-tagged `.metallib` (`apple7`, `apple9`, `apple10`) or gate `.metallib` selection on `supportsFamily(.apple9)`. |
| **D5** | **Planned (V4.1)** | **P1 (RL Reset Perf & Warm-Start Loss)** | `chrono/gym_env.py:307-320` & `chrono/native/chrono_physics_host.cpp:855` | Whenever *any* single environment in a batch of `B` resets (`np.any(done)`), `ChronoVecEnv.step()` calls `sim.set_state(q_next, v_next, None)` which runs CPU `aos_to_soa` over all `B` rows AND executes `memset_async(ctx->S.ws_nc, 0, B * sizeof(int32_t))` — **wiping Delassus SPG warm-starts for all `B - 1` non-resetting environments**. | Add a masked GPU reset kernel `hsim_reset_masked(mask_dev, q0, v0)` that zeroes `ws_nc[e]` and resets `qpos`/`qvel` solely for `mask[e] != 0`. |
| **D6** | **FIXED in V4** | **P1 (V4 Gym Wrapper Sync)** | `chrono/render.py:1796-1799` & `chrono/gym_env.py:276, 290-331` | `ChronoRenderVecEnv._extract_geoms()` previously read stale `env._qpos` on wrapped `ChronoVecEnv` instances that did not refresh `_qpos` inside `step()`. | Updated `ChronoRenderVecEnv` to sync live poses via `env.sim.read_state()` / `env.get_qpos()` fallback with unit test coverage in `test_chrono_v4_render_vla.py` (V4.1 adds direct on-device `S.xpos`/`S.xquat` sync). |

---

## 3. Deep Subsystem-by-Subsystem Bottleneck Audit

```mermaid
flowchart LR
    subgraph Physics ["V1/V2.1 Rigid Physics (gpu_physics.gpu)"]
        ABA["k_aba (AoSoA32, 1 thr/env)"] --> NP["k_narrow (HsConAcc, 1 thr/env)"]
        NP --> T0["reg5_pack2 (2 env/warp)"]
        NP --> T1["reg10_blk32 / reg10"]
        NP --> T2["reg21 (BLK_T=64) / reg32 (BLK_T=96)"]
        T0 & T1 & T2 --> EPI["k_epilogue (Fused Impulse+Euler)"]
    end
    subgraph Soft ["V3 Deformable (gpu_soft_cloth.gpu)"]
        SP["predict -> 33-color SNH/Cloth -> contact (12 atomics/v) -> vel"]
    end
    subgraph Render ["V4 Render2Sim2Real (gpu_render.gpu)"]
        RR["rigid_f32 (O(G) x2 rays)"] --> RM["mesh_f32 (128x redundant AABB + O(T))"]
        RM --> RP["post_f32 (rgb_f32 round-trip)"]
    end
    subgraph Policy ["PPO (ppo_kernels.gpu) & Non-PPO VLA/Diffusion (policies.py)"]
        PPO["cuBLASLt / HGEMM / FP8 + GAE + AdamW"]
        VLA["NumPy CPU Resize + Per-Env Python Loop (No DLPack Fast Path)"]
    end
    Physics -. "D2H + CPU aos_to_soa (D5/D6)" .-> Render
    Soft -. "Blocking sync_stream + D2D copy" .-> Render
    Render -. "D2H NumPy staging" .-> VLA
    Physics -. "D2D copy + sync_stream" .-> PPO
```

### 3.1 Rigid Physics Kernels (`gpu_physics.gpu`, `chrono_physics_host.cpp`)

1. **Pre-Model Over-Allocation of `S.IA` and `S.acc` (`chrono_physics_host.cpp:415-420`):**
   `hsim_create_generic()` allocates `S.IA = NB * 21 * Bs_pad` and `S.acc = NB * 6 * Bs_pad` *before* `hsim_upload_model()` inspects the kinematic tree and computes `M.n_br_slots` (`4` for a 78-body humanoid, `1` for a 13-body quadruped). Although `k_aba` only touches `[0..M.n_br_slots-1]` in VRAM (saving L2 traffic at runtime), the unused slots permanently consume VRAM:

   | Robot Model | Batch `B` | Allocated Physics VRAM | Optimal Deferred-Slot VRAM | Wasted `S.IA + S.acc` VRAM | Active L2 Working Set |
   |---|---:|---:|---:|---:|---:|
   | **Quadruped (`13b / 18-DoF`, `n_br=1`)** | `16,384` | `101.12 MB` | `79.89 MB` | **`21.23 MB` (`21.0%`)** | `36.11 MB` |
   | **Quadruped (`13b / 18-DoF`, `n_br=1`)** | `32,768` | `202.24 MB` | `159.78 MB` | **`42.47 MB` (`21.0%`)** | `72.22 MB` |
   | **Humanoid (`78b / 79-DoF`, `n_br=4`)** | `1,024` *(iGPU)* | `23.81 MB` | `15.63 MB` | **`8.18 MB` (`34.4%`)** | `10.65 MB` |
   | **Humanoid (`78b / 79-DoF`, `n_br=4`)** | `8,192` | `190.48 MB` | `125.01 MB` | **`65.47 MB` (`34.4%`)** | `85.20 MB` |
   | **Humanoid (`78b / 79-DoF`, `n_br=4`)** | `32,768` | `761.92 MB` | `500.04 MB` | **`261.88 MB` (`34.4%`)** | `340.80 MB` |
   | **Humanoid (`78b / 79-DoF`, `n_br=4`)** | `65,536` | `1,523.84 MB` | `1,000.08 MB` | **`523.76 MB` (`34.4%`)** | `681.60 MB` |

   *(Note: `S.pA` must remain `NB * 6 * Bs_pad` because the Delassus pre-scatter writes full body wrenches at `gpu_physics.gpu:3295`; deferring `S.IA` and `S.acc` allocation until `hsim_upload_model()` immediately recovers `34.4%` of humanoid physics VRAM with zero kernel math change.)*

2. **Delassus `S.U_aba` Stride Mismatch (`gpu_physics.gpu:765, 2265-2285, 2948-2968`):**
   `S.U_aba` uses Wave32 AoSoA32 layout `[w32][b][15][lane32]`, which yields 100% coalesced 128 B transactions inside `k_aba` (where 32 threads in a warp map 1-to-1 to 32 consecutive environments). Inside Delassus (`reg5/10/21/32`), however, 16, 32, 64, or 96 threads cooperate on **one single environment `e`**, so reading `su_b[0<<5 .. 13<<5]` strides by **128 B per float** — touching **14 separate 128 B cache lines (`1,792 B`) to fetch `56 B` (`3.1%` cache-line utilization)** unless peer environments in the same `w32` group co-execute concurrently in L2. By contrast, `S.L_root` (`gpu_physics.gpu:2332`) is already stored contiguously per environment (`21` floats = 1–2 cache lines). Storing `S.U_aba` in a compact per-env layout `[e][b][16]` (aligned to `float4` / `LDG.128` or Blackwell `LDG.256`) eliminates cache-line thrashing in Delassus at the cost of a single warp-transpose on write in `k_aba`.

3. **Delassus Multi-Warp Barriers & Unconditional Empty-Tier Launches (`gpu_physics.gpu:1752-1754, 1953, 2313-2325`; `chrono_physics_host.cpp:951-964`):**
   - Exact shared-memory footprints (note stale inline comments at `gpu_physics.gpu:1752-1754`): `HsDelassusReg5Smem` = `720 B × 4` (`2,880 B`), `RegSmem<32>` = `1,520 B` (`×2` in `reg10_w32` = `3,040 B`), `RegSmem<64>` (`reg21`) = `2,912 B`, `RegSmem<96>` (`reg32`) = `4,224 B`.
   - `reg21` (`BLK_T=64`) and `reg32` (`BLK_T=96`) cannot use single-warp `__match_any_sync` across warps, so they fall back to **3 `__syncthreads()` barriers per tree depth level** plus an `O(BLK_T)` shared-memory `sb[]` scan (`gpu_physics.gpu:2313-2325`).
   - Host dispatch (`chrono_physics_host.cpp:951-964`) unconditionally launches all 4 tiers across 3 streams (`stream`, `stream_t1`, `stream_t2`) + 3 cross-stream events on *every* substep even when 3 tiers have `qcnt == 0` (e.g., quadrupeds only populate `reg5`). Replacing empty launches with **CUDA 12.4+ Graph Conditional Nodes** (`CU_GRAPH_COND_TYPE_IF`) or a single **persistent megakernel work-stealing dispatcher** eliminates empty-grid tail latency and cross-stream event bubbles.

4. **Missing Zero-Copy Device-Pointer C-ABI (`chrono_physics_host.cpp:313-329, 835-866, 1057-1103`):**
   `hsim_set_state()` and `hsim_get_state()` heap-allocate `std::vector<float> tmp`, perform single-threaded CPU `aos_to_soa` / `soa_to_aos` transposes, and execute up to **11 blocking `memcpy_d2h` calls** per `get_state()`. Exposing `hsim_get_device_ptrs()` + GPU `aos <-> soa` transpose kernels eliminates PCIe/CPU staging entirely for RL, VLA, and V4 rendering.

---

### 3.2 V3 Soft Bodies & Cloth Kernels (`gpu_soft_cloth.gpu`, `chrono_physics_host.cpp:1300-1961`)

1. **Uncoalesced AoS `(B, V, 3)` Layout & Env-Outer Thread Indexing (`gpu_soft_cloth.gpu:42-52, 277-296, 795-809`):**
   All V3 vertex buffers use `(B, V, 3)` AoS, and color-solving kernels compute `gid = b * color_cnt + k` (with integer divisions `gid / color_cnt`, `gid / V` at lines `190, 277, 447, 795, 854, 942`). Adjacent threads within a 32-lane warp therefore process **different tetrahedra/edges `ti` in the same environment**:
   - Mesh topology (`tets`, `dm_inv`, `rest_vol`, `inv_mass`) cannot be scalar-broadcast via SGPR/Uniform Registers.
   - Vertex position reads/writes (`pos[b, v, 0..2]`) scatter across random `12 B` strides (non-coalesced 32-byte sectors).
   - **Fix:** Transpose vertex state to **AoSoA32 `[V][3][B/32][32]`** (or SoA `[3][V][B]`) with `b` as the fastest-varying dimension (`gid = k * B + b`). Every warp then solves the *same* tetrahedron/edge across 32 environments simultaneously — achieving **100% coalesced 128 B transactions** and **uniform scalar-broadcast** of all mesh topology & rest matrices (`dm_inv`, `rest_vol`, `inv_mass`), while eliminating all 6 integer divisions via 2D grids `(ceil(B/32), color_cnt)`.

2. **Graph-Coloring Kernel-Launch Storm (`chrono_physics_host.cpp:1472-1497, 1827-1871`):**
   A `3×3×3` tetrahedral box (`135` tets) produces **`33` graph colors** → `33 × 4 iters × 4 substeps = 528` kernel launches per `step()` (many tail colors contain only `1–4` tets, starving 108-SM A100 / 188-SM Blackwell SMs). Switching to **chebyshev-accelerated Jacobi XPBD** (1 launch/iter instead of 33) or **persistent per-environment block-cooperative XPBD** (loading all `64–256` vertices into SMEM once and iterating all 33 colors in-SMEM across 4 substeps) slashes launches from **`528 → 1`** (`>4×` speedup at `B >= 512`).

3. **12 Contended Global `atomicAdd`s per Penetrating Vertex (`gpu_soft_cloth.gpu:549-561`):**
   `chrono_soft_contact_f32` executes an unculled `O(R)` linear loop over all rigid primitives (`L487`), calling `csoft_qnorm` per vertex per rigid (`L493`), and emits **12 global `atomicAdd`s** (`6` to `rb_imp_sub` + `6` duplicate writes to `rb_imp_step`) with zero warp reduction. Performing warp-level `__shfl_down_sync` reduction before 1 atomic per warp and deferring `rb_imp_step += rb_imp_sub` to `chrono_soft_update_vel_f32` cuts atomic contention by **`~64×`**.

4. **Cloth Aerodynamics & `O(V^2)` Self-Collision (`gpu_soft_cloth.gpu:682-690, 960-994`):**
   `chrono_cloth_aero_f32` issues **9 global `atomicAdd`s per triangle** (gather-from-incident-tris eliminates all atomics). `chrono_cloth_self_contact_f32` scans `for j in 0..V-1` directly from global AoS memory with zero SMEM vertex tiling and zero spatial hash — fine at `V=121`, but catastrophic for `V >= 1,024` (`1M+` global checks/env). Adding SMEM 128-vertex tiling + 3D spatial hash cell lists makes self-collision `O(V)`.

---

### 3.3 Standalone PPO & V4 Render2Sim2Real / VLA / Diffusion Runtime

#### A. PPO Runtime (`ppo_kernels.gpu`, `chrono_ppo_host.cpp`, `chrono/ppo.py`)
- **Zero-Copy Staging Overhead (`chrono/ppo.py:225`, `chrono_ppo_host.cpp:2252-2295`):** `chrono/ppo.py:225` checks only `torch.Tensor.is_cuda` (missing Apple MPS and zero-copy DLPack), allocates **5 fresh `torch.empty` output tensors** on every `act()` call, and `hstr_ppo_act` performs 5 D2D copies + an unconditional `sync_stream`. Similarly, `hstr_ppo_update` D2D-copies all 9 rollout buffers (`obs`, `act`, `logp`, `mean`, `std`, `val`, `rew`, `done`, `last_obs`) into internal staging even when caller tensors already live in contiguous VRAM.
- **GEMM / Precision Gaps (`gpu_runtime.hpp:424, 753, 1541-1542`; `ppo_kernels.gpu:11-17, 2452`):**
  - FP8 `cuBLASLt` (`gpu_runtime.hpp:1541-1542`) currently runs plain `E4M3 × E4M3 → BF16` without fused `CUBLASLT_EPILOGUE_RELU_BIAS` / `GELU_BIAS` or Blackwell `MXFP8`/`NVFP4` block scaling.
  - AMD RDNA3/4 (`gfx1100`/`gfx1200`) still executes RDNA2 `v_dot2c_f32_f16` dot-product loops instead of Wave32 `wmma_f32_16x16x16_f16/bf16`.
  - Windows ROCm disables `hipBLASLt`/`rocBLAS` (`gpu_runtime.hpp:424, 753`) to avoid loading incompatible `amdhip64_7.dll` — leaving custom HIP HGEMM as the sole GEMM path on Windows AMD GPUs.

#### B. V4 Render2Sim2Real (`gpu_render.gpu`, `chrono_physics_host.cpp:2112-2445`, `chrono/render.py`)
- **Linear `O(G)` Global Geom Scan Twice per Pixel (`gpu_render.gpu:379-386, 444-451`):** `chrono_render_rigid_f32` scans all `n_geoms` from global memory for the primary ray and *again* for the shadow ray, calling `cr_qnorm` per non-sphere primitive (`L261`) with **zero `__shared__` geom caching** (`20 floats = 80 B/geom` → `64` geoms fit in just `5,120 B` SMEM!). Launching 1D `128×1` scanlines (`L343-351`) causes 3 integer divisions per pixel and higher ray divergence than 2D `16×8` pixel tiles.
- **128× Redundant AABB Reduction in `chrono_render_mesh_f32` (`gpu_render.gpu:520-559, 595-624`):** Every 128-pixel threadblock recomputes the full per-environment mesh AABB over all `n_verts` using `3,072 B` SMEM + **8 `__syncthreads()` barriers**! For a `128×128` camera (`128` blocks/env), the exact same AABB is recomputed **128 times per frame** (256 times for 2 cameras), followed by an unaccelerated `O(T)` global triangle scan with zero SMEM triangle batching and zero LBVH. Computing the `B` per-env AABBs once (1 tiny `B`-block kernel or fused into `chrono_soft_update_vel_f32`) eliminates `128×` wasted vertex traffic and `3,072 B` SMEM/block.
- **Unfused Post-Process & Missing Graph Capture (`gpu_render.gpu:654-724`; `chrono_physics_host.cpp:2291, 2327, 2362-2411`):**
  - When `enable_mesh == 0` (rigid-only rendering), splitting `chrono_render_rigid_f32` and `chrono_render_post_f32` forces an unnecessary `12 B/px` (`rgb_f32`) VRAM write + read round-trip (`393 MB` traffic at `B=1024, C=2, 128×128`). Fusing post-processing into `chrono_render_rigid_f32` for rigid-only scenes eliminates `rgb_f32` traffic completely.
  - `crender_render()` (`chrono_physics_host.cpp:2362-2411`) has **no CUDA/HIP Graph capture** and calls unconditional `sync_stream(ctx->stream)` every frame.
  - `crender_sync_mesh_from_soft()` / `crender_sync_mesh_from_cloth()` (`L2291, L2327`) execute host-blocking `sync_stream` + D2D `memcpy` instead of a GPU-side event wait (`cuStreamWaitEvent`) + zero-copy pointer aliasing.
- **CPU Bottlenecks in V4 Non-PPO Policy Adapters (`chrono/policies.py:38-83, 282-330, 440-493, 627-641`):**
  - `_resize_images_bilinear()` (`L52-83`) runs pure NumPy on CPU; `VLAAdapter.preprocess()` (`L440-493`) forces `_to_numpy()` D2H transfers even when `crender_get_device_ptrs()` already holds `rgb_u8` / `depth_f32` in VRAM!
  - `ActionChunkingWrapper.act()` (`L306-328`) and `VLMPlannerAdapter.act()` (`L627-641`) iterate over `range(B)` in Python. Vectorizing temporal ensembling in PyTorch/NumPy and wrapping `crender_get_device_ptrs()` via zero-copy **DLPack (`__dlpack__`)** eliminates the entire CPU↔GPU bottleneck for high-throughput VLA/Diffusion training & evaluation.

---

### 3.4 Cross-Backend & Host Dispatch (`gpu_runtime.hpp`, `metal_backend.mm`)

1. **Unused CUDA L2 Cache Residency Pinning (`gpu_runtime.hpp:1291`):** `gpu_runtime.hpp` already queries `CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE` (attribute `38`) but never invokes `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, ...)` or `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` to pin `HsStateDev` active arrays (`qpos`, `vel`, `ws_lam`, `con_f`) and `geom_data` on L2-rich Ada (`48–96 MB`), Hopper (`50 MB`), and Blackwell (`96–128 MB`) GPUs.
2. **Metal Per-Dispatch Full Buffer Barrier (`metal_backend.mm:1078, 1090, 1128-1161`):** Because kernel pointers pass raw 64-bit `gpuAddress` inside 512 B `setBytes` argument packets, Metal's automatic hazard tracker cannot see buffer dependencies — forcing `metal_backend.mm:1156-1159` to issue `[enc memoryBarrierWithScope:MTLBarrierScopeBuffers]` after *every* dispatch, serializing independent streams (`reg5`/`reg10`/`reg21`/`reg32` tiers!). Furthermore, `memcpy_h2d_async` and `memcpy_d2h_async` (`L1078, L1090`) call `wait_stream()`, blocking the host thread. Migrating to `MTLHeap` + explicit `MTLBuffer` bindings or **Metal 4 `MTL4CommandAllocator` + residency sets** unlocks true multi-tier concurrency and zero-copy UMA handoff.
3. **ROCm Architecture Coverage (`build_rocm.sh:16`):** Default `ROCM_ARCHS` omits `gfx90a` (MI250X) and `gfx1150`/`gfx1151` (Ryzen AI Strix Point / Strix Halo Radeon 890M/8060S).
4. **Windows `amdhip64_6.dll` ABI & 2-Second TDR Safety (`gpu_runtime.hpp:118-126`):** Dynamically pinning `amdhip64_6.dll` guarantees crash-free Windows ROCm operation, while `CHRONO_USE_GRAPH=1` on Windows WDDM must chunk substeps below `~300 ms` per submission to prevent the 2-second Windows TDR reset.

---

## 4. Architecture-by-Architecture Deep Optimization Matrix (All 9 Silicon Families)

> **Methodology Note:** Hardware figures are official vendor specifications; current bottlenecks cite primary-source findings from Sections 1–3; projected speedups are engineering estimates grounded in measured roofline arithmetic intensity and memory traffic reductions.

### 4.1 NVIDIA Blackwell (`sm_120` RTX PRO 6000 / RTX 5090 & `sm_100` B200 / GB200)
- **Hardware Specs:** `sm_120` (RTX PRO 6000: `188` SMs, `96 GB` GDDR7 @ `1.8 TB/s`, `128 MB` L2, `99 KB` SMEM/SM, 5th-gen Tensor Cores FP4/FP8, `LDG.256`, 4th-gen RT Cores); `sm_100` (B200: `148–160` SMs, `192 GB` HBM3e @ `8 TB/s`, `128 MB` L2, `228 KB` SMEM/SM, `tcgen05` 2-CTA MMA + Tensor Memory `TMEM`, TMA, Thread Block Clusters + DSMEM, NVLink-C2C on GB200).
- **Current Measured Bottlenecks:** Already hits **`46.48M` env-steps/s** (`232.41M` substeps/s) quadruped physics on RTX PRO 6000 (`85/85 = 0 B` spill on both `sm_100` and `sm_120`), but suffers from empty multi-tier Delassus launches, unpinned 128 MB L2, unused `LDG.256` / TMA / `tcgen05`, 528-launch V3 color storms starving 188 SMs, and host-synced Render2Sim2Real → VLA transitions.
- **Prioritized Optimizations:**
  - **P0 — 128 MB L2 Residency Pinning (`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`) + Deferred `S.IA`/`S.acc` Allocation:** Pin the entire `72.2 MB` (`B=32,768` quadruped) or `85.2 MB` (`B=8,192` humanoid) active physics working set + V4 `geom_data` into Blackwell's `128 MB` L2. **Projected:** **`+15–25%`** physics, **`+30%`** V4 rigid render.
  - **P0 — CUDA 12.8 Green Contexts (`cuGreenCtxCreate`) for Concurrent Physics + Render2Sim2Real + VLA/Diffusion:** Partition SMs (e.g., `60` SMs Physics, `48` SMs Render2Sim2Real, `80` SMs VLA/Diffusion Tensor Cores) with zero-copy DLPack ring buffers so all 3 stages overlap continuously with zero CPU barriers. **Projected:** **`1.8×–2.6×`** end-to-end visuomotor VLA/Diffusion throughput.
  - **P1 — `tcgen05` + MXFP8 / NVFP4 PPO & Diffusion Backbones (`sm_100`/`sm_120`):** Adopt `cuBLASLt` MXFP8/NVFP4 with fused `RELU_BIAS`/`GELU_BIAS` epilogues for PPO MLPs and Diffusion DiT/UNet blocks. **Projected:** **`1.6×–2.2×`** policy/training step throughput.
  - **P1 — TMA Async Bulk Copy + `LDG.256` (`float8`) + Thread Block Clusters / DSMEM (`sm_100`):** Stream `S.U_aba` and V3 SoA tet meshes via TMA directly into SMEM/DSMEM; merge `reg32` cross-warp reduction inside a 2-CTA Cluster via DSMEM. **Projected:** **`+20–35%`** many-contact (`24–32` contacts) and V3 soft-body speed.
  - **P2 — CUDA 12.4+ Graph Conditional Nodes + OptiX / RT-Core Hybrid Raycaster (`sm_120`):** Skip empty Delassus tiers inside static CUDA Graphs; accelerate `>64`-geom and `>1K`-tri V4 deformable meshes using Blackwell's 4th-gen RT Cores. **Projected:** **`3×–8×`** complex-scene V4 rendering.

### 4.2 NVIDIA Hopper (`sm_90` H100 / H200)
- **Hardware Specs:** `132` SMs, `80–141 GB` HBM3/HBM3e (`3.35–4.8 TB/s`), `50 MB` L2, `228 KB` SMEM/SM, WGMMA (`warpgroup.mma`), TMA, DPX instructions (`__vimax3_s32`, fused 3-way min/max), FP8 E4M3/E5M2, Thread Block Clusters + DSMEM.
- **Current Measured Bottlenecks:** Already delivers **`2.91M` env-steps/s** (`1× H100` FP8) and **`10.94M` env-steps/s** (`4× H100` DDP, `95.6%` weak scaling), but FP8 `cuBLASLt` lacks fused epilogues, Delassus `reg21`/`reg32` don't use Clusters/DPX, and V4 render lacks Graph capture & SMEM geom caching.
- **Prioritized Optimizations:**
  - **P0 — Fused FP8 `cuBLASLt` Epilogues + WGMMA Policy/VLA Kernels:** Eliminate standalone `fp8_bias_act_bf16_to_e4m3_f32` round-trips using `CUBLASLT_EPILOGUE_GELU_AUX_BIAS` / `RELU_BIAS` and async WGMMA pipelines. **Projected:** **`+20–30%`** PPO & Diffusion policy speed.
  - **P0 — TMA + 228 KB SMEM Persistent V3 Soft-Body & V4 Triangle Batching:** Double-buffer V3 mesh blocks and V4 `n_tris` batches via TMA into Hopper's `228 KB` SMEM, eliminating the `528`-launch color storm and global triangle reads. **Projected:** **`3.0×–5.0×`** V3 soft-body & V4 mesh rendering.
  - **P1 — DPX Contact Clamping + Thread Block Cluster `reg32` Solver:** Use Hopper DPX (`__vimax3_s32`, `__vibmin_s32`) in narrowphase/SPG clamping and 2-CTA Cluster DSMEM for `reg32` tree reduction. **Projected:** **`+12–20%`** dense-contact physics.
  - **P2 — NVLink Direct Multi-GPU P2P Rollout & Scene-Graph Sharding:** Replace host-staged DDP metadata with NVLink-direct peer pointers and CUDA Graph conditional tier dispatch. **Projected:** **`+8–12%`** `4–8× H100` weak scaling.

### 4.3 NVIDIA Ada Lovelace (`sm_89` L4 / L40S / RTX 4090)
- **Hardware Specs:** L4 (`58` SMs, `24 GB` GDDR6 @ `300 GB/s`, **`48 MB` L2**, `72W`); L40S (`142` SMs, `48 GB` GDDR6 @ `864 GB/s`, **`96 MB` L2**); RTX 4090 (`128` SMs, `24 GB` GDDR6X @ `1.0 TB/s`, **`72 MB` L2**); `100 KB` unified L1/SMEM/SM, FP8 Tensor Cores, 3rd-gen RT Cores.
- **Current Measured Bottlenecks:** Ada's defining architectural feature is its **massive L2-to-DRAM bandwidth ratio** (`k_aba` already sustains `368 GB/s` = `123%` of L4's `300 GB/s` DRAM peak via L2 residency, hitting **`14.29M` quadruped / `1.46M` humanoid env-steps/s**). However, `gpu_runtime.hpp` does not explicitly pin persistent L2 windows, and uncoalesced V3 AoS + unfused V4 `rgb_f32` spills L2 unnecessarily.
- **Prioritized Optimizations:**
  - **P0 — Explicit `48–96 MB` L2 Persistence Window for `HsStateDev` & V4 `geom_data`:** Pin active physics arrays (`36.1 MB` at `B=16,384` quadruped fits 100% inside L4's `48 MB` L2; `85.2 MB` at `B=8,192` humanoid fits inside L40S's `96 MB` L2!) and keep `rgb_f32` streaming-evict (`cudaAccessPropertyStreaming`). **Projected:** **`+15–25%`** physics & **`+35%`** V4 rigid render on L4/L40S.
  - **P0 — Fused `chrono_render_rigid_post_f32` + SMEM Geom Cache (`5 KB`) + 2D `16×8` Tiles:** Eliminates `12 B/px` `rgb_f32` GDDR6 round-trip (huge on `300 GB/s` L4) and fits `<=64` rigid geoms inside `64 KB` SMEM without lowering occupancy. **Projected:** **`1.8×–2.5×`** V4 rigid rendering on L4.
  - **P1 — Occupancy-Aware `64 KB` SMEM Split + FP8 PPO/VLA Inference:** Keep `cudaFuncAttributePreferredSharedMemoryCarveout` at `32 KB` for Delassus (`<=4.2 KB` SMEM) to maximize L1 cache for `S.U_aba`, and enable FP8 inference for V4 Diffusion/VLA policies. **Projected:** **`+15–20%`** dense-contact & **`1.5×`** policy rollout FPS.
  - **P2 — V3 SoA Transpose + Precomputed Per-Env Mesh AABB:** Fits `B=2,048` soft-body vertex working sets cleanly inside L2. **Projected:** **`2.5×–4.0×`** V3 soft-body throughput.

### 4.4 NVIDIA Ampere (`sm_80` A100 40GB / 80GB)
- **Hardware Specs:** `108` SMs, `40–80 GB` HBM2e (`1.56–2.04 TB/s`), `40 MB` L2, **`164 KB` SMEM/SM**, `cp.async` (global → SMEM bypasses registers), TF32 & BF16 Tensor Cores (`312 TFLOPS` dense BF16).
- **Current Measured Bottlenecks:** High HBM2e bandwidth makes A100 insensitive to small L2 misses, exposing **kernel launch latency** (`528` launches/step in V3 color XPBD, non-graphed V4 render + unconditional `sync_stream`), non-overlapped `S.U_aba` global fetches in Delassus, and CPU-staged PyTorch policy loops.
- **Prioritized Optimizations:**
  - **P0 — CUDA Graph Capture for `crender_render()` + Zero-Copy DLPack Handoff to PyTorch BF16/TF32 VLA & Diffusion:** Removes host `sync_stream` + NumPy staging + CPU bilinear resize between A100 Render2Sim2Real and PyTorch training/eval loops. **Projected:** **`2.0×–3.5×`** end-to-end V4 closed-loop VLA/Diffusion steps/s.
  - **P0 — `cp.async` Software-Pipelined `S.U_aba` & V4 Geom/Tri Loading into `164 KB` SMEM:** Hide HBM2e latency across `reg21`/`reg32` Delassus tiers and prefetch V4 triangle chunks (`128` tris/stage) while Möller–Trumbore runs on the prior stage. **Projected:** **`+20–30%`** Delassus `reg21/32` & **`2.5×`** V4 deformable mesh render.
  - **P1 — Persistent Block-Cooperative V3 XPBD in `164 KB` SMEM:** Cache up to `13,000` floats of vertex positions + inv_mass per block in A100's `164 KB` SMEM, running all 33 colors × 4 iters in 1 kernel launch. **Projected:** **`3.5×–5.0×`** V3 soft-body & cloth speed.
  - **P2 — Contiguous Per-Env `S.U_aba` (`float4` `LDG.128`) + Deferred `S.IA`/`S.acc`:** Cuts `reg21`/`reg32` HBM2e cache-line amplification by `10×` and frees `262–524 MB` VRAM at `B=32K–64K`. **Projected:** **`+15–22%`** many-contact humanoid physics.

### 4.5 NVIDIA Turing (`sm_75` Tesla T4 / RTX 20)
- **Hardware Specs:** `40` SMs (`T4`, `70W`), `16 GB` GDDR6 (`300 GB/s`), `4 MB` L2, `64 KB` SMEM / `96 KB` combined L1+SMEM per SM, **max `1,024` threads/SM** (half of Ampere/Hopper!), `65,536` 32-bit regs/SM, FP16 Tensor Cores (`65 TFLOPS`), no BF16/FP8/TMA/`cp.async`.
- **Current Measured Bottlenecks:** Already beats `mujoco-warp 4.1.0` by **`26.9×`** on humanoid (`414.8K` env-steps/s) and **`4.49×`** on quadruped (`2.47M` env-steps/s), and already hits **`261,072 FPS` (`1.07 GPix/s`)** on `64×64` V4 rigid render! Primary constraints are Turing's tiny `4 MB` L2, `1,024` threads/SM occupancy ceiling (making the `64`-reg vs `48`-reg threshold critical), and `300 GB/s` GDDR6 bandwidth.
- **Prioritized Optimizations:**
  - **P0 — Trim 1–4 Registers on Near-Cliff Kernels (`<= 48` / `<= 32` Regs for 100% / 50%+ Occupancy):** On Turing (`64K` regs / `1,024` threads = `64` regs/thread for 100% occupancy, `128` regs for 50% occupancy), trimming `chrono_render_post_f32` (`33 → 32` regs) and `chrono_render_mesh_f32` (`35 → 32` regs) + keeping `chrono_render_rigid_f32` `<= 48` regs maximizes active warps on T4's 40 SMs. **Projected:** **`+12–20%`** V4 render throughput (`~300K+ FPS` at `64×64`).
  - **P0 — Fused Rigid+Post Pass + 2D `16×8` Tiling + `32 KB` L1/SMEM Carveout:** Eliminates `rgb_f32` GDDR6 traffic on T4's `300 GB/s` bus and keeps `geom_data` in L1/SMEM instead of thrashing T4's small `4 MB` L2. **Projected:** **`1.7×–2.3×`** V4 rigid render on T4.
  - **P1 — `__half2` Vectorized PBR Shading & Depth/Normal Compression + FP16 Tensor Core Diffusion/VLA:** Compute albedo/hemisphere/tone-mapping in packed `__half2` (2× ALU throughput on Turing) and run non-PPO policies in pure FP16 Tensor Core mode (`torch.amp.autocast(dtype=torch.float16)`). **Projected:** **`+25–40%`** shading & **`2.0×–3.0×`** Diffusion/VLA training speed on T4.
  - **P2 — `B`-Fastest SoA V3 Soft-Body Layout + L2-Fit Batch Tiling (`B=2,048` / `4,096`):** Prevents `4 MB` L2 thrashing in V3 tet/cloth solves and V1 humanoid ABA. **Projected:** **`2.0×–3.0×`** V3 soft-body throughput (`~45–65M` tet-steps/s on T4).

### 4.6 AMD RDNA2 / RDNA3 / RDNA4 (`gfx1032` RX 6800S, `gfx1100` RX 7900 XTX, `gfx1200` RX 9070 XT)
- **Hardware Specs:** Native **Wave32** execution (`32` lanes/wave); RDNA2 `gfx1032` (`28–32` CUs, `32–128 MB` Infinity Cache, `256` VGPRs/SIMD with `8`-VGPR granules, `106` SGPRs, `64 KB` LDS/CU, `v_dot2c_f32_f16`); RDNA3 `gfx1100` (`96` CUs, `96 MB` Infinity Cache, **`12`-VGPR allocation granules**, dual-issue VOPD, **Wave32 WMMA FP16/BF16**); RDNA4 `gfx1200` (`64` CUs, enhanced **WMMA FP16/BF16/FP8**, 3rd-gen Ray Accelerators, improved out-of-order memory).
- **Current Measured Bottlenecks (Primary HSACO Evidence):**
  - `hypersim_delassus_reg5_pack2_w32_f32` (`90` VGPRs) sits **2 VGPRs above RDNA2's `88`-VGPR cliff** (`11 → 10` waves/SIMD); `hypersim_aba_substep_f32` (`128` VGPRs) sits **4 VGPRs above RDNA3's `120`-VGPR cliff**; `chrono_soft_snh_color_f32` (`84` VGPRs) sits **4 VGPRs above the `80`-VGPR cliff**; `hypersim_delassus_reg32_w32_f32` (`102` SGPRs) nearly exhausts RDNA2's `106`-SGPR ceiling!
  - `ppo_kernels.gpu:11-17, 2452` still runs RDNA2 `v_dot2c_f32_f16` on `gfx1100`/`gfx1200` instead of native WMMA; Windows ROCm disables `hipBLASLt`/`rocBLAS` (`gpu_runtime.hpp:424, 753`) for `amdhip64_6.dll` ABI safety; `StructurizeCFG` linearizes divergent branches in `cr_geom_intersect_t` (`gpu_render.gpu:125-209`).
- **Prioritized Optimizations:**
  - **P0 — Surgical VGPR Cliff Trimming (`reg5_pack2`: `90→88`, `k_aba`: `128→120`, `soft_snh`: `84→80`, `render_post`: `33→32`):** Re-order temporary lifetimes & mark invariant model constants `SGPR`-friendly (`__builtin_amdgcn_readfirstlane`). Recovers 1–2 full occupancy waves/SIMD across RDNA2 & RDNA3 with **zero spills**. **Projected:** **`+10–18%`** physics & V3 soft-body on RX 6800S / RX 7900 XTX.
  - **P0 — Native Wave32 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16/bf16`, FP8 on `gfx1200`) in `ppo_kernels.gpu`:** Unlocks `4×` matrix throughput on RDNA3/4 (and rescues Windows ROCm where `rocBLAS` is bypassed for `amdhip64_6.dll` safety!). **Projected:** **`2.5×–3.8×`** standalone PPO GEMMs on RX 7900 XTX / RX 9070 XT.
  - **P1 — `StructurizeCFG` Branch Flattening in `cr_test_geom` & Infinity Cache Pinning (`32–96 MB`):** Separate primitive-kind loops (or sort geoms by `kind`: spheres → boxes → capsules) so all 32 lanes in a Wave32 execute identical primitive code without `StructurizeCFG` masking overhead, while fitting `HsStateDev` + `geom_data` inside Infinity Cache. **Projected:** **`1.6×–2.2×`** V4 Render2Sim2Real on RDNA2/3/4.
  - **P2 — Windows WDDM 2-Second TDR Sub-Batch Chunking & `gfx1150`/`gfx1151` Build Targets:** Chunk CUDA/HIP Graph replays under `250 ms` per submit on Windows WDDM and add `gfx1150`/`gfx1151` to `build_rocm.sh` for Radeon 890M / Strix Halo APUs. **Projected:** Eliminates Windows TDR drops at `B >= 16,384` + full APU support.

### 4.7 AMD CDNA2 / CDNA3 (`gfx90a` MI250X & `gfx942` MI300X)
- **Hardware Specs:** Native **Wave64** execution (`64` lanes/wave); `gfx90a` (`110` CUs/GCD, `64 GB` HBM2e/GCD @ `1.6 TB/s`); `gfx942` MI300X (`304` CUs across **`8` XCDs**, `192 GB` HBM3 @ `5.3 TB/s`, **`256 MB` Infinity Cache**, `512` VGPRs = `256` ArchVGPR + `256` AccVGPR, `64 KB` LDS/CU, **MFMA FP16/BF16/FP8/TF32** matrix cores).
- **Current Measured Bottlenecks:** Chrono's core AoSoA32 layout (`[w32][...][32]`) and warp reductions (`__shfl_xor_sync` width 32) assume 32-lane warps — on Wave64 CDNA, 32-lane assumptions waste half the shuffle symmetry or cause split-wave divergence in `reg5_pack2` and `k_aba`. Furthermore, `build_rocm.sh:16` omits `gfx90a`, `ppo_kernels.gpu` lacks native MFMA kernels, and a single global physics batch crosses all 8 XCDs without NUMA-aware sharding (thrashing inter-XCD Infinity Fabric).
- **Prioritized Optimizations:**
  - **P0 — Wave64 Dual-Group Mapping (`AoSoA64` or `2× AoSoA32` Packed per Wave64) + `__amdgcn_ds_bpermute` Reductions:** Map 2 independent 32-env tiles (`w32_lo`, `w32_hi`) per Wave64 in `k_aba`/`k_narrow` and 4 envs/wave in `reg5_pack4_w64`, saturating all 64 ALUs per instruction with zero wasted lanes. **Projected:** **`1.5×–1.9×`** physics throughput on MI250X / MI300X.
  - **P0 — XCD-Aware Batch Sharding (`8` XCDs × `B/8` Independent Tiles) + `256 MB` Infinity Cache Residency:** Align block-to-env scheduling to contiguous `B/8` partitions (`gpu_physics.gpu` & `gpu_render.gpu`) so each of MI300X's 8 XCDs keeps its entire physics & render working set local to its own `4 MB` L2 + shared `256 MB` Infinity Cache. **Projected:** **`+25–40%`** scaling at `B = 65,536–262,144`.
  - **P1 — Native MFMA (`v_mfma_f32_16x16x16_bf16` / `fp8`) for PPO, Diffusion & Batched Delassus `G·λ`:** Leverage AccVGPRs (`256` dedicated matrix registers) to accelerate PPO/VLA GEMMs and dense `32×32` Delassus SPG matrix-vector products without consuming ArchVGPRs. **Projected:** **`2.5×–4.0×`** PPO & **`+20–30%`** `reg32` Delassus.
  - **P2 — 32-Bank LDS Padding (`+1` stride) & `gfx90a` Build Restoration:** Eliminate 2-way LDS bank conflicts in `RegSmem<64>/<96>` and `s_min_x[128]` (`gpu_render.gpu:521-526`) and add `gfx90a` to `build_rocm.sh`. **Projected:** **`+8–15%`** LDS-heavy kernels.

### 4.8 Apple Silicon Metal 3 / Metal 4 (`M1–M5+`, `Apple7..Apple10+`)
- **Hardware Specs:** Unified Memory Architecture (`MTLStorageModeShared` — zero CPU↔GPU copies, `100–800 GB/s` LPDDR5/5X across M1..M4 Max/Ultra & M5); **32-lane SIMD groups** (`simdgroup_matrix_multiply_accumulate`); `32 KB` threadgroup memory; `8–96 MB` System-Level Cache (SLC); **Hardware Ray Tracing (`MTLAccelerationStructure`, M3+/Apple9+)**; **Metal 4 (`MTL4CommandAllocator`, Residency Sets, native `MTLTensor` & Neural Accelerators on M5/Apple10+)**.
- **Current Measured Bottlenecks (Primary-Source Verified):**
  - **D1 (`metal/ppo_kernels.metal:11`)** & **D2 (`metal_backend.mm:259-270`)** — **FIXED in V4** (restored macOS compilation + `MTLMathModeSafe` & SIMD-multiple dispatch for all V3/V4 kernels).
  - **D4 (`build_metal.sh:36`)** — *Planned (V4.1)*: precompiled `.metallib` still locks offline builds to `Apple7` (`BF16=0`, `METAL4=0`, `MPP_MATMUL=0`).
  - `metal_backend.mm:1156-1159` inserts a full `[enc memoryBarrierWithScope:MTLBarrierScopeBuffers]` after *every* dispatch (killing multi-tier overlap), and `memcpy_h2d_async`/`d2h_async` (`L1078, L1090`) block the host thread.
- **Prioritized Optimizations:**
  - **P0 — Fix D4 (Arch-Tagged `.metallib`) & Eliminate Per-Dispatch Global Buffer Barriers:** Enable Apple9/Apple10 `.metallib` dispatch and bind `MTLBuffer` handles (or Metal 4 Residency Sets) with explicit hazard fences only at true phase boundaries (`ABA → Narrow → [4 parallel tiers] → Epilogue`). **Projected:** **`1.4×–2.0×`** end-to-end Metal physics & V3/V4 throughput.
  - **P0 — True Zero-Copy Unified Memory (`MTLStorageModeShared`) Handoff to PyTorch-MPS & Apple MLX:** Expose underlying `MTLBuffer` / `contents()` pointers directly to `torch.mps` and `mlx.core` with `0` byte copies (`memcpy_h2d`/`d2h` becomes a pointer exchange!). **Projected:** **`2.5×–4.0×`** end-to-end V4 Render2Sim2Real → MLX/MPS VLA & Diffusion loops on M3/M4/M5.
  - **P1 — Metal 3/4 Hardware Ray Tracing (`intersect()` + `MTLAccelerationStructure`) for V4 Render2Sim2Real:** Replace the software `O(G)` / `O(T)` loop in `metal/gpu_render.metal` with hardware-accelerated ray tracing on M3/M4/M5 (`Apple9+`). **Projected:** **`3.0×–6.0×`** complex-scene V4 rendering.
  - **P1 — `simdgroup_matrix` BF16/FP16 & Metal 4 `MTLTensor` / MPP Matmul (`Apple9/10+`):** Activate `HS_HAS_BF16=1`, `HS_HAS_METAL4=1`, and `HS_HAS_MPP_MATMUL=1` for PPO & Diffusion/VLA MLP/Attention layers directly inside Metal compute encoders. **Projected:** **`2.0×–3.5×`** on-device RL & Diffusion training on M4 Max / M5.
  - **P2 — SLC-Aware Tiling (`16–48 MB` Working Set) & `MTLIndirectCommandBuffer`:** Keep `B=1,024–4,096` physics + render tiles resident inside Apple's SLC and replay full substeps via ICB with near-zero Objective-C/CPU encode overhead. **Projected:** **`+15–25%`** small/medium-batch step rate.

### 4.9 Edge / CPU-Class iGPU (`CHRONO_IGPU_MODE=1` `256 MiB`, Ryzen 680M/780M/890M, Jetson Orin `sm_87` & Jetson Thor `sm_110`)
- **Hardware Specs:** Shared LPDDR5/5X unified memory (`50–273 GB/s`), tiny `2–8 MB` L2, `8–16` CUs/SMs (`680M/780M/890M`, Jetson Orin `sm_87` `16` SMs / `275 TOPS` INT8, Jetson Thor `sm_110` Blackwell robotics SoC with `FP4/FP8` Tensor Cores + `2,070 TFLOPS` FP4), strict `256 MiB` memory envelope for laptop/edge iGPU mode.
- **Current Measured Bottlenecks:**
  - **D3 (`gpu_runtime.hpp:110`)** — **FIXED in V4** (`CHRONO_IGPU_MODE=1` is now recognized directly).
  - Pre-model `S.IA`/`S.acc` over-allocation wastes **`8.18 MB` (`34.4%` of humanoid physics VRAM)** even at `B=1,024` in `256 MiB` mode!
  - `B=64–512` small-batch workloads under-utilize SMs/CUs when 1 thread = 1 env (`64` threads = only 2 warps!).
- **Prioritized Optimizations:**
  - **P0 — Deferred `S.IA`/`S.acc` Allocation + Mixed-Precision FP16 Kinematic State (`xpos`/`xquat`/`U_aba`):** Cuts humanoid physics footprint at `B=1,024` from **`23.81 MB → ~10.5 MB` (`2.26×` smaller)**, unlocking **`B=4,096` humanoids + V4 64×64 RGB-D rendering inside `256 MiB`!** **Projected:** **`2.0×–2.3×`** memory capacity & **`+25–40%`** LPDDR5 bandwidth efficiency.
  - **P0 — Unified Zero-Copy Pinned Buffers (`cudaHostAllocMapped` / `hipHostMallocMapped`):** On Jetson Orin/Thor and Ryzen APUs, eliminate `memcpy_h2d`/`d2h` entirely so CPU controllers, ROS 2 nodes, and GPU physics/render share one physical LPDDR5 page table. **Projected:** **`-40%` to `-65%`** end-to-end control-loop latency (sub-millisecond Sim2Real loop).
  - **P1 — Small-`B` Parallelization (`B=1..64` Multi-Thread per Env in `k_aba` / `k_narrow` & 2D Render Tiles):** For onboard Jetson MPC / real-time VLA rollout (`B=1..32`), split kinematic branches and narrowphase geom pairs across 8–32 threads/env so all `16` SMs stay active. **Projected:** **`2.5×–4.5×`** low-latency MPC / single-robot Sim2Real speed.
  - **P2 — Jetson Thor (`sm_110`) FP4/FP8 VLA Tensor Core Co-Execution + `gfx1150/1151` APU Support:** Run quantized FP4/FP8 Vision-Language-Action policies concurrently with Chrono V4 physics on a single robot SoC. **Projected:** **`>60 Hz`** onboard closed-loop VLA + physics digital twin.

---

## 5. Top-5 Highest-ROI Optimizations (Ranked Across All Silicon)

| Rank | Optimization | Target Files (Reference Only) | Effort | Affected Silicon | Projected Impact |
|---:|---|---|---|---|---|
| **1** | **Finish D4/D5 + Zero-Copy GPU Device-Pointer / DLPack Pipeline (`Physics ↔ Render ↔ VLA/PPO`)** *(D1/D2/D3/D6 already patched in V4!)* | `build_metal.sh`, `autotune.py`, `gym_env.py`, `chrono_physics_host.cpp`, `render.py`, `policies.py` | **Low (1–2 days)** | **ALL 9 families** | Unlocks M3–M5 BF16/Metal 4, eliminates partial-reset warm-start wipes & CPU staging (**`2.0×–4.0×`** end-to-end V4 VLA/Diffusion throughput) |
| **2** | **V4 Render2Sim2Real Fast Path: Precompute Per-Env Mesh AABB (1× instead of 128×) + SMEM Geom Cache (`5 KB`) + Fused Rigid+Post Pass + 2D `16×8` Tiles + CUDA/HIP Graph Capture** | `gpu_render.gpu`, `metal/gpu_render.metal`, `chrono_physics_host.cpp:2291-2411` | **Low–Med (2–3 days)** | **ALL 9 families** | **`1.8×–3.0×`** rigid FPS (eliminates `12 B/px` `rgb_f32` round-trip) & **`3×–6×`** deformable mesh render FPS |
| **3** | **V3 Soft-Body & Cloth AoSoA32 `[V][3][B/32][32]` Transpose + Persistent SMEM / Chebyshev-Jacobi XPBD + Warp-Reduced Two-Way Atomics** | `gpu_soft_cloth.gpu`, `metal/gpu_soft_cloth.metal`, `chrono_physics_host.cpp:1300-1961` | **Med (3–5 days)** | **ALL 9 families** | Eliminates `528`-launch color storm & `64×` atomic contention (**`3.0×–5.0×`** soft-body/cloth element-steps/s) |
| **4** | **Deferred `S.IA`/`S.acc` Branch-Slot Allocation + Explicit L2 Persistence Pinning (`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`) + Contiguous `S.U_aba` + CUDA Graph Conditional Tiers** | `chrono_physics_host.cpp:415-420, 951-964`, `gpu_physics.gpu:765, 2265`, `gpu_runtime.hpp:1291` | **Med (3–4 days)** | **Blackwell, Hopper, Ada, Ampere, RDNA, iGPU** | Reclaims **`34.4%`** humanoid physics VRAM (`65–524 MB`) + **`+15–30%`** rigid & many-contact physics throughput |
| **5** | **Silicon-Native Matrix & Concurrency Backends: Blackwell Green Contexts + `tcgen05` MXFP8/NVFP4, RDNA3/4 WMMA, CDNA3 Wave64 + XCD Sharding, Metal 4 Residency Sets + HW Ray Tracing** | `ppo_kernels.gpu`, `metal_backend.mm`, `metal/gpu_render.metal`, `gpu_runtime.hpp` | **Med–High (1–2 weeks)** | **Blackwell, RDNA3/4, CDNA2/3, Apple M3–M5+** | **`2.0×–4.0×`** PPO/VLA/Diffusion throughput & **`1.5×–2.6×`** multi-stage hardware utilization across flagship accelerators |
