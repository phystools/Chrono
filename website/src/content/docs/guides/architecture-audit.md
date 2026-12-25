---
title: Architecture Audit & 9-Silicon Optimization Roadmap
description: Primary-source microarchitectural audit of all 136 ChronoLogic GPU kernels (441/441 HSACOs = 0 B spill), 237 Lean 4 invariants, ChronoBLAS, stackless LBVH, V4.1–V4.3.0 shipped optimizations, and P1/P2 roadmap across all 9 silicon families.
---

This engineering audit examines **ChronoLogic V1–V4.1** (`v4.1.0-alpha.1`) directly from primary native sources (`gpu_physics.gpu`, `gpu_soft_cloth.gpu`, `gpu_render.gpu`, `ppo_kernels.gpu`, `gpu_runtime.hpp`, `metal_backend.mm`, `chrono_physics_host.cpp`, `chrono_ppo_host.cpp`) and Python SDK modules (`physics.py`, `ppo.py`, `soft_gpu.py`, `gym_env.py`, `render.py`, `policies.py`, `torch_bridge.py`, `model_zoo.py`), tracking **all 6 shipped audit fixes (`D1–D6`)**, the **verified V4.1 P0 optimization wave**, and the **P1 / P2 roadmap across all 9 GPU & accelerator silicon families**.

## 1. System-Wide Kernel, Memory & Proof Inventory (`87/87` Zero-Spill in V4.1)

ChronoLogic maintains **strict 3-way ABI and struct lockstep (`136/136` unique kernels in `v4.3.0`, `441/441` HSACOs = `0 B` spill)** across NVIDIA CUDA, AMD ROCm/HIP, and Apple Silicon Metal 3/4, verified statically via `tests/audit_kernels.py` and mathematically via **`237` zero-`sorry` Lean 4 theorems** (`proofs/lean4/ChronoProofs/`).

| Subsystem | CUDA/HIP Source | Metal Mirror | Kernels | Verified Lean 4 Modules & V4.1 Upgrades |
|---|---|---|---:|---|
| **V1/V2.1/V4.1 Rigid Physics** | `gpu_physics.gpu` | `metal/gpu_physics.metal` | **10** | `Algebra` (80), `ContactCone` (19), `AtmosphereAndMotor` (11), `ViscoelasticPassivity` (6), `TreeElimination` (13) + **V4.1 `hypersim_reset_ws_mask_f32` (D5)** |
| **RNG & Permutations** | `chrono_rng_utils.gpu` | `metal/chrono_rng_utils.metal` | **2** | Counter-based stateless Philox RNG |
| **V1/V2 Standalone PPO** | `ppo_kernels.gpu` | `metal/ppo_kernels.metal` | **62** | FP32 SGEMM, FP16/BF16 Tensor Core / `v_dot2c`, Dynamic Scaled FP8 |
| **V3/V4.1 Soft Bodies & Cloth** | `gpu_soft_cloth.gpu` | `metal/gpu_soft_cloth.metal` | **9** | `Hyperelasticity` (25), `XPBDConvergence` (13), `DeformableContact` (22) + **V4.1 warp-reduced two-way rigid atomics** |
| **V4/V4.1 Render2Sim2Real** | `gpu_render.gpu` | `metal/gpu_render.metal` | **4** | `Render2Sim2Real` (24) + **V4.1 `chrono_render_mesh_aabb_f32`**, `5 KB` SMEM geom cache, 2D `(16,8)` tiles, Cook-Torrance GGX & ACES Filmic |
| **Total** | `chrono_all.gpu` + `gpu_blas.gpu` | `metal/chrono_all.metal` + `gpu_blas.metal` | **87** *(136 in v4.3.0)* | **`237` verified theorems (`0 sorry`, `0 admit`, `0 warnings`)** |

### Zero-Spill Compilation Audit (`87/87` Across All 6 NVIDIA Archs + AMD `gfx1032`)

| Target | Silicon Family | Toolchain | Kernels | Max Regs / VGPRs | Max SMEM / LDS | Spill / Scratch |
|---|---|---|---:|---:|---:|---:|
| `sm_75` | NVIDIA Turing (`T4`) | `nvcc 13.0.88` | `87 / 87` | `165` | `16,896 B` | **`0 B`** |
| `sm_80` | NVIDIA Ampere (`A100`) | `nvcc 13.0.88` | `87 / 87` | `165` | `16,896 B` | **`0 B`** |
| `sm_89` | NVIDIA Ada (`L4`, `L40S`, `4090`) | `nvcc 13.0.88` | `87 / 87` | `167` | `16,896 B` | **`0 B`** |
| `sm_90` | NVIDIA Hopper (`H100`, `H200`) | `nvcc 13.0.88` | `87 / 87` | `165` | `16,896 B` | **`0 B`** |
| `sm_100` | NVIDIA Blackwell DC (`B200`, `GB200`) | `nvcc 13.0.88` | `87 / 87` | `167` | `16,896 B` | **`0 B`** |
| `sm_120` | NVIDIA Blackwell WS (`RTX PRO 6000`, `5090`) | `nvcc 13.0.88` | `87 / 87` | `165` | `16,896 B` | **`0 B`** |
| `gfx1032` | AMD RDNA2 (`RX 6800S`) | `hipcc / clang` | `87 / 87` | `150 VGPR / 102 SGPR` | `25,600 B` | **`0 B`** |

:::tip[V4.1 Kernel Register & SMEM Wins (`v41_nvcc_arch_audit.json` & `chrono_all_gfx1032.hsaco`)]
- **`chrono_render_mesh_f32`:** Precomputing per-env AABBs in `chrono_render_mesh_aabb_f32` (`19` VGPRs / `32–40` CUDA regs) cut `chrono_render_mesh_f32` SMEM/LDS **`3,072 B → 0 B`** across every GPU and trimmed AMD VGPRs **`35 → 27` (`-23%`)**!
- **`chrono_render_post_f32`:** Added ACES Filmic + graph-safe 4-byte `d_frame_seed` while dropping `gfx1032` VGPRs **`33 → 31`** (crossing the 32-VGPR 100%-occupancy cliff!) and hitting `32` regs on `sm_80/90/100`.
- **`chrono_render_rigid_f32`:** Added `5,120 B` SMEM geom cache, 2D `(16,8)` tiles, Cook-Torrance GGX, and 4 procedural PBR materials while holding `42` VGPRs (`gfx1032`) and `46–48` regs (`sm_75..sm_120`) at **`0 B` spill**.
- **`hypersim_reset_ws_mask_f32` (D5):** `6` VGPRs (`gfx1032`), `6–8` CUDA regs, `0 B` spill. **`chrono_soft_contact_f32`:** warp-reduced two-way atomics at `48` VGPRs (`59–62` CUDA regs, `0 B` spill).
:::

---

## 2. Primary-Source Defects & Shipped V4.1 P0 Optimization Wave (`6/6` Defects FIXED!)

:::tip[All 6 Audit Defects Resolved (D1–D3, D6 in V4.0 · D4 & D5 Shipped in V4.1)]
1. **D1 — FIXED (V4.0) (`metal/ppo_kernels.metal:11`):** Replaced stale `#include "hypersim_metal_common.h"` with `"chrono_metal_common.h"`.
2. **D2 — FIXED (V4.0) (`metal_backend.mm:259-270`):** Added `chrono_soft_`, `chrono_cloth_`, `chrono_render_` prefixes to IEEE-safe `MTLMathModeSafe` & SIMD-multiple classification.
3. **D3 — FIXED (V4.0) (`gpu_runtime.hpp:110`):** Updated `hs_is_igpu_mode_env()` to honor `CHRONO_IGPU_MODE=1`.
4. **D4 — SHIPPED (V4.1) (`build_metal.sh`, `chrono/autotune.py`):** Built family-tagged `chrono_all_apple{7,9,10}[_fast].metallib` + `detect_apple_gpu_family()` so M3–M5 (`Apple9+`) Macs unlock BF16 & Metal 4 instead of downgrading to `Apple7`.
5. **D5 — SHIPPED (V4.1) (`gpu_physics.gpu`, `chrono_physics_host.cpp`, `physics.py`, `gym_env.py`):** Added `hypersim_reset_ws_mask_f32` + `hsim_set_state_ex(..., clear_ws=0)` + `hsim_reset_ws_masked()` so partial resets preserve Delassus SPG warm-starts for all `B - 1` active environments.
6. **D6 — FIXED (V4.0) + V4.1 Zero-Copy (`render.py`, `chrono_physics_host.cpp`, `torch_bridge.py`):** Live pose sync in V4.0 + zero-copy `hsim_get_device_ptrs()` and `renderer.torch_views()` in V4.1.
:::

### Verified Before / After Impact of the Shipped V4.1 P0 Optimization Wave

| V4.1 Shipped P0 Optimization | Before (V4.0) | **After (V4.1 Measured)** |
|---|---|---|
| **Render2Sim2Real Fast Path** (`mesh_aabb`, `5 KB` SMEM cache, 2D `16×8` tiles, CUDA/HIP Graph, GGX+ACES) | `mesh_f32` `3,072 B` SMEM; A100 `rigid+mesh512`: `332K / 377K / 118K FPS` | `mesh_f32` **`0 B` SMEM**; same-silicon A100 **`+22.0%` (`405K`), `+17.6%` (`443K`), `+11.8%` (`132K FPS`)**; standalone Blackwell `sm_120` **`2.32M FPS` (`9.51 GPix/s`)** rigid & **`1.35M FPS` (`5.53 GPix/s`)** `rigid+mesh512` |
| **Zero-Copy GPU Bridge + 6-Family Model Zoo** (`hsim_get_device_ptrs`, `torch_bridge.py`, `model_zoo.py`) | CPU NumPy RGB-D (`116.8 ms` @ `B=256`), FP32 eager, 10-step RF | **6/6 CUDA Graphs on Blackwell!** RGB-D **`321.9×` (`B=64`) / `170.5×` (`B=256`, A100 `270×`)**; VLA **`97.8×` (`152.8×` A100)**; ACT **`88.5×` (`136.6×` A100)**; 1-Step Consistency **`21.6×` (`1.55M/s`, `45.6×` A100)**; WorldModel+MPPI **`4.08×–15.65×`**; DecisionTransformer **`2.23×` (`630K/s`)**; FastTD3/SAC **`3.40M/s`** |
| **Deferred `S.IA`/`S.acc` Branch-Slot VRAM** (`chrono_physics_host.cpp`) | Allocated full `NB` slots pre-model | Allocates `max(1, M.n_br_slots)` -> reclaims **`34.4%`** humanoid physics VRAM (`8.18 MB` @ `B=1K`, `65.47 MB` @ `B=8K`, `261.88 MB` @ `B=32K`, **`523.76 MB`** @ `B=65K`) |
| **Explicit CUDA L2 Persistence Window** (`gpu_runtime.hpp`, `chrono_physics_host.cpp`) | Queried `L2_CACHE_SIZE` without pinning | Pins `S.qpos` & `d_geom_data` via `cuStreamSetAttribute` on GPUs with `L2 >= 16 MB` |
| **V3 Warp-Reduced Two-Way Rigid Atomics** (`gpu_soft_cloth.gpu`, `metal/gpu_soft_cloth.metal`) | 12 global `atomicAdd`s per penetrating vertex | Warp/SIMD shuffle reduction before lane-0 `atomicAdd` (`48` VGPRs, `0 B` spill, `<=0.03 mm` parity) |

---

## 3. 9-Silicon-Family Deep Optimization Matrix (V4.1 Shipped + P1 / P2 Next)

| Silicon Family | Key Hardware Envelope | V4.1 Shipped & Verified | Next P1 / P2 Microarchitectural Roadmap | Projected Next Gain |
|---|---|---|---|---|
| **1. NVIDIA Blackwell** (`sm_120` RTX PRO 6000 / 5090, `sm_100` B200) | `148–188` SMs, `128 MB` L2, `1.8–8 TB/s`, `tcgen05`, `LDG.256`, TMA, Green Contexts, 4th-gen RT | `87/87 = 0 B` spill; `128 MB` L2 pin; **`2.32M FPS`** rigid / **`1.35M FPS`** mesh render; **6/6** CUDA Graphs | **P1:** Green Contexts overlapping Physics/Render/VLA + `tcgen05` MXFP8/NVFP4 + `reg10` trim (`126→96`); **P2:** TMA/`LDG.256` + Graph Conditionals + RT-Core meshes | **`1.6×–2.6×`** concurrent VLA, **`3×–8×`** `>1K`-tri render |
| **2. NVIDIA Hopper** (`sm_90` H100 / H200) | `132` SMs, `50 MB` L2, `228 KB` SMEM/SM, `3.35–4.8 TB/s`, WGMMA, TMA, DPX, FP8 | `87/87 = 0 B` spill; `32`-reg `render_post`/`mesh_aabb`; `50 MB` L2 pin; `-34.4%` VRAM | **P1:** Fused FP8 `cuBLASLt` epilogues + WGMMA + TMA `228 KB` SMEM persistent V3/V4; **P2:** DPX clamping + Cluster DSMEM `reg32` + NVLink P2P | **`+20–30%`** PPO/VLA, **`3×–5×`** V3 soft & V4 mesh |
| **3. NVIDIA Ada Lovelace** (`sm_89` L4 / L40S / 4090) | `58–142` SMs, **`48–96 MB` L2**, `300–1000 GB/s`, `100 KB` L1+SMEM, FP8 | `87/87 = 0 B` spill; explicit `48–96 MB` L2 pin (`36.1 MB` quadruped fits 100% in L4 L2!); `5 KB` SMEM geom cache | **P1:** Fused `rigid+post` (drops `12 B/px` `rgb_f32` GDDR6 traffic) + FP8 VLA; **P2:** AoSoA32 V3 + `32 KB` SMEM carveout | **`1.6×–2.2×`** L4 rigid render, **`2.5×–4×`** V3 soft |
| **4. NVIDIA Ampere** (`sm_80` A100 40/80GB) | `108` SMs, `40 MB` L2, **`164 KB` SMEM/SM**, `1.56–2.04 TB/s`, `cp.async`, BF16 | `87/87 = 0 B` spill; **`+22.0%`** V4.1 mesh render; **`270×`** RGB-D, **`152.8×`** VLA, **`45.6×`** 1-Step Flow | **P1:** `cp.async` pipelined `S.U_aba`/tris into `164 KB` SMEM + persistent SMEM V3 XPBD; **P2:** Contiguous `S.U_aba` `LDG.128` | **`3.5×–5.0×`** V3 soft-body, **`+20–30%`** `reg21/32` |
| **5. NVIDIA Turing** (`sm_75` Tesla T4 / RTX 20) | `40` SMs, `4 MB` L2, `300 GB/s`, max `1,024` thr/SM, FP16 TC | `87/87 = 0 B` spill; `render_rigid` `47` regs (`<=48`); `0 B`-SMEM `mesh_f32`; FP16 Model Zoo | **P1:** Fused `rigid+post` + `__half2` PBR shading; **P2:** `B`-fastest SoA V3 soft-body | **`1.6×–2.2×`** V4 render (`>420K FPS`), **`2×–3×`** V3 soft |
| **6. AMD RDNA2/3/4** (`gfx1032`, `gfx1100`, `gfx1200`) | Wave32, `32–96 MB` Infinity Cache, `8`/`12`-VGPR granules, WMMA (`gfx1100/1200`) | `87/87 = 0 B` spill on `gfx1032`; `post` **`33→31` VGPR**; `mesh` **`35→27` VGPR / `0 B` LDS**; `39/39` tests pass | **P1:** VGPR cliff trim (`reg5: 90→88`, `aba: 128→120`, `snh: 84→80`) + native Wave32 **WMMA**; **P2:** Primitive-sorted render + WDDM `<250 ms` chunks + `gfx1150/1151` | **`+10–18%`** physics, **`2.5×–3.8×`** RDNA3/4 PPO |
| **7. AMD CDNA2/3** (`gfx90a` MI250X, `gfx942` MI300X) | Wave64, `8` XCDs (`304` CUs), `256 MB` Infinity Cache, `5.3 TB/s`, MFMA | Warp-reduced V3 atomics, HIP-Graphed `0 B`-LDS mesh render, `-34.4%` VRAM, D5 reset | **P1:** Dual-group Wave64 (`2× AoSoA32`) + 8-XCD sharding + native **MFMA**; **P2:** 32-bank LDS `+1` padding & `gfx90a` build | **`1.5×–1.9×`** physics, **`2.5×–4.0×`** PPO/VLA |
| **8. Apple Silicon Metal 3/4** (`M1–M5+`, `Apple7..10+`) | Unified Memory (`100–800 GB/s`), 32-lane SIMD, SLC, HW RT (M3+), Metal 4 `MTLTensor` | **`87/87` MSL lockstep**; **D1/D2/D4 SHIPPED** (family-tagged `apple7/9/10` `.metallib` unlocks BF16 & Metal 4!) | **P1:** Remove per-dispatch `MTLBarrierScopeBuffers` + zero-copy `MTLStorageModeShared` → MPS/MLX; **P2:** HW RT (`MTLAccelerationStructure`) + `MTLTensor` + ICB | **`1.4×–2.0×`** Metal physics, **`2.5×–4.0×`** UMA VLA, **`3×–6×`** RT render |
| **9. Edge / iGPU** (`256 MiB`, Ryzen `680M–890M`, Jetson Orin `sm_87` & Thor `sm_110`) | Unified LPDDR5/5X, `8–16` SMs/CUs, `2–8 MB` L2, Thor `2,070 TFLOPS` FP4 | **D3 fixed**; **Deferred `S.IA`/`S.acc` SHIPPED** (`23.81 → 15.63 MB` @ `B=1K`, `-34.4%`!); 1-Step Flow edge policy | **P1:** FP16 kinematic state (`15.6 → 10.5 MB`) + mapped zero-copy buffers; **P2:** `B=1..64` multi-thread MPC + Jetson Thor FP4/FP8 VLA | **`2.26×`** iGPU capacity (`B=4K` + render in `256 MiB`), **`-40% to -65%`** latency |

---

## 4. Optimization Tracker (V4.1 Shipped vs. V4.2 / V5 Next)

1. **[SHIPPED in V4.1] D1–D6 Complete + Zero-Copy GPU Bridge (`hsim_get_device_ptrs`, `torch_bridge.py`) + 6-Family CUDA-Graphed Model Zoo** — Verified **`170.5×–321.9×`** RGB-D, **`97.8×–152.8×`** VLA, **`88.5×–136.6×`** ACT, **`21.6×–45.6×`** 1-Step Consistency Flow, **6/6** CUDA Graphs, M3–M5 `.metallib` unlocked, and warm-starts preserved.
2. **[SHIPPED in V4.1] V4.1 Render2Sim2Real Fast Path** — `mesh_f32` **`3,072→0 B`** SMEM (`35→27` VGPRs), `5 KB` SMEM geom cache, 2D `16×8` tiles, Cook-Torrance GGX + ACES, CUDA/HIP Graph -> **`+22.0%`** A100 soft-mesh & **`2.32M FPS` (`9.51 GPix/s`)** Blackwell (`sm_120`).
3. **[SHIPPED in V4.1] Deferred `S.IA`/`S.acc` (`-34.4%` VRAM) + Explicit L2 Persistence Pinning + V3 Warp-Reduced Atomics** — Saves up to **`523.76 MB`** humanoid VRAM (`B=65K`), pins `S.qpos`/`d_geom_data` in L2 (`>=16 MB`), cuts V3 atomic contention at `0 B` spill.
5. **[SHIPPED in V4.3.0 & `ChronoLogic Engine v0.2.0`] `ChronoBLAS`, Stackless LBVH PBR, RGB-D RB-SOR Diffusion & `O(1)/O(log n)` Linearization (`136/136` Zero-Spill Kernels, `441/441` HSACOs, `237` Lean 4 Proofs, `410/410` pytest PASS):** `9`-kernel `ChronoBLAS` (Split-K skinny `9.42×`, ViT `3.72×`, `4096³` `10.00 TF` FP16 / `5.27 TF` FP32 on RX 6800S, fused `SwiGLU` `7.79 TF`, zero-HBM `MLP2` `0.272 ms`, zero-`nvcc` PTX 8.x `nvidia_isa.py` + `bench_vs_cublas.py`), `7.46×` stackless LBVH, `1.23×` fused 1-pass rigid+post, `111.9×` GPU 3D bboxes, `32× R → 1.57×` SMEM soft-contact cull, `1.14×` deterministic cloth aero gather, `40.3×` zero-copy `sync_geoms_to_ptr`, `fused_rgbd_patch_norm` (`2.88×` GPU / `37.4×` CPU), multi-CTA `prefix_scan_u32` (`0.239 ms` @ `2M`), `O(N)` `radix_topk` (`434.8×`), 8-warp `attention_pool` (`5.90×`), GPU RB-SOR depth diffusion (`0.30–0.73 ms`) + `depth_normals` (`0.09 ms`), `ChronoVM` ops 9/10 (`1.34×`), `O(L log L)` + `O(1)` bitmask `ptx_to_rdna2.py` (`3.2×`), `ActionChunkingWrapper` (`18.3×–22.7×`), `O(1)` `DecisionTransformer` (`10.6×–14.3×`), `ChronoReplayBuffer` (`348×–420×`), streaming `LeRobotEpisodeWriter` (`85×–88×`), and VLM 3D waypoint lift (`21.4×–24.8×`).
4. **[SHIPPED in V4.2.4] Multi-Free-Body Physics, Full MuJoCo Contacts, `222` Lean Proofs & `ChronoLogic Engine v0.1.4` (`113/113` Zero-Spill Kernels):** Multi-free-body scenes (`n_free_roots >= 1`) + dynamic-vs-dynamic collisions + exact two-body Delassus coupling + full `<pair>`/`<exclude>`/`contype`/`conaffinity`/`friction`/`solref`/`solimp` (`0.0006–0.0447 mm` RMSE vs MuJoCo 4.1.0, `hypersim_aba_substep_f32` down to `126 VGPR / 86 SGPR / 0 B spill`), explicit `on_mesh`, 23 single-pass & linearized ML/AI kernels (8-row Wave32 `dwconv1d_ln` **`2.87×`** & `residual_layernorm` **`2.11×`** @ `211.9 GB/s`, `O(1)`/`O(log T)` multi-CTA `linear_scan` **`2.57×`** + `eval_linear_scan_sequence`, `O(N+K)` GPU `radix_bucket` **`276.3×`** + `O(log N)` Blelloch scan, zero-BLAS `wave32_gemv` `139.3 GB/s`, up to **`13.82×` vs PyTorch** on Blackwell), `ChronoVM` v2 LDS-hoisted (**`1.61×` vs v1**), exact $O(V)$ cloth spatial hash (`1.603 ms/step` @ `64×64`), CUDA 12.9 `sm_75..sm_120` `nvidia_sass_probe` + 5 zero-spill PTX 8.x emitters, clean-room $O(N)$ PTX→RDNA2 compiler (`-60%` VGPRs, 2D/3D, loops, `abs.f32`/`sqrt.approx.f32`/`div.approx.f32`/u64 imm/`;`, `797.25 GFLOPS`), lock-free UAF-safe `chrono_dropin_shim` (`4.25 us/launch`), `hiprtc` build fallback, and WDDM VRAM budget guardrails.
5. **[Queued — V4.3/V5] V3 AoSoA32 Transpose + Persistent SMEM / Chebyshev-Jacobi XPBD + Fused Rigid+Post + Silicon-Native Matrix Backends** — Blackwell Green Contexts + `tcgen05` MXFP8/NVFP4, RDNA3/4 WMMA, CDNA3 Wave64 + XCD sharding, and Metal 4 Residency Sets + Hardware Ray Tracing.

For the full per-kernel register tables and exact primary-source measurements, see [`docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md`](https://github.com/phystools/ChronoLogic/blob/main/docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md).
