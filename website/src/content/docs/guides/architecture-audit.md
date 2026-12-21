---
title: Architecture Audit & 9-Silicon Optimization Roadmap
description: Primary-source microarchitectural audit of all 85 Chrono V1–V4 GPU kernels, 213 Lean 4 invariants, concrete defects, and prioritized P0/P1/P2 optimizations across all 9 silicon families.
---

This engineering audit examines **Chrono V1–V4** (`v4.0.0-alpha.1`) directly from primary native sources (`gpu_physics.gpu`, `gpu_soft_cloth.gpu`, `gpu_render.gpu`, `ppo_kernels.gpu`, `gpu_runtime.hpp`, `metal_backend.mm`, `chrono_physics_host.cpp`, `chrono_ppo_host.cpp`) and Python SDK bindings (`physics.py`, `ppo.py`, `soft_gpu.py`, `gym_env.py`, `render.py`, `policies.py`), culminating in a concrete **P0 / P1 / P2 optimization roadmap across all 9 GPU & accelerator silicon families**.

## 1. System-Wide Kernel, Memory & Proof Inventory

Chrono maintains **strict 3-way ABI and struct lockstep (`85/85` unique kernels)** across NVIDIA CUDA, AMD ROCm/HIP, and Apple Silicon Metal 3/4, verified statically via `tests/audit_kernels.py` and mathematically via **`213` zero-`sorry` Lean 4 theorems** (`proofs/lean4/ChronoProofs/`).

| Subsystem | CUDA/HIP Source | Metal Mirror | Kernels | Verified Lean 4 Modules |
|---|---|---|---:|---|
| **V1/V2.1 Rigid Physics** | `gpu_physics.gpu` | `metal/gpu_physics.metal` | **9** | `Algebra` (80), `ContactCone` (19), `AtmosphereAndMotor` (11), `ViscoelasticPassivity` (6), `TreeElimination` (13) |
| **RNG & Permutations** | `chrono_rng_utils.gpu` | `metal/chrono_rng_utils.metal` | **2** | Counter-based stateless Philox RNG |
| **V1/V2 Standalone PPO** | `ppo_kernels.gpu` | `metal/ppo_kernels.metal` | **62** | FP32 SGEMM, FP16/BF16 Tensor Core / `v_dot2c`, Dynamic Scaled FP8 |
| **V3 Soft Bodies & Cloth** | `gpu_soft_cloth.gpu` | `metal/gpu_soft_cloth.metal` | **9** | `Hyperelasticity` (25), `XPBDConvergence` (13), `DeformableContact` (22) |
| **V4 Render2Sim2Real** | `gpu_render.gpu` | `metal/gpu_render.metal` | **3** | `Render2Sim2Real` (24: pinhole, ray-sphere/plane, Z-buffer, PBR, Reinhard, convex ensembling) |
| **Total** | `chrono_all.gpu` | `metal/chrono_all.metal` | **85** | **`213` verified theorems (`0 sorry`, `0 admit`, `0 warnings`)** |

### Zero-Spill Compilation Audit (`85/85` Across All 6 NVIDIA Archs + AMD `gfx1032`)

| Target | Silicon Family | Toolchain | Kernels | Max Regs / VGPRs | Max SMEM / LDS | Spill / Scratch |
|---|---|---|---:|---:|---:|---:|
| `sm_75` | NVIDIA Turing (`T4`) | `nvcc 13.0` | `85 / 85` | `165` | `16,896 B` | **`0 B`** |
| `sm_80` | NVIDIA Ampere (`A100`) | `nvcc 13.0` | `85 / 85` | `165` | `16,896 B` | **`0 B`** |
| `sm_89` | NVIDIA Ada (`L4`, `L40S`, `4090`) | `nvcc 13.0` | `85 / 85` | `167` | `16,896 B` | **`0 B`** |
| `sm_90` | NVIDIA Hopper (`H100`, `H200`) | `nvcc 13.0` | `85 / 85` | `165` | `16,896 B` | **`0 B`** |
| `sm_100` | NVIDIA Blackwell DC (`B200`, `GB200`) | `nvcc 13.0` | `85 / 85` | `167` | `16,896 B` | **`0 B`** |
| `sm_120` | NVIDIA Blackwell WS (`RTX PRO 6000`, `5090`) | `nvcc 13.0` | `85 / 85` | `165` | `16,896 B` | **`0 B`** |
| `gfx1032` | AMD RDNA2 (`RX 6800S`) | `hipcc / clang` | `85 / 85` | `150 VGPR / 102 SGPR` | `25,600 B` | **`0 B`** |

:::tip[Real `sm_120` Zero-Spill Catch & Blackwell `ptxas` Register-Jump Findings]
1. Initial V4 `nvcc 13.0.88` builds compiled `chrono_render_rigid_f32` spill-free at `54–56` regs on `sm_75..sm_100`, while `sm_120` spilled (`28 B` stores / `12 B` loads) under its tighter 48-reg granule. Early `depth_f32`/`seg_i32` stores, scalar `(ndotl, ndoth, nz)` compaction, a rotationally invariant sphere fast path, and merged cylinder/capsule side-wall code cut `chrono_render_rigid_f32` down to **`40–46` regs** (`40` regs on `sm_100`/`sm_120`, `42` VGPRs on `gfx1032`) with **`0 B` spills across all 6 NVIDIA targets**.
2. Full 6-arch per-kernel profiling (`v4_nvcc_arch_audit.json`) also revealed a **Blackwell-specific `ptxas` register jump** on `hypersim_delassus_reg10_w32_f32` (`96 → 126/118` regs), `reg10_blk32` (`96 → 123/124` regs), `hgemm_nt_bias_act_tc_f16` (`64 → 91` regs), and `chrono_soft_snh_color_f32` (`72 → 80` regs), plus `chrono_render_post_f32` sitting at `34–35` regs on `sm_75/80/89/120` (just 2–3 regs above the 32-reg 100%-occupancy tier it already hits on `sm_90`/`sm_100`).
:::

---

## 2. Concrete Defects & Runtime Gaps Identified (4 Patched in V4, 2 Queued for V4.1)

:::tip[Primary-Source Defects Patched in V4 vs. Queued for V4.1]
1. **D1 — FIXED in V4 (`metal/ppo_kernels.metal:11`):** Replaced stale `#include "hypersim_metal_common.h"` with `"chrono_metal_common.h"`, restoring macOS runtime compilation.
2. **D2 — FIXED in V4 (`metal_backend.mm:259-270`):** Added `chrono_soft_`, `chrono_cloth_`, and `chrono_render_` prefixes to `is_physics_or_env_kernel()` so all V3/V4 kernels compile with IEEE-safe precision (`MTLMathModeSafe`) and SIMD-multiple dispatch.
3. **D3 — FIXED in V4 (`gpu_runtime.hpp:110`):** Updated `hs_is_igpu_mode_env()` to honor `CHRONO_IGPU_MODE=1`.
4. **D4 — Planned (V4.1) (`build_metal.sh:36`, `autotune.py:154-162`):** Precompiled `.metallib` hardcodes `HS_APPLE_FAMILY=7`, `HS_HAS_BF16=0`, `HS_HAS_METAL4=0`, disabling M3/M4/M5 features whenever `.metallib` is newer than `.metal`.
5. **D5 — Planned (V4.1) (`gym_env.py:307-320`, `chrono_physics_host.cpp:855`):** Partial single-env resets call full-batch `sim.set_state()` + `memset_async(S.ws_nc, 0)`, wiping Delassus SPG warm-starts for all `B - 1` active environments.
6. **D6 — FIXED in V4 (`render.py:1796-1799`):** Updated `ChronoRenderVecEnv` to read live poses via `env.sim.read_state()` / `env.get_qpos()` fallback instead of stale `env._qpos` (with V4.1 adding on-device `S.xpos`/`S.xquat` sync).
:::

---

## 3. Core Subsystem Bottlenecks

### 3.1 V1/V2.1 Rigid Physics (`gpu_physics.gpu`, `chrono_physics_host.cpp`)
- **Pre-Model `S.IA` / `S.acc` VRAM Over-Allocation (`chrono_physics_host.cpp:415-420`):** Allocates full `NB` slots before `hsim_upload_model()` computes `M.n_br_slots` (`4` for 78-body humanoid, `1` for quadruped), permanently wasting **`34.4%` of humanoid physics VRAM** (`8.18 MB` at `B=1,024` iGPU, `65.47 MB` at `B=8,192`, `261.88 MB` at `B=32,768`, **`523.76 MB` at `B=65,536`**).
- **`S.U_aba` Stride Mismatch in Delassus (`gpu_physics.gpu:765, 2265-2285`):** AoSoA32 `[w32][b][15][32]` gives 100% coalescing in `k_aba` (1 thread/env) but causes 128 B strides per field in Delassus (16–96 threads on 1 env), fetching 14 cache lines (`1,792 B`) for `56 B` (`3.1%` utilization).
- **Multi-Warp Barriers & Empty-Tier Launches (`gpu_physics.gpu:2313-2325`, `chrono_physics_host.cpp:951-964`):** `reg21` (`2,912 B` SMEM) and `reg32` (`4,224 B` SMEM) pay 3 `__syncthreads()` per tree level; the host unconditionally launches all 4 tiers across 3 streams + 3 events even when 3 tiers have `qcnt == 0`.
- **No Zero-Copy Device-Pointer C-ABI (`chrono_physics_host.cpp:835-866, 1057-1103`):** `hsim_get_state`/`set_state` allocate host `std::vector<float>` buffers, perform CPU `aos ↔ soa`, and run up to 11 blocking `memcpy_d2h` calls.

### 3.2 V3 Matrix-Free Soft Bodies & Cloth (`gpu_soft_cloth.gpu`, `chrono_physics_host.cpp:1300-1961`)
- **Uncoalesced AoS `(B, V, 3)` & Env-Outer Indexing (`gpu_soft_cloth.gpu:42-52, 277-296`):** Adjacent warp lanes solve different tets/edges, breaking scalar broadcast of topology (`dm_inv`, `rest_vol`, `inv_mass`) and scattering 12 B reads/writes. Transposing to **AoSoA32 `[V][3][B/32][32]`** (`b` fastest) yields 100% coalesced 128 B transactions.
- **528-Launch Graph-Coloring Storm (`chrono_physics_host.cpp:1472-1497`):** `33` colors × `4` iters × `4` substeps = `528` launches/step with tiny tail grids (`1–4` tets/color) starving large GPUs. Persistent SMEM block-cooperative XPBD or Chebyshev-Jacobi reduces this to `1–16` launches/step.
- **12 Contended Global `atomicAdd`s per Contacting Vertex (`gpu_soft_cloth.gpu:549-561`):** Writes 6 `rb_imp_sub` + 6 duplicate `rb_imp_step` atomics with zero warp reduction, plus `O(R)` unculled rigid loops and `O(V^2)` global-memory cloth self-collision (`L960-994`).

### 3.3 PPO & V4 Render2Sim2Real / VLA / Diffusion (`ppo_kernels.gpu`, `gpu_render.gpu`, `policies.py`)
- **PPO Staging & Precision (`chrono/ppo.py:225`, `chrono_ppo_host.cpp:2252-2295`, `gpu_runtime.hpp:1541`):** `ppo.py` checks only `is_cuda` (missing MPS/DLPack), allocates 5 fresh tensors per `act()`, and `hstr_ppo_act` runs 5 D2D copies + `sync_stream`. FP8 `cuBLASLt` lacks fused `RELU_BIAS`/`GELU_BIAS` epilogues; RDNA3/4 still run RDNA2 `v_dot2c_f32_f16` instead of WMMA.
- **V4 Render2Sim2Real (`gpu_render.gpu:327-724`, `chrono_physics_host.cpp:2291-2411`):**
  - `chrono_render_rigid_f32` scans `O(G)` global geoms twice (primary + shadow) without a `5 KB` `__shared__` geom cache and launches 1D `128×1` scanlines instead of 2D `16×8` pixel tiles.
  - `chrono_render_mesh_f32` recomputes the entire per-env mesh AABB (`3,072 B` SMEM + 8 barriers) inside **every** 128-px block (**`128×` redundant work** per `128×128` view) before an unbatched `O(T)` triangle scan.
  - `chrono_render_post_f32` forces a `12 B/px` `rgb_f32` VRAM round-trip even when `enable_mesh == 0`; `crender_render` lacks CUDA/HIP Graph capture and calls blocking `sync_stream`; `crender_sync_mesh_from_soft/cloth` block the host and D2D-copy instead of pointer aliasing.
- **V4 Non-PPO Adapters (`chrono/policies.py:52-83, 306-328, 440-493`):** Pure NumPy CPU bilinear resize + `_to_numpy()` D2H transfers + per-env Python loops in `ActionChunkingWrapper.act()` and `VLMPlannerAdapter.act()` prevent zero-copy GPU tensor handoff from `crender_get_device_ptrs()`.

### 3.4 Cross-Backend & Host Dispatch (`gpu_runtime.hpp`, `metal_backend.mm`)
- `gpu_runtime.hpp:1291` queries `CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE` but never configures `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` L2 residency pinning.
- `metal_backend.mm:1156-1159` inserts `[enc memoryBarrierWithScope:MTLBarrierScopeBuffers]` after *every* dispatch (blocking multi-tier concurrency), and `memcpy_h2d_async`/`d2h_async` block the host thread.
- `build_rocm.sh:16` omits `gfx90a` (MI250X) and `gfx1150`/`gfx1151` (Radeon 890M / Strix Halo).

---

## 4. 9-Silicon-Family Deep Optimization Matrix (P0 / P1 / P2)

| Silicon Family | Key Hardware Envelope | Top Measured Bottlenecks | P0 / P1 / P2 Microarchitectural Optimizations | Projected Speedup |
|---|---|---|---|---|
| **1. NVIDIA Blackwell** (`sm_120` RTX PRO 6000 / 5090, `sm_100` B200 / GB200) | `148–188` SMs, `128 MB` L2, `1.8–8 TB/s`, `tcgen05`, `LDG.256`, TMA, Clusters, Green Contexts, 4th-gen RT | Unpinned 128 MB L2, empty Delassus tiers, V3 528-launch storm, host-synced Render → VLA | **P0:** 128 MB L2 pinning (`HsStateDev` + geoms) + **Green Contexts** overlapping Physics/Render/VLA; **P1:** `tcgen05` MXFP8/NVFP4 + TMA/`LDG.256` + Cluster DSMEM; **P2:** CUDA Graph Conditional Nodes + RT-Core V4 mesh raytracing | **`+15–25%`** physics, **`1.8×–2.6×`** end-to-end VLA/Diffusion, **`3×–8×`** complex render |
| **2. NVIDIA Hopper** (`sm_90` H100 / H200) | `132` SMs, `50 MB` L2, `228 KB` SMEM/SM, `3.35–4.8 TB/s`, WGMMA, TMA, DPX, FP8, Clusters | Unfused FP8 epilogues, non-TMA V3/V4 meshes, multi-warp `reg32` barriers | **P0:** Fused FP8 `cuBLASLt` epilogues + WGMMA + TMA `228 KB` SMEM persistent V3/V4 batching; **P1:** DPX contact clamping + Cluster DSMEM `reg32`; **P2:** NVLink P2P rollout + Graph Conditionals | **`+20–30%`** PPO/VLA, **`3×–5×`** V3 soft & V4 mesh |
| **3. NVIDIA Ada Lovelace** (`sm_89` L4 / L40S / 4090) | `58–142` SMs, **`48–96 MB` L2**, `300–1000 GB/s`, `100 KB` L1+SMEM, FP8 | Unpinned L2, unfused `rgb_f32` GDDR6 traffic on 300 GB/s L4 | **P0:** Pin `36–85 MB` `HsStateDev` in `48–96 MB` L2 + fused `rigid+post` + `5 KB` SMEM geom cache + 2D `16×8` tiles; **P1:** `32 KB` SMEM carveout + FP8 VLA; **P2:** SoA V3 + precomputed AABB | **`+15–25%`** physics, **`1.8×–2.5×`** V4 rigid render on L4 |
| **4. NVIDIA Ampere** (`sm_80` A100 40/80GB) | `108` SMs, `40 MB` L2, **`164 KB` SMEM/SM**, `1.56–2.04 TB/s`, `cp.async`, BF16/TF32 | Launch latency (V3 & non-graphed V4), `S.U_aba` HBM2e stride, CPU VLA staging | **P0:** CUDA Graph `crender_render` + zero-copy DLPack → PyTorch BF16 + `cp.async` pipelined `S.U_aba`/tris into `164 KB` SMEM; **P1:** Persistent SMEM V3 XPBD; **P2:** Contiguous `S.U_aba` `LDG.128` | **`2.0×–3.5×`** closed-loop V4 VLA, **`3.5×–5.0×`** V3 soft-body |
| **5. NVIDIA Turing** (`sm_75` Tesla T4 / RTX 20) | `40` SMs, `4 MB` L2, `300 GB/s`, max `1,024` thr/SM, FP16 TC | Tight `1,024` thr/SM occupancy, small `4 MB` L2, `rgb_f32` GDDR6 round-trip | **P0:** Trim `post`/`mesh` (`33–35 → 32` regs) & `rigid <= 48` + fused `rigid+post` + 2D tiles; **P1:** `__half2` PBR/tone-mapping + FP16 TC Diffusion/VLA; **P2:** `B`-fastest SoA V3 | **`1.7×–2.3×`** V4 render (`>450K FPS`), **`2×–3×`** V3 & Diffusion |
| **6. AMD RDNA2/3/4** (`gfx1032`, `gfx1100`, `gfx1200`) | Wave32, `32–96 MB` Infinity Cache, `8`/`12`-VGPR granules, WMMA (`gfx1100/1200`) | `reg5` (`90` VGPR > `88` cliff), `k_aba` (`128` > `120` RDNA3 cliff), `v_dot2c` instead of WMMA, `StructurizeCFG`, Windows 2s TDR | **P0:** VGPR cliff trim (`reg5: 90→88`, `aba: 128→120`, `snh: 84→80`) + native Wave32 **WMMA** FP16/BF16/FP8; **P1:** Primitive-sorted loop flattening + Infinity Cache pinning; **P2:** WDDM `<250 ms` Graph chunks + `gfx1150/1151` | **`+10–18%`** physics, **`2.5×–3.8×`** PPO on RDNA3/4, **`1.6×–2.2×`** V4 render |
| **7. AMD CDNA2/3** (`gfx90a` MI250X, `gfx942` MI300X) | Wave64, `8` XCDs (`304` CUs), `256 MB` Infinity Cache, `5.3 TB/s`, MFMA + `256` AccVGPR | Wave32 assumptions under-utilize Wave64, cross-XCD NUMA thrashing, missing `gfx90a` build | **P0:** Dual-group Wave64 (`2× AoSoA32` / `reg5_pack4_w64`) + **8-XCD batch sharding**; **P1:** Native **MFMA** for PPO/Diffusion & `32×32` Delassus `G·λ`; **P2:** 32-bank LDS `+1` padding + `gfx90a` build target | **`1.5×–1.9×`** physics, **`2.5×–4.0×`** PPO/VLA, **`+25–40%`** large-`B` scaling |
| **8. Apple Silicon Metal 3/4** (`M1–M5+`, `Apple7..10+`) | Unified Memory (`100–800 GB/s`), 32-lane SIMD, `simdgroup_matrix`, SLC, HW RT (M3+), Metal 4 `MTLTensor` | D4 Apple7 `.metallib` lock, per-dispatch `MTLBarrierScopeBuffers` *(D1/D2 fixed in V4)* | **P0:** Fix D4 + remove per-dispatch buffer barriers + **zero-copy `MTLStorageModeShared` → PyTorch-MPS / MLX**; **P1:** Metal 3/4 HW Ray Tracing (`MTLAccelerationStructure`) + `MTLTensor`/BF16 MPP; **P2:** SLC tiling + ICB | **`1.4×–2.0×`** Metal physics, **`2.5×–4.0×`** UMA VLA/Diffusion, **`3×–6×`** RT render |
| **9. Edge / iGPU** (`256 MiB` Mode, Ryzen `680M–890M`, Jetson Orin `sm_87` & Thor `sm_110`) | Unified LPDDR5/5X, `8–16` SMs/CUs, `2–8 MB` L2, Thor `2,070 TFLOPS` FP4 | `34.4%` `S.IA`/`S.acc` waste, low small-`B` occupancy *(D3 fixed in V4)* | **P0:** Deferred `S.IA`/`S.acc` + FP16 kinematic state (`23.8 → 10.5 MB` @ `B=1024`) + zero-copy pinned buffers; **P1:** Multi-thread/env `B=1..64` MPC kernels; **P2:** Jetson Thor FP4/FP8 VLA co-execution | **`2.26×`** memory capacity (`B=4K` + V4 render in `256 MiB`), **`-40% to -65%`** control latency |

---

## 5. Top-5 Highest-ROI Optimizations

1. **Finish D4/D5 + Zero-Copy GPU Device-Pointer / DLPack Pipeline (`Physics ↔ Render ↔ VLA/PPO`)** *(D1/D2/D3/D6 already patched in V4!)* — Unlocks M3–M5 BF16/Metal 4, stops partial-reset warm-start wipes, and removes CPU/NumPy staging (**`2.0×–4.0×`** end-to-end V4 VLA/Diffusion throughput).
2. **V4 Render2Sim2Real Fast Path** — Precompute per-env mesh AABB once instead of `128×`, cache geoms in `5 KB` SMEM, fuse `rigid + post` for rigid-only scenes, switch to 2D `16×8` pixel tiles, and capture CUDA/HIP Graphs (**`1.8×–3.0×`** rigid FPS, **`3×–6×`** mesh FPS).
3. **V3 Soft-Body & Cloth AoSoA32 Transpose + Persistent SMEM / Chebyshev-Jacobi XPBD + Warp-Reduced Atomics** — Eliminates the 528-launch color storm and 64× atomic contention (**`3.0×–5.0×`** element-steps/s).
4. **Deferred `S.IA`/`S.acc` Allocation + Explicit L2 Persistence Pinning + Contiguous `S.U_aba` + Graph Conditional Tiers** — Reclaims **`34.4%`** humanoid VRAM (`65–524 MB`) and boosts rigid/many-contact physics **`+15–30%`**.
5. **Silicon-Native Matrix & Concurrency Backends** — Blackwell Green Contexts + `tcgen05` MXFP8/NVFP4, RDNA3/4 WMMA, CDNA3 Wave64 + XCD sharding, and Metal 4 Residency Sets + Hardware Ray Tracing (**`2.0×–4.0×`** flagship accelerator utilization).

For the complete file-and-line forensic reference and `gfx1032` AMDHSA ELF msgpack register table, see [`docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md`](https://github.com/phystools/Chrono/blob/main/docs/ARCHITECTURE_AUDIT_AND_OPTIMIZATION.md).
