---
title: "Benchmarks & Hardware Roofline"
description: "Verified hardware-roofline speedups (46.48M/s Blackwell, 14.29M/s L4), E2E RL vs. mujoco-warp 4.1.0, ChronoEngine v0.1.3 linearized ML/VM/CUDA-SASS/PTX->RDNA2 benchmarks, and v4.2.3 linear-scaling upgrades."
---

Every benchmark reported below is measured with **CUDA Graphs enabled** and **overflow device-printf warnings disabled (`warn_overflow=0`)** on `mujoco-warp 4.1.0` so neither host launch overhead nor console logging throttles the baseline.

---

## 1. Chrono v1.0 vs. `mujoco-warp 4.1.0`

<img class="chrono-fig-light" src="/Chrono/figures/chart7_chrono_vs_mujoco_warp.png" alt="Chrono v1.0 vs. Standard GPU-Accelerated MuJoCo-Warp 4.1.0" />
<img class="chrono-fig-dark" src="/Chrono/figures/chart7_chrono_vs_mujoco_warp_dark.png" alt="Chrono v1.0 vs. Standard GPU-Accelerated MuJoCo-Warp 4.1.0" />

### Raw Physics Scaling (`decimation=5`, `dt=0.004 s`)

| Robot Benchmark | GPU Silicon | Batch `B` | `mujoco-warp 4.1.0` (Graph ON) | **Chrono v1.0** | **Speedup** | Chrono Substeps/s |
|---|---|---:|---:|---:|---:|---:|
| **78-Body / 79-DoF Humanoid + Dual Hands** (21 contacts/env) | `1× Tesla T4` (70W) | `128` | `7,624` | **`30,590`** | `4.01×` | `152,949 / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× Tesla T4` (70W) | `512` | `14,251` | **`131,873`** | `9.25×` | `659,365 / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× Tesla T4` (70W) | `1,024` | `14,964` | **`204,706`** | `13.68×` | `1.02M / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× Tesla T4` (70W) | `2,048` | `15,429` *(peak)* | **`306,743`** | `19.88×` | `1.53M / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× Tesla T4` (70W) | `4,096` | `15,419` | **`386,121`** | `25.04×` | `1.93M / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× Tesla T4` (70W) | `8,192` | *(saturates @ 15.4K)* | **`414,802`** | **`26.88×`** | **`2.07M / s`** |
| **13-Body / 18-DoF Quadruped** (4 contacts/env) | `1× Tesla T4` (70W) | `8,192` | `550,717` | **`2,471,780`** *(2.72M SDK)* | **`4.49×`** *(4.94×)* | **`12.36M–13.61M / s`** |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× H100 80GB` | `4,096` / `65,536` | `82,114` *(89.7K @ B=8K)* | **`807,996`** *(4.81M @ B=64K)* | **`9.84×`** *(53.6× peak)* | **`24.05M / s`** |

### End-to-End Humanoid RL Training (`T=24`, 5 Epochs × 4 Minibatches, `[512, 256, 128]` MLP)

| Stack | Silicon | Batch `B` | Throughput (`env-steps/s`) | Speedup vs. `1× H100` `mujoco-warp` | Time for `100M` Steps |
|---|---|---:|---:|---:|---:|
| MuJoCo 4.1 CPU C++20 Pool (16t) | Ryzen 9 6900HS | `64` | `4,853` | `0.17×` | `5.7 hr` |
| Standard `mujoco-warp 4.1.0 + rsl_rl` | `1× H100 80GB` | `4,096` | `28,627` | `1.0×` (Base) | `58.2 min` |
| **Chrono v1.0** (`iGPU_TURBO`, `256.4 MiB`) | `1× Tesla T4` | `1,024` | **`93,119`** (`95,075` peak) | `3.3×` | `17.9 min` |
| **Chrono v1.0** (Laptop ROCm, 80W) | `1× AMD RX 6800S` | `4,096` | **`201,553`** | **`7.0×`** | `8.3 min` |
| **Chrono v1.0** (`RELU_BIAS` cuBLASLt) | `1× Tesla T4` (70W) | `8,192` | **`252,452`** (`ppo=309ms`, `15.7 TF/s`) | **`8.8×`** | `6.6 min` |
| **Chrono v1.0** (Default BF16) | `1× H100 80GB` | `65,536` | **`2,799,436`** | **`97.8×`** | **`35.7 s`** |
| **Chrono v1.0** (Native FP8) | `1× H100 80GB` | `65,536` | **`2,905,617`** | **`101.5×`** | **`34.4 s`** |
| **Chrono v1.0 DDP** (Native FP8, `94–96%` eff.) | `4× H100 80GB` | `262,144` | **`10,935,090`** | **`382.0×`** | **`9.1 s`** |

---

## 2. Hardware Roofline & Occupancy-vs-L2 Duality

<img class="chrono-fig-light" src="/Chrono/figures/chart6_chrono_roofline_analysis.png" alt="Chrono v1.0 Hardware Roofline & Tesla T4 Occupancy Sweeps" />
<img class="chrono-fig-dark" src="/Chrono/figures/chart6_chrono_roofline_analysis_dark.png" alt="Chrono v1.0 Hardware Roofline & Tesla T4 Occupancy Sweeps" />

### Occupancy-vs-L2 Tile Sweep on Tesla T4 (`40` SMs, `4 MB` L2, `B=8,192`)

| Configuration | Active Blocks / SM | Physics (`ms`) | PPO (`ms`) | Throughput (`env-steps/s`) | Total VRAM (`MiB`) |
|---|---:|---:|---:|---:|---:|
| `phys_tile=1024` | `0.4` | `1,244.2` | `367.3` | `115,411` | `1,404.9` |
| `phys_tile=2048` | `0.8` | `731.3` | `367.3` | `164,508` | `1,404.9` |
| `phys_tile=4096` | `1.6` | `484.1` | `367.3` | `208,742` | `1,404.9` |
| `phys_tile=8192` | `3.2` | `384.0` | `367.3` | `232,813` | `1,404.9` |
| **Chrono v1.0 Auto-Tune (ELU)** | **`3.2`** | **`359.0`** | **`367.3`** (`13.2 TF/s`) | **`251,851`** (`262K` peak) | **`1,404.9`** |
| **Chrono v1.0 `RELU_BIAS` (cuBLASLt)** | **`3.2`** | `417.3` | **`309.0`** (**`15.7 TF/s`**) | **`252,452`** | `1,404.9` |
| **Chrono v1.0 `iGPU_TURBO` (`B=2048`)** | `0.8` | — | — | **`132,337`** | **`406.7`** |
| **Chrono v1.0 `iGPU_TURBO` (`B=1024`)** | `0.4` | — | — | **`93,119`** | **`256.4`** |

:::tip[Reproduce on Your GPU]
```bash
python benchmarks/run_roofline_suite.py --light --backend auto --out benchmarks/roofline_light.json
python benchmarks/run_roofline_suite.py --accurate --backend auto --out benchmarks/roofline_accurate.json
```
:::

---

## 3. Chrono v2.0.0 Hardware-Roofline Sprint & Dual-Fidelity (`--light` vs. `--accurate`)

<img class="chrono-fig-light" src="/Chrono/figures/chart9_chrono_v2_roofline_progression.png" alt="Chrono v2.0.0 Hardware-Roofline Optimization Sprint on NVIDIA L4" />
<img class="chrono-fig-dark" src="/Chrono/figures/chart9_chrono_v2_roofline_progression_dark.png" alt="Chrono v2.0.0 Hardware-Roofline Optimization Sprint on NVIDIA L4" />

<img class="chrono-fig-light" src="/Chrono/figures/chart8_chrono_v2_light_vs_accurate.png" alt="Chrono v2.0.0 --light vs --accurate Throughput & Verified Physics Fidelity" />
<img class="chrono-fig-dark" src="/Chrono/figures/chart8_chrono_v2_light_vs_accurate_dark.png" alt="Chrono v2.0.0 --light vs --accurate Throughput & Verified Physics Fidelity" />

### NVIDIA L4 (`sm_89`, 58 SMs, 48 MB L2, 300 GB/s GDDR6) Roofline Progression (`decimation=5`, `pg_iters=16`, CUDA Graph ON)

Zero register spills verified across **all 73 kernels** on `sm_75, sm_80, sm_89, sm_90, sm_100, sm_120` (and all 9 physics kernels on AMD RDNA2 `gfx1032`):

| Sprint Stage | Quadruped `B=16,384` Kernel Time (20 steps × 5 sub) | Quadruped `--light` (`env-steps/s`) | Quadruped Substeps/s | Key Hardware Wins |
|---|---:|---:|---:|---|
| `v2.0-dev` Baseline (3-tier SPG) | `49.147 ms` | `6,962,439` | `34.81M / s` | Starting point (`reg10` = `59.2%` of time) |
| **Iter 1** (`reg5_pack2` + Fused Epilogue) | `28.164 ms` (`1.75×`) | `11,169,589` | `55.85M / s` | 2-envs/warp Tier-0 solver (`nc <= 5`), fused impulse+Euler (`-46%`), L2 tile sizing |
| **Iter 3** (AoSoA32 + Level-Sync Elim) | `24.860 ms` (`1.98×`) | `12,913,744` | `64.57M / s` | Coalesced `con_f`/`ws`/`xpos`/`xquat`/`U_aba[15]`, `__match_any_sync` concurrent-branch Phase 1 (`4×` fewer barriers) |
| **Iter 4** (Shfl Cone + O(1) WS + 80-Reg) | `22.570 ms` (`2.18×`) | `13,867,507` | `69.34M / s` | Register-shuffle cone projection (`2 → 1` barrier/iter), O(1) warm-start, `__launch_bounds__(64, 12)` (`80` regs, `+20%` occupancy) |
| **`v2.0.0` Final** (0-Spill + Float4 + `blk=32`) | **`21.899 ms` (`2.24×`)** | **`14,285,304`** | **`71.43M / s`** | 4-arg `GPU_NOINLINE` pose loader (`0B` spill all 6 archs), branchless `float4` matvec, multi-stream tier DAG, `blk=32` wave tuning |

### Dual-Fidelity Throughput Across Silicon (`--light` vs. `--accurate` vs. `ChronoDR`)

| Robot Benchmark | GPU Silicon | Batch `B` | `--light` (`env-steps/s`) | `--accurate` (`env-steps/s`) | `--accurate + ChronoDR` (`env-steps/s`) | `--accurate` Retention |
|---|---|---:|---:|---:|---:|---:|
| **13-Body / 18-DoF Quadruped** (`v2.0.0`, Graph ON) | **NVIDIA L4** (72W, CUDA) | `16,384` | **`14,285,304`** (`71.43M` sub/s) | **`13,447,627`** (`67.24M` sub/s) | — | **`94.1%`** (`5.9%` overhead) |
| **13-Body / 18-DoF Quadruped** (`v2.0.0`, Graph ON) | **NVIDIA L4** (72W, CUDA) | `8,192` | **`13,793,941`** (`68.97M` sub/s) | **`12,747,380`** (`63.74M` sub/s) | — | **`92.4%`** (`7.6%` overhead) |
| **78-Body / 83-DoF Humanoid** (`v2.0.0`, `tile=4096`) | **NVIDIA L4** (72W, CUDA) | `8,192` | **`1,456,014`** (`7.28M` sub/s) | **`1,319,250`** (`6.60M` sub/s) | — | **`90.6%`** (`k_aba` `~368 GB/s` = `123%` GDDR6 peak via L2) |
| **13-Body / 18-DoF Quadruped** | **AMD RX 6800S** (80W, ROCm) | `4,096` | `3,646,854` | `3,480,825` | `3,323,158` | **`95.4%`** (`4.6%` overhead) |
| **13-Body / 18-DoF Quadruped** | **NVIDIA Tesla T4** (70W, CUDA) | `8,192` | `2,599,342` | `2,490,126` | `2,246,464` | **`95.8%`** (`4.2%` overhead) |

---

## 4. Chrono v4.2.3 & `ChronoEngine v0.1.3` — Compute, Pure-ISA & Linear-Scaling Benchmarks

Every entry below is primary-source verified on live silicon with **`0 bytes` register spills** across **all `113/113` Chrono kernels** (`24/24` standalone in [`phystools/ChronoEngine`](https://github.com/phystools/ChronoEngine)), **all 7 NVIDIA CUDA 12.9 targets (`sm_75..sm_120`)**, and **100% explicit `GPU_LAUNCH_BOUNDS`**.

### 4.1 `ChronoMLOps` Single-Pass Kernels vs. PyTorch (`1× NVIDIA RTX PRO 6000 Blackwell sm_120`, `bench_ml_ops.py`)

| Single-Pass Zero-Copy Kernel | PyTorch Baseline | **ChronoEngine `v0.1.3`** | **Speedup** | Verified Parity |
|---|---:|---:|---:|---|
| `unpack_bitplane_bf16` (IEEE-754 RNE) | `0.0915 ms` | **`0.0066 ms`** | **`13.82×`** | `bf16_torch_equal = True` (`0` bit diffs) |
| `scale_orient_1pass` | `0.0476 ms` | **`0.0075 ms`** | **`6.35×`** | Exact orientation + scale |
| `attention_pool` (Flash online softmax) | `0.0405 ms` | **`0.0066 ms`** | **`6.18×`** | `0` `[B, T]` VRAM alloc |
| `residual_rmsnorm` | `0.0346 ms` | **`0.0065 ms`** | **`5.33×`** | Single-pass register-cached |
| `dwconv1d_ln` (`dwConv1d + Resid + LN`) | `0.0339 ms` | **`0.0070 ms`** | **`4.87×`** | Single-pass fused |
| `residual_layernorm` | `0.0112 ms` | **`0.0073 ms`** | **`1.53×`** | Single-pass centered variance |
| `kron_fwht64` (register-resident) | `0.0077 ms` | **`0.0055 ms`** | **`1.40×`** | `0.0` exact, `0 B` SMEM |

### 4.2 Live AMD RX 6800S (`gfx1032`) & CUDA 12.9 (`sm_75..sm_120`) — Pass 15 Linearized Kernels, `ChronoVM` v2 & Pure-ISA Stack

| Workload / Benchmark | Hardware | Before / Baseline | **Chrono `v4.2.3` / `ChronoEngine v0.1.3`** | **Speedup / Metric** | Verified Parity |
|---|---|---|---|---|---|
| **Small-`D` (`D=96`) 8-Row Wave32 `dwconv1d_ln`** (`M=552,960`) | RX 6800S (`gfx1032`) | `8.213 ms` (`51.7 GB/s`) | **`2.863 ms` (`148.35 GB/s`)** | **`2.87×` faster** (`0` SMEM barriers) | `max_err = 9.54e-7` |
| **Small-`D` (`D=96`) 8-Row Wave32 `residual_layernorm`** (`M=552,960`) | RX 6800S (`gfx1032`) | `6.347 ms` (`100.3 GB/s`) | **`3.006 ms` (`211.93 GB/s`)** | **`2.11×` faster** (GDDR6 roofline!) | `max_err = 7.15e-7` |
| **2-Pass Multi-CTA $O(\log T)$ `linear_scan`** (`B=1, D=64, T=65,536`) | RX 6800S (`gfx1032`) | `1.094 ms` (1-CTA) | **`0.426 ms` (`118.04 GB/s`)** | **`2.57×` faster** (`1.66×` @ 16K, `2.13×` @ 32K) | `diff = 2.38e-7` |
| **`O(1)` Streaming `linear_scan_stateful`** (`T=1`, `h_init`/`h_final`) | RX 6800S (`gfx1032`) | Full re-scan | **`79.60 us`** (`B=256, D=96`) / **`88.45 us`** (`B=1, D=1920`) | Strictly $O(1)$ per token | `err = 1.19e-7` |
| **Native GPU $O(N+K)$ `radix_bucket`** (`K=256`, `N=1,048,576`) | RX 6800S (`gfx1032`) | `97.89 ms` (`np.argsort`) | **`0.354 ms` (`2.96 Gelem/s`)** | **`276.29×` faster** (`31.4×` @ 65K, `114.3×` @ 262K) | Bit-exact bucket partition |
| **Zero-BLAS Coalesced `wave32_gemv`** (`B=1, K=N=2048`, bias+GELU) | RX 6800S (`gfx1032`) | External BLAS dep | **`0.1206 ms` (`139.32 GB/s`)** | Zero cuBLAS/rocBLAS/PyTorch | `err = 1.07e-6` |
| **`ChronoVM` v2 LDS-Hoisted Persistent Mega-Kernel** (`M=64, D=256`) | RX 6800S (`gfx1032`) | v1 `0.1352 ms` GPU | 8-op **`0.0839 ms` GPU** / 16-op **`0.0984 ms` GPU** | **`1.61×` vs v1** / **`1.63×` wall** (16-op) | `0.0` bit diff, `4 KB` LDS |
| **Fused 1-Pass `unpack_bitplane_fwht64_bf16`** (`[2, 1024, 1024]`) | RX 6800S (`gfx1032`) | `0.2118 ms` (2-pass) | **`0.0993 ms`** (`15` VGPR, `0 B` LDS/spill) | **`2.13×` faster** | **`bf16_bit_diff = 0`** |
| **True Gauss-Seidel Cross-Block HCD** (`[2, 64, 512]`, `4×128`) | RX 6800S (`gfx1032`) | Block-Jacobi | **`0.3095 ms`** (`sparse_trail` `14` VGPR, `0 B` spill) | Exact cross-block GS | **`bit_diff = 0`, `BH_err = 0.0`** |
| **Clean-Room $O(N)$ PTX → RDNA2 Compiler** (`512×512` 2D Tiled GEMM) | RX 6800S (`gfx1032`) | `80` VGPR (`0.3769 ms`) | **`32` VGPR (`-60%`, `0.3367 ms`, `797.25 GFLOPS`)** | **`+11.9%` faster**, `0 B` spills, 2D/3D + loops | Live parity `< 1e-4` |
| **Lock-Free `ChronoDropInShim`** (`cuLaunchKernel` enqueue) | RX 6800S (`gfx1032`) | Mutex-locked shim | **`4.25 us / launch`** (`276 KB` `.dll`, zero graphics APIs) | Lock-free UAF-safe fast path | `cuGraphLaunch` **`1.63×`** |
| **CUDA 12.9 SASS/PTX Probing & 5 PTX 8.x Emitters** (`ptxas V12.9.86`) | `sm_75..sm_120` (7 archs) | Generic PTX | **`0 B` spills across 100% of targets** (`9–48` regs) | `ATOMS.POPC.INC.32`, `PRMT+LOP3`, `HMMA.16816`, `IADD.64` | Verified via `cuobjdump` |

### 4.3 Verified Linear-Scaling Algorithmic Complexity Upgrades (`v4.2.3`)

| Component | Before → After Complexity | Verified Measurement | Exact Parity |
|---|---|---|---|
| **GPU Counting-Radix Bucketing & Blelloch Scan (`gpu_ml_ops.gpu`)** | $O(N \log N) \to O(N + K)$ + $O(\log N)$ | `1M` paired `(k, v)`: **`0.354 ms`** (**`276.3×`** vs `np.argsort`); Blelloch scan `62.8 us` | Exact bucket counts & scatter |
| **2-Pass Multi-CTA Long-Context Scan (`gpu_ml_ops.gpu`)** | $O(T)$ single-CTA $\to O(\log T)$ span | `B=1, D=64, T=65,536`: **`0.426 ms`** (**`2.57×`** vs 1-CTA, `118.04 GB/s`) | `max_diff = 2.38e-7` |
| **GPU Cloth Self-Collision (`gpu_soft_cloth.gpu`)** | $O(V^2) \to O(V)$ 27-neighbor spatial hash | Folded cloth `B=4`, `64×64` (`V=4,225`, `213.7×` quadratic pairs): **`1.603 ms/step`** (**`2.56×` wall vs `16×16`**) | Exact integer cell-coordinate equivalence |
| **CPU `ClothReferenceSolver.min_nonadjacent_clearance()`** | $O(V^2) \to O(V)$ spatial hash + certificate | `32×32` (`V=1,089`): `2,705.0 → 20.82 ms` (**`129.9×` faster**) | **`abs_err = 0.0`** |
| **Constraint Graph Coloring (`color_constraints_greedy`)** | $O(M \cdot K \cdot \Delta^2) \to O(M \cdot K)$ bitmask | `20,480` tets: `166.71 → 45.74 ms` (**`3.64×` faster**) | **`exact_color_match = True`** |
| **PTX → RDNA2 Loop-Interval Register Recycler (`ptx_to_rdna2.py`)** | $O(N \cdot R)$ / global hammer $\to O(N)$ loop-interval | 16×16 tiled GEMM VGPRs **`80 → 32` (`-60%`)**, **`797.25 GFLOPS`** | Identical `0 B`-spill RDNA2 binaries |
