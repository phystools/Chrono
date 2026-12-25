---
title: "Physics Accuracy, Benchmarks & Hardware Roofline"
description: "ChronoLogic v4.3.0 vs. MuJoCo 4.1.0 accuracy table, strict same-GPU/same-batch speedups, peak multi-GPU throughput, ChronoBLAS, stackless LBVH, RGB-D RB-SOR & ChronoLogic Engine v0.2.0 benchmarks."
---

Every speedup ratio in Section 1 is measured **strictly on the same GPU and at the same batch size `B`** with **CUDA Graphs enabled** and **overflow device-printf warnings disabled (`warn_overflow=0`)** on `mujoco-warp 4.1.0`. Peak high-batch single-GPU and multi-GPU DDP wall-clock numbers are reported in a clearly separated table so throughput scaling is never conflated with per-step hardware speedups.

---

## 0. Physics Accuracy vs. MuJoCo 4.1.0 (`ChronoLogic v4.3.0`)

Reproduce directly on any GPU via `python benchmarks/mujoco_accuracy_table.py`:

Measured step-by-step (`dt = 0.002 s`, semi-implicit Euler, isotropic 3D elliptic friction cone, `pg_iters = 30–35`) against live `mujoco==4.1.0`:

| Scenario | Steps | Trajectory RMSE | Max Pos/Joint Error | Bounce Height Error | Peak Contact Force Error |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Ball Drop — Damped** (`solref="0.02 1.0"`) | 450 | **`0.0006 mm`** | `0.0016 mm` | **`0.0014 mm` (`0.001%`)** | **`0.005%`** (`218.0` vs. `218.0 N`) |
| **Ball Drop — High Bounce** (`solref="0.02 0.1"`) | 450 | **`0.0447 mm`** | `0.1079 mm` | **`0.0703 mm` (`0.013%`)** | **`0.006%`** (`944.8` vs. `944.7 N`) |
| **Ball Drop — Direct Elastic** (`solref="-5000 -10"`) | 450 | **`0.0007 mm`** | `0.0016 mm` | **`0.0005 mm` (`0.000%`)** | **`0.000%`** (`139.8` vs. `139.8 N`) |
| **Sliding Blocks — Ice (`mu=0.05`) vs. Rubber (`mu=0.95`)**\* | 350 | `14.8055 mm` | `28.1284 mm` | — | *See note\** (`5.1` vs. `51.6 N`) |
| **Two Free Balls — Dynamic-vs-Dynamic Collision** | 250 | **`3.2037 mm`** | `8.8077 mm` | — | **`2.122%`** (`236.5` vs. `241.7 N`) |
| **Multi-Free-Body Humanoid + Free Ball (Kick Impact)** | 150 | **`13.4034 mm`** | `39.0216 mm` | — | `16.862%` (`908.6` vs. `777.5 N`) |
| **Quadruped (8-DoF) Locomotion + Floor Contact** | 200 | **`0.3240 mm`** | `0.5462 mm` | — | **`6.009%`** (`167.4` vs. `157.9 N`) |
| **Fixed-Base 4-DoF Arm Trajectory** | 250 | **`1.5758 mrad`** | `6.0788 mrad` | — | — |

:::note[Contact Mechanics Note — Sliding Blocks]
Exact Newtonian Coulomb friction for the `1 kg` rubber cube (`mu=0.95`, `v0=2.0 m/s`) predicts stopping distance `v0²/(2μg) = 0.2146 m` and steady normal load `mg = 9.81 N` (`~4.9 N` per front corner). ChronoLogic's non-associative 3D elliptic-cone SPG achieves **`0.213 m`** (**`1.6 mm`** vs. analytical) with `5.08 N` peak corner load (`9.82 N` total, zero chatter), whereas MuJoCo's convex QCQP relaxation exhibits Todorov's tangential-to-normal lift-off coupling (`51.6 N` spike on a `1 kg` cube, stopping short at `0.187 m`). On the `mu=0.05` ice cube (`analytical = 1.2798 m`), ChronoLogic (`1.280 m`) and MuJoCo (`1.2795 m`) agree to `< 0.5 mm`.
:::

---

## 1. Same-GPU, Same-Batch Raw Physics vs. `mujoco-warp 4.1.0`

<img class="chrono-fig-light" src="/ChronoLogic/figures/chart7_chrono_vs_mujoco_warp.png" alt="ChronoLogic vs. Standard GPU-Accelerated MuJoCo-Warp 4.1.0" />
<img class="chrono-fig-dark" src="/ChronoLogic/figures/chart7_chrono_vs_mujoco_warp_dark.png" alt="ChronoLogic vs. Standard GPU-Accelerated MuJoCo-Warp 4.1.0" />

### Strict Same-GPU, Same-Batch Scaling (`decimation=5`, `dt=0.004 s`, CUDA Graphs ON on Both)

| Robot Benchmark | GPU Silicon | Batch `B` | `mujoco-warp 4.1.0` (Graph ON) | **ChronoLogic** | **Same-GPU, Same-Batch Speedup** | ChronoLogic Substeps/s |
|---|---|---:|---:|---:|---:|---:|
| **78-Body / 79-DoF Humanoid + Dual Hands** (21 contacts/env) | `1× Tesla T4` (70W) | `128` | `7,624` | **`30,590`** | **`4.01×`** | `152,949 / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× Tesla T4` (70W) | `512` | `14,251` | **`131,873`** | **`9.25×`** | `659,365 / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× Tesla T4` (70W) | `1,024` | `14,964` | **`204,706`** | **`13.68×`** | `1.02M / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× Tesla T4` (70W) | `2,048` | `15,429` | **`306,743`** | **`19.88×`** | `1.53M / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× Tesla T4` (70W) | `4,096` | `15,419` | **`386,121`** | **`25.04×`** | `1.93M / s` |
| **13-Body / 18-DoF Quadruped** (4 contacts/env) | `1× Tesla T4` (70W) | `8,192` | `550,717` | **`2,471,780`** | **`4.49×`** | `12.36M / s` |
| **78-Body / 79-DoF Humanoid + Dual Hands** | `1× H100 80GB` | `4,096` | `82,114` | **`807,996`** | **`9.84×`** | `4.04M / s` |

### Peak Single-GPU & Multi-GPU Wall-Clock Throughput (`T=24` E2E RL & High-Batch Raw Physics)

*(Larger batches and multi-GPU DDP are listed separately here — no cross-GPU or cross-batch multipliers.)*

| Workload & Stack | Silicon | Batch `B` | Throughput (`env-steps/s`) | Wall-Clock Time for `100M` RL Steps / Substeps | Notes |
|---|---|---:|---:|---:|---|
| Raw Humanoid Physics (ChronoLogic, `B=8,192`) | `1× Tesla T4` (70W) | `8,192` | **`414,802`** | `2.07M` substeps/s | High-batch T4 peak (`mujoco-warp` peaks at `15.4K` @ `B=2,048`) |
| Raw Humanoid Physics (ChronoLogic, `B=65,536`) | `1× H100 80GB` | `65,536` | **`4,810,000`** | `24.05M` substeps/s | `5.95×` batch scaling vs. `B=4,096` on same H100 |
| Raw Quadruped Physics (ChronoLogic `--light`/`--accurate`) | `1× RTX PRO 6000` (Blackwell) | `32,768` | **`46,481,150`** (`43.46M` acc.) | **`232.41M` substeps/s** | `93.5%` `--accurate` retention |
| E2E Humanoid RL — MuJoCo 4.1 CPU C++20 Pool (16t) | Ryzen 9 6900HS | `64` | `4,853` | `5.7 hr` | CPU baseline |
| E2E Humanoid RL — `mujoco-warp 4.1.0 + rsl_rl` | `1× H100 80GB` | `4,096` | `28,627` | `58.2 min` | Standard `rsl_rl` reference batch |
| E2E Humanoid RL — **ChronoLogic** (`iGPU_TURBO`, `256.4 MiB`) | `1× Tesla T4` | `1,024` | **`93,119`** (`95,075` peak) | `17.9 min` | Fits in `256.4 MiB` total VRAM |
| E2E Humanoid RL — **ChronoLogic** (Laptop ROCm, 80W) | `1× AMD RX 6800S` | `4,096` | **`201,553`** | `8.3 min` | Laptop dGPU, `0 B` spills |
| E2E Humanoid RL — **ChronoLogic** (`RELU_BIAS` cuBLASLt) | `1× Tesla T4` (70W) | `8,192` | **`252,452`** | `6.6 min` | Free Colab T4 (`ppo=309ms`, `15.7 TF/s`) |
| E2E Humanoid RL — **ChronoLogic** (Default BF16) | `1× H100 80GB` | `65,536` | **`2,799,436`** | **`35.7 s`** | Single-H100 high-batch peak |
| E2E Humanoid RL — **ChronoLogic** (Native FP8) | `1× H100 80GB` | `65,536` | **`2,905,617`** | **`34.4 s`** | `+3.8%` vs. BF16 on same GPU & batch |
| E2E Humanoid RL — **ChronoLogic DDP** (Native FP8) | `4× H100 80GB` | `262,144` | **`10,935,090`** | **`9.1 s`** | **`3.76×` 4-GPU weak scaling** vs. `1× H100` (`94%` eff.) |

---

## 2. Hardware Roofline & Occupancy-vs-L2 Duality

<img class="chrono-fig-light" src="/ChronoLogic/figures/chart6_chrono_roofline_analysis.png" alt="ChronoLogic v1.0 Hardware Roofline & Tesla T4 Occupancy Sweeps" />
<img class="chrono-fig-dark" src="/ChronoLogic/figures/chart6_chrono_roofline_analysis_dark.png" alt="ChronoLogic v1.0 Hardware Roofline & Tesla T4 Occupancy Sweeps" />

### Occupancy-vs-L2 Tile Sweep on Tesla T4 (`40` SMs, `4 MB` L2, `B=8,192`)

| Configuration | Active Blocks / SM | Physics (`ms`) | PPO (`ms`) | Throughput (`env-steps/s`) | Total VRAM (`MiB`) |
|---|---:|---:|---:|---:|---:|
| `phys_tile=1024` | `0.4` | `1,244.2` | `367.3` | `115,411` | `1,404.9` |
| `phys_tile=2048` | `0.8` | `731.3` | `367.3` | `164,508` | `1,404.9` |
| `phys_tile=4096` | `1.6` | `484.1` | `367.3` | `208,742` | `1,404.9` |
| `phys_tile=8192` | `3.2` | `384.0` | `367.3` | `232,813` | `1,404.9` |
| **ChronoLogic v1.0 Auto-Tune (ELU)** | **`3.2`** | **`359.0`** | **`367.3`** (`13.2 TF/s`) | **`251,851`** (`262K` peak) | **`1,404.9`** |
| **ChronoLogic v1.0 `RELU_BIAS` (cuBLASLt)** | **`3.2`** | `417.3` | **`309.0`** (**`15.7 TF/s`**) | **`252,452`** | `1,404.9` |
| **ChronoLogic v1.0 `iGPU_TURBO` (`B=2048`)** | `0.8` | — | — | **`132,337`** | **`406.7`** |
| **ChronoLogic v1.0 `iGPU_TURBO` (`B=1024`)** | `0.4` | — | — | **`93,119`** | **`256.4`** |

:::tip[Reproduce on Your GPU]
```bash
python benchmarks/mujoco_accuracy_table.py
python benchmarks/run_roofline_suite.py --light --backend auto --out benchmarks/roofline_light.json
python benchmarks/run_roofline_suite.py --accurate --backend auto --out benchmarks/roofline_accurate.json
```
:::

---

## 3. ChronoLogic v2.0.0 Hardware-Roofline Sprint & Dual-Fidelity (`--light` vs. `--accurate`)

<img class="chrono-fig-light" src="/ChronoLogic/figures/chart9_chrono_v2_roofline_progression.png" alt="ChronoLogic v2.0.0 Hardware-Roofline Optimization Sprint on NVIDIA L4" />
<img class="chrono-fig-dark" src="/ChronoLogic/figures/chart9_chrono_v2_roofline_progression_dark.png" alt="ChronoLogic v2.0.0 Hardware-Roofline Optimization Sprint on NVIDIA L4" />

<img class="chrono-fig-light" src="/ChronoLogic/figures/chart8_chrono_v2_light_vs_accurate.png" alt="ChronoLogic v2.0.0 --light vs --accurate Throughput & Verified Physics Fidelity" />
<img class="chrono-fig-dark" src="/ChronoLogic/figures/chart8_chrono_v2_light_vs_accurate_dark.png" alt="ChronoLogic v2.0.0 --light vs --accurate Throughput & Verified Physics Fidelity" />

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

## 4. ChronoLogic v4.3.0 & `ChronoLogic Engine v0.2.0` — `ChronoBLAS`, Compute, Pure-ISA & Linear-Scaling Benchmarks

Every entry below is primary-source verified on live silicon with **`0 bytes` register spills** across **all `136/136` ChronoLogic kernels** (`441/441` HSACOs = `0 B` spill across `gfx1032/1035/1103`, **`237` Lean 4 proofs**, **`410/410` pytest PASS**) and **`40/40` standalone `ChronoLogic Engine v0.2.0` kernels** (`120/120` HSACOs, **`317/317` pytest PASS**). `ChronoBLAS` + `nvidia_isa.py` PTX 8.x + `bench_vs_cublas.py` are ready for NVIDIA CUDA GPUs (zero NVIDIA Colab runtime numbers fabricated for `v4.3.0`/`v0.2.0`).

### 4.0 `v4.3.0` / `v0.2.0` Live RX 6800S (`gfx1032`) `ChronoBLAS`, LBVH, RGB-D & E2E Linearization Suite

| Subsystem / Benchmark | Workload | Before / Baseline | After (`v4.3.0` / `v0.2.0`) | Verified Speedup / Metric |
|---|---|---:|---:|---:|
| **`ChronoBLAS` Skinny Split-K FP32** | `(M=1/8/16, 2048, 6144)` vs `wave32_gemv` | `0.548 / 1.984 / 3.726 ms` | **`0.432 / 0.379 / 0.396 ms`** | **`1.27× / 5.24× / 9.42×`** |
| **`ChronoBLAS` Non-Pow2 ViT** | `(197, 768, 3072)` cold FP32 / warm FP16 | `2.269 ms` (`wave32_gemv`) | **`0.610 ms`** / **`0.371 ms`** (`2.50 TF`) | **`3.72×`** |
| **`ChronoBLAS` Dense `4096³`** | FP32 / FP16 | — | **`26.09 ms` (`5.27 TF`) / `13.74 ms` (`10.00 TF`)** | `44.6% / 42.4%` RX 6800S peak |
| **`ChronoBLAS` Fused `SwiGLU`** | `(2048, 2048, 5632)` FP32 / FP16 | Unfused 2-GEMM | **`23.38 ms` (`4.04 TF`) / `12.13 ms` (`7.79 TF`)** | Single `X` load |
| **`ChronoBLAS` Persistent `MLP2`** | `(4096 × 128→256→64)` FP32 | `D_hid` HBM spill | **`0.272 ms` (`1.48 TF`)** | `0 B` mid-layer HBM |
| **Stackless LBVH Mesh Raycast** | `B=16, 128×128, T=2048` | `2.218 ms` (brute-force) | **`0.297 ms`** | **`7.46×`** |
| **Fused 1-Pass Rigid+Post** | `B=32, 256×256, G=16` | `0.860 ms` (2-pass HDR) | **`0.698 ms`** (`write_hdr=False`) | **`1.23×`** |
| **GPU 3D Semantic BBoxes** | `B=32, 128×128, K=64` | `80.776 ms` (CPU) | **`0.722 ms`** (raw) / `27.29 ms` (dicts) | **`111.9×` / `2.96×`** |
| **SMEM Soft-Contact Cull** | `B=64, V=216`, `R=8 → 256` | `R=8: 1.608 ms` | `R=64: 1.782 ms` / **`R=256: 2.523 ms`** | **`32× R → 1.57×` time** |
| **Deterministic Cloth Aero Gather** | `B=64, V=1089, Tr=2048` | `2.249 ms` (scatter) | **`1.965 ms`** (`0.0f` det) | **`1.14×`** |
| **Zero-Copy `sync_geoms_to_ptr`** | `B=256, G=13` | `10.277 ms` (D2H+FK+H2D) | **`0.255 ms`** (`max_px_diff=0`) | **`40.3×`** |
| **`fused_rgbd_patch_norm`** | `B=16, 224², P=16, D=768` | `13.59 ms` (v1) / `176.25 ms` (CPU) | **`4.711 ms`** (`0` NCHW VRAM) | **`2.88×` GPU / `37.4×` CPU** |
| **Multi-CTA `prefix_scan_u32`** | `N=2,000,000` | Capped `N <= 1024` | **`0.2392 ms`** (`66.9 GB/s`, `0` diff) | Unlocked (`2000×` cap) |
| **Batched `O(N)` `radix_topk`** | `B=64, N=65,536, K=64` | `246.30 ms` (`np.argsort`) | **`0.5665 ms`** (`0.0f` diff) | **`434.8×`** |
| **8-Warp `attention_pool`** | `B=16, T=4096, C=64` | `2.499 ms` | **`0.424 ms`** (`1` barrier) | **`5.90×`** |
| **GPU RB-SOR Depth Diffusion + Normals** | `240×320, C=8` / `480×640, C=3/8` | Iterative CPU | **`0.298–0.731 ms`** + **`0.070–0.099 ms`** | `1,369–3,357 FPS` (FP64 `<=2.38e-6`) |
| **`ActionChunkingWrapper`** | `B=512, A=12, H=64` | `139.7–142.6 ms` | **`6.30–7.65 ms`** | **`18.3×–22.7×`** |
| **`O(1)` `DecisionTransformer`** | `B=8, K=384` (`ChronoLinearScanBlock`) | `48.1–52.0 ms` | **`3.63–4.55 ms`** | **`10.6×–14.3×`** |
| **`ChronoReplayBuffer`** | `T=16,384, B=16, L=16` | `225.6–230.5 ms` | **`0.549–0.649 ms`** | **`348×–420×`** |
| **`LeRobotEpisodeWriter`** | `N=200k, D=12` stats finalize | `173.9–183.2 ms` | **`2.04–2.08 ms`** | **`85×–88×`** |
| **VLM 3D Waypoint Lift** | GPU 3D stats vs depth unproject | `0.537–0.650 ms` | **`0.025–0.026 ms`** | **`21.4×–24.8×`** |
| **`ChronoVM` Ops 9/10 & `ptx_to_rdna2.py`** | 5-op SSM+GEMV / `_compute_last_use` `L=40` | `0.136 ms` / `4.787 ms` | **`0.101 ms`** / **`1.475 ms`** | **`1.34×`** / **`3.2×`** |

### 4.1 `ChronoMLOps` Single-Pass Kernels vs. PyTorch (`1× NVIDIA RTX PRO 6000 Blackwell sm_120`, `bench_ml_ops.py`)

| Single-Pass Zero-Copy Kernel | PyTorch Baseline | **ChronoLogic Engine `v0.1.4`** | **Speedup** | Verified Parity |
|---|---:|---:|---:|---|
| `unpack_bitplane_bf16` (IEEE-754 RNE) | `0.0915 ms` | **`0.0066 ms`** | **`13.82×`** | `bf16_torch_equal = True` (`0` bit diffs) |
| `scale_orient_1pass` | `0.0476 ms` | **`0.0075 ms`** | **`6.35×`** | Exact orientation + scale |
| `attention_pool` (Flash online softmax) | `0.0405 ms` | **`0.0066 ms`** | **`6.18×`** | `0` `[B, T]` VRAM alloc |
| `residual_rmsnorm` | `0.0346 ms` | **`0.0065 ms`** | **`5.33×`** | Single-pass register-cached |
| `dwconv1d_ln` (`dwConv1d + Resid + LN`) | `0.0339 ms` | **`0.0070 ms`** | **`4.87×`** | Single-pass fused |
| `residual_layernorm` | `0.0112 ms` | **`0.0073 ms`** | **`1.53×`** | Single-pass centered variance |
| `kron_fwht64` (register-resident) | `0.0077 ms` | **`0.0055 ms`** | **`1.40×`** | `0.0` exact, `0 B` SMEM |

### 4.2 Live AMD RX 6800S (`gfx1032`) & CUDA 12.9 (`sm_75..sm_120`) — Linearized Kernels, `ChronoVM` v2 & Pure-ISA Stack

| Workload / Benchmark | Hardware | Before / Baseline | **ChronoLogic `v4.2.4` / `ChronoLogic Engine v0.1.4`** | **Speedup / Metric** | Verified Parity |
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
| **Clean-Room $O(N)$ PTX → RDNA2 Compiler** (`512×512` 2D Tiled GEMM) | RX 6800S (`gfx1032`) | `80` VGPR (`0.3769 ms`) | **`32` VGPR (`-60%`, `0.3367 ms`, `797.25 GFLOPS`)** | **`+11.9%` faster**, `0 B` spills, 2D/3D + loops + `abs`/`sqrt`/`div` | Live parity `< 1e-4` |
| **Lock-Free `ChronoDropInShim`** (`cuLaunchKernel` enqueue) | RX 6800S (`gfx1032`) | Mutex-locked shim | **`4.25 us / launch`** (`276 KB` `.dll`, zero graphics APIs) | Lock-free UAF-safe fast path | `cuGraphLaunch` **`1.63×`** |
| **CUDA 12.9 SASS/PTX Probing & 5 PTX 8.x Emitters** (`ptxas V12.9.86`) | `sm_75..sm_120` (7 archs) | Generic PTX | **`0 B` spills across 100% of targets** (`9–48` regs) | `ATOMS.POPC.INC.32`, `PRMT+LOP3`, `HMMA.16816`, `IADD.64` | Verified via `cuobjdump` |

### 4.3 Verified Linear-Scaling Algorithmic Complexity Upgrades (`v4.2.4`)

| Component | Before → After Complexity | Verified Measurement | Exact Parity |
|---|---|---|---|
| **GPU Counting-Radix Bucketing & Blelloch Scan (`gpu_ml_ops.gpu`)** | $O(N \log N) \to O(N + K)$ + $O(\log N)$ | `1M` paired `(k, v)`: **`0.354 ms`** (**`276.3×`** vs `np.argsort`); Blelloch scan `62.8 us` | Exact bucket counts & scatter |
| **2-Pass Multi-CTA Long-Context Scan (`gpu_ml_ops.gpu`)** | $O(T)$ single-CTA $\to O(\log T)$ span | `B=1, D=64, T=65,536`: **`0.426 ms`** (**`2.57×`** vs 1-CTA, `118.04 GB/s`) | `max_diff = 2.38e-7` |
| **GPU Cloth Self-Collision (`gpu_soft_cloth.gpu`)** | $O(V^2) \to O(V)$ 27-neighbor spatial hash | Folded cloth `B=4`, `64×64` (`V=4,225`, `213.7×` quadratic pairs): **`1.603 ms/step`** (**`2.56×` wall vs `16×16`**) | Exact integer cell-coordinate equivalence |
| **CPU `ClothReferenceSolver.min_nonadjacent_clearance()`** | $O(V^2) \to O(V)$ spatial hash + certificate | `32×32` (`V=1,089`): `2,705.0 → 20.82 ms` (**`129.9×` faster**) | **`abs_err = 0.0`** |
| **Constraint Graph Coloring (`color_constraints_greedy`)** | $O(M \cdot K \cdot \Delta^2) \to O(M \cdot K)$ bitmask | `20,480` tets: `166.71 → 45.74 ms` (**`3.64×` faster**) | **`exact_color_match = True`** |
| **PTX → RDNA2 Loop-Interval Register Recycler (`ptx_to_rdna2.py`)** | $O(N \cdot R)$ / global hammer $\to O(N)$ loop-interval | 16×16 tiled GEMM VGPRs **`80 → 32` (`-60%`)**, **`797.25 GFLOPS`** | Identical `0 B`-spill RDNA2 binaries |
