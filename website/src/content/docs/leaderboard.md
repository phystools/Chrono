---
title: "Community GPU Leaderboard"
description: "Verified multi-vendor GPU physics throughput leaderboard across NVIDIA CUDA, AMD ROCm, Apple Silicon Metal, and CPU iGPUs — plus 3-command PR submission."
---

Run Chrono's reproducible physics benchmark on **your own GPU** (NVIDIA CUDA, AMD ROCm, Apple Silicon Metal, or laptop CPU iGPU) and open a 1-line Pull Request to add your hardware!

---

## 1. Verified Raw Physics Entries (`13-Body / 18-DoF Quadruped`, `decimation=5`, `pg_iters=16`)

| Rank | GPU Silicon | Backend | Batch `B` | `--light` (`env-steps/s`) | `--accurate` (`env-steps/s`) | Substeps/s (`--light`) | `--accurate` Retention | Notes |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | **NVIDIA L4** (72W, Ada) | CUDA (`sm_89`) | `16,384` | **`14,285,304`** | **`13,447,627`** | **`71.43M / s`** | **`94.1%`** | `v2.0.0`, CUDA Graph ON, `0B` spill |
| 2 | **NVIDIA L4** (72W, Ada) | CUDA (`sm_89`) | `8,192` | **`13,793,941`** | **`12,747,380`** | **`68.97M / s`** | **`92.4%`** | `v2.0.0`, CUDA Graph ON |
| 3 | **AMD Radeon RX 6800S** (80W, Laptop) | ROCm (`gfx1032`) | `4,096` | **`3,646,854`** | **`3,480,825`** | **`18.23M / s`** | **`95.4%`** | `0` VGPR/SGPR spills, `--accurate + DR`: `3.32M` |
| 4 | **NVIDIA Tesla T4** (70W, Turing) | CUDA (`sm_75`) | `8,192` | **`2,599,342`** | **`2,490,126`** | **`13.00M / s`** | **`95.8%`** | Free Colab T4 tier (`--accurate + DR`: `2.25M`) |

:::tip[Missing Your GPU?]
We would love verified runs on **RTX 5090 / 4090 / 3090**, **H100 / B200**, **Apple M1–M4 Max/Ultra**, **AMD RX 7900 XTX / 9070 XT**, and **Ryzen 780M / 890M iGPUs**! Run the 3 commands below and open a 1-line PR.
:::

---

## 2. Verified 78-Body Humanoid & End-to-End RL Entries

| Workload | GPU Silicon | Backend | Batch `B` | Throughput (`env-steps/s`) | Substeps/s | Notes |
|---|---|---|---:|---:|---:|---|
| **78-Body / 83-DoF Humanoid** (raw physics) | **NVIDIA L4** (72W) | CUDA (`sm_89`) | `8,192` | **`1,456,014`** (`1.32M` acc.) | **`7.28M / s`** | `v2.0.0`, `tile=4096`, `k_aba` `~368 GB/s` (`123%` DRAM peak via L2) |
| **78-Body / 79-DoF Humanoid** (raw physics) | **NVIDIA H100 80GB** | CUDA (`sm_90`) | `65,536` | **`4,810,000`** | **`24.05M / s`** | `53.6×` peak vs. CUDA-graphed `mujoco-warp 4.1.0` |
| **78-Body / 79-DoF Humanoid** (raw physics) | **NVIDIA Tesla T4** (70W) | CUDA (`sm_75`) | `8,192` | **`414,802`** | **`2.07M / s`** | `26.9×` vs. CUDA-graphed `mujoco-warp 4.1.0` |
| **78-Body Humanoid E2E RL** (Native FP8 DDP) | **4× NVIDIA H100 80GB** | CUDA (`sm_90`) | `262,144` | **`10,935,090`** | — | `100M` RL steps in **`9.1 s`** (`382×` vs. `1× H100` baseline) |
| **78-Body Humanoid E2E RL** (Native FP8) | **1× NVIDIA H100 80GB** | CUDA (`sm_90`) | `65,536` | **`2,905,617`** | — | `100M` RL steps in **`34.4 s`** (`101.5×`) |
| **78-Body Humanoid E2E RL** (iGPU Turbo, `256 MiB`) | **1× Tesla T4** (`CHRONO_IGPU_MODE=1`) | CUDA (`sm_75`) | `1,024` | **`93,119`** (`95.1K` peak) | — | Runs in **`256.4 MiB`** total VRAM |

---

## 3. Submit Your GPU in 3 Commands

```bash
# 1. Build Chrono for your GPU (auto-detects CUDA / ROCm / Apple Metal)
chrono-build --backend auto

# 2. Run both --light and --accurate with GPU graphs enabled
CHRONO_USE_GRAPH=1 chrono-bench --light --batch-sizes 1024,4096,8192,16384 --out my_gpu_light.json
CHRONO_USE_GRAPH=1 chrono-bench --accurate --batch-sizes 1024,4096,8192,16384 --out my_gpu_accurate.json
```

Open a Pull Request updating `docs/LEADERBOARD.md` and `website/src/content/docs/leaderboard.md` with your printed `env-steps/s`, `substeps/s`, GPU name, OS, and Chrono commit hash — or paste the JSON output into a [GitHub Issue](https://github.com/phystools/Chrono/issues/new)!
