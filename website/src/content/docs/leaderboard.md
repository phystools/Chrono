---
title: "Community GPU Leaderboard"
description: "Verified multi-vendor GPU physics throughput leaderboard across NVIDIA CUDA, AMD ROCm, Apple Silicon Metal, and CPU iGPUs — plus 3-command PR submission."
---

Run ChronoLogic's reproducible physics benchmark on **your own GPU** (NVIDIA CUDA, AMD ROCm, Apple Silicon Metal, or laptop CPU iGPU) and open a 1-line Pull Request to add your hardware!

---

## 1. Verified Raw Physics Entries (`13-Body / 18-DoF Quadruped`, `decimation=5`, `pg_iters=16`)

| Rank | GPU Silicon | Backend | Batch `B` | `--light` (`env-steps/s`) | `--accurate` (`env-steps/s`) | Substeps/s (`--light`) | `--accurate` Retention | Notes |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | **NVIDIA RTX PRO 6000 Blackwell Server Edition** (96 GB, 600W) | CUDA (`sm_120`) | `32,768` | **`46,481,150`** | **`43,464,179`** | **`232.41M / s`** | **`93.5%`** | `v2.0.0`, CUDA Graph ON, `quad13_nc4_reg5` (`4` contacts, `13` geoms); peak `47,407,428` (`237.04M / s` sub., `44,257,940` acc. / `93.4%`) on `17`-geom variant (`quad13_nc8_reg10`, `4` active contacts) |
| 2 | **NVIDIA RTX PRO 6000 Blackwell Server Edition** (96 GB, 600W) | CUDA (`sm_120`) | `8,192` | **`19,765,415`** | **`18,495,051`** | **`98.83M / s`** | **`93.6%`** | `v2.0.0`, CUDA Graph ON, `quad13_nc4_reg5` (`4` contacts, `13` geoms) |
| 3 | **NVIDIA L4** (72W, Ada) | CUDA (`sm_89`) | `16,384` | **`14,285,304`** | **`13,447,627`** | **`71.43M / s`** | **`94.1%`** | `v2.0.0`, CUDA Graph ON, `0B` spill |
| 4 | **NVIDIA L4** (72W, Ada) | CUDA (`sm_89`) | `8,192` | **`13,793,941`** | **`12,747,380`** | **`68.97M / s`** | **`92.4%`** | `v2.0.0`, CUDA Graph ON |
| 5 | **AMD Radeon RX 6800S** (80W, Laptop) | ROCm (`gfx1032`) | `4,096` | **`3,646,854`** | **`3,480,825`** | **`18.23M / s`** | **`95.4%`** | `0` VGPR/SGPR spills, `--accurate + DR`: `3.32M` |
| 6 | **NVIDIA Tesla T4** (70W, Turing) | CUDA (`sm_75`) | `8,192` | **`2,599,342`** | **`2,490,126`** | **`13.00M / s`** | **`95.8%`** | Free Colab T4 tier (`--accurate + DR`: `2.25M`) |

:::tip[Missing Your GPU?]
We would love verified runs on **RTX 5090 / 4090 / 3090**, **H100 / B200**, **Apple M1–M4 Max/Ultra**, **AMD RX 7900 XTX / 9070 XT**, and **Ryzen 780M / 890M iGPUs**! Follow the 3 commands below and submit a 1-line PR.
:::

---

## 2. Many-Contact Tier Scaling (`NVIDIA RTX PRO 6000 Blackwell`, `B=32,768`)

Verified across all four Delassus SPG register tiers (`reg5`, `reg10`, `reg21`, `reg32`) plus the `HS_MAX_CON=32` contact-eviction overflow cap on **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`96 GB`, `sm_120`, `600W`, `decimation=5`, `pg_iters=16`, CUDA Graph ON, `100%` finite):

| Active Contacts | SPG Tier | Benchmark Case (`NB` / `DoF` / Geoms) | `--light` (`env-steps/s`) | `--accurate` (`env-steps/s`) | Substeps/s (`--light`) | `--accurate` Retention | Max Pen. (`--light`) |
|---:|---|---|---:|---:|---:|---:|---:|
| `4` | `reg5` | `quad13_nc4_reg5` (`13` / `18` / `13`) | **`46,481,150`** (`46.48M`) | **`43,464,179`** (`43.46M`) | **`232.41M / s`** | **`93.5%`** | `0.675 mm` |
| `8` | `reg10` | `quad13_nc44_ovflw` (`13` / `18` / `53`) | **`23,600,645`** (`23.60M`) | **`22,048,813`** (`22.05M`) | **`118.00M / s`** | **`93.4%`** | `0.329 mm` |
| `16` | `reg21` | `art25b_nc16_reg21` (`17` / `22` / `33`) | **`13,401,930`** (`13.40M`) | **`12,441,447`** (`12.44M`) | **`67.01M / s`** | **`92.8%`** | `0.108 mm` |
| `24` | `reg32` | `art33b_nc24_reg32` (`25` / `30` / `49`) | **`5,706,422`** (`5.71M`) | **`5,337,284`** (`5.34M`) | **`28.53M / s`** | **`93.5%`** | `0.093 mm` |
| `32` | `reg32` ceiling | `art41b_nc32_ceil` (`33` / `38` / `65`) | **`4,477,182`** (`4.48M`) | **`4,236,081`** (`4.24M`) | **`22.39M / s`** | **`94.6%`** | `0.086 mm` |
| `40 → 32 cap` | `reg32` overflow | `art49b_nc40_ovflw` (`41` / `46` / `81`) | **`2,846,740`** (`2.85M`) | **`2,118,406`** (`2.12M`) | **`14.23M / s`** | **`74.4%`** | `0.122 mm` |

Reproduce on any CUDA, ROCm, or Apple Metal GPU in one command:

```bash
python benchmarks/many_contact_stress.py --backend auto
```

---

## 3. Verified 78-Body Humanoid & End-to-End RL Entries

| Workload | GPU Silicon | Backend | Batch `B` | Throughput (`env-steps/s`) | Substeps/s | Notes |
|---|---|---|---:|---:|---:|---|
| **78-Body / 83-DoF Humanoid** (raw physics) | **NVIDIA L4** (72W) | CUDA (`sm_89`) | `8,192` | **`1,456,014`** (`1.32M` acc.) | **`7.28M / s`** | `v2.0.0`, `tile=4096`, `k_aba` `~368 GB/s` (`123%` DRAM peak via L2) |
| **78-Body / 79-DoF Humanoid** (raw physics) | **NVIDIA H100 80GB** | CUDA (`sm_90`) | `4,096` / `65,536` | **`807,996`** / **`4,810,000`** | `4.04M` / **`24.05M / s`** | **`9.84×`** same-GPU, same-batch (`B=4,096`) vs. `mujoco-warp 4.1.0`; `4.81M` high-batch peak |
| **78-Body / 79-DoF Humanoid** (raw physics) | **NVIDIA Tesla T4** (70W) | CUDA (`sm_75`) | `4,096` / `8,192` | **`386,121`** / **`414,802`** | `1.93M` / **`2.07M / s`** | **`25.04×`** same-GPU, same-batch (`B=4,096`) vs. `mujoco-warp 4.1.0`; `414.8K` peak @ `B=8,192` |
| **78-Body Humanoid E2E RL** (Native FP8 DDP) | **4× NVIDIA H100 80GB** | CUDA (`sm_90`) | `262,144` | **`10,935,090`** | — | `100M` RL steps in **`9.1 s`** (**`3.76×`** 4-GPU weak scaling vs. `1× H100`) |
| **78-Body Humanoid E2E RL** (Native FP8) | **1× NVIDIA H100 80GB** | CUDA (`sm_90`) | `65,536` | **`2,905,617`** | — | `100M` RL steps in **`34.4 s`** (high-batch single-H100 peak) |
| **78-Body Humanoid E2E RL** (iGPU Turbo, `256 MiB`) | **1× Tesla T4** (`CHRONO_IGPU_MODE=1`) | CUDA (`sm_75`) | `1,024` | **`93,119`** (`95.1K` peak) | — | Runs in **`256.4 MiB`** total VRAM |

---

## 4. Submit Your GPU in 3 Commands

```bash
# 1. Build ChronoLogic for your GPU (auto-detects CUDA / ROCm / Apple Metal)
chronologic-build --backend auto

# 2. Run both --light and --accurate with GPU graphs enabled
CHRONO_USE_GRAPH=1 chronologic-bench --light --batch-sizes 1024,4096,8192,16384 --out my_gpu_light.json
CHRONO_USE_GRAPH=1 chronologic-bench --accurate --batch-sizes 1024,4096,8192,16384 --out my_gpu_accurate.json
```

Open a Pull Request updating `docs/LEADERBOARD.md` and `website/src/content/docs/leaderboard.md` with your printed `env-steps/s`, `substeps/s`, GPU name, OS, and ChronoLogic commit hash — or paste the JSON output into a [GitHub Issue](https://github.com/phystools/ChronoLogic/issues/new)!
