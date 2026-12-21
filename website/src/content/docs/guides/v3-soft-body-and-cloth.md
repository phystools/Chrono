---
title: V3 Soft Bodies & Cloth
description: Lean-verified matrix-free batched GPU Stable Neo-Hookean soft bodies, ISA-aerodynamic cloth, two-way rigid coupling, and V2.1 many-contact scaling.
---

Chrono V3 extends Chrono's single-source multi-vendor GPU architecture (**NVIDIA CUDA `sm_75..sm_120`**, **AMD ROCm `RDNA2/3/4` & `CDNA`**, **Apple Silicon Metal 3/4**) with **matrix-free batched tetrahedral soft bodies**, **ISA-aerodynamic dihedral cloth**, **exact two-way rigid-deformable momentum coupling**, **PhysX Deformable USD & Newton importers**, and **189 machine-checked Lean 4 theorems (`0 sorry`, `0 admit`, zero external dependencies)**.

## Key Capabilities

1. **Coupled 2×2 Stable Neo-Hookean XPBD Tetrahedral Soft Bodies (`ChronoSoftBodyGPU`, `SoftBodyReferenceSolver`):**
   - Uses the Macklin & Müller (2021) coupled 2×2 SPD Gram formulation (`C_D = ||F||_F`, `C_H = det(F) - (1 + μ/λ)`) for **exact zero rest drift** (`1.64e-8 m` at rest) and unconditional inversion resistance (`det(F) > 0` under extreme compression).
   - Race-free greedy graph coloring (`color_constraints_greedy`, formally proved in `XPBDConvergence.lean`) with **zero register spills** (`72–80` regs on CUDA `sm_75..sm_120`, `84` VGPRs on RDNA2 `gfx1032`).
   - Supports optional smooth IPC floor barrier repulsion, Rayleigh damping, and Lean-verified $C^1$ Stribeck floor friction.
2. **ISA-Aerodynamic Isometric Dihedral Cloth (`ChronoClothGPU`, `ClothReferenceSolver`):**
   - Graph-colored XPBD stretch constraints with Rayleigh damping + exact Müller (2007) isometric dihedral bending (`55–63` regs on CUDA, `61` VGPRs on RDNA2, `0B` spill).
   - Coupled directly to Chrono's **ISA atmosphere (`compute_isa_air_density`)** for dissipative aerodynamic drag & tangential lift, plus Jacobi thickness self-collision with 1-ring CSR exclusion.
3. **Exact Two-Way Rigid-Deformable Coupling (`RigidPrimitive`):**
   - Analytical sphere, box, and capsule SDF primitives with $C^1$ Stribeck friction cones and atomic 6D wrench accumulation conserving linear & angular momentum.
4. **PhysX Deformable USD & Newton/Warp Soft-Body Importers:**
   - `from_physx_deformable_usd()` and `from_newton_soft_body()` convert tetrahedral meshes and material parameters directly into `SoftBodyModelData`.

## 5-Line GPU Quickstart

```python
import numpy as np
from chrono import (
    AtmosphereConfig, ChronoClothGPU, ChronoSoftBodyGPU,
    ClothMaterial, RigidPrimitive, SoftBodyMaterial,
    make_cloth_grid, make_tet_box,
)

# 1. Batched GPU Stable Neo-Hookean Soft Body (B=2,048 parallel worlds)
box = make_tet_box(size=(0.2, 0.2, 0.2), divs=(3, 3, 3), center=(0.0, 0.0, 0.25),
                   material=SoftBodyMaterial(youngs_modulus=3.0e4, poissons_ratio=0.35))
sb = ChronoSoftBodyGPU(box, B=2048, backend="auto", floor_z=0.0)
sb.step(100, dt=0.01, substeps=4, iters=4)
pos_sb = sb.get_state()["pos"]  # (2048, 64, 3) float32
sb.close()

# 2. Batched GPU ISA-Aerodynamic Cloth draped over an analytical rigid sphere
cloth = make_cloth_grid(width=0.6, height=0.6, nx=10, ny=10, origin=(-0.3, -0.3, 0.50),
                        material=ClothMaterial(area_density=0.25, stretch_stiffness=2.0e4))
cl = ChronoClothGPU(cloth, B=512, backend="auto", floor_z=0.0, max_rigids=1,
                    atmosphere=AtmosphereConfig(enabled=True, elevation_m=0.0, wind_vel=(2.0, 0.0, 0.0)))
cl.set_rigids([RigidPrimitive(kind="sphere", pos=np.array([0.0, 0.0, 0.25]), size=np.array([0.16, 0.0, 0.0]))])
cl.step(100, dt=0.01, substeps=4, iters=4, update_dynamic_primitives=False)
pos_cl = cl.get_state()["pos"]  # (512, 121, 3) float32
cl.close()
```

## Lean 4 Formal Proofs (`189` Total Theorems, `0 sorry`)

| Module | Theorems | Verified Properties |
|---|---:|---|
| `Hyperelasticity.lean` | `20` | Lamé positivity, SNH zero rest energy/stress, coupled 2×2 Gram SPD, IPC barrier repulsion |
| `XPBDConvergence.lean` | `18` | Positive XPBD denominator, singular-Jacobian boundedness, strict contraction, race-free graph coloring |
| `DeformableContact.lean` | `22` | Cloth stretch & bending potentials, $C^1$ Stribeck feasibility, exact two-way linear/angular momentum conservation |
| Rigid & Solver V2.0 Modules | `129` | Friction cones, Stribeck, Hunt–Crossley, 3D rotational couples, Delassus SPD, ISA air, motors, `bv_decide` packing, concurrent-branch tree elimination |
| **Total (`lake build`)** | **`189`** | **`0 sorry`, `0 admit`, `0 warnings`** |

## Verified Parity, Zero-Spill & Benchmarks (`1× Tesla T4`, 70W, CUDA Graph ON)

- **Cross-Backend Lockstep:** **`82/82`** CUDA/ROCm ↔ Apple Metal ABI parity, **`0B` spills** on `sm_75, sm_80, sm_89, sm_90, sm_100, sm_120` and `gfx1032`.
- **GPU vs. FP64 CPU Parity (Interleaved XPBD Contact):** `0.0057 mm` soft-body drop + Stribeck, `0.0296 mm` cloth drape, `0.0016 mm` ISA wind billowing, `4.9 × 10⁻⁵` relative two-way linear momentum error.

## Visual Stress Tests (`40 → 8,640` Tets on `64` Rigid Obstacles, 80% Crush, 2-Way Bowling & Cloth)

Interleaved per-iteration XPBD contact projection yields **`0/8,640` residual inverted tets (`end J = +0.279`, `99.4%` volume retained)** on a 64-obstacle peg bed, **`0 → 0` inversions** across `40–1,715` tets, **`7.5×` fewer peak inversions** under 80% hydraulic press crush (`28 → 0`), and **`2.24×` lower cloth edge strain (`17.66%`)**:

![Chrono V3 4x5 3D Shaded Soft-Body & Cloth Stress Filmstrip](/Chrono/figures/v3_soft_body_stress_filmstrip.png)

![Chrono V3 Complexity & Contact-Count Stress Telemetry Dashboard](/Chrono/figures/v3_complexity_and_contact_scaling.png)

### Batched V3 Soft-Body & Cloth Throughput (`substeps=4, iters=4`)

| Workload | Batch `B` | Mesh Size | Time / Step | `env-steps/s` | `vertex-steps/s` | `element-steps/s` |
|---|---:|---|---:|---:|---:|---:|
| **SNH Soft Body** | `512` | `64` verts, `135` tets (`33` colors) | `3.59 ms` | **`143K / s`** | **`9.12M / s`** | **`19.24M tets/s`** |
| **SNH Soft Body** | **`2,048`** | `64` verts, `135` tets (`33` colors) | `12.67 ms` | **`162K / s`** | **`10.34M / s`** | **`21.82M tets/s`** |
| **ISA-Wind Cloth** | **`512`** | `121` verts, `200` tris, `320` edges | `3.95 ms` | **`129K / s`** | **`15.67M / s`** | **`25.90M tris/s`** |
| **ISA-Wind Cloth** | `4,096` | `121` verts, `200` tris, `320` edges | `45.68 ms` | **`90K / s`** | **`10.85M / s`** | **`17.93M tris/s`** |

### V2.1 Many-Contact Tier & Overflow Scaling (`NB=13` Quadruped, `B=32,768`, `decimation=5`)

| Contacts / Env | Tier | `max_pen` (`--light` / `--accurate`) | 25-Step `|Δz|` vs MuJoCo | `--light` (`env-steps/s`) | `--accurate` (`env-steps/s`) | Retention | Narrowphase (`B=8K`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **`4`** | `reg5` | `0.522 / 0.523 mm` | `0.213 mm` | **`4.18M / s`** | **`4.02M / s`** | **`96.2%`** | `7.1%` |
| **`8`** | `reg10` | `0.262 / 0.263 mm` | `0.235 mm` | **`2.88M / s`** | **`2.78M / s`** | **`96.4%`** | `7.0%` |
| **`16`** | `reg21` | `0.152 / 0.152 mm` | `0.779 mm` | **`1.60M / s`** | **`1.54M / s`** | **`96.8%`** | `6.3%` |
| **`24`** | `reg32` | `0.104 / 0.104 mm` | `0.094 mm` | **`747K / s`** | **`710K / s`** | **`95.1%`** | `4.1%` |
| **`32`** (Cap) | `reg32` | `0.077 / 0.080 mm` | `0.166 mm` | **`674K / s`** | **`647K / s`** | **`96.0%`** | `4.7%` |
| **`44 → 32`** (Overflow) | `reg32` | `0.073 / 0.074 mm` | `0.833 mm` | **`367K / s`** | **`332K / s`** | **`90.6%`** | `12.2%` |

## V4+ Roadmap: Render2Sim2Real & Beyond-PPO Foundation Models

Chrono `V4+` expands beyond standalone GPU PPO to support **Render2Sim2Real** batched GPU multi-view RGB-D / segmentation / tactile rendering directly from GPU physics buffers, plus model-agnostic training and closed-loop evaluation adapters for **VLAs (Vision-Language-Action models)**, **VLMs**, **Diffusion & Flow-Matching Policies**, **Off-Policy RL (SAC / TD3 / Dreamer)**, and **World Models**.
