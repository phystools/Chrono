# ChronoLogic V3 — Lean-Verified Matrix-Free GPU Soft Bodies & Cloth

ChronoLogic V3 (upgraded in `v4.3.0`) extends ChronoLogic's single-source multi-vendor GPU architecture (**NVIDIA CUDA `sm_75..sm_120`**, **AMD ROCm `RDNA2/3/4` & `CDNA`**, **Apple Silicon Metal 3/4**) with **matrix-free batched tetrahedral soft bodies** (`32× R → 1.57×` SMEM soft-contact cull), **ISA-aerodynamic dihedral cloth** (`1.14×` deterministic aero gather), **exact $O(V)$ 27-neighbor spatial-hash cloth self-collision**, **exact $O(M \cdot K)$ bitmask constraint coloring**, **exact two-way rigid-deformable momentum coupling**, **PhysX Deformable USD & Newton importers**, and **237 machine-checked Lean 4 theorems (`0 sorry`, `0 admit`, zero external dependencies)**.

---

## Key Capabilities

1. **Coupled 2×2 Stable Neo-Hookean XPBD Tetrahedral Soft Bodies (`ChronoSoftBodyGPU`, `SoftBodyReferenceSolver`)**
   - Uses the Macklin & Müller (2021) coupled 2×2 SPD Gram formulation (`C_D = ||F||_F`, `C_H = det(F) - (1 + μ/λ)`) for **exact zero rest drift** (`1.64e-8 m` at rest) and unconditional inversion resistance (`det(F) > 0` even under extreme compression).
   - Race-free greedy graph coloring (`color_constraints_greedy`, formally proved in `XPBDConvergence.lean`) with **zero register spills** (`72–80` regs on CUDA `sm_75..sm_120`, `84` VGPRs on RDNA2 `gfx1032`).
   - Supports optional smooth IPC floor barrier repulsion, Rayleigh damping, and Lean-verified $C^1$ Stribeck static-to-kinetic floor friction.

2. **ISA-Aerodynamic Isometric Dihedral Cloth (`ChronoClothGPU`, `ClothReferenceSolver`)**
   - Graph-colored XPBD stretch constraints with Rayleigh damping + exact Müller (2007) isometric dihedral bending (`55–63` regs on CUDA, `61` VGPRs on RDNA2, `0B` spill).
   - Coupled directly to ChronoLogic's **ISA ground-level / altitude atmosphere (`compute_isa_air_density`)** for physically dissipative aerodynamic normal drag & tangential lift (`0 m` sea-level air billows stronger than `5,000 m` high-altitude air).
   - Exact $O(V)$ 27-neighbor spatial-hash GPU cloth self-collision (`chrono_cloth_shash_build_f32` `13` VGPR + `chrono_cloth_shash_contact_f32` `54` VGPR, `0 B` spill/LDS) with 1-ring CSR exclusion — mathematically equivalent to all-pairs self-collision while scaling linearly with vertex count $V$.

3. **Exact Newton-Third-Law Two-Way Rigid-Deformable Coupling (`RigidPrimitive`)**
   - Analytical sphere, box, and capsule SDF primitives with $C^1$ Stribeck friction cone projection and atomic 6D wrench accumulation (`[fx, fy, fz, tx, ty, tz]`).
   - Preserves total linear and angular momentum (`Δp = 0`, `ΔL = 0`) across soft-body/cloth and dynamic rigid bodies (verified both formally in `DeformableContact.lean` and empirically on GPU & CPU).

4. **Drop-In PhysX Deformable USD & Newton/Warp Soft-Body Importers**
   - `from_physx_deformable_usd()` parses `PhysxSchemaPhysxDeformableBodyAPI` / `PhysxDeformableMaterialAPI` (`.usda`), automatically repairing inverted tetrahedra and applying transforms.
   - `from_newton_soft_body()` converts Newton / NVIDIA Warp tetrahedral arrays & Lamé parameters directly into `SoftBodyModelData`.

---

## 5-Line GPU Quickstart

```python
import numpy as np
from chronologic import (
    AtmosphereConfig, ChronoClothGPU, ChronoSoftBodyGPU,
    ClothMaterial, RigidPrimitive, SoftBodyMaterial,
    make_cloth_grid, make_tet_box,
)

# 1. Batched GPU Stable Neo-Hookean Soft Body (B=2,048 parallel worlds, CUDA/ROCm/Metal)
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

---

## Machine-Checked Lean 4 Formal Proofs (`189` Total Theorems, `0 sorry`)

| Module | Theorems | Verified Mathematical Properties |
|---|---:|---|
| `proofs/lean4/ChronoProofs/Hyperelasticity.lean` | `20` | Lamé parameter positivity, SNH energy non-negativity & zero rest energy/stress (`F = I`), coupled 2×2 Gram SPD & non-zero determinant, IPC barrier positivity & repulsion |
| `proofs/lean4/ChronoProofs/XPBDConvergence.lean` | `18` | Non-negative XPBD denominator, singular-Jacobian boundedness (`|\Delta\lambda| \le |C|/\tilde{\alpha}`), strict residual contraction (`\rho \in (0, 1)`), race-free graph coloring (`ColorBatchRaceFree`) |
| `proofs/lean4/ChronoProofs/DeformableContact.lean` | `22` | Cloth stretch & dihedral bending non-negativity / zero-at-rest, $C^1$ Stribeck cone feasibility, exact single & multi-contact Newton-Third-Law linear & angular momentum conservation |
| Rigid-body & solver V2.0 modules (`ContactCone`, `DelassusQP`, `AtmosphereAndMotor`, `PackedContact`, `TreeElimination`) | `129` | Friction cones, Stribeck, Hunt–Crossley, 3D rotational couples, Delassus SPD, ISA air, motors, `bv_decide` bit-packing, concurrent-branch tree elimination |
| **Total (`cd proofs/lean4 && lake build`)** | **`189`** | **`0 sorry`, `0 admit`, `0 warnings`, pure Lean 4 `Init`** |

---

## Verified Cross-Backend Audit & Parity Results

- **Static ABI & Hygiene Audit (`python tests/audit_kernels.py`):** **`136/136`** exact CUDA/ROCm ↔ Apple Metal kernel parity (`441/441` HSACOs = `0 B` spill), 100% explicit `GPU_LAUNCH_BOUNDS`, `0` Metal lambdas, `0` `double` types in Metal, pure LF, `MITNC-1.0`.
- **Zero Register Spills (`0 bytes spill stores / 0 bytes spill loads`):**
  - **NVIDIA CUDA:** Verified `0B` spill across **all 113 kernels** on **`sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_100`, and `sm_120`** (`nvcc -O3 -Xptxas=-v --cubin chrono/native/chrono_all.gpu`).
  - **AMD ROCm:** Verified `vspill=0, sspill=0, scratch=0` across **all 113 kernels** on **`gfx1032`, `gfx1035`, `gfx1103`** (`python tests/audit_hsaco_spills.py`).
- **Live GPU vs. FP64 CPU Golden-Oracle Parity (`python tests/test_chrono_v3_soft_cloth.py --gpu`):**
  - Soft-body drop + floor $C^1$ Stribeck friction: **`0.0057 mm`** (`5.7 µm`) max vertex error (`B=4`, 15 steps, graph-captured, interleaved XPBD contact).
  - Cloth drape over rigid sphere: **`0.0296 mm`** (`29.6 µm`) max vertex error.
  - Cloth ISA wind billowing: **`0.0016 mm`** (`1.6 µm`) max vertex error.
  - GPU two-way soft-rigid impact: **`|Δp| / |p₀| = 4.9 × 10⁻⁵`** (FP32 machine precision), dynamic sphere spin = `4.43 rad/s`.
  - GPU cloth-cloth self-collision clearance: **`103.05 mm`** (`≥ 0.85 × thickness`).

---

## Visual Stress Tests: Complexity & Contact-Count Scaling (`40 → 8,640` Tets on `64` Rigid Obstacles)

Interleaved per-iteration XPBD contact projection eliminates sharp-corner surface pinching across all tested mesh resolutions (`0/8,640` residual inverted tets, `99.4%` volume retained, `2.24×` lower cloth edge strain, and zero NaNs/explosions up to `25 m/s` impacts and `11,250` tets):

![ChronoLogic V3 4x5 3D Shaded Soft-Body & Cloth Stress Filmstrip](figures/v3_soft_body_stress_filmstrip.png)

![ChronoLogic V3 Complexity & Contact-Count Stress Telemetry Dashboard](figures/v3_complexity_and_contact_scaling.png)

| Stress Test (`B=1`, Live RX 6800S GPU) | Mesh / Contacts | Transient → Final Inverted Tets | Volume Retained / Strain | Peak Speed |
|---|---|---:|---|---:|
| **64-Peg Bed (`40` → `1,715` tets)** | `27–512` verts, `9–71` peak con | **`0 → 0`** (`min J > +0.06` always) | `98.9%–99.1%` vol | `1.86–3.58 m/s` |
| **64-Peg Bed (`5,000` tets)** | `1,331` verts, `120` peak con | **`8 → 0`** (`end J = +0.362`) | **`98.9%`** vol | `3.25 m/s` |
| **64-Peg Bed (`8,640` tets)** | `2,197` verts, `153` peak con | **`28 → 0`** (`end J = +0.279`) | **`99.4%`** vol (`27.8 ms/step`) | `2.80 m/s` |
| **Hydraulic Press 80% Crush (`625` tets)** | `216` verts, `103` peak con | **`28 → 0`** (`end J = +0.783`) | **`97.9%`** vol (`21.4% → 83.1%` H) | `1.47 m/s` |
| **5.5 m/s Two-Way Dynamic Bowling** | `625` tets → `12` dynamic rigids | **`16 → 0`** (`end J = +0.909`) | `|Δp|/|p₀| = 1.02×10⁻⁴` | `7.63 m/s` |
| **800-Tri Cloth + 9 Pegs + ISA Breeze** | `441` verts, `1,240` edges, self-col | N/A (`100%` finite) | **`17.66%`** max strain | `4.58 m/s` |

---

## Verified Benchmarks (`1× NVIDIA Tesla T4`, 70W, CUDA Graph ON)

### 1. ChronoLogic V3 Batched Soft-Body & Cloth Throughput (`benchmarks/v3_soft_cloth_bench.py`, `substeps=4, iters=4`)

| Workload | Batch `B` | Mesh Size | Time / Step | `env-steps/s` | `vertex-steps/s` | `element-steps/s` | Finite |
|---|---:|---|---:|---:|---:|---:|:---:|
| **SNH Soft Body** (`3×3×3` hex → 5-tet) | `512` | `64` verts, `135` tets (`33` colors) | `3.59 ms` | **`143K / s`** | **`9.12M / s`** | **`19.24M tets/s`** | Yes |
| **SNH Soft Body** (`3×3×3` hex → 5-tet) | **`2,048`** | `64` verts, `135` tets (`33` colors) | `12.67 ms` | **`162K / s`** | **`10.34M / s`** | **`21.82M tets/s`** | Yes |
| **ISA-Wind Cloth** (sphere drape + wind) | **`512`** | `121` verts, `200` tris, `320` edges | `3.95 ms` | **`129K / s`** | **`15.67M / s`** | **`25.90M tris/s`** | Yes |
| **ISA-Wind Cloth** (sphere drape + wind) | `4,096` | `121` verts, `200` tris, `320` edges | `45.68 ms` | **`90K / s`** | **`10.85M / s`** | **`17.93M tris/s`** | Yes |

### 2. ChronoLogic V2.1 Many-Contact Tier & Overflow Stress Test (`benchmarks/many_contact_stress.py`, Fixed `NB=13` Quadruped, `B=32,768`, `decimation=5`)

Verifies the O(1) lazy-rescan `HsConAcc` overflow fast-reject, warp-level warm-start matching, zero-race `sm.cb` pre-scatter, and zero-atomic grid-stride `reg21`/`reg32` Delassus SPG fixes:

| Contacts / Env | Delassus Tier | `max_pen` (`--light` / `--accurate`) | 25-Step `|Δz|` vs MuJoCo 4.1 | `--light` (`env-steps/s`) | `--accurate` (`env-steps/s`) | Retention | Narrowphase Share (`B=8K`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **`4`** | `reg5` | `0.522 / 0.523 mm` | `0.213 mm` | **`4.18M / s`** (`20.89M` sub/s) | **`4.02M / s`** | **`96.2%`** | `7.1%` |
| **`8`** | `reg10` | `0.262 / 0.263 mm` | `0.235 mm` | **`2.88M / s`** (`14.41M` sub/s) | **`2.78M / s`** | **`96.4%`** | `7.0%` |
| **`16`** | `reg21` | `0.152 / 0.152 mm` | `0.779 mm` | **`1.60M / s`** (`7.98M` sub/s) | **`1.54M / s`** | **`96.8%`** | `6.3%` |
| **`24`** | `reg32` | `0.104 / 0.104 mm` | `0.094 mm` | **`747K / s`** (`3.74M` sub/s) | **`710K / s`** | **`95.1%`** | `4.1%` |
| **`32`** (Cap) | `reg32` | `0.077 / 0.080 mm` | `0.166 mm` | **`674K / s`** (`3.37M` sub/s) | **`647K / s`** | **`96.0%`** | `4.7%` |
| **`44 → 32`** (Overflow) | `reg32` | `0.073 / 0.074 mm` | `0.833 mm` | **`367K / s`** (`1.84M` sub/s) | **`332K / s`** | **`90.6%`** | `12.2%` |

---

## V4.2.3 Linear-Scaling Complexity Upgrades (100% Exact Parity)

In **`v4.2.2–v4.2.3`**, every remaining nonlinear bottleneck in deformable mesh setup, GPU cloth self-collision, and CPU reference verification was replaced with exact linear-time algorithms (verified live on AMD RX 6800S & Ryzen 9 6900HS):

| Subsystem / Algorithm | Complexity Upgrade | Verified Before → After (`v4.2.3`) | Parity |
|---|---|---|---|
| **GPU Cloth Self-Collision (`chrono_cloth_shash_build` + `contact`)** | $O(V^2) \to O(V)$ lock-free 27-neighbor spatial hash (`13` / `54` VGPR, `0 B` spill/LDS) | Folded cloth `B=4`: `16×16` (`V=289`) `0.627 ms` → `32×32` (`V=1,089`, `14.2×` pairs) `0.775 ms` → `50×50` (`V=2,601`, `81.0×` pairs) `1.123 ms` → **`64×64` (`V=4,225`, `213.7×` quadratic pairs) `1.603 ms/step`** (**`2.56×` wall!**) | 100% exact cell-coord equivalence to all-pairs |
| **CPU `ClothReferenceSolver.min_nonadjacent_clearance()`** | $O(V^2) \to O(V)$ adaptive 27-neighbor spatial hash w/ exact `min_d2 <= h^2` certificate | `10×10`: `27.08 → 1.40 ms` (`19.4×`); `20×20`: `414.82 → 10.25 ms` (`40.5×`); **`32×32` (`V=1,089`): `2,705.0 → 20.82 ms` (`129.9×` faster!)** | **`abs_err = 0.0`** (bit-exact) |
| **Greedy Constraint Graph Coloring (`color_constraints_greedy`)** | $O(M \cdot K \cdot \Delta^2) \to O(M \cdot K)$ bitmask OR + `(~used) & (used + 1)` | `2,560` tets `13.65 → 4.48 ms` (`3.05×`); `8,640` tets `49.71 → 15.67 ms` (`3.17×`); **`20,480` tets `166.71 → 45.74 ms` (`3.64×` faster!)** | **`exact_color_match = True`** |

---

## Shipped in V4.1 & V4.2.4: Render2Sim2Real, 6-Family Non-PPO Zoo & `ChronoLogic Engine v0.1.4`

Deformable soft bodies and cloth integrate directly with ChronoLogic's shipped V4.1 & V4.2.4 stack:
- **Zero-Copy PBR Mesh Rendering ([V4 & V4.1 Guide](V4_RENDER2SIM2REAL_AND_VLA.md)):** Non-blocking GPU-event D2D vertex sync feeds live V3 soft-body & cloth meshes straight into `ChronoRendererGPU` (`1,350,315 FPS` `+512`-tri deformable mesh on RTX PRO 6000 Blackwell, `0 B` SMEM mesh pass) and live `Qwen2.5-VL-7B` deformable physics QA.
- **Zero-Copy 6-Family Non-PPO Zoo & `ChronoLogic Engine v0.2.0`:** Train ACT, 1-Step Consistency Flow, VLAs, World Models + GPU-MPPI, FastTD3/SAC, and Decision Transformers directly over GPU state, or use `ChronoLogic Engine`'s standalone `40/40` zero-spill ML/`ChronoBLAS`/VM/CUDA-SASS/PTX→RDNA2 compute core.
