---
title: "Accurate Physics, DR & Lean 4 Proofs"
description: "ChronoLogic dual-fidelity --light / --accurate physics modes, ISA ground-level atmosphere, ChronoDR domain randomization, URDF/SDF/USD & motor Sys-ID, and 237 Lean 4 formal proofs across 10 modules."
---

ChronoLogic introduces a dual-fidelity physics engine (`--light` vs. `--accurate`), built-in GPU-native domain randomization (`ChronoDR`), multi-format robot & real-world characterization importers, and a self-contained **Lean 4** formal verification suite (`proofs/lean4/`) verifying every new contact, viscoelastic, atmospheric, motor, and bit-packing law with **zero `sorry`**.

---

## 1. Dual Fidelity Modes: `--light` vs. `--accurate`

Switch seamlessly between maximum roofline throughput (`--light`) and ultra-realistic real-world contact, motor, and atmospheric physics (`--accurate`) from the CLI, environment variables (`CHRONO_PHYSICS_MODE`), or Python SDK:

| Dimension | `--light` (Maximum Throughput) | `--accurate` (Ultra-Realistic Physics) |
|---|---|---|
| **Use Case** | Early-stage exploration, architecture search, low-VRAM iGPUs | High-fidelity sim2real refinement, hardware validation, dexterous contact & climbing |
| **Normal & Tangential Contact** | 4-tier level-synchronous register-resident Delassus SPG (`condim=3` Coulomb) | Smooth $C^1$ **Stribeck stick-slip** ($\mu_s \to \mu_k$), **Hunt–Crossley** non-adhesive viscoelastic damping, and **3D torsional spin + rolling resistance** contact couples |
| **Electromechanical Motors** | Implicit PD + effort clamp | **Back-EMF torque–speed envelope** ($\omega_{\max}$), **thermal derating** ($s_T \in [0, 1]$), **gearbox backlash deadzone**, and smooth **Coulomb + viscous joint friction** |
| **Atmosphere & Aerodynamics** | Disabled (`0` overhead) | **ISA troposphere drag model** — defaults to **sea-level ground (`elevation = 0 m`, `T = 15 °C`, `ρ = 1.225 kg/m³`) with zero wind (`[0, 0, 0] m/s`)**; configurable elevation and 3D wind fields |
| **Zero-Overhead Isolation** | Single uniform branch (`physics_mode == 0`) — zero extra DRAM loads | All laws execute natively inside the same zero-spill CUDA / ROCm / Metal kernels |

<img class="chrono-fig-light" src="/ChronoLogic/figures/chart8_chrono_v2_light_vs_accurate.png" alt="ChronoLogic v2.0 --light vs --accurate Throughput & Verified Physics Fidelity" />
<img class="chrono-fig-dark" src="/ChronoLogic/figures/chart8_chrono_v2_light_vs_accurate_dark.png" alt="ChronoLogic v2.0 --light vs --accurate Throughput & Verified Physics Fidelity" />

### Python SDK & CLI Usage

```python
from chronologic import ChronoPhysics, MotorConfig, PhysicsConfig, extract_mujoco_model
import numpy as np

md = extract_mujoco_model("robot.xml")

# Maximum roofline throughput (--light)
sim_fast = ChronoPhysics(md, B=4096, mode="light")

# Ultra-realistic physics (--accurate): defaults to ground level (0 m, 1.225 kg/m^3, zero wind)
sim_real = ChronoPhysics(md, B=4096, mode="accurate")

# Customize elevation, wind, and per-joint motor characteristics at runtime (zero recompilation)
sim_real.set_physics_config(
    PhysicsConfig.accurate(
        elevation_m=1600.0,                 # High-altitude air density (~1.048 kg/m^3)
        wind_vel=(3.5, -1.0, 0.0),          # 3D world wind vector (m/s)
        stribeck_ratio=1.30,                # Static / kinetic friction ratio
        restitution_damping=0.20,           # Hunt-Crossley viscoelastic dissipation
        rolling_mu=0.015,                   # Rolling / torsional contact resistance radius (m)
        motor=MotorConfig(
            omega_max=np.full(md.nu, 21.0, np.float32),
            thermal_scale=np.full(md.nu, 0.90, np.float32),
            coulomb_fric=np.full(md.nu, 0.15, np.float32),
            backlash=np.full(md.nu, 0.005, np.float32),
        ),
    )
)
```

```bash
# CLI flags supported by chronologic-bench & chronologic-studio
chronologic-bench --light --backend auto
chronologic-bench --accurate --elevation 0 --wind 0 0 0 --backend auto
chronologic-studio --sim2sim-check robot.xml --accurate
```

---

## 2. Built-In GPU-Native Domain Randomization (`ChronoDR`)

`ChronoDR` vectorizes per-environment (`B`) physical parameter distributions and uploads them directly into GPU state buffers (`dr_friction_scale`, `dr_stiff_scale`, `dr_pd_scale`, `dr_mass_scale`, `dr_motor_scale`, `dr_gravity_z`, `dr_air_density`, `dr_wind_vel`, `dr_joint_offset`) with **zero host recompilation** and **zero VRAM leaks**:

```python
from chronologic import ChronoDR, ChronoPhysics, DRConfig, extract_mujoco_model

md = extract_mujoco_model("robot.xml")
sim = ChronoPhysics(md, B=4096, mode="accurate")
dr = ChronoDR(DRConfig.sim2real_default(), B=4096, nu=md.nu, seed=42)

# Curriculum ramp: start at nominal (strength=0.0) and ramp smoothly to full DR (strength=1.0)
sim.apply_domain_randomization(dr, strength=0.5)

# Partial episode-reset randomization & Ornstein-Uhlenbeck wind gusts
sample = dr.sample(strength=1.0, env_mask=done_mask)
sample.wind_vel = dr.step_wind_gusts(dt=0.02, strength=1.0)
sim.apply_domain_randomization(sample)

# Action latency ring buffer & sensor noise / packet dropouts
ctrl_delayed = dr.apply_action_latency_and_noise(raw_actions, strength=1.0)
obs_noisy = dr.apply_obs_noise(raw_obs, strength=1.0)
```

---

## 3. Multi-Format Loaders & Real-World Motor Characterization

Bring existing robot descriptions and real hardware test-bench data straight into ChronoLogic:

- **Robot & Scene Formats:** Native `load_robot_model(...)` supports **MuJoCo MJCF (`.xml`)**, **URDF (`.urdf`)**, **Gazebo SDF (`.sdf`)**, and **OpenUSD ASCII (`.usda`)** with automatic geometry, inertia, and joint extraction.
- **Hardware Presets:** Built-in `ACTUATOR_PRESETS` (Unitree Go2 M8010, Unitree A1, MIT Mini Cheetah QDD, Dynamixel XM430, ODrive Pro) and `CONTACT_MATERIAL_PRESETS` (rubber on granite/concrete/wood, TPU on aluminum, steel on steel).
- **Bench CSV Motor Sys-ID (`chronologic-studio --fit-motor-data`):** Fit real PD gains, viscous damping, Coulomb dry friction, peak torque, and no-load back-EMF speed directly from recorded motor sweeps (`t, q, qd, q_des, tau`):

```bash
# Fit motor parameters from a real hardware bench CSV and save a RobotCharacterization JSON
chronologic-studio --fit-motor-data bench_sweep.csv --out my_robot_char.json

# Inspect URDF / SDF / USDA / MJCF directly
chronologic-studio --inspect robot.urdf
```

```python
from chronologic import ChronoPhysics, load_robot_model

# Load a URDF and automatically apply measured hardware characterization -> --accurate PhysicsConfig
md, accurate_cfg = load_robot_model("robot.urdf", characterization="my_robot_char.json")
sim = ChronoPhysics(md, B=4096, physics_config=accurate_cfg)
```

---

## 4. Machine-Checked Lean 4 Formal Verification (`proofs/lean4/`)

Every newly implemented contact, viscoelastic, atmospheric, motor, and bit-packing law in ChronoLogic is paired with a machine-checked **Lean 4** proof (`zero sorry`, `zero admit`, zero external Mathlib dependencies — compiles in ~3 s via `lake build` and gated in GitHub Actions CI):

| Module | Verified Theorems (`237` total across 10 modules, `0 sorry`) | Guarantee |
|---|---|---|
| `ChronoProofs/ContactCone.lean` | `projCone3_*` (4), `projCone6_*` (3), `stribeckMu_*` (4), `rotCouple_*` (4) | Unilateral non-penetration ($\lambda_n \ge 0$), zero adhesion, exact 3D & 6D elliptic cone membership, idempotence, smooth monotone Stribeck bounds ($\mu_k \le \mu(v) \le \mu_s$), and discrete-time contractive 3D spin/rolling couples ($\|\boldsymbol{\omega}'\|^2 \le \|\boldsymbol{\omega}\|^2$) |
| `ChronoProofs/ViscoelasticPassivity.lean` | `huntCrossley_nonneg`, `huntCrossley_zero_separated`, `huntCrossley_dissipative`, `delassus_regularized_spd` | Non-adhesive normal contact force ($f_n \ge 0$), hysteresis dissipation on rebound, and strict positive-definiteness of the regularized Delassus QP ($W + \operatorname{diag}(\text{cfm}) \succ 0$) ensuring a unique global solution |
| `ChronoProofs/AtmosphereAndMotor.lean` | `relVel_zero_wind`, `isaDensity_ground/pos/antitone`, `aeroDrag_dissipative`, `motorTorque_bounded`, `motorTorque_backEmf_forward_cap`, `jointFriction_dissipative`, `backlashDeadzone_zero_inside`, `hsPackCi_roundtrip` | Exact ground-level default ($h = 0 \implies \rho = \rho_0$, $\mathbf{v}_{\text{rel}} = \mathbf{v}$), drag & joint-friction passivity ($\mathbf{F}\cdot\mathbf{v} \le 0$), thermal + back-EMF torque ceilings, zero deadzone deflection, and `bv_decide`-verified lossless 32-bit GPU contact packing |
| `ChronoProofs/TreeElimination.lean` | `depth_step_exact`, `depth_lt_of_proper_ancestor`, `equal_depth_not_ancestor`, `equal_depth_disjoint_subtrees`, `levelSweep_reaches_root`, `levelSync_rank1_exact` (13) | Strict tree-depth monotonicity, disjoint subtrees at equal depth (zero cross-branch races), termination in $\le \text{max\_depth}$ barriers (`4×` fewer barriers on quadrupeds), and exact algebraic equivalence between serial and `__match_any_sync` concurrent rank-1 Delassus elimination |
| `ChronoProofs/MuJoCoContactLaw.lean` *(v4.2.4+)* | `solref_damping_pos`, `solref_stiffness_pos`, `solimp_bounds`, `filter_symmetric`, `two_body_delassus_symm`, `two_body_delassus_psd` (9) | Positive damping/stiffness/impedance for standard & direct `solref`/`solimp`, symmetric `contype`/`conaffinity` filtering, and symmetric PSD two-body Delassus Schur-complement coupling *(plus 15 new `v4.3.0` theorems for AABB cull, deterministic cloth aero gather, BVH child bounds & exact pinhole 3D unprojection = `237` total)* |

### Reproduce Locally

```bash
cd proofs/lean4
lake build
```
