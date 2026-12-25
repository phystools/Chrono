# Chrono v4.3.0 — Machine-Checked Lean 4 Physics Proofs

Self-contained, zero-dependency **Lean 4** formal verification suite (**`237` verified public theorems across 10 modules, `0 sorry`, `0 admit`**) verifying the mathematical and physical invariants of Chrono's `--accurate` contact solver, MuJoCo 4.1 `solref`/`solimp` & two-body Delassus Schur-complement laws, viscoelastic compliance, level-synchronous concurrent-branch Delassus tree elimination, atmosphere/aerodynamics, electromechanical motors, lossless 32-bit GPU contact bit-packing, V3 Stable Neo-Hookean hyperelasticity/XPBD/deformable-contact/aero-gather, and V4 pinhole optics/BVH/Reinhard/convex action chunking.

Because `ChronoProofs` builds purely on Lean 4's core `Init` and `Std.Tactic.BVDecide` (zero Mathlib download), `lake build` compiles from scratch in ~3 seconds locally and in GitHub Actions CI.

## Verified Theorem Inventory (`237` Total Public Theorems Across 10 Modules, `0 sorry`)

*(Modules below highlight V2.0 rigid-body core; see also `Algebra.lean` (80), `Hyperelasticity.lean` (25), `XPBDConvergence.lean` (13), `DeformableContact.lean` (22), `Render2Sim2Real.lean` (24), and `MuJoCoContactLaw.lean` (9) for the complete `222`-theorem suite.)*

### `ChronoProofs/ContactCone.lean` (`15` Theorems)
- **3D Coulomb Cone (`hs_proj_cone_3`):**
  - `projCone3_normal_nonneg` — Unilateral Signorini non-penetration ($\lambda_n \ge 0$).
  - `projCone3_zero_when_separating` — Zero adhesion ($\lambda_n \le 0 \implies \boldsymbol{\lambda} = \mathbf{0}$).
  - `projCone3_in_cone` — Exact Coulomb cone membership ($\lambda_{t1}^2 + \lambda_{t2}^2 \le (\mu \lambda_n)^2$).
  - `projCone3_idempotent` — Feasible impulses are fixed points.
- **6D Elliptic Friction Cone (`condim=4/6`):**
  - `projCone6_normal_nonneg`, `projCone6_in_cone`, `projCone6_idempotent` — Anisotropic sliding + torsional spin + rolling elliptic cone membership and idempotence.
- **Smooth $C^1$ Stribeck Stick-Slip Friction (`hs_stribeck_mu`):**
  - `stribeckMu_at_rest` — Exact static friction at zero slip ($\mu_{\text{eff}}(0) = \mu_s$).
  - `stribeckMu_bounds` — Global boundedness ($\mu_k \le \mu_{\text{eff}}(v) \le \mu_s$).
  - `stribeckMu_pos` — Strict positivity ($\mu_{\text{eff}}(v) > 0$).
  - `stribeckMu_antitone` — Monotone smooth decay with slip speed ($0 \le v_1 \le v_2 \implies \mu(v_2) \le \mu(v_1)$).
- **3D Torsional Spin & Rolling Contact Couple (`hs_rot_contact_couple`):**
  - `rotCouple_zero_when_separating` — Zero rotational adhesion when $\lambda_n \le 0$.
  - `rotCouple_in_elliptic_cone` — Elliptic rotational cone bound $(\tau_n/\mu_s)^2 + (\tau_{r1}/\mu_r)^2 + (\tau_{r2}/\mu_r)^2 \le \max(0, \lambda_n)^2$.
  - `rotCouple_dissipative` — Strict rotational passivity ($\boldsymbol{\tau} \cdot \boldsymbol{\omega} \le 0$).
  - `rotCouple_discrete_contractive` — Discrete-time substep contractivity ($\|\boldsymbol{\omega} + \boldsymbol{\tau}/I\|^2 \le \|\boldsymbol{\omega}\|^2$ for $0 \le c_{\text{rot}} \le I$), ruling out oscillation or sign reversal on lightweight bodies.

### `ChronoProofs/ViscoelasticPassivity.lean` (`4` Theorems)
- `huntCrossley_nonneg` — Zero adhesive pull during rapid contact rebound ($f_n \ge 0$).
- `huntCrossley_zero_separated` — Zero normal force when separated ($\delta \le 0 \implies f_n = 0$).
- `huntCrossley_dissipative` — Hysteresis energy dissipation ($f_n(\delta, -v) \le f_n(\delta, +v)$).
- `delassus_regularized_spd` — Strict positive-definiteness of $A = W + \operatorname{diag}(\text{cfm})$ for any $W \succeq 0$ and $\text{cfm} > 0$, guaranteeing a unique global minimizer for Chrono's SPG solver.

### `ChronoProofs/AtmosphereAndMotor.lean` (`10` Theorems)
- **ISA Atmosphere & Aerodynamics:**
  - `relVel_zero_wind` — Exact zero-wind default ($\mathbf{v}_{\text{rel}} = \mathbf{v}$).
  - `isaDensity_ground` — Exact sea-level ground default ($h = 0 \implies \rho = \rho_0 = 1.225\text{ kg/m}^3$).
  - `isaDensity_pos`, `isaDensity_antitone` — Positive, monotonically decreasing density with altitude.
  - `aeroDrag_dissipative` — Unconditional drag passivity ($\mathbf{F}_{\text{drag}} \cdot \mathbf{v}_{\text{rel}} \le 0$).
- **Electromechanical Motors (`hs_motor_envelope`, `hs_backlash_deadzone`):**
  - `motorTorque_bounded` — Strict peak & thermal-derated torque envelope ($|\tau| \le s_T \tau_{\text{peak}}$).
  - `motorTorque_backEmf_forward_cap` — Back-EMF no-load ceiling ($\dot{q} \ge \omega_{\max} \implies \tau \le 0$).
  - `jointFriction_dissipative` — Viscous + smooth Coulomb friction passivity.
  - `backlashDeadzone_zero_inside` — Exact zero transmitted deflection inside $[-\delta_b, +\delta_b]$.
- **GPU Contact Bit-Packing (`hs_pack_ci` / `hs_unpack_*`):**
  - `hsPackCi_roundtrip` — `bv_decide`-verified lossless 32-bit `UInt32` round-trip for all `body < 1024`, `geom < 1024`, and `etag + 4 < 4096`.

### `ChronoProofs/TreeElimination.lean` (`6` Headline / `13` Total Theorems)
- **Level-Synchronous Concurrent-Branch Delassus Elimination (`hs_delassus_spg_reg5_core`, `hs_delassus_spg_reg_core`):**
  - `KinematicTree.depth_step_exact` — Advancing `cur_b := parent cur_b` decreases tree depth by exactly `1` (`depth b = 1 + depth (parent b)`).
  - `KinematicTree.depth_lt_of_proper_ancestor` — Every proper ancestor has strictly smaller depth (`depth a < depth b`), ensuring all descendants (`> d`) are eliminated strictly before level `d`.
  - `KinematicTree.equal_depth_not_ancestor` — Two distinct bodies `u ≠ v` at equal tree depth cannot be ancestors of one another.
  - `KinematicTree.equal_depth_disjoint_subtrees` — Distinct bodies at equal depth have completely disjoint subtrees (`∀ x, IsAncestor u x → ¬ IsAncestor v x`), guaranteeing zero cross-branch coupling or race conditions.
  - `KinematicTree.levelSweep_reaches_root` — Exact termination in at most `max_depth` level-synchronous barriers (`3` instead of `12` on a 4-legged quadruped).
  - `levelSync_rank1_exact` — Exact algebraic equivalence between serial single-body elimination and Chrono's concurrent `__match_any_sync`-gated rank-1 update (`body i = body j`).

## Build & Verify

```bash
cd proofs/lean4
lake build
```
