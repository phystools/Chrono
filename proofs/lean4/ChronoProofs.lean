import ChronoProofs.Algebra
import ChronoProofs.ContactCone
import ChronoProofs.ViscoelasticPassivity
import ChronoProofs.AtmosphereAndMotor
import ChronoProofs.TreeElimination
import ChronoProofs.Hyperelasticity
import ChronoProofs.XPBDConvergence
import ChronoProofs.DeformableContact
import ChronoProofs.Render2Sim2Real
import ChronoProofs.MuJoCoContactLaw

/-!
# ChronoProofs — Root Formal Verification Module for Chrono v2.0 / V3 / V4

Imports and exports all machine-checked Lean 4 theorems verifying:
- Chrono v2.0 rigid-body contact cones, Stribeck friction, Hunt–Crossley viscoelastic passivity,
  regularized Delassus QP uniqueness, level-synchronous concurrent-branch tree elimination,
  ISA ground-level atmosphere & aerodynamic drag passivity, electromechanical motor
  torque–speed / thermal / backlash bounds, and exact 32-bit GPU contact metadata packing.
- Chrono V3 soft-body hyperelasticity (Lamé positivity, StVK, Corotated, Stable Neo-Hookean),
  XPBD & Vertex Block Descent (VBD) contraction / energy passivity / graph-color race-freedom,
  IPC non-interpenetration barriers, cloth stretch & bending potentials, and exact Newton-third-law
  linear & angular momentum conservation across two-way deformable ↔ rigid coupling.
- Chrono V4 Render2Sim2Real pinhole optics, exact ray-plane/ray-sphere/Z-buffer soundness,
  PBR Lambert radiance & Reinhard tone-mapping `[0, 1)` bounds, depth sensor clamping, and
  inductive convex temporal-ensembling action safety for VLA / Diffusion / Flow-Matching policies.
-/
