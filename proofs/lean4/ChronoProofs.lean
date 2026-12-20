import ChronoProofs.Algebra
import ChronoProofs.ContactCone
import ChronoProofs.ViscoelasticPassivity
import ChronoProofs.AtmosphereAndMotor
import ChronoProofs.TreeElimination

/-!
# ChronoProofs — Root Formal Verification Module for Chrono v2.0

Imports and exports all machine-checked Lean 4 theorems verifying Chrono v2.0's
contact cones, Stribeck friction, Hunt–Crossley viscoelastic passivity, regularized
Delassus QP uniqueness, level-synchronous concurrent-branch tree elimination,
ISA ground-level atmosphere & aerodynamic drag passivity, electromechanical motor
torque–speed / thermal / backlash bounds, and exact 32-bit GPU contact metadata packing.
-/
