import ChronoProofs.Algebra
import Std.Tactic.BVDecide

/-!
# ChronoProofs.AtmosphereAndMotor — Atmosphere, Aerodynamic Passivity, Motor Bounds & GPU Bit-Packing

Formally verifies Chrono v2.0 `--accurate` physical characteristics and core kernel invariants:
  1. ISA Troposphere Atmosphere & Aerodynamic Drag:
     - Exact sea-level ground default (`h = 0, wind = 0 → T = T0, ρ = ρ0, v_rel = v`)
     - Positivity & altitude monotonicity (`0 ≤ h1 ≤ h2 → ρ(h2) ≤ ρ(h1)`)
     - Unconditional aerodynamic drag passivity (`F_drag · v_rel ≤ 0`)
  2. Electromechanical Motor Model (Torque–Speed, Back-EMF, Thermal Derating & Backlash):
     - Thermal & peak torque envelope (`|τ_out| ≤ s_T · τ_peak`)
     - Back-EMF forward cap (`qd ≥ ω_max → τ_out ≤ 0`, zero super-synchronous runaway!)
     - Joint viscous + Coulomb/Stribeck friction passivity (`-τ_fric(qd) · qd ≤ 0`)
     - Gearbox backlash deadzone soundness (`|θ| ≤ δ_b → deadzone(θ, δ_b) = 0`)
  3. Exact GPU 32-Bit Contact Metadata Packing (`hs_pack_ci` / `hs_unpack_*`):
     - Machine-checked bit-level invertibility proof on `UInt32` for all valid `(body, geom, etag)`!
-/

namespace ChronoProofs
section AtmosphereAndMotor
variable {R : Type} [ChronoReal R]

/-! ### 1. ISA Troposphere Atmosphere & Aerodynamic Drag Passivity -/

structure Vec3 (R : Type) where
  x : R
  y : R
  z : R
deriving Repr

def v3Sub (a b : Vec3 R) : Vec3 R := ⟨a.x - b.x, a.y - b.y, a.z - b.z⟩
def v3Scale (s : R) (a : Vec3 R) : Vec3 R := ⟨s * a.x, s * a.y, s * a.z⟩
def v3Dot (a b : Vec3 R) : R := a.x * b.x + a.y * b.y + a.z * b.z
def v3NormSq (a : Vec3 R) : R := rsq a.x + rsq a.y + rsq a.z

theorem v3NormSq_nonneg (a : Vec3 R) : (0 : R) ≤ v3NormSq a :=
  r_add_nonneg (r_add_nonneg (r_sq_nonneg a.x) (r_sq_nonneg a.y)) (r_sq_nonneg a.z)

/-- Exact zero-wind default: `v_rel(v, 0) = v`. -/
theorem relVel_zero_wind (v : Vec3 R) :
    v3Sub v ⟨(0 : R), 0, 0⟩ = v := by
  cases v with | mk x y z =>
  unfold v3Sub
  have hs : ∀ a : R, a - (0 : R) = a := by
    intro a; rw [r_sub_eq_add_neg, r_neg_zero, r_add_zero]
  rw [hs x, hs y, hs z]

/-- ISA troposphere temperature `T(h) = T0 - L · h` and polynomial density model `ρ(h) = ρ0 · (T(h) / T0)⁴`
    (exact exponent 4.2561 approximated via integer power 4 for rational/algebraic monotonicity;
    identical behavior at sea-level ground default `h = 0`!). -/
def isaTemp (T0 L h : R) : R := T0 - L * h
def rpow4 (x : R) : R := rsq (rsq x)
def isaDensityPow4 (rho0 T0 L h : R) : R := rho0 * rpow4 (isaTemp T0 L h / T0)

/-- Exact ground-level default: at elevation `h = 0`, `T(0) = T0` and `ρ(0) = ρ0` (`1.225 kg/m³`). -/
theorem isaDensity_ground {rho0 T0 L : R} (hT0 : T0 ≠ 0) :
    isaDensityPow4 rho0 T0 L (0 : R) = rho0 := by
  unfold isaDensityPow4 isaTemp rpow4 rsq
  rw [r_mul_zero, r_sub_eq_add_neg, r_neg_zero, r_add_zero, r_div_self hT0, r_one_mul, r_one_mul, r_mul_one]

/-- Positivity & altitude monotonicity: higher elevation yields lower or equal air density, always `> 0`. -/
theorem isaDensity_pos {rho0 T0 L h : R}
    (hrho : (0 : R) < rho0) (hT0 : (0 : R) < T0) (hTh : (0 : R) < isaTemp T0 L h) :
    (0 : R) < isaDensityPow4 rho0 T0 L h := by
  unfold isaDensityPow4 rpow4 rsq
  have hq : (0 : R) < isaTemp T0 L h / T0 := r_div_pos hTh hT0
  exact r_mul_pos hrho (r_mul_pos (r_mul_pos hq hq) (r_mul_pos hq hq))

theorem isaDensity_antitone {rho0 T0 L h1 h2 : R}
    (hrho : (0 : R) ≤ rho0) (hT0 : (0 : R) < T0) (hL : (0 : R) ≤ L)
    (h12 : h1 ≤ h2) (hTh2 : (0 : R) ≤ isaTemp T0 L h2) :
    isaDensityPow4 rho0 T0 L h2 ≤ isaDensityPow4 rho0 T0 L h1 := by
  unfold isaDensityPow4 rpow4
  have hLh : L * h1 ≤ L * h2 := r_mul_le_mul_of_nonneg_left h12 hL
  have hT_le : isaTemp T0 L h2 ≤ isaTemp T0 L h1 := by
    unfold isaTemp
    exact r_add_le_add_left (r_neg_le_neg hLh) T0
  have hq2 : (0 : R) ≤ isaTemp T0 L h2 / T0 := r_div_nonneg hTh2 (r_le_of_lt hT0)
  have hq_le : isaTemp T0 L h2 / T0 ≤ isaTemp T0 L h1 / T0 :=
    r_div_le_div_of_nonneg_right hT_le (r_le_of_lt hT0)
  have hq1 : (0 : R) ≤ isaTemp T0 L h1 / T0 := r_le_trans hq2 hq_le
  have hsq_le : rsq (isaTemp T0 L h2 / T0) ≤ rsq (isaTemp T0 L h1 / T0) := by
    unfold rsq
    exact r_le_trans (r_mul_le_mul_of_nonneg_left hq_le hq2) (r_mul_le_mul_of_nonneg_right hq_le hq1)
  have hsq2 : (0 : R) ≤ rsq (isaTemp T0 L h2 / T0) := r_sq_nonneg _
  have hsq1 : (0 : R) ≤ rsq (isaTemp T0 L h1 / T0) := r_sq_nonneg _
  have h4_le : rsq (rsq (isaTemp T0 L h2 / T0)) ≤ rsq (rsq (isaTemp T0 L h1 / T0)) := by
    unfold rsq
    exact r_le_trans (r_mul_le_mul_of_nonneg_left hsq_le hsq2) (r_mul_le_mul_of_nonneg_right hsq_le hsq1)
  exact r_mul_le_mul_of_nonneg_left h4_le hrho

/-- Aerodynamic quadratic + linear drag force: `F_d = -(c_quad · ρ · ‖v_rel‖ + c_lin · ρ) · v_rel`. -/
def aeroDragForce (rho cQuad cLin : R) (vRel : Vec3 R) : Vec3 R :=
  let coeff := cQuad * rho * rsqrt (v3NormSq vRel) + cLin * rho
  v3Scale (-coeff) vRel

/-- Aerodynamic drag passivity: `F_drag · v_rel ≤ 0` unconditionally (zero spurious energy injection!). -/
theorem aeroDrag_dissipative {rho cQuad cLin : R}
    (hrho : (0 : R) ≤ rho) (hcq : (0 : R) ≤ cQuad) (hcl : (0 : R) ≤ cLin) (vRel : Vec3 R) :
    v3Dot (aeroDragForce rho cQuad cLin vRel) vRel ≤ (0 : R) := by
  unfold aeroDragForce v3Scale v3Dot
  dsimp only
  let coeff := cQuad * rho * rsqrt (v3NormSq vRel) + cLin * rho
  have hcoeff : (0 : R) ≤ coeff :=
    r_add_nonneg
      (r_mul_nonneg (r_mul_nonneg hcq hrho) (r_sqrt_nonneg _))
      (r_mul_nonneg hcl hrho)
  have hdot :
      (-coeff * vRel.x) * vRel.x + (-coeff * vRel.y) * vRel.y + (-coeff * vRel.z) * vRel.z =
      -(coeff * v3NormSq vRel) := by
    unfold v3NormSq rsq
    rw [r_mul_assoc, r_mul_assoc, r_mul_assoc,
        r_neg_mul, r_neg_mul, r_neg_mul,
        r_left_distrib, r_left_distrib]
    have hneg_add : ∀ a b : R, -a + -b = -(a + b) := by
      intro a b; symm; apply r_neg_eq_of_add_eq_zero
      rw [r_add_assoc, ← r_add_assoc b (-a) (-b), r_add_comm b (-a),
          r_add_assoc (-a) b (-b), r_add_right_neg, r_add_zero, r_add_right_neg]
    rw [hneg_add, hneg_add]
  change (-coeff * vRel.x) * vRel.x + (-coeff * vRel.y) * vRel.y + (-coeff * vRel.z) * vRel.z ≤ 0
  rw [hdot]
  exact r_neg_nonpos_of_nonneg (r_mul_nonneg hcoeff (v3NormSq_nonneg vRel))

/-! ### 2. Electromechanical Motor Envelope (Torque–Speed, Back-EMF, Thermal Derating & Backlash) -/

/-- Realistic DC/BLDC motor torque clamp with thermal derating `s_T ∈ [0, 1]` and linear back-EMF
    torque–speed envelope `ω_max > 0`:
      τ_max_pos(qd) = min(τ_eff, τ_eff · (1 - qd / ω_max))  (clamped below at 0 when qd ≥ ω_max)
      τ_max_neg(qd) = max(-τ_eff, -τ_eff · (1 + qd / ω_max)) (clamped above at 0 when qd ≤ -ω_max) -/
def motorTorqueEnvelope (tauPeak thermalScale omegaMax qd tauCmd : R) : R :=
  let tauEff := tauPeak * rclamp thermalScale (0 : R) (1 : R)
  let hiPos  := rmin tauEff (rmax (0 : R) (tauEff * ((1 : R) - qd / omegaMax)))
  let loNeg  := rmax (-tauEff) (rmin (0 : R) (-(tauEff * ((1 : R) + qd / omegaMax))))
  rclamp tauCmd loNeg hiPos

/-- Thermal & peak torque bound: output torque ALWAYS lies in `[-τ_eff, +τ_eff]`. -/
theorem motorTorque_bounded {tauPeak thermalScale omegaMax qd tauCmd : R}
    (htp : (0 : R) ≤ tauPeak) :
    -(tauPeak * rclamp thermalScale (0 : R) (1 : R)) ≤
      motorTorqueEnvelope tauPeak thermalScale omegaMax qd tauCmd ∧
    motorTorqueEnvelope tauPeak thermalScale omegaMax qd tauCmd ≤
      tauPeak * rclamp thermalScale (0 : R) (1 : R) := by
  unfold motorTorqueEnvelope
  dsimp only
  let tauEff := tauPeak * rclamp thermalScale (0 : R) (1 : R)
  have hte : (0 : R) ≤ tauEff := r_mul_nonneg htp (r_lo_le_clamp r_zero_le_one)
  have hhi_nonneg : (0 : R) ≤ rmin tauEff (rmax (0 : R) (tauEff * ((1 : R) - qd / omegaMax))) :=
    r_le_rmin hte (r_le_rmax_left 0 _)
  have hlo_nonpos : rmax (-tauEff) (rmin (0 : R) (-(tauEff * ((1 : R) + qd / omegaMax)))) ≤ 0 :=
    r_rmax_le_iff.mpr ⟨r_neg_nonpos_of_nonneg hte, r_rmin_le_left 0 _⟩
  have hlo_le_hi : rmax (-tauEff) (rmin (0 : R) (-(tauEff * ((1 : R) + qd / omegaMax)))) ≤
                   rmin tauEff (rmax (0 : R) (tauEff * ((1 : R) - qd / omegaMax))) :=
    r_le_trans hlo_nonpos hhi_nonneg
  constructor
  · exact r_le_trans (r_le_rmax_left (-tauEff) _) (r_lo_le_clamp hlo_le_hi)
  · exact r_le_trans (r_clamp_le_hi _ _ _) (r_rmin_le_left tauEff _)

/-- Back-EMF no-load speed enforcement: when `qd ≥ ω_max > 0`, forward motoring torque is capped at `≤ 0`. -/
theorem motorTorque_backEmf_forward_cap {tauPeak thermalScale omegaMax qd tauCmd : R}
    (htp : (0 : R) ≤ tauPeak) (hw : (0 : R) < omegaMax) (hover : omegaMax ≤ qd) :
    motorTorqueEnvelope tauPeak thermalScale omegaMax qd tauCmd ≤ (0 : R) := by
  unfold motorTorqueEnvelope
  dsimp only
  let tauEff := tauPeak * rclamp thermalScale (0 : R) (1 : R)
  have hte : (0 : R) ≤ tauEff := r_mul_nonneg htp (r_lo_le_clamp r_zero_le_one)
  have hratio : (1 : R) ≤ qd / omegaMax := by
    have h := r_div_le_div_of_nonneg_right hover (r_le_of_lt hw)
    rw [r_div_self (r_ne_of_gt hw)] at h; exact h
  have hdiff_nonpos : (1 : R) - qd / omegaMax ≤ 0 := by
    have h := r_add_le_add_left (r_neg_le_neg hratio) (1 : R)
    rw [r_add_right_neg] at h; exact h
  have hprod_nonpos : tauEff * ((1 : R) - qd / omegaMax) ≤ 0 := by
    have h := r_mul_le_mul_of_nonneg_left hdiff_nonpos hte
    rw [r_mul_zero] at h; exact h
  have hmax0 : rmax (0 : R) (tauEff * ((1 : R) - qd / omegaMax)) = 0 :=
    r_le_antisymm (r_rmax_le_iff.mpr ⟨r_le_refl 0, hprod_nonpos⟩) (r_le_rmax_left 0 _)
  change rclamp tauCmd (rmax (-tauEff) (rmin 0 (-(tauEff * (1 + qd / omegaMax)))))
         (rmin tauEff (rmax 0 (tauEff * (1 - qd / omegaMax)))) ≤ 0
  rw [hmax0]
  exact r_le_trans (r_clamp_le_hi _ _ _) (r_rmin_le_right tauEff 0)

/-- Joint friction passivity: viscous + smooth Coulomb/Stribeck damping `-(d · qd + f_c · qd / √(qd² + ε))`
    always satisfies `τ_fric(qd) · qd ≤ 0`. -/
theorem jointFriction_dissipative {damp fc eps : R}
    (hd : (0 : R) ≤ damp) (hfc : (0 : R) ≤ fc) (heps : (0 : R) < eps) (qd : R) :
    (-(damp * qd + fc * (qd / rsqrt (rsq qd + eps)))) * qd ≤ (0 : R) := by
  have hden_pos : (0 : R) < rsqrt (rsq qd + eps) :=
    r_sqrt_pos (by rw [r_add_comm]; exact r_add_pos_of_pos_of_nonneg heps (r_sq_nonneg qd))
  have hcoeff : (0 : R) ≤ damp + fc / rsqrt (rsq qd + eps) :=
    r_add_nonneg hd (r_div_nonneg hfc (r_le_of_lt hden_pos))
  have hrew : (-(damp * qd + fc * (qd / rsqrt (rsq qd + eps)))) * qd =
              -((damp + fc / rsqrt (rsq qd + eps)) * rsq qd) := by
    rw [r_neg_mul]
    congr 1
    unfold rsq
    rw [r_right_distrib, r_right_distrib, r_mul_assoc]
    congr 1
    rw [r_div_eq_mul_inv, r_div_eq_mul_inv, r_mul_assoc fc, r_mul_comm qd (rinv _),
        r_mul_assoc (rinv _), ← r_mul_assoc fc]
  rw [hrew]
  exact r_neg_nonpos_of_nonneg (r_mul_nonneg hcoeff (r_sq_nonneg qd))

/-- Gearbox backlash deadzone: zero transmitted deflection inside `[-δ_b, +δ_b]`. -/
def backlashDeadzone (theta halfGap : R) : R :=
  if halfGap < theta then theta - halfGap
  else if theta < -halfGap then theta + halfGap
  else (0 : R)

theorem backlashDeadzone_zero_inside {theta halfGap : R}
    (hlo : -halfGap ≤ theta) (hhi : theta ≤ halfGap) :
    backlashDeadzone theta halfGap = 0 := by
  unfold backlashDeadzone
  split
  · rename_i hgt; exact absurd hhi (r_not_le_of_lt hgt)
  · split
    · rename_i hlt; exact absurd hlo (r_not_le_of_lt hlt)
    · rfl

end AtmosphereAndMotor

/-! ### 3. Exact GPU 32-Bit Contact Metadata Packing (`hs_pack_ci` / `hs_unpack_*`) -/

section BitPack

/-- Exact Lean 4 mirror of Chrono's GPU kernel `hs_pack_ci(b, g, etag)` on `UInt32`. -/
def hsPackCi (b g etagPlus4 : UInt32) : UInt32 :=
  ((b &&& 0x3FF) <<< 22) ||| ((g &&& 0x3FF) <<< 12) ||| (etagPlus4 &&& 0xFFF)

def hsUnpackCb (pk : UInt32) : UInt32 := (pk >>> 22) &&& 0x3FF
def hsUnpackCg (pk : UInt32) : UInt32 := (pk >>> 12) &&& 0x3FF
def hsUnpackEtagPlus4 (pk : UInt32) : UInt32 := pk &&& 0xFFF

/-- Machine-checked bit-level round-trip theorem: `hs_pack_ci` is 100% lossless
    for every body `b < 1024`, geom `g < 1024`, and `etag + 4 < 4096`! -/
theorem hsPackCi_roundtrip (b g e4 : UInt32)
    (hb : b < 1024) (hg : g < 1024) (he : e4 < 4096) :
    hsUnpackCb (hsPackCi b g e4) = b ∧
    hsUnpackCg (hsPackCi b g e4) = g ∧
    hsUnpackEtagPlus4 (hsPackCi b g e4) = e4 := by
  unfold hsPackCi hsUnpackCb hsUnpackCg hsUnpackEtagPlus4
  bv_decide

end BitPack
end ChronoProofs
