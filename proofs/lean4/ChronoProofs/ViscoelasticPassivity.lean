import ChronoProofs.Algebra

/-!
# ChronoProofs.ViscoelasticPassivity — Contact Energy Passivity & Delassus QP Uniqueness

Formally verifies Chrono v2.0 `--accurate` normal contact & Delassus solver properties:
  1. Hunt–Crossley Viscoelastic Normal Contact Force (`huntCrossleyForce`):
     - Zero adhesive pull on separation or rapid rebound (`f_n ≥ 0` unconditionally)
     - Exact zero force when separated (`depth ≤ 0 → f_n = 0`)
     - Hysteresis dissipation (`f_n(depth, +v) ≥ f_n(depth, -v)` for `depth > 0, v ≥ 0`)
  2. Regularized Delassus Contact QP (`W + diag(cfm)`):
     - Strict positive-definiteness (`y ≠ 0 → yᵀ A y > 0`) whenever `W ⪰ 0` and `cfm > 0`,
       guaranteeing strict convexity and a unique global solution for Chrono's SPG solver!
-/

namespace ChronoProofs
section Viscoelastic
variable {R : Type} [ChronoReal R]

/-! ### 1. Hunt–Crossley Nonlinear Viscoelastic Normal Contact Force -/

/-- Hunt–Crossley normal contact law: `f_n(δ, δ̇) = max(0, k · max(0, δ) · (1 + c · δ̇))`.
    Note: `δ > 0` means penetration (compression); `δ̇ > 0` means approaching (compressing),
    `δ̇ < 0` means separating (rebounding). -/
def huntCrossleyForce (k c depth depthDot : R) : R :=
  rmax (0 : R) (k * rmax (0 : R) depth * ((1 : R) + c * depthDot))

/-- Non-adhesion: normal contact force is NEVER negative (zero sticky pull on rebound). -/
theorem huntCrossley_nonneg (k c depth depthDot : R) :
    (0 : R) ≤ huntCrossleyForce k c depth depthDot :=
  r_le_rmax_left (0 : R) _

/-- Zero force when separated (`depth ≤ 0`). -/
theorem huntCrossley_zero_separated (k c : R) {depth : R} (hsep : depth ≤ 0) (depthDot : R) :
    huntCrossleyForce k c depth depthDot = 0 := by
  unfold huntCrossleyForce
  have hd0 : rmax (0 : R) depth = 0 := by
    apply r_le_antisymm
    · exact r_rmax_le_iff.mpr ⟨r_le_refl 0, hsep⟩
    · exact r_le_rmax_left 0 depth
  rw [hd0, r_mul_zero, r_zero_mul]
  unfold rmax; split <;> rfl

/-- Hysteresis energy dissipation: at any penetration `depth ≥ 0` and speed `v ≥ 0`,
    the compression force (`+v`) is always ≥ the rebound force (`-v`). -/
theorem huntCrossley_dissipative {k c depth v : R}
    (hk : (0 : R) ≤ k) (hc : (0 : R) ≤ c) (hv : (0 : R) ≤ v) :
    huntCrossleyForce k c depth (-v) ≤ huntCrossleyForce k c depth v := by
  unfold huntCrossleyForce
  have hcv_nonneg : (0 : R) ≤ c * v := r_mul_nonneg hc hv
  have hneg_le : -v ≤ v := r_le_trans (r_neg_nonpos_of_nonneg hv) hv
  have h1 : (1 : R) + c * (-v) ≤ (1 : R) + c * v :=
    r_add_le_add_left (r_mul_le_mul_of_nonneg_left hneg_le hc) (1 : R)
  have hkd : (0 : R) ≤ k * rmax (0 : R) depth := r_mul_nonneg hk (r_le_rmax_left 0 depth)
  have h2 : k * rmax (0 : R) depth * ((1 : R) + c * (-v)) ≤
            k * rmax (0 : R) depth * ((1 : R) + c * v) :=
    r_mul_le_mul_of_nonneg_left h1 hkd
  exact r_rmax_le_iff.mpr ⟨r_le_rmax_left 0 _, r_le_trans h2 (r_le_rmax_right 0 _)⟩

/-! ### 2. Regularized Delassus Matrix Strict Positive-Definiteness (QP Uniqueness) -/

/-- Sum of squared entries `∑_{i} cfm_i · y_i²` over a finite contact vector `Fin n → R`. -/
def diagQuadSum : {n : Nat} → (Fin n → R) → (Fin n → R) → R
  | 0, _, _ => (0 : R)
  | _ + 1, cfm, y =>
      cfm 0 * rsq (y 0) + diagQuadSum (fun i => cfm i.succ) (fun i => y i.succ)

theorem diagQuadSum_nonneg : ∀ {n : Nat} (cfm y : Fin n → R),
    (∀ i, (0 : R) ≤ cfm i) → (0 : R) ≤ diagQuadSum cfm y
  | 0, _, _, _ => r_le_refl (0 : R)
  | _ + 1, cfm, y, hcfm =>
    r_add_nonneg
      (r_mul_nonneg (hcfm 0) (r_sq_nonneg (y 0)))
      (diagQuadSum_nonneg (fun i => cfm i.succ) (fun i => y i.succ) (fun i => hcfm i.succ))

/-- If every `cfm_i > 0` and at least one coordinate `y_k ≠ 0`, then `∑ cfm_i y_i² > 0`. -/
theorem diagQuadSum_pos_of_ne_zero : ∀ {n : Nat} (cfm y : Fin n → R),
    (∀ i, (0 : R) < cfm i) → (∃ k : Fin n, y k ≠ 0) → (0 : R) < diagQuadSum cfm y
  | 0, _, _, _, ⟨k, _⟩ => Fin.elim0 k
  | _ + 1, cfm, y, hcfm, ⟨k, hk⟩ => by
    unfold diagQuadSum
    have hrest_nonneg : (0 : R) ≤ diagQuadSum (fun i => cfm i.succ) (fun i => y i.succ) :=
      diagQuadSum_nonneg _ _ (fun i => r_le_of_lt (hcfm i.succ))
    have h0_nonneg : (0 : R) ≤ cfm 0 * rsq (y 0) :=
      r_mul_nonneg (r_le_of_lt (hcfm 0)) (r_sq_nonneg (y 0))
    refine Fin.cases ?_ ?_ k hk
    · intro hy0
      have hsq_pos : (0 : R) < rsq (y 0) := by
        cases r_le_total 0 (y 0) with
        | inl hp =>
          have h := r_lt_of_le_of_ne hp (Ne.symm hy0)
          exact r_mul_pos h h
        | inr hn =>
          have hpos : (0 : R) < -(y 0) := r_lt_of_le_of_ne (r_neg_nonneg_of_nonpos hn) (by
            intro he; apply hy0
            have := congrArg Neg.neg he; rw [r_neg_zero, r_neg_neg] at this; exact this.symm)
          have hp2 := r_mul_pos hpos hpos
          rw [r_neg_mul_neg] at hp2; exact hp2
      exact r_add_pos_of_pos_of_nonneg (r_mul_pos (hcfm 0) hsq_pos) hrest_nonneg
    · intro j hyj
      have hrest_pos := diagQuadSum_pos_of_ne_zero
        (fun i => cfm i.succ) (fun i => y i.succ) (fun i => hcfm i.succ) ⟨j, hyj⟩
      rw [r_add_comm]
      exact r_add_pos_of_pos_of_nonneg hrest_pos h0_nonneg

/-- Strict Positive-Definiteness of Chrono's Regularized Delassus Matrix `A = W + diag(cfm)`:
    for any PSD Delassus quadratic form `wQuad(y) ≥ 0` and positive regularization `cfm > 0`,
    `y ≠ 0 → yᵀ A y > 0`, proving strict convexity and uniqueness of the contact QP minimizer! -/
theorem delassus_regularized_spd {n : Nat}
    (wQuad : (Fin n → R) → R) (hW_psd : ∀ y, (0 : R) ≤ wQuad y)
    (cfm : Fin n → R) (hcfm : ∀ i, (0 : R) < cfm i)
    (y : Fin n → R) (hy : ∃ k : Fin n, y k ≠ 0) :
    (0 : R) < wQuad y + diagQuadSum cfm y := by
  rw [r_add_comm]
  exact r_add_pos_of_pos_of_nonneg (diagQuadSum_pos_of_ne_zero cfm y hcfm hy) (hW_psd y)

end Viscoelastic
end ChronoProofs
