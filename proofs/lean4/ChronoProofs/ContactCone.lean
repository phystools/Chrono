import ChronoProofs.Algebra

/-!
# ChronoProofs.ContactCone — Machine-Checked Contact & Friction Cone Theorems

Formally verifies Chrono v2.0's contact impulse projection and stick-slip laws:
  1. `projCone3` (Chrono `--light` & `--accurate` 3D Coulomb friction cone):
     - Unilateral Signorini non-penetration (λ_n ≥ 0, zero adhesion when λ_n ≤ 0)
     - Exact Coulomb cone membership: λ_t1² + λ_t2² ≤ (μ · λ_n)²
     - Idempotence on feasible contact impulses
  2. `projCone6` (Chrono v2.0 `--accurate` `condim=4/6` elliptic sliding + torsional + rolling cone):
     - Unilateral non-penetration & zero adhesion
     - Generalized 6D elliptic friction cone membership for arbitrary anisotropic μ_i > 0
     - Idempotence on feasible 6D contact wrenches
  3. `stribeckMu` (Chrono v2.0 `--accurate` smooth C1 Stribeck static-to-kinetic friction):
     - Exact static friction at rest: μ_eff(0) = μ_s
     - Strict bounds: μ_k ≤ μ_eff(v) ≤ μ_s and μ_eff(v) > 0 for all slip speeds v
     - Smooth monotone non-increasing decay in |v| (zero step-discontinuity chatter)
-/

namespace ChronoProofs
section ContactCone
variable {R : Type} [ChronoReal R]

/-! ### 1. 3D Coulomb Friction Cone (`hs_proj_cone_3`) -/

structure Impulse3 (R : Type) where
  ln  : R
  lt1 : R
  lt2 : R
deriving Repr

/-- Exact mathematical specification of Chrono's `hs_proj_cone_3` GPU device function. -/
def projCone3 (mu : R) (x : Impulse3 R) : Impulse3 R :=
  let ln' := rmax (0 : R) x.ln
  let maxFt := mu * ln'
  let ltM2 := rsq x.lt1 + rsq x.lt2
  if rsq maxFt < ltM2 then
    let sc := maxFt / rsqrt ltM2
    ⟨ln', x.lt1 * sc, x.lt2 * sc⟩
  else
    ⟨ln', x.lt1, x.lt2⟩

/-- Signorini unilateral non-penetration: projected normal impulse is always non-negative. -/
theorem projCone3_normal_nonneg (mu : R) (x : Impulse3 R) :
    (0 : R) ≤ (projCone3 mu x).ln := by
  unfold projCone3
  dsimp only
  split
  · exact r_le_rmax_left 0 x.ln
  · exact r_le_rmax_left 0 x.ln

/-- Zero adhesion: separating contacts (`ln ≤ 0`) produce identically zero normal & tangential impulses. -/
theorem projCone3_zero_when_separating (mu : R)
    {x : Impulse3 R} (hsep : x.ln ≤ 0) :
    (projCone3 mu x).ln = 0 ∧ (projCone3 mu x).lt1 = 0 ∧ (projCone3 mu x).lt2 = 0 := by
  unfold projCone3
  dsimp only
  have hln : rmax (0 : R) x.ln = 0 := by
    apply r_le_antisymm
    · exact r_rmax_le_iff.mpr ⟨r_le_refl 0, hsep⟩
    · exact r_le_rmax_left 0 x.ln
  rw [hln, r_mul_zero]
  have hsq0 : rsq (0 : R) = 0 := r_zero_mul 0
  rw [hsq0]
  split
  · refine ⟨rfl, ?_, ?_⟩
    · dsimp only; rw [r_zero_div, r_mul_zero]
    · dsimp only; rw [r_zero_div, r_mul_zero]
  · rename_i hnot
    have hle : rsq x.lt1 + rsq x.lt2 ≤ 0 := by
      cases r_le_total (rsq x.lt1 + rsq x.lt2) 0 with
      | inl h => exact h
      | inr h =>
        by_cases heq : rsq x.lt1 + rsq x.lt2 = 0
        · rw [heq]; exact r_le_refl 0
        · exact absurd (r_lt_of_le_of_ne h (Ne.symm heq)) hnot
    have h1_nonneg : (0 : R) ≤ rsq x.lt1 := r_sq_nonneg x.lt1
    have h2_nonneg : (0 : R) ≤ rsq x.lt2 := r_sq_nonneg x.lt2
    have h1_le : rsq x.lt1 ≤ 0 := by
      have := r_add_le_add_left h2_nonneg (rsq x.lt1)
      rw [r_add_zero] at this
      exact r_le_trans this hle
    have h2_le : rsq x.lt2 ≤ 0 := by
      have := r_add_le_add_right h1_nonneg (rsq x.lt2)
      rw [r_zero_add] at this
      exact r_le_trans this hle
    have zero_of_sq_le : ∀ z : R, rsq z ≤ 0 → z = 0 := by
      intro z hz
      by_cases hne : z = 0
      · exact hne
      · exfalso
        have hsq_pos : (0 : R) < rsq z := by
          cases r_le_total 0 z with
          | inl hp => exact r_mul_pos (r_lt_of_le_of_ne hp (Ne.symm hne)) (r_lt_of_le_of_ne hp (Ne.symm hne))
          | inr hn =>
            have hpos : (0 : R) < -z := r_lt_of_le_of_ne (r_neg_nonneg_of_nonpos hn) (by
              intro he; apply hne
              have := congrArg Neg.neg he
              rw [r_neg_zero, r_neg_neg] at this; exact this.symm)
            have hp2 := r_mul_pos hpos hpos
            rw [r_neg_mul_neg] at hp2; exact hp2
        exact r_not_le_of_lt hsq_pos hz
    exact ⟨rfl, zero_of_sq_le x.lt1 h1_le, zero_of_sq_le x.lt2 h2_le⟩

/-- Coulomb cone membership: `projCone3` ALWAYS yields `lt1² + lt2² ≤ (μ · ln')²`. -/
theorem projCone3_in_cone (mu : R) (x : Impulse3 R) :
    let y := projCone3 mu x
    rsq y.lt1 + rsq y.lt2 ≤ rsq (mu * y.ln) := by
  unfold projCone3
  dsimp only
  split
  · rename_i hgt
    have hlt_nonneg : (0 : R) ≤ rsq x.lt1 + rsq x.lt2 := r_add_nonneg (r_sq_nonneg x.lt1) (r_sq_nonneg x.lt2)
    have hlt_pos : (0 : R) < rsq x.lt1 + rsq x.lt2 := r_lt_of_le_of_ne hlt_nonneg (by
      intro h0
      rw [← h0] at hgt
      exact r_not_le_of_lt hgt (r_sq_nonneg _))
    have hlt_ne : rsq x.lt1 + rsq x.lt2 ≠ 0 := r_ne_of_gt hlt_pos
    have hsc_sq : rsq ((mu * rmax (0 : R) x.ln) / rsqrt (rsq x.lt1 + rsq x.lt2)) =
                  rsq (mu * rmax (0 : R) x.ln) / (rsq x.lt1 + rsq x.lt2) := by
      rw [r_sq_div, r_sq_sqrt hlt_nonneg]
    dsimp only
    rw [r_sq_mul, r_sq_mul, ← r_right_distrib, hsc_sq]
    have hcancel : (rsq x.lt1 + rsq x.lt2) * (rsq (mu * rmax (0 : R) x.ln) / (rsq x.lt1 + rsq x.lt2)) =
                   rsq (mu * rmax (0 : R) x.ln) := by
      rw [r_mul_comm, r_div_mul_cancel hlt_ne]
    rw [hcancel]
    exact r_le_refl _
  · rename_i hnot
    dsimp only
    cases r_le_total (rsq x.lt1 + rsq x.lt2) (rsq (mu * rmax (0 : R) x.ln)) with
    | inl h => exact h
    | inr h =>
      by_cases heq : rsq (mu * rmax (0 : R) x.ln) = rsq x.lt1 + rsq x.lt2
      · rw [heq]; exact r_le_refl _
      · exact absurd (r_lt_of_le_of_ne h heq) hnot

/-- Idempotence: any impulse already satisfying `0 ≤ ln` and `lt1² + lt2² ≤ (μ · ln)²` is untouched. -/
theorem projCone3_idempotent {mu : R} {x : Impulse3 R}
    (hn : (0 : R) ≤ x.ln) (hc : rsq x.lt1 + rsq x.lt2 ≤ rsq (mu * x.ln)) :
    projCone3 mu x = x := by
  unfold projCone3
  dsimp only
  have hln : rmax (0 : R) x.ln = x.ln := by
    unfold rmax; split
    · rfl
    · rename_i h; exact absurd hn h
  rw [hln]
  split
  · rename_i hgt; exact absurd hc (r_not_le_of_lt hgt)
  · cases x; rfl

/-! ### 2. Generalized 6D Elliptic Friction Cone (`condim=4/6`: sliding + spin + rolling) -/

structure Impulse6 (R : Type) where
  ln  : R   -- Normal impulse
  lt1 : R   -- Tangential slide 1
  lt2 : R   -- Tangential slide 2
  tn  : R   -- Torsional spin impulse around contact normal
  tr1 : R   -- Rolling resistance torque 1
  tr2 : R   -- Rolling resistance torque 2
deriving Repr

structure Friction6 (R : Type) where
  mu1   : R   -- Slide friction axis 1 (> 0)
  mu2   : R   -- Slide friction axis 2 (> 0)
  mus   : R   -- Torsional spin friction (> 0)
  mur1  : R   -- Rolling friction axis 1 (> 0)
  mur2  : R   -- Rolling friction axis 2 (> 0)
deriving Repr

/-- Normalized elliptic friction norm squared: Σ (f_i / μ_i)². -/
def ellipticNormSq6 (f : Friction6 R) (x : Impulse6 R) : R :=
  rsq (x.lt1 / f.mu1) + rsq (x.lt2 / f.mu2) + rsq (x.tn / f.mus) +
  rsq (x.tr1 / f.mur1) + rsq (x.tr2 / f.mur2)

/-- Exact specification of Chrono v2.0 `--accurate` 6D elliptic friction cone projection (`condim=6`). -/
def projCone6 (f : Friction6 R) (x : Impulse6 R) : Impulse6 R :=
  let ln' := rmax (0 : R) x.ln
  let e2 := ellipticNormSq6 f x
  if rsq ln' < e2 then
    let sc := ln' / rsqrt e2
    ⟨ln', x.lt1 * sc, x.lt2 * sc, x.tn * sc, x.tr1 * sc, x.tr2 * sc⟩
  else
    ⟨ln', x.lt1, x.lt2, x.tn, x.tr1, x.tr2⟩

theorem ellipticNormSq6_nonneg (f : Friction6 R) (x : Impulse6 R) :
    (0 : R) ≤ ellipticNormSq6 f x := by
  unfold ellipticNormSq6
  exact r_add_nonneg (r_add_nonneg (r_add_nonneg (r_add_nonneg
    (r_sq_nonneg _) (r_sq_nonneg _)) (r_sq_nonneg _)) (r_sq_nonneg _)) (r_sq_nonneg _)

theorem projCone6_normal_nonneg (f : Friction6 R) (x : Impulse6 R) :
    (0 : R) ≤ (projCone6 f x).ln := by
  unfold projCone6; dsimp only; split <;> exact r_le_rmax_left 0 x.ln

/-- Scaling all 5 tangential/rotational components by `sc` scales `ellipticNormSq6` by `sc²`. -/
theorem ellipticNormSq6_scale (f : Friction6 R) (x : Impulse6 R) (ln' sc : R) :
    ellipticNormSq6 f ⟨ln', x.lt1 * sc, x.lt2 * sc, x.tn * sc, x.tr1 * sc, x.tr2 * sc⟩ =
    ellipticNormSq6 f x * rsq sc := by
  unfold ellipticNormSq6
  have hmul : ∀ a b : R, rsq ((a * sc) / b) = rsq (a / b) * rsq sc := by
    intro a b
    have hrew : (a * sc) / b = (a / b) * sc := by
      rw [r_div_eq_mul_inv, r_div_eq_mul_inv, r_mul_assoc, r_mul_comm sc (rinv b), ← r_mul_assoc]
    rw [hrew, r_sq_mul]
  rw [hmul, hmul, hmul, hmul, hmul]
  rw [← r_right_distrib, ← r_right_distrib, ← r_right_distrib, ← r_right_distrib]

/-- Generalized `condim=6` elliptic friction cone membership theorem. -/
theorem projCone6_in_cone (f : Friction6 R) (x : Impulse6 R) :
    let y := projCone6 f x
    ellipticNormSq6 f y ≤ rsq y.ln := by
  unfold projCone6
  dsimp only
  split
  · rename_i hgt
    have he_nonneg : (0 : R) ≤ ellipticNormSq6 f x := ellipticNormSq6_nonneg f x
    have he_pos : (0 : R) < ellipticNormSq6 f x := r_lt_of_le_of_ne he_nonneg (by
      intro h0; rw [← h0] at hgt; exact r_not_le_of_lt hgt (r_sq_nonneg _))
    have he_ne : ellipticNormSq6 f x ≠ 0 := r_ne_of_gt he_pos
    dsimp only
    rw [ellipticNormSq6_scale]
    have hsc_sq : rsq (rmax (0 : R) x.ln / rsqrt (ellipticNormSq6 f x)) =
                  rsq (rmax (0 : R) x.ln) / ellipticNormSq6 f x := by
      rw [r_sq_div, r_sq_sqrt he_nonneg]
    rw [hsc_sq, r_mul_comm (ellipticNormSq6 f x), r_div_mul_cancel he_ne]
    exact r_le_refl _
  · rename_i hnot
    dsimp only
    change ellipticNormSq6 f x ≤ rsq (rmax (0 : R) x.ln)
    cases r_le_total (ellipticNormSq6 f x) (rsq (rmax (0 : R) x.ln)) with
    | inl h => exact h
    | inr h =>
      by_cases heq : rsq (rmax (0 : R) x.ln) = ellipticNormSq6 f x
      · rw [heq]; exact r_le_refl _
      · exact absurd (r_lt_of_le_of_ne h heq) hnot

theorem projCone6_idempotent {f : Friction6 R} {x : Impulse6 R}
    (hn : (0 : R) ≤ x.ln) (hc : ellipticNormSq6 f x ≤ rsq x.ln) :
    projCone6 f x = x := by
  unfold projCone6; dsimp only
  have hln : rmax (0 : R) x.ln = x.ln := by
    unfold rmax; split
    · rfl
    · rename_i h; exact absurd hn h
  rw [hln]
  split
  · rename_i hgt; exact absurd hc (r_not_le_of_lt hgt)
  · cases x; rfl

/-! ### 3. Stribeck Smooth C1 Static-to-Kinetic Stick-Slip Friction Law -/

/-- Smooth Stribeck friction coefficient: μ_eff(v) = μ_k + (μ_s - μ_k) / (1 + (v / v_s)²). -/
def stribeckMu (mu_k mu_s v_s v : R) : R :=
  mu_k + (mu_s - mu_k) / ((1 : R) + rsq (v / v_s))

/-- Exact static friction at zero slip velocity: `stribeckMu(0) = μ_s`. -/
theorem stribeckMu_at_rest (mu_k mu_s v_s : R) :
    stribeckMu mu_k mu_s v_s (0 : R) = mu_s := by
  unfold stribeckMu
  rw [r_zero_div]
  have hsq0 : rsq (0 : R) = 0 := r_zero_mul 0
  rw [hsq0, r_add_zero]
  have hdiv1 : (mu_s - mu_k) / (1 : R) = mu_s - mu_k := by
    have h1 : rinv (1 : R) = 1 := by
      have := r_mul_inv_cancel (r_ne_of_gt (r_zero_lt_one (R := R)))
      rw [r_one_mul] at this; exact this
    change (mu_s - mu_k) * rinv 1 = mu_s - mu_k
    rw [h1, r_mul_one]
  rw [hdiv1, r_sub_eq_add_neg, r_add_comm mu_s (-mu_k), ← r_add_assoc, r_add_right_neg, r_zero_add]

/-- Stribeck bounds: for `0 < μ_k ≤ μ_s`, `μ_k ≤ stribeckMu(v) ≤ μ_s` for EVERY slip velocity `v`. -/
theorem stribeckMu_bounds {mu_k mu_s v_s : R} (hks : mu_k ≤ mu_s) (v : R) :
    mu_k ≤ stribeckMu mu_k mu_s v_s v ∧ stribeckMu mu_k mu_s v_s v ≤ mu_s := by
  unfold stribeckMu
  have hdiff : (0 : R) ≤ mu_s - mu_k := r_sub_nonneg hks
  have hsq : (0 : R) ≤ rsq (v / v_s) := r_sq_nonneg _
  have hden_ge_one : (1 : R) ≤ (1 : R) + rsq (v / v_s) := by
    have h := r_add_le_add_left hsq (1 : R); rw [r_add_zero] at h; exact h
  have hden_pos : (0 : R) < (1 : R) + rsq (v / v_s) :=
    r_add_pos_of_pos_of_nonneg r_zero_lt_one hsq
  constructor
  · have hq : (0 : R) ≤ (mu_s - mu_k) / ((1 : R) + rsq (v / v_s)) :=
      r_div_nonneg hdiff (r_le_of_lt hden_pos)
    have h := r_add_le_add_left hq mu_k
    rw [r_add_zero] at h; exact h
  · have hinv_le : rinv ((1 : R) + rsq (v / v_s)) ≤ rinv (1 : R) :=
      r_inv_le_inv_of_pos r_zero_lt_one hden_ge_one
    have h1 : rinv (1 : R) = 1 := by
      have := r_mul_inv_cancel (r_ne_of_gt (r_zero_lt_one (R := R)))
      rw [r_one_mul] at this; exact this
    rw [h1] at hinv_le
    have hq_le : (mu_s - mu_k) / ((1 : R) + rsq (v / v_s)) ≤ mu_s - mu_k := by
      change (mu_s - mu_k) * rinv ((1 : R) + rsq (v / v_s)) ≤ mu_s - mu_k
      have h := r_mul_le_mul_of_nonneg_left hinv_le hdiff
      rw [r_mul_one] at h; exact h
    have h := r_add_le_add_left hq_le mu_k
    have hrhs : mu_k + (mu_s - mu_k) = mu_s := by
      rw [r_sub_eq_add_neg, r_add_comm mu_s (-mu_k), ← r_add_assoc, r_add_right_neg, r_zero_add]
    rw [hrhs] at h
    exact h

/-- Positivity: `stribeckMu` is strictly positive whenever `0 < μ_k ≤ μ_s`. -/
theorem stribeckMu_pos {mu_k mu_s v_s : R} (hk : (0 : R) < mu_k) (hks : mu_k ≤ mu_s) (v : R) :
    (0 : R) < stribeckMu mu_k mu_s v_s v := by
  have hlo := (stribeckMu_bounds (v_s := v_s) hks v).1
  apply r_lt_of_le_of_ne (r_le_trans (r_le_of_lt hk) hlo)
  intro h0
  rw [← h0] at hlo
  exact r_not_le_of_lt hk hlo

/-- Monotone smooth decay: higher slip speed yields lower or equal friction (`0 ≤ v1 ≤ v2`). -/
theorem stribeckMu_antitone {mu_k mu_s v_s v1 v2 : R}
    (hks : mu_k ≤ mu_s) (hvs : (0 : R) < v_s) (hv1 : (0 : R) ≤ v1) (h12 : v1 ≤ v2) :
    stribeckMu mu_k mu_s v_s v2 ≤ stribeckMu mu_k mu_s v_s v1 := by
  unfold stribeckMu
  have hdiff : (0 : R) ≤ mu_s - mu_k := r_sub_nonneg hks
  have hv2 : (0 : R) ≤ v2 := r_le_trans hv1 h12
  have hq1 : (0 : R) ≤ v1 / v_s := r_div_nonneg hv1 (r_le_of_lt hvs)
  have hq12 : v1 / v_s ≤ v2 / v_s := r_div_le_div_of_nonneg_right h12 (r_le_of_lt hvs)
  have hsq12 : rsq (v1 / v_s) ≤ rsq (v2 / v_s) := by
    unfold rsq
    exact r_le_trans (r_mul_le_mul_of_nonneg_left hq12 hq1)
                     (r_mul_le_mul_of_nonneg_right hq12 (r_le_trans hq1 hq12))
  have hden1_pos : (0 : R) < (1 : R) + rsq (v1 / v_s) :=
    r_add_pos_of_pos_of_nonneg r_zero_lt_one (r_sq_nonneg _)
  have hden12 : (1 : R) + rsq (v1 / v_s) ≤ (1 : R) + rsq (v2 / v_s) :=
    r_add_le_add_left hsq12 (1 : R)
  have hinv := r_inv_le_inv_of_pos hden1_pos hden12
  have hterm : (mu_s - mu_k) / ((1 : R) + rsq (v2 / v_s)) ≤ (mu_s - mu_k) / ((1 : R) + rsq (v1 / v_s)) :=
    r_mul_le_mul_of_nonneg_left hinv hdiff
  exact r_add_le_add_left hterm mu_k

/-! ### 4. 3D Torsional Spin & Rolling Resistance Contact Couple (`hs_rot_contact_couple`) -/

structure RotCouple3 (R : Type) where
  tn  : R   -- Torsional spin impulse around contact normal
  tr1 : R   -- Rolling resistance impulse along tangent 1
  tr2 : R   -- Rolling resistance impulse along tangent 2
deriving Repr

def rotEllipticNormSq (mu_s mu_r : R) (t : RotCouple3 R) : R :=
  rsq (t.tn / mu_s) + rsq (t.tr1 / mu_r) + rsq (t.tr2 / mu_r)

/-- Exact specification of Chrono v2.0 `--accurate` passive torsional & rolling contact couple.
    Given normal impulse `ln`, damping gain `c_rot ≥ 0`, spin/rolling radii `mu_s, mu_r > 0`,
    and body angular velocity `(wn, w1, w2)` in the contact frame, projects the passive damping
    trial couple `-c_rot · ω` onto the 3D elliptic rotational friction cone. -/
def rotContactCouple (ln c_rot mu_s mu_r wn w1 w2 : R) : RotCouple3 R :=
  let ln' := rmax (0 : R) ln
  let t0 : RotCouple3 R := ⟨-(c_rot * wn), -(c_rot * w1), -(c_rot * w2)⟩
  let e2 := rotEllipticNormSq mu_s mu_r t0
  if rsq ln' < e2 then
    let sc := ln' / rsqrt e2
    ⟨t0.tn * sc, t0.tr1 * sc, t0.tr2 * sc⟩
  else
    t0

theorem rotEllipticNormSq_nonneg (mu_s mu_r : R) (t : RotCouple3 R) :
    (0 : R) ≤ rotEllipticNormSq mu_s mu_r t := by
  unfold rotEllipticNormSq
  exact r_add_nonneg (r_add_nonneg (r_sq_nonneg _) (r_sq_nonneg _)) (r_sq_nonneg _)

theorem rotEllipticNormSq_scale (mu_s mu_r sc : R) (t : RotCouple3 R) :
    rotEllipticNormSq mu_s mu_r ⟨t.tn * sc, t.tr1 * sc, t.tr2 * sc⟩ =
    rotEllipticNormSq mu_s mu_r t * rsq sc := by
  unfold rotEllipticNormSq
  have hmul : ∀ a b : R, rsq ((a * sc) / b) = rsq (a / b) * rsq sc := by
    intro a b
    have hrew : (a * sc) / b = (a / b) * sc := by
      rw [r_div_eq_mul_inv, r_div_eq_mul_inv, r_mul_assoc, r_mul_comm sc (rinv b), ← r_mul_assoc]
    rw [hrew, r_sq_mul]
  rw [hmul, hmul, hmul, ← r_right_distrib, ← r_right_distrib]

/-- Zero rotational adhesion: separating contacts (`ln ≤ 0`) exert identically zero spin/rolling torque. -/
theorem rotCouple_zero_when_separating {ln c_rot mu_s mu_r wn w1 w2 : R}
    (hsep : ln ≤ 0) (hms : mu_s ≠ 0) (hmr : mu_r ≠ 0) :
    let t := rotContactCouple ln c_rot mu_s mu_r wn w1 w2
    t.tn = 0 ∧ t.tr1 = 0 ∧ t.tr2 = 0 := by
  unfold rotContactCouple
  dsimp only
  have hln : rmax (0 : R) ln = 0 :=
    r_le_antisymm (r_rmax_le_iff.mpr ⟨r_le_refl 0, hsep⟩) (r_le_rmax_left 0 ln)
  rw [hln]
  have hsq0 : rsq (0 : R) = 0 := r_zero_mul 0
  rw [hsq0]
  split
  · refine ⟨?_, ?_, ?_⟩ <;> dsimp only <;> rw [r_zero_div, r_mul_zero]
  · rename_i hnot
    let t0 : RotCouple3 R := ⟨-(c_rot * wn), -(c_rot * w1), -(c_rot * w2)⟩
    have hle : rotEllipticNormSq mu_s mu_r t0 ≤ 0 := by
      cases r_le_total (rotEllipticNormSq mu_s mu_r t0) 0 with
      | inl h => exact h
      | inr h =>
        by_cases heq : rotEllipticNormSq mu_s mu_r t0 = 0
        · rw [heq]; exact r_le_refl 0
        · exact absurd (r_lt_of_le_of_ne h (Ne.symm heq)) hnot
    have zero_of_sq_le : ∀ z : R, rsq z ≤ 0 → z = 0 := by
      intro z hz
      by_cases hne : z = 0
      · exact hne
      · exfalso
        have hsq_pos : (0 : R) < rsq z := by
          cases r_le_total 0 z with
          | inl hp => exact r_mul_pos (r_lt_of_le_of_ne hp (Ne.symm hne)) (r_lt_of_le_of_ne hp (Ne.symm hne))
          | inr hn =>
            have hpos : (0 : R) < -z := r_lt_of_le_of_ne (r_neg_nonneg_of_nonpos hn) (by
              intro he; apply hne
              have := congrArg Neg.neg he; rw [r_neg_zero, r_neg_neg] at this; exact this.symm)
            have hp2 := r_mul_pos hpos hpos
            rw [r_neg_mul_neg] at hp2; exact hp2
        exact r_not_le_of_lt hsq_pos hz
    have h12 : rsq (t0.tn / mu_s) + rsq (t0.tr1 / mu_r) ≤ 0 := by
      have h := r_add_le_add_left (r_sq_nonneg (t0.tr2 / mu_r)) (rsq (t0.tn / mu_s) + rsq (t0.tr1 / mu_r))
      rw [r_add_zero] at h; exact r_le_trans h hle
    have h1 : rsq (t0.tn / mu_s) ≤ 0 := by
      have h := r_add_le_add_left (r_sq_nonneg (t0.tr1 / mu_r)) (rsq (t0.tn / mu_s))
      rw [r_add_zero] at h; exact r_le_trans h h12
    have h2 : rsq (t0.tr1 / mu_r) ≤ 0 := by
      have h := r_add_le_add_right (r_sq_nonneg (t0.tn / mu_s)) (rsq (t0.tr1 / mu_r))
      rw [r_zero_add] at h; exact r_le_trans h h12
    have h3 : rsq (t0.tr2 / mu_r) ≤ 0 := by
      have h := r_add_le_add_right (r_add_nonneg (r_sq_nonneg (t0.tn / mu_s)) (r_sq_nonneg (t0.tr1 / mu_r))) (rsq (t0.tr2 / mu_r))
      rw [r_zero_add] at h; exact r_le_trans h hle
    have undo : ∀ a b : R, b ≠ 0 → a / b = 0 → a = 0 := by
      intro a b hb hab
      have := congrArg (fun x => x * b) hab
      rw [r_div_mul_cancel hb, r_zero_mul] at this
      exact this
    exact ⟨undo _ mu_s hms (zero_of_sq_le _ h1),
           undo _ mu_r hmr (zero_of_sq_le _ h2),
           undo _ mu_r hmr (zero_of_sq_le _ h3)⟩

/-- Elliptic rotational friction cone membership: `(τ_n/μ_s)² + (τ_r1/μ_r)² + (τ_r2/μ_r)² ≤ max(0, λ_n)²`. -/
theorem rotCouple_in_elliptic_cone (ln c_rot mu_s mu_r wn w1 w2 : R) :
    let t := rotContactCouple ln c_rot mu_s mu_r wn w1 w2
    rotEllipticNormSq mu_s mu_r t ≤ rsq (rmax (0 : R) ln) := by
  unfold rotContactCouple
  dsimp only
  split
  · rename_i hgt
    let t0 : RotCouple3 R := ⟨-(c_rot * wn), -(c_rot * w1), -(c_rot * w2)⟩
    have he_nn : (0 : R) ≤ rotEllipticNormSq mu_s mu_r t0 := rotEllipticNormSq_nonneg mu_s mu_r t0
    have he_pos : (0 : R) < rotEllipticNormSq mu_s mu_r t0 := r_lt_of_le_of_ne he_nn (by
      intro h0; rw [← h0] at hgt; exact r_not_le_of_lt hgt (r_sq_nonneg _))
    have he_ne : rotEllipticNormSq mu_s mu_r t0 ≠ 0 := r_ne_of_gt he_pos
    change rotEllipticNormSq mu_s mu_r
      ⟨t0.tn * (rmax (0 : R) ln / rsqrt (rotEllipticNormSq mu_s mu_r t0)),
       t0.tr1 * (rmax (0 : R) ln / rsqrt (rotEllipticNormSq mu_s mu_r t0)),
       t0.tr2 * (rmax (0 : R) ln / rsqrt (rotEllipticNormSq mu_s mu_r t0))⟩ ≤ rsq (rmax (0 : R) ln)
    rw [rotEllipticNormSq_scale, r_sq_div, r_sq_sqrt he_nn, r_mul_comm (rotEllipticNormSq mu_s mu_r t0), r_div_mul_cancel he_ne]
    exact r_le_refl _
  · rename_i hnot
    let t0 : RotCouple3 R := ⟨-(c_rot * wn), -(c_rot * w1), -(c_rot * w2)⟩
    change rotEllipticNormSq mu_s mu_r t0 ≤ rsq (rmax (0 : R) ln)
    cases r_le_total (rotEllipticNormSq mu_s mu_r t0) (rsq (rmax (0 : R) ln)) with
    | inl h => exact h
    | inr h =>
      by_cases heq : rsq (rmax (0 : R) ln) = rotEllipticNormSq mu_s mu_r t0
      · rw [heq]; exact r_le_refl _
      · exact absurd (r_lt_of_le_of_ne h heq) hnot

/-- Rotational passivity: `τ · ω ≤ 0` unconditionally whenever `c_rot ≥ 0` (never injects energy!). -/
theorem rotCouple_dissipative {ln c_rot mu_s mu_r wn w1 w2 : R} (hc : (0 : R) ≤ c_rot) :
    let t := rotContactCouple ln c_rot mu_s mu_r wn w1 w2
    t.tn * wn + t.tr1 * w1 + t.tr2 * w2 ≤ (0 : R) := by
  have hterm : ∀ (k w : R), (0 : R) ≤ k → (-(k * w)) * w ≤ (0 : R) := by
    intro k w hk
    rw [r_neg_mul, r_mul_assoc]
    exact r_neg_nonpos_of_nonneg (r_mul_nonneg hk (r_sq_nonneg w))
  have hsum3 : ∀ a b c : R, a ≤ (0 : R) → b ≤ (0 : R) → c ≤ (0 : R) → a + b + c ≤ (0 : R) := by
    intro a b c ha hb hc3
    have hab : a + b ≤ (0 : R) := by
      have h := r_add_le_add ha hb; rw [r_add_zero] at h; exact h
    have habc := r_add_le_add hab hc3; rw [r_add_zero] at habc; exact habc
  unfold rotContactCouple
  dsimp only
  split
  · rename_i hgt
    let t0 : RotCouple3 R := ⟨-(c_rot * wn), -(c_rot * w1), -(c_rot * w2)⟩
    let sc := rmax (0 : R) ln / rsqrt (rotEllipticNormSq mu_s mu_r t0)
    have hsc : (0 : R) ≤ sc := r_div_nonneg (r_le_rmax_left 0 ln) (r_sqrt_nonneg _)
    have hk : (0 : R) ≤ c_rot * sc := r_mul_nonneg hc hsc
    have hrew : ∀ w : R, (-(c_rot * w) * sc) * w = -((c_rot * sc) * w) * w := by
      intro w
      rw [r_neg_mul, r_mul_assoc c_rot w sc, r_mul_comm w sc, ← r_mul_assoc c_rot sc w]
    dsimp only
    change (-(c_rot * wn) * sc) * wn + (-(c_rot * w1) * sc) * w1 + (-(c_rot * w2) * sc) * w2 ≤ 0
    rw [hrew wn, hrew w1, hrew w2]
    exact hsum3 _ _ _ (hterm _ wn hk) (hterm _ w1 hk) (hterm _ w2 hk)
  · dsimp only
    exact hsum3 _ _ _ (hterm c_rot wn hc) (hterm c_rot w1 hc) (hterm c_rot w2 hc)

/-- Discrete-time substep contractivity: whenever `0 ≤ c_rot ≤ I` (`I > 0`), applying the
    rotational contact couple reduces (or preserves) squared angular speed `‖ω + τ/I‖² ≤ ‖ω‖²`,
    guaranteeing zero oscillation or sign reversal on lightweight bodies like 15g fingertips! -/
theorem rotCouple_discrete_contractive {ln c_rot I mu_s mu_r wn w1 w2 : R}
    (hc : (0 : R) ≤ c_rot) (hI : (0 : R) < I) (hcI : c_rot ≤ I) :
    let t := rotContactCouple ln c_rot mu_s mu_r wn w1 w2
    rsq (wn + t.tn / I) + rsq (w1 + t.tr1 / I) + rsq (w2 + t.tr2 / I) ≤
    rsq wn + rsq w1 + rsq w2 := by
  have hcomp : ∀ (k w : R), (0 : R) ≤ k → k ≤ I → rsq (w + (-(k * w)) / I) ≤ rsq w := by
    intro k w hk hkI
    have h1 : w + (-(k * w)) / I = ((1 : R) - k / I) * w := by
      have hfrac : (-(k * w)) / I = -(k / I) * w := by
        rw [r_div_eq_mul_inv, r_neg_mul, r_neg_mul, r_mul_assoc k w (rinv I), r_mul_comm w (rinv I),
            ← r_mul_assoc k (rinv I) w, ← r_div_eq_mul_inv]
      rw [hfrac, r_sub_eq_add_neg, r_right_distrib, r_one_mul]
    rw [h1, r_sq_mul]
    have hki_nn : (0 : R) ≤ k / I := r_div_nonneg hk (r_le_of_lt hI)
    have hki_le1 : k / I ≤ (1 : R) := by
      have h := r_div_le_div_of_nonneg_right hkI (r_le_of_lt hI)
      rw [r_div_self (r_ne_of_gt hI)] at h; exact h
    have hfac_nn : (0 : R) ≤ (1 : R) - k / I := r_sub_nonneg hki_le1
    have hfac_le1 : (1 : R) - k / I ≤ (1 : R) := by
      have h := r_add_le_add_left (r_neg_nonpos_of_nonneg hki_nn) (1 : R)
      rw [r_add_zero] at h; exact h
    have hsq_le1 : rsq ((1 : R) - k / I) ≤ (1 : R) := by
      unfold rsq
      have h := r_mul_le_mul_of_nonneg_left hfac_le1 hfac_nn
      rw [r_mul_one] at h
      exact r_le_trans h hfac_le1
    have hfin := r_mul_le_mul_of_nonneg_right hsq_le1 (r_sq_nonneg w)
    rw [r_one_mul] at hfin
    exact hfin
  unfold rotContactCouple
  dsimp only
  split
  · rename_i hgt
    let t0 : RotCouple3 R := ⟨-(c_rot * wn), -(c_rot * w1), -(c_rot * w2)⟩
    let e2 := rotEllipticNormSq mu_s mu_r t0
    let sc := rmax (0 : R) ln / rsqrt e2
    have he_nn : (0 : R) ≤ e2 := rotEllipticNormSq_nonneg mu_s mu_r t0
    have he_pos : (0 : R) < e2 := r_lt_of_le_of_ne he_nn (by
      intro h0
      change rsq (rmax (0 : R) ln) < e2 at hgt
      rw [← h0] at hgt
      exact r_not_le_of_lt hgt (r_sq_nonneg _))
    have hsq_pos : (0 : R) < rsqrt e2 := r_sqrt_pos he_pos
    have hsc_nn : (0 : R) ≤ sc := r_div_nonneg (r_le_rmax_left 0 ln) (r_le_of_lt hsq_pos)
    have hsc_le1 : sc ≤ (1 : R) := by
      have hln_le_sqrt : rmax (0 : R) ln ≤ rsqrt e2 := by
        cases r_le_total (rmax (0 : R) ln) (rsqrt e2) with
        | inl h => exact h
        | inr h =>
          exfalso
          have hsq_ge : e2 ≤ rsq (rmax (0 : R) ln) := by
            have h1 := r_mul_le_mul_of_nonneg_left h (r_le_of_lt hsq_pos)
            have h2 := r_mul_le_mul_of_nonneg_right h (r_le_rmax_left 0 ln)
            have h3 := r_le_trans h1 h2
            rw [r_mul_self_sqrt he_nn] at h3
            exact h3
          exact r_not_le_of_lt hgt hsq_ge
      have h := r_div_le_div_of_nonneg_right hln_le_sqrt (r_le_of_lt hsq_pos)
      rw [r_div_self (r_ne_of_gt hsq_pos)] at h; exact h
    have hk_nn : (0 : R) ≤ c_rot * sc := r_mul_nonneg hc hsc_nn
    have hk_leI : c_rot * sc ≤ I := by
      have h1 := r_mul_le_mul_of_nonneg_left hsc_le1 hc
      rw [r_mul_one] at h1
      exact r_le_trans h1 hcI
    have hrew : ∀ w : R, (-(c_rot * w)) * sc = -((c_rot * sc) * w) := by
      intro w
      rw [r_neg_mul, r_mul_assoc c_rot w sc, r_mul_comm w sc, ← r_mul_assoc c_rot sc w]
    dsimp only
    change rsq (wn + (-(c_rot * wn) * sc) / I) + rsq (w1 + (-(c_rot * w1) * sc) / I) +
           rsq (w2 + (-(c_rot * w2) * sc) / I) ≤ rsq wn + rsq w1 + rsq w2
    rw [hrew wn, hrew w1, hrew w2]
    exact r_add_le_add (r_add_le_add (hcomp _ wn hk_nn hk_leI) (hcomp _ w1 hk_nn hk_leI)) (hcomp _ w2 hk_nn hk_leI)
  · dsimp only
    exact r_add_le_add (r_add_le_add (hcomp c_rot wn hc hcI) (hcomp c_rot w1 hc hcI)) (hcomp c_rot w2 hc hcI)

end ContactCone
end ChronoProofs
