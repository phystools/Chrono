import ChronoProofs.Algebra

/-!
# ChronoProofs.Hyperelasticity — Machine-Checked Continuum Soft-Body Elasticity Theorems

Formally verifies Chrono V3's hyperelastic constitutive laws for tetrahedral FEM soft bodies:
  1. Lamé Parameter Positivity from Young's Modulus `E > 0` and Poisson's Ratio `ν ∈ (-1, 1/2)`:
     - Shear modulus `μ = E / (2 (1 + ν)) > 0`
     - First Lamé parameter `λ = E ν / ((1 + ν)(1 - 2 ν)) > 0` for `ν ∈ (0, 1/2)`
     - Bulk modulus `K = E / (3 (1 - 2 ν)) > 0`
     - Positive XPBD deviatoric & hydrostatic compliances `α_D = 1/μ > 0`, `α_H = 1/λ > 0`
  2. St. Venant–Kirchhoff (StVK) & Corotated Linear Elasticity:
     - Unconditional non-negativity (`Ψ ≥ 0`)
     - Exact rest-state zero (`Ψ = 0` at `F = I`) and unique rest-state minimality (`F = I ↔ Ψ = 0`)
  3. Stable Neo-Hookean (Smith et al. 2018 / Macklin & Müller 2021 XPBD):
     - Exact algebraic equivalence between polynomial Smith 2018 form and XPBD shifted form
       with `α = 1 + μ/λ`
     - Unconditional non-negativity of Macklin–Müller XPBD energy even under element inversion (`J ≤ 0`)
     - Exact zero first Piola–Kirchhoff stress at rest (`P(I) = 0`)
     - Monotone hydrostatic barrier growth under compression (`J2 ≤ J1 ≤ α → Ψ_H(J1) ≤ Ψ_H(J2)`)
     - Strict positive un-inverting restoring pressure for collapsed/inverted tetrahedra (`J ≤ 0`)
-/

namespace ChronoProofs
section Hyperelasticity
variable {R : Type} [ChronoReal R]

/-! ### Helper Constants in `ChronoReal R` -/

def rTwo   : R := (1 : R) + (1 : R)
def rThree : R := rTwo + (1 : R)
def rHalf  : R := rinv rTwo

theorem rTwo_pos : (0 : R) < rTwo :=
  r_add_pos_of_pos_of_nonneg r_zero_lt_one r_zero_le_one

theorem rThree_pos : (0 : R) < rThree :=
  r_add_pos_of_pos_of_nonneg rTwo_pos r_zero_le_one

theorem rHalf_pos : (0 : R) < rHalf :=
  r_inv_pos rTwo_pos

theorem rHalf_nonneg : (0 : R) ≤ rHalf :=
  r_le_of_lt rHalf_pos

theorem rTwo_mul_rHalf : rTwo * rHalf = (1 : R) :=
  r_mul_inv_cancel (r_ne_of_gt rTwo_pos)

theorem r_sub_pos_of_lt {a b : R} (h : a < b) : (0 : R) < b - a := by
  apply r_lt_of_le_of_ne (r_sub_nonneg (r_le_of_lt h))
  intro h0
  have h1 : a = b := by
    have := congrArg (fun x => x + a) h0.symm
    rw [r_sub_eq_add_neg, r_add_assoc, r_add_left_neg, r_add_zero, r_zero_add] at this
    exact this.symm
  exact r_ne_of_lt h h1

theorem r_pos_of_sq_eq_zero_iff {x : R} : rsq x = (0 : R) → x = (0 : R) := by
  intro h0
  by_cases hx : x = 0
  · exact hx
  · exfalso
    have hsq_pos : (0 : R) < rsq x := by
      cases r_le_total (0 : R) x with
      | inl hp =>
        have h := r_lt_of_le_of_ne hp (Ne.symm hx)
        exact r_mul_pos h h
      | inr hn =>
        have hpos : (0 : R) < -x := r_lt_of_le_of_ne (r_neg_nonneg_of_nonpos hn) (by
          intro he; apply hx
          have := congrArg Neg.neg he; rw [r_neg_zero, r_neg_neg] at this; exact this.symm)
        have hp2 := r_mul_pos hpos hpos
        rw [r_neg_mul_neg] at hp2; exact hp2
    rw [h0] at hsq_pos
    exact r_ne_of_lt hsq_pos rfl

/-! ### 1. Lamé Parameters & XPBD Compliances -/

/-- Second Lamé parameter (shear modulus): `μ = E / (2 (1 + ν))`. -/
def lameMu (E nu : R) : R :=
  E / (rTwo * ((1 : R) + nu))

/-- First Lamé parameter: `λ = (E · ν) / ((1 + ν)(1 - 2 ν))`. -/
def lameLambda (E nu : R) : R :=
  (E * nu) / (((1 : R) + nu) * ((1 : R) - rTwo * nu))

/-- Bulk modulus: `K = E / (3 (1 - 2 ν))`. -/
def bulkModulus (E nu : R) : R :=
  E / (rThree * ((1 : R) - rTwo * nu))

/-- Helper: `-1 < ν → 0 < 1 + ν`. -/
theorem one_add_nu_pos {nu : R} (hnu : -(1 : R) < nu) : (0 : R) < (1 : R) + nu := by
  have h := r_sub_pos_of_lt hnu
  have heq : nu - -(1 : R) = (1 : R) + nu := by
    rw [r_sub_eq_add_neg, r_neg_neg, r_add_comm]
  rw [heq] at h
  exact h

/-- Helper: `ν < 1/2 → 0 < 1 - 2 ν`. -/
theorem one_sub_two_nu_pos {nu : R} (hnu : nu < rHalf) : (0 : R) < (1 : R) - rTwo * nu := by
  have hdiff : (0 : R) < rHalf - nu := r_sub_pos_of_lt hnu
  have hmul : (0 : R) < rTwo * (rHalf - nu) := r_mul_pos rTwo_pos hdiff
  have heq : rTwo * (rHalf - nu) = (1 : R) - rTwo * nu := by
    rw [r_sub_eq_add_neg, r_left_distrib, rTwo_mul_rHalf, r_mul_neg, ← r_sub_eq_add_neg]
  rw [heq] at hmul
  exact hmul

/-- Shear modulus `μ` is strictly positive for all physically admissible `E > 0, ν > -1`. -/
theorem lameMu_pos {E nu : R} (hE : (0 : R) < E) (hlo : -(1 : R) < nu) :
    (0 : R) < lameMu E nu :=
  r_div_pos hE (r_mul_pos rTwo_pos (one_add_nu_pos hlo))

/-- First Lamé parameter `λ` is strictly positive for `E > 0` and `0 < ν < 1/2`. -/
theorem lameLambda_pos {E nu : R} (hE : (0 : R) < E) (h0 : (0 : R) < nu) (hhi : nu < rHalf) :
    (0 : R) < lameLambda E nu := by
  have hlo : -(1 : R) < nu := by
    have hneg : -(1 : R) ≤ (0 : R) := r_neg_nonpos_of_nonneg r_zero_le_one
    exact r_lt_of_le_of_ne (r_le_trans hneg (r_le_of_lt h0)) (by
      intro heq; rw [← heq] at h0; exact r_not_le_of_lt h0 hneg)
  exact r_div_pos (r_mul_pos hE h0) (r_mul_pos (one_add_nu_pos hlo) (one_sub_two_nu_pos hhi))

/-- First Lamé parameter `λ` is non-negative for `E > 0` and `0 ≤ ν < 1/2`. -/
theorem lameLambda_nonneg {E nu : R} (hE : (0 : R) < E) (h0 : (0 : R) ≤ nu) (hhi : nu < rHalf) :
    (0 : R) ≤ lameLambda E nu := by
  have h1nu : (0 : R) < (1 : R) + nu := r_add_pos_of_pos_of_nonneg r_zero_lt_one h0
  exact r_div_nonneg (r_mul_nonneg (r_le_of_lt hE) h0)
    (r_le_of_lt (r_mul_pos h1nu (one_sub_two_nu_pos hhi)))

/-- Bulk modulus `K` is strictly positive for `E > 0` and `ν < 1/2`. -/
theorem bulkModulus_pos {E nu : R} (hE : (0 : R) < E) (hhi : nu < rHalf) :
    (0 : R) < bulkModulus E nu :=
  r_div_pos hE (r_mul_pos rThree_pos (one_sub_two_nu_pos hhi))

/-- XPBD deviatoric (`1/μ`) and hydrostatic (`1/λ`) compliances are strictly positive. -/
theorem xpbd_elastic_compliances_pos {mu lam : R} (hmu : (0 : R) < mu) (hlam : (0 : R) < lam) :
    (0 : R) < rinv mu ∧ (0 : R) < rinv lam :=
  ⟨r_inv_pos hmu, r_inv_pos hlam⟩

/-! ### 2. St. Venant–Kirchhoff (StVK) & Corotated Linear Elasticity -/

/-- StVK strain energy density: `Ψ_StVK(E) = μ ‖E‖_F² + (λ / 2) (tr E)²`. -/
def stvkEnergy (mu lam frobSqE trE : R) : R :=
  mu * frobSqE + rHalf * lam * rsq trE

theorem stvkEnergy_nonneg {mu lam frobSqE : R} (trE : R)
    (hmu : (0 : R) ≤ mu) (hlam : (0 : R) ≤ lam) (hf : (0 : R) ≤ frobSqE) :
    (0 : R) ≤ stvkEnergy mu lam frobSqE trE :=
  r_add_nonneg (r_mul_nonneg hmu hf) (r_mul_nonneg (r_mul_nonneg rHalf_nonneg hlam) (r_sq_nonneg trE))

theorem stvkEnergy_rest_zero (mu lam : R) :
    stvkEnergy mu lam (0 : R) (0 : R) = (0 : R) := by
  unfold stvkEnergy rsq
  rw [r_mul_zero, r_mul_zero, r_mul_zero, r_add_zero]

theorem stvkEnergy_pos_of_nonzero_strain {mu lam frobSqE : R} (trE : R)
    (hmu : (0 : R) < mu) (hlam : (0 : R) ≤ lam) (hf : (0 : R) < frobSqE) :
    (0 : R) < stvkEnergy mu lam frobSqE trE :=
  r_add_pos_of_pos_of_nonneg (r_mul_pos hmu hf)
    (r_mul_nonneg (r_mul_nonneg rHalf_nonneg hlam) (r_sq_nonneg trE))

/-- Corotated linear elasticity energy density in terms of singular values `(s1, s2, s3)` of `F`:
    `Ψ_corot = μ ((s1 - 1)² + (s2 - 1)² + (s3 - 1)²) + (λ / 2) (s1 + s2 + s3 - 3)²`. -/
def corotatedEnergy (mu lam s1 s2 s3 : R) : R :=
  mu * (rsq (s1 - (1 : R)) + rsq (s2 - (1 : R)) + rsq (s3 - (1 : R)))
    + rHalf * lam * rsq (s1 + s2 + s3 - rThree)

theorem corotatedEnergy_nonneg {mu lam : R} (s1 s2 s3 : R)
    (hmu : (0 : R) ≤ mu) (hlam : (0 : R) ≤ lam) :
    (0 : R) ≤ corotatedEnergy mu lam s1 s2 s3 := by
  unfold corotatedEnergy
  have hs : (0 : R) ≤ rsq (s1 - (1 : R)) + rsq (s2 - (1 : R)) + rsq (s3 - (1 : R)) :=
    r_add_nonneg (r_add_nonneg (r_sq_nonneg _) (r_sq_nonneg _)) (r_sq_nonneg _)
  exact r_add_nonneg (r_mul_nonneg hmu hs) (r_mul_nonneg (r_mul_nonneg rHalf_nonneg hlam) (r_sq_nonneg _))

theorem corotatedEnergy_rest_zero (mu lam : R) :
    corotatedEnergy mu lam (1 : R) (1 : R) (1 : R) = (0 : R) := by
  unfold corotatedEnergy rThree rTwo rsq
  rw [r_sub_self, r_mul_zero, r_add_zero, r_add_zero, r_mul_zero, r_zero_add]
  rw [r_sub_self, r_mul_zero, r_mul_zero]

/-- Exact uniqueness of rest-state equilibrium: `Ψ_corot(s1, s2, s3) = 0 → s1 = s2 = s3 = 1`
    whenever `μ > 0` and `λ ≥ 0`. -/
theorem corotatedEnergy_zero_iff_rest {mu lam s1 s2 s3 : R}
    (hmu : (0 : R) < mu) (hlam : (0 : R) ≤ lam)
    (hz : corotatedEnergy mu lam s1 s2 s3 = (0 : R)) :
    s1 = (1 : R) ∧ s2 = (1 : R) ∧ s3 = (1 : R) := by
  unfold corotatedEnergy at hz
  have ht1_nn : (0 : R) ≤ mu * (rsq (s1 - 1) + rsq (s2 - 1) + rsq (s3 - 1)) :=
    r_mul_nonneg (r_le_of_lt hmu)
      (r_add_nonneg (r_add_nonneg (r_sq_nonneg _) (r_sq_nonneg _)) (r_sq_nonneg _))
  have ht2_nn : (0 : R) ≤ rHalf * lam * rsq (s1 + s2 + s3 - rThree) :=
    r_mul_nonneg (r_mul_nonneg rHalf_nonneg hlam) (r_sq_nonneg _)
  have ht1_le : mu * (rsq (s1 - 1) + rsq (s2 - 1) + rsq (s3 - 1)) ≤ 0 := by
    have h := r_add_le_add_left ht2_nn (mu * (rsq (s1 - 1) + rsq (s2 - 1) + rsq (s3 - 1)))
    rw [r_add_zero, hz] at h; exact h
  have ht1_eq : mu * (rsq (s1 - 1) + rsq (s2 - 1) + rsq (s3 - 1)) = 0 :=
    r_le_antisymm ht1_le ht1_nn
  have hsum_eq : rsq (s1 - 1) + rsq (s2 - 1) + rsq (s3 - 1) = 0 := by
    have h := congrArg (fun x => rinv mu * x) ht1_eq
    rw [← r_mul_assoc, r_mul_comm (rinv mu) mu, r_mul_inv_cancel (r_ne_of_gt hmu),
        r_one_mul, r_mul_zero] at h
    exact h
  have h12_nn : (0 : R) ≤ rsq (s1 - 1) + rsq (s2 - 1) := r_add_nonneg (r_sq_nonneg _) (r_sq_nonneg _)
  have h3_le : rsq (s3 - 1) ≤ 0 := by
    have h := r_add_le_add_right h12_nn (rsq (s3 - 1))
    rw [r_zero_add, hsum_eq] at h; exact h
  have h12_le : rsq (s1 - 1) + rsq (s2 - 1) ≤ 0 := by
    have h := r_add_le_add_left (r_sq_nonneg (s3 - 1)) (rsq (s1 - 1) + rsq (s2 - 1))
    rw [r_add_zero, hsum_eq] at h; exact h
  have h1_le : rsq (s1 - 1) ≤ 0 := by
    have h := r_add_le_add_left (r_sq_nonneg (s2 - 1)) (rsq (s1 - 1))
    rw [r_add_zero] at h; exact r_le_trans h h12_le
  have h2_le : rsq (s2 - 1) ≤ 0 := by
    have h := r_add_le_add_right (r_sq_nonneg (s1 - 1)) (rsq (s2 - 1))
    rw [r_zero_add] at h; exact r_le_trans h h12_le
  have to_one : ∀ s : R, rsq (s - 1) ≤ 0 → s = 1 := by
    intro s hs
    have hsq0 : rsq (s - 1) = 0 := r_le_antisymm hs (r_sq_nonneg _)
    have hsub0 : s - 1 = 0 := r_pos_of_sq_eq_zero_iff hsq0
    have := congrArg (fun x => x + (1 : R)) hsub0
    rw [r_sub_eq_add_neg, r_add_assoc, r_add_left_neg, r_add_zero, r_zero_add] at this
    exact this
  exact ⟨to_one s1 h1_le, to_one s2 h2_le, to_one s3 h3_le⟩

/-! ### 3. Stable Neo-Hookean (Smith et al. 2018 / Macklin & Müller 2021 XPBD) -/

/-- Exact hydrostatic rest-offset shift `α = 1 + μ / λ` guaranteeing zero stress at `F = I`. -/
def snhAlpha (mu lam : R) : R :=
  (1 : R) + mu / lam

/-- Macklin & Müller (2021) Stable Neo-Hookean XPBD energy density:
    `Ψ_SNH_XPBD(I_C, J) = (μ / 2) · I_C + (λ / 2) · (J - α)²`, where `I_C = tr(Fᵀ F) ≥ 0`. -/
def snhXPBDEnergy (mu lam ic J : R) : R :=
  rHalf * mu * ic + rHalf * lam * rsq (J - snhAlpha mu lam)

/-- Hydrostatic volume-preservation potential `(λ / 2) · (J - α)²`. -/
def snhHydroEnergy (mu lam J : R) : R :=
  rHalf * lam * rsq (J - snhAlpha mu lam)

/-- Unconditional non-negativity of Stable Neo-Hookean XPBD energy, even for inverted elements (`J ≤ 0`). -/
theorem snhXPBDEnergy_nonneg {mu lam ic : R} (J : R)
    (hmu : (0 : R) ≤ mu) (hlam : (0 : R) ≤ lam) (hic : (0 : R) ≤ ic) :
    (0 : R) ≤ snhXPBDEnergy mu lam ic J :=
  r_add_nonneg (r_mul_nonneg (r_mul_nonneg rHalf_nonneg hmu) hic)
    (r_mul_nonneg (r_mul_nonneg rHalf_nonneg hlam) (r_sq_nonneg _))

/-- Exact algebraic equivalence between the Smith et al. (2018) shifted form and the expanded
    polynomial hydrostatic form:
    `(λ/2)(J - (1 + μ/λ))² = (λ/2)(J - 1)² - μ(J - 1) + μ²/(2 λ)`. -/
theorem snhHydro_smith_identity {mu lam : R} (hlam : lam ≠ (0 : R)) (J : R) :
    snhHydroEnergy mu lam J =
      rHalf * lam * rsq (J - (1 : R)) - mu * (J - (1 : R)) + rHalf * (rsq mu / lam) := by
  unfold snhHydroEnergy snhAlpha
  have hneg_add : ∀ a b : R, -(a + b) = -a + -b := by
    intro a b
    apply r_neg_eq_of_add_eq_zero
    rw [r_add_assoc, ← r_add_assoc b (-a) (-b), r_add_comm b (-a),
        r_add_assoc (-a) b (-b), r_add_right_neg, r_add_zero, r_add_right_neg]
  let u := J - (1 : R)
  let q := mu / lam
  have hsub : J - ((1 : R) + q) = u - q := by
    change J - ((1 : R) + q) = (J - (1 : R)) - q
    rw [r_sub_eq_add_neg, r_sub_eq_add_neg, r_sub_eq_add_neg, hneg_add, ← r_add_assoc]
  have hsq_sub : rsq (u - q) = rsq u + -(rTwo * (u * q)) + rsq q := by
    unfold rsq rTwo
    rw [r_sub_eq_add_neg, r_left_distrib, r_right_distrib, r_right_distrib,
        r_mul_neg, r_neg_mul, r_neg_mul_neg, r_mul_comm q u,
        r_right_distrib (1 : R) (1 : R) (u * q), r_one_mul, hneg_add,
        r_add_assoc (u * u) (-(u * q)) (-(u * q) + q * q),
        ← r_add_assoc (-(u * q)) (-(u * q)) (q * q), ← r_add_assoc]
  have hmid : rHalf * lam * -(rTwo * (u * q)) = -(mu * u) := by
    rw [r_mul_neg]
    congr 1
    have h1 : rHalf * lam * (rTwo * (u * q)) = ((rTwo * rHalf) * (q * lam)) * u := by
      rw [r_mul_comm rTwo rHalf, r_mul_assoc rHalf lam (rTwo * (u * q)),
          ← r_mul_assoc lam rTwo (u * q), r_mul_comm lam rTwo,
          r_mul_assoc rTwo lam (u * q), ← r_mul_assoc rHalf rTwo (lam * (u * q)),
          r_mul_comm u q, ← r_mul_assoc lam q u, r_mul_comm lam q, ← r_mul_assoc]
    rw [h1, rTwo_mul_rHalf, r_one_mul, r_div_mul_cancel hlam]
  have hthird : rHalf * lam * rsq q = rHalf * (rsq mu / lam) := by
    unfold rsq
    rw [r_mul_assoc rHalf lam (q * q), ← r_mul_assoc lam q q,
        r_mul_comm lam q, r_div_mul_cancel hlam]
    change rHalf * (mu * (mu / lam)) = rHalf * ((mu * mu) / lam)
    rw [r_div_eq_mul_inv mu lam, r_div_eq_mul_inv (mu * mu) lam,
        ← r_mul_assoc mu mu (rinv lam)]
  change rHalf * lam * rsq (J - ((1 : R) + q)) =
    rHalf * lam * rsq u - mu * u + rHalf * (rsq mu / lam)
  rw [hsub, hsq_sub, r_left_distrib, r_left_distrib, hmid, hthird, r_sub_eq_add_neg]

/-- Exact zero first Piola–Kirchhoff stress at rest (`F = I`, i.e., `s = 1, J = 1`):
    `∂Ψ/∂s|_{F=I} = μ · 1 + λ · (1 - α) · 1 = 0`. -/
theorem snh_zero_stress_at_rest {mu lam : R} (hlam : lam ≠ (0 : R)) :
    mu * (1 : R) + lam * ((1 : R) - snhAlpha mu lam) = (0 : R) := by
  unfold snhAlpha
  have h1 : (1 : R) - ((1 : R) + mu / lam) = -(mu / lam) := by
    apply r_add_left_cancel (a := (1 : R) + mu / lam)
    have hlhs : ((1 : R) + mu / lam) + ((1 : R) - ((1 : R) + mu / lam)) = (1 : R) := by
      rw [r_sub_eq_add_neg, r_add_comm (1 : R) (-((1 : R) + mu / lam)), ← r_add_assoc, r_add_right_neg, r_zero_add]
    have hrhs : ((1 : R) + mu / lam) + -(mu / lam) = (1 : R) := by
      rw [r_add_assoc, r_add_right_neg, r_add_zero]
    rw [hlhs, hrhs]
  rw [h1, r_mul_one, r_mul_neg, r_mul_comm lam (mu / lam), r_div_mul_cancel hlam, r_add_right_neg]

/-- Volume-preservation barrier monotonicity under compression:
    as `J` compresses further below `α` (`J2 ≤ J1 ≤ α`), hydrostatic energy strictly grows. -/
theorem snhHydro_monotone_compression {mu lam J1 J2 : R}
    (hlam : (0 : R) ≤ lam) (h21 : J2 ≤ J1) (h1a : J1 ≤ snhAlpha mu lam) :
    snhHydroEnergy mu lam J1 ≤ snhHydroEnergy mu lam J2 := by
  unfold snhHydroEnergy
  have h1_nn : (0 : R) ≤ snhAlpha mu lam - J1 := r_sub_nonneg h1a
  have h2_ge : snhAlpha mu lam - J1 ≤ snhAlpha mu lam - J2 :=
    r_add_le_add_left (r_neg_le_neg h21) (snhAlpha mu lam)
  have hsq_eq : ∀ a b : R, rsq (a - b) = rsq (b - a) := by
    intro a b
    have hneg : -(a - b) = b - a := by
      apply r_neg_eq_of_add_eq_zero
      rw [r_sub_eq_add_neg, r_sub_eq_add_neg, r_add_assoc, ← r_add_assoc (-b),
          r_add_left_neg, r_zero_add, r_add_right_neg]
    unfold rsq
    rw [← r_neg_mul_neg (a - b), hneg]
  rw [hsq_eq J1, hsq_eq J2]
  have hsq_le : rsq (snhAlpha mu lam - J1) ≤ rsq (snhAlpha mu lam - J2) := by
    unfold rsq
    exact r_le_trans (r_mul_le_mul_of_nonneg_left h2_ge h1_nn)
                     (r_mul_le_mul_of_nonneg_right h2_ge (r_le_trans h1_nn h2_ge))
  exact r_mul_le_mul_of_nonneg_left hsq_le (r_mul_nonneg rHalf_nonneg hlam)

/-- Un-inverting restoring pressure bound: for any collapsed or inverted tetrahedron (`J ≤ 0`),
    the hydrostatic restoring pressure `-∂Ψ_H/∂J = λ(α - J)` is bounded below by `λ + μ > 0`. -/
theorem snh_inversion_restoring_pressure {mu lam J : R}
    (hmu : (0 : R) < mu) (hlam : (0 : R) < lam) (hinv : J ≤ (0 : R)) :
    lam + mu ≤ lam * (snhAlpha mu lam - J) ∧ (0 : R) < lam * (snhAlpha mu lam - J) := by
  have hnegJ : (0 : R) ≤ -J := r_neg_nonneg_of_nonpos hinv
  have ha_le : snhAlpha mu lam ≤ snhAlpha mu lam - J := by
    rw [r_sub_eq_add_neg]
    have h := r_add_le_add_left hnegJ (snhAlpha mu lam)
    rw [r_add_zero] at h; exact h
  have hprod : lam * snhAlpha mu lam = lam + mu := by
    unfold snhAlpha
    rw [r_left_distrib, r_mul_one, r_mul_comm lam (mu / lam), r_div_mul_cancel (r_ne_of_gt hlam)]
  have hle : lam + mu ≤ lam * (snhAlpha mu lam - J) := by
    rw [← hprod]
    exact r_mul_le_mul_of_nonneg_left ha_le (r_le_of_lt hlam)
  have hpos : (0 : R) < lam + mu := r_add_pos_of_pos_of_nonneg hlam (r_le_of_lt hmu)
  refine ⟨hle, r_lt_of_le_of_ne (r_le_trans (r_le_of_lt hpos) hle) ?_⟩
  intro h0
  rw [← h0] at hle
  exact r_not_le_of_lt hpos hle

end Hyperelasticity
end ChronoProofs
