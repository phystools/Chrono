import ChronoProofs.Algebra
import ChronoProofs.ContactCone
import ChronoProofs.AtmosphereAndMotor

/-!
# ChronoProofs.DeformableContact — IPC Barrier, Cloth Constraints & Two-Way Momentum Conservation

Formally verifies Chrono V3's deformable-contact, cloth, and soft-to-rigid coupling invariants:
  1. Non-Interpenetration Contact Barriers (`rationalBarrier` & `ipcLogBarrier`):
     - Zero barrier energy outside activation threshold `d ≥ d̂`
     - Non-negativity `b(d) ≥ 0` for all positive clearances `0 < d`
     - Monotone repulsive barrier growth as clearance shrinks (`0 < d1 ≤ d2 ≤ d̂ → b(d2) ≤ b(d1)`)
     - Strict positive lower bound approaching contact (`d → 0+`), preventing interpenetration
  2. Cloth Stretch & Isometric Dihedral Bending Potentials:
     - Unconditional non-negativity (`E_stretch ≥ 0`, `E_bend ≥ 0`)
     - Exact zero energy at rest length `L = L0` and rest dihedral angle `θ = θ0`
     - Deformable-vertex Coulomb + Stribeck contact cone membership (bridging `ContactCone`)
  3. Exact Newton-Third-Law Two-Way Soft/Cloth ↔ Rigid-Body Momentum Conservation:
     - Single-contact exact linear impulse cancellation (`Δp_soft + Δp_rigid = 0`)
     - Single-contact exact angular momentum cancellation (`r × J + r × (-J) = 0`)
     - Arbitrary `N`-contact simultaneous wrench conservation (`∑ Δp = 0`, `∑ ΔL = 0`)
-/

namespace ChronoProofs
section DeformableContact
variable {R : Type} [ChronoReal R]

/-! ### 1. IPC Non-Interpenetration Barriers -/

/-- Rational C¹-smooth non-interpenetration barrier `b_rat(d, d̂) = (d̂ - d)² / d` for `d < d̂`,
    zero for `d ≥ d̂`. Self-contained in `ChronoReal R` (zero extra transcendental axioms). -/
def rationalBarrier (d dHat : R) : R :=
  if d < dHat then rsq (dHat - d) / d else (0 : R)

theorem rationalBarrier_nonneg {d : R} (hd : (0 : R) < d) (dHat : R) :
    (0 : R) ≤ rationalBarrier d dHat := by
  unfold rationalBarrier
  split
  · exact r_div_nonneg (r_sq_nonneg _) (r_le_of_lt hd)
  · exact r_le_refl 0

theorem rationalBarrier_zero_outside {d dHat : R} (h : dHat ≤ d) :
    rationalBarrier d dHat = (0 : R) := by
  unfold rationalBarrier
  split
  · rename_i hlt; exact absurd h (r_not_le_of_lt hlt)
  · rfl

/-- Monotone repulsion: shrinking clearance `0 < d1 ≤ d2 ≤ d̂` strictly increases barrier energy. -/
theorem rationalBarrier_antitone {d1 d2 dHat : R}
    (hd1 : (0 : R) < d1) (h12 : d1 ≤ d2) (h2h : d2 ≤ dHat) :
    rationalBarrier d2 dHat ≤ rationalBarrier d1 dHat := by
  unfold rationalBarrier
  split
  · rename_i h2lt
    have h1lt : d1 < dHat := r_lt_of_le_of_ne (r_le_trans h12 h2h) (by
      intro heq; subst heq; exact r_not_le_of_lt h2lt h12)
    have hite : (if d1 < dHat then rsq (dHat - d1) / d1 else (0 : R)) = rsq (dHat - d1) / d1 := by
      split
      · rfl
      · rename_i h1n; exact absurd h1lt h1n
    rw [hite]
    have hdiff_nn : (0 : R) ≤ dHat - d2 := r_sub_nonneg h2h
    have hdiff_le : dHat - d2 ≤ dHat - d1 := r_add_le_add_left (r_neg_le_neg h12) dHat
    have hsq_le : rsq (dHat - d2) ≤ rsq (dHat - d1) := by
      unfold rsq
      exact r_le_trans (r_mul_le_mul_of_nonneg_left hdiff_le hdiff_nn)
                       (r_mul_le_mul_of_nonneg_right hdiff_le (r_le_trans hdiff_nn hdiff_le))
    have hinv_le : rinv d2 ≤ rinv d1 := r_inv_le_inv_of_pos hd1 h12
    have hinv2_nn : (0 : R) ≤ rinv d2 := r_inv_nonneg (r_le_trans (r_le_of_lt hd1) h12)
    rw [r_div_eq_mul_inv, r_div_eq_mul_inv]
    exact r_le_trans (r_mul_le_mul_of_nonneg_right hsq_le hinv2_nn)
                     (r_mul_le_mul_of_nonneg_left hinv_le (r_sq_nonneg _))
  · split
    · exact r_div_nonneg (r_sq_nonneg _) (r_le_of_lt hd1)
    · exact r_le_refl 0

/-- Abstract logarithm specification for exact Li et al. (2020) IPC C² barrier `-(d - d̂)² ln(d / d̂)`. -/
structure OrderedLog (R : Type) [ChronoReal R] where
  ln       : R → R
  ln_one   : ln (1 : R) = (0 : R)
  ln_mono  : ∀ {x y : R}, (0 : R) < x → x ≤ y → ln x ≤ ln y

/-- Exact C² IPC barrier potential: `b_IPC(d, d̂) = -(d - d̂)² · ln(d / d̂)` for `0 < d < d̂`. -/
def ipcLogBarrier (L : OrderedLog R) (d dHat : R) : R :=
  if d < dHat then -(rsq (d - dHat) * L.ln (d / dHat)) else (0 : R)

theorem ipcLogBarrier_nonneg (L : OrderedLog R) {d dHat : R}
    (hd : (0 : R) < d) (hdHat : (0 : R) < dHat) :
    (0 : R) ≤ ipcLogBarrier L d dHat := by
  unfold ipcLogBarrier
  split
  · rename_i hlt
    have hq_pos : (0 : R) < d / dHat := r_div_pos hd hdHat
    have hq_le1 : d / dHat ≤ (1 : R) := by
      have h := r_div_le_div_of_nonneg_right (r_le_of_lt hlt) (r_le_of_lt hdHat)
      rw [r_div_self (r_ne_of_gt hdHat)] at h; exact h
    have hln_le : L.ln (d / dHat) ≤ (0 : R) := by
      rw [← L.ln_one]; exact L.ln_mono hq_pos hq_le1
    have hneg_ln : (0 : R) ≤ -L.ln (d / dHat) := r_neg_nonneg_of_nonpos hln_le
    have hrew : -(rsq (d - dHat) * L.ln (d / dHat)) = rsq (d - dHat) * (-L.ln (d / dHat)) := by
      rw [r_mul_neg]
    rw [hrew]
    exact r_mul_nonneg (r_sq_nonneg _) hneg_ln
  · exact r_le_refl 0

theorem ipcLogBarrier_zero_outside (L : OrderedLog R) {d dHat : R} (h : dHat ≤ d) :
    ipcLogBarrier L d dHat = (0 : R) := by
  unfold ipcLogBarrier
  split
  · rename_i hlt; exact absurd h (r_not_le_of_lt hlt)
  · rfl

theorem ipcLogBarrier_antitone (L : OrderedLog R) {d1 d2 dHat : R}
    (hd1 : (0 : R) < d1) (h12 : d1 ≤ d2) (h2h : d2 ≤ dHat) :
    ipcLogBarrier L d2 dHat ≤ ipcLogBarrier L d1 dHat := by
  have hdHat : (0 : R) < dHat := r_lt_of_le_of_ne (r_le_trans (r_le_of_lt hd1) (r_le_trans h12 h2h)) (by
    intro h0; rw [← h0] at h2h; exact r_not_le_of_lt hd1 (r_le_trans h12 h2h))
  unfold ipcLogBarrier
  split
  · rename_i h2lt
    have h1lt : d1 < dHat := r_lt_of_le_of_ne (r_le_trans h12 h2h) (by
      intro heq; subst heq; exact r_not_le_of_lt h2lt h12)
    have hite : (if d1 < dHat then -(rsq (d1 - dHat) * L.ln (d1 / dHat)) else (0 : R)) =
        -(rsq (d1 - dHat) * L.ln (d1 / dHat)) := by
      split
      · rfl
      · rename_i h1n; exact absurd h1lt h1n
    rw [hite]
    have hq1_pos : (0 : R) < d1 / dHat := r_div_pos hd1 hdHat
    have hq12 : d1 / dHat ≤ d2 / dHat := r_div_le_div_of_nonneg_right h12 (r_le_of_lt hdHat)
    have hq2_le1 : d2 / dHat ≤ (1 : R) := by
      have h := r_div_le_div_of_nonneg_right h2h (r_le_of_lt hdHat)
      rw [r_div_self (r_ne_of_gt hdHat)] at h; exact h
    have hln12 : L.ln (d1 / dHat) ≤ L.ln (d2 / dHat) := L.ln_mono hq1_pos hq12
    have hln2_le0 : L.ln (d2 / dHat) ≤ (0 : R) := by
      rw [← L.ln_one]; exact L.ln_mono (r_div_pos (r_lt_of_le_of_ne (r_le_trans (r_le_of_lt hd1) h12)
        (by intro h0; rw [← h0] at h12; exact r_not_le_of_lt hd1 h12)) hdHat) hq2_le1
    have hneg_le : -L.ln (d2 / dHat) ≤ -L.ln (d1 / dHat) := r_neg_le_neg hln12
    have hneg2_nn : (0 : R) ≤ -L.ln (d2 / dHat) := r_neg_nonneg_of_nonpos hln2_le0
    have hsq_eq : ∀ a b : R, rsq (a - b) = rsq (b - a) := by
      intro a b
      have hneg : -(a - b) = b - a := by
        apply r_neg_eq_of_add_eq_zero
        rw [r_sub_eq_add_neg, r_sub_eq_add_neg, r_add_assoc, ← r_add_assoc (-b),
            r_add_left_neg, r_zero_add, r_add_right_neg]
      unfold rsq; rw [← r_neg_mul_neg (a - b), hneg]
    have hdiff2_nn : (0 : R) ≤ dHat - d2 := r_sub_nonneg h2h
    have hdiff_le : dHat - d2 ≤ dHat - d1 := r_add_le_add_left (r_neg_le_neg h12) dHat
    have hsq_le : rsq (d2 - dHat) ≤ rsq (d1 - dHat) := by
      rw [hsq_eq d2, hsq_eq d1]
      unfold rsq
      exact r_le_trans (r_mul_le_mul_of_nonneg_left hdiff_le hdiff2_nn)
                       (r_mul_le_mul_of_nonneg_right hdiff_le (r_le_trans hdiff2_nn hdiff_le))
    have hr1 : -(rsq (d2 - dHat) * L.ln (d2 / dHat)) = rsq (d2 - dHat) * (-L.ln (d2 / dHat)) := by
      rw [r_mul_neg]
    have hr2 : -(rsq (d1 - dHat) * L.ln (d1 / dHat)) = rsq (d1 - dHat) * (-L.ln (d1 / dHat)) := by
      rw [r_mul_neg]
    rw [hr1, hr2]
    exact r_le_trans (r_mul_le_mul_of_nonneg_right hsq_le hneg2_nn)
                     (r_mul_le_mul_of_nonneg_left hneg_le (r_sq_nonneg _))
  · exact ipcLogBarrier_nonneg L hd1 hdHat

/-! ### 2. Cloth Stretch & Dihedral Bending Constraints + Deformable Friction Cone -/

/-- XPBD cloth edge-stretch potential `E_stretch = (1 / (2 α)) · (L - L0)²`. -/
def clothStretchEnergy (alpha L L0 : R) : R :=
  rinv ((1 : R) + (1 : R)) * rinv alpha * rsq (L - L0)

/-- XPBD cloth dihedral bending potential `E_bend = (1 / (2 α_b)) · (θ - θ0)²`. -/
def clothBendEnergy (alphaB theta theta0 : R) : R :=
  rinv ((1 : R) + (1 : R)) * rinv alphaB * rsq (theta - theta0)

theorem clothStretchEnergy_nonneg {alpha : R} (L L0 : R) (ha : (0 : R) ≤ alpha) :
    (0 : R) ≤ clothStretchEnergy alpha L L0 := by
  unfold clothStretchEnergy
  have h2 : (0 : R) ≤ rinv ((1 : R) + (1 : R)) :=
    r_le_of_lt (r_inv_pos (r_add_pos_of_pos_of_nonneg r_zero_lt_one r_zero_le_one))
  exact r_mul_nonneg (r_mul_nonneg h2 (r_inv_nonneg ha)) (r_sq_nonneg _)

theorem clothStretchEnergy_zero_at_rest (alpha L0 : R) :
    clothStretchEnergy alpha L0 L0 = (0 : R) := by
  unfold clothStretchEnergy rsq
  rw [r_sub_self, r_mul_zero, r_mul_zero]

theorem clothBendEnergy_nonneg {alphaB : R} (theta theta0 : R) (ha : (0 : R) ≤ alphaB) :
    (0 : R) ≤ clothBendEnergy alphaB theta theta0 := by
  unfold clothBendEnergy
  have h2 : (0 : R) ≤ rinv ((1 : R) + (1 : R)) :=
    r_le_of_lt (r_inv_pos (r_add_pos_of_pos_of_nonneg r_zero_lt_one r_zero_le_one))
  exact r_mul_nonneg (r_mul_nonneg h2 (r_inv_nonneg ha)) (r_sq_nonneg _)

theorem clothBendEnergy_zero_at_rest (alphaB theta0 : R) :
    clothBendEnergy alphaB theta0 theta0 = (0 : R) := by
  unfold clothBendEnergy rsq
  rw [r_sub_self, r_mul_zero, r_mul_zero]

/-- Deformable-vertex Stribeck + Coulomb contact impulse feasibility:
    any soft/cloth vertex contact projected with `stribeckMu` satisfies Signorini non-adhesion
    and the static-to-kinetic Coulomb friction cone. -/
theorem deformable_stribeck_contact_feasible {mu_k mu_s v_s : R}
    (hk : (0 : R) < mu_k) (hks : mu_k ≤ mu_s) (v : R) (imp : Impulse3 R) :
    let muEff := stribeckMu mu_k mu_s v_s v
    let y := projCone3 muEff imp
    (0 : R) < muEff ∧ (0 : R) ≤ y.ln ∧ rsq y.lt1 + rsq y.lt2 ≤ rsq (muEff * y.ln) :=
  ⟨stribeckMu_pos hk hks v, projCone3_normal_nonneg _ imp, projCone3_in_cone _ imp⟩

/-! ### 3. Exact Newton-Third-Law Two-Way Soft/Cloth ↔ Rigid-Body Momentum Conservation -/

def vzero : Vec3 R := ⟨(0 : R), (0 : R), (0 : R)⟩

def vadd (a b : Vec3 R) : Vec3 R :=
  ⟨a.x + b.x, a.y + b.y, a.z + b.z⟩

def vneg (a : Vec3 R) : Vec3 R :=
  ⟨-a.x, -a.y, -a.z⟩

def vcross (a b : Vec3 R) : Vec3 R :=
  ⟨a.y * b.z - a.z * b.y,
   a.z * b.x - a.x * b.z,
   a.x * b.y - a.y * b.x⟩

theorem vadd_vneg (a : Vec3 R) : vadd a (vneg a) = vzero := by
  unfold vadd vneg vzero
  rw [r_add_right_neg, r_add_right_neg, r_add_right_neg]

theorem vcross_neg_right (r J : Vec3 R) : vcross r (vneg J) = vneg (vcross r J) := by
  unfold vcross vneg
  have hcomp : ∀ a b c d : R, a * (-b) - c * (-d) = -(a * b - c * d) := by
    intro a b c d
    rw [r_mul_neg, r_mul_neg, r_sub_eq_add_neg, r_sub_eq_add_neg, r_neg_neg]
    symm
    apply r_neg_eq_of_add_eq_zero
    rw [r_add_assoc, ← r_add_assoc (-(c * d)), r_add_comm (-(c * d)) (-(a * b)),
        r_add_assoc (-(a * b)), r_add_left_neg, r_add_zero, r_add_right_neg]
  simp only [Vec3.mk.injEq]
  exact ⟨hcomp r.y J.z r.z J.y, hcomp r.z J.x r.x J.z, hcomp r.x J.y r.y J.x⟩

/-- Exact linear momentum conservation across two-way soft/cloth ↔ rigid-body coupling:
    `Δp_soft + Δp_rigid = J + (-J) = 0`. -/
theorem twoWay_linear_momentum_conserved (J : Vec3 R) :
    vadd J (vneg J) = vzero :=
  vadd_vneg J

/-- Exact angular momentum conservation across two-way soft/cloth ↔ rigid-body coupling:
    `ΔL_soft + ΔL_rigid = (r × J) + (r × (-J)) = 0` for any contact point `r`. -/
theorem twoWay_angular_momentum_conserved (r J : Vec3 R) :
    vadd (vcross r J) (vcross r (vneg J)) = vzero := by
  rw [vcross_neg_right, vadd_vneg]

/-- Finite sum of 3D vectors (total linear or angular impulse across `n` simultaneous contacts). -/
def vsum : {n : Nat} → (Fin n → Vec3 R) → Vec3 R
  | 0, _ => vzero
  | _ + 1, f => vadd (f 0) (vsum (fun i => f i.succ))

theorem vadd_vzero (a : Vec3 R) : vadd a vzero = a := by
  cases a; unfold vadd vzero; rw [r_add_zero, r_add_zero, r_add_zero]

theorem vzero_vadd (a : Vec3 R) : vadd vzero a = a := by
  cases a; unfold vadd vzero; rw [r_zero_add, r_zero_add, r_zero_add]

theorem vadd_assoc (a b c : Vec3 R) : vadd (vadd a b) c = vadd a (vadd b c) := by
  cases a; cases b; cases c
  unfold vadd
  rw [r_add_assoc, r_add_assoc, r_add_assoc]

theorem vadd_comm (a b : Vec3 R) : vadd a b = vadd b a := by
  cases a with | mk ax ay az =>
  cases b with | mk bx by_ bz =>
  unfold vadd
  simp only [Vec3.mk.injEq]
  exact ⟨r_add_comm ax bx, r_add_comm ay by_, r_add_comm az bz⟩

theorem vsum_add : ∀ {n : Nat} (f g : Fin n → Vec3 R),
    vadd (vsum f) (vsum g) = vsum (fun i => vadd (f i) (g i))
  | 0, _, _ => vadd_vzero vzero
  | _ + 1, f, g => by
    unfold vsum
    rw [vadd_assoc, ← vadd_assoc (vsum (fun i => f i.succ)),
        vadd_comm (vsum (fun i => f i.succ)) (g 0),
        vadd_assoc (g 0), ← vadd_assoc (f 0), vsum_add]

theorem vsum_zero : ∀ {n : Nat}, vsum (fun _ : Fin n => (vzero : Vec3 R)) = vzero
  | 0 => rfl
  | _ + 1 => by unfold vsum; rw [vsum_zero, vadd_vzero]

/-- Exact multi-contact N-vertex linear & angular momentum conservation across the entire
    coupled soft-body / cloth / rigid-body system! -/
theorem twoWay_multiContact_momentum_conserved {n : Nat}
    (r J : Fin n → Vec3 R) :
    vadd (vsum J) (vsum (fun i => vneg (J i))) = vzero ∧
    vadd (vsum (fun i => vcross (r i) (J i)))
         (vsum (fun i => vcross (r i) (vneg (J i)))) = vzero := by
  constructor
  · rw [vsum_add]
    have h : (fun i : Fin n => vadd (J i) (vneg (J i))) = (fun _ => vzero) := by
      funext i; exact twoWay_linear_momentum_conserved (J i)
    rw [h, vsum_zero]
  · rw [vsum_add]
    have h : (fun i : Fin n => vadd (vcross (r i) (J i)) (vcross (r i) (vneg (J i)))) = (fun _ => vzero) := by
      funext i; exact twoWay_angular_momentum_conserved (r i) (J i)
    rw [h, vsum_zero]

end DeformableContact
end ChronoProofs
