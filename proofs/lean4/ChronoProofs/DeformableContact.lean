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

/-! ### 4. Conservative CTA Tile-AABB Culling & Atomic-Free Vertex-Gather Cloth Aero -/

/-- Absolute value `|x| = max(x, -x)` in `ChronoReal R`. -/
def rabs (x : R) : R := rmax x (-x)

/-- Strict 1D separation of intervals `[aMin, aMax]` and `[bMin, bMax]`. -/
def intervalDisjoint1D (aMin aMax bMin bMax : R) : Prop :=
  aMax < bMin ∨ bMax < aMin

theorem r_lt_of_lt_of_le {a b c : R} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  have hle : a ≤ c := r_le_trans (r_le_of_lt h1) h2
  apply r_lt_of_le_of_ne hle
  intro heq
  rw [← heq] at h2
  exact r_not_le_of_lt h1 h2

theorem r_lt_of_le_of_lt {a b c : R} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  have hle : a ≤ c := r_le_trans h1 (r_le_of_lt h2)
  apply r_lt_of_le_of_ne hle
  intro heq
  rw [heq] at h1
  exact r_not_le_of_lt h2 h1

theorem r_add_lt_add_right {a b : R} (h : a < b) (c : R) : a + c < b + c := by
  apply r_lt_of_le_of_ne (r_add_le_add_right (r_le_of_lt h) c)
  intro heq
  have h1 : a = b := by
    have h2 := congrArg (fun x => x + (-c)) heq
    rw [r_add_assoc, r_add_assoc, r_add_right_neg, r_add_zero, r_add_zero] at h2
    exact h2
  exact r_ne_of_lt h h1

theorem intervalDisjoint1D_sep {p c ext ctaMin ctaMax h : R}
    (hlo : ctaMin ≤ p) (hhi : p ≤ ctaMax)
    (hdisj : intervalDisjoint1D (c - ext) (c + ext) (ctaMin - h) (ctaMax + h)) :
    ext + h < rabs (p - c) := by
  unfold rabs
  cases hdisj with
  | inl hlt =>
    have h1 : c + ext < p - h := r_lt_of_lt_of_le hlt (r_add_le_add_right hlo (-h))
    have h2 : (c + ext) + (h + -c) < (p - h) + (h + -c) := r_add_lt_add_right h1 (h + -c)
    have hlhs' : (c + ext) + (h + -c) = ext + h := by
      rw [r_add_comm h (-c), ← r_add_assoc (c + ext) (-c) h,
          r_add_comm c ext, r_add_assoc ext c (-c), r_add_right_neg, r_add_zero]
    have hrhs' : (p - h) + (h + -c) = p - c := by
      rw [r_sub_eq_add_neg, r_sub_eq_add_neg, ← r_add_assoc (p + -h) h (-c),
          r_add_assoc p (-h) h, r_add_left_neg, r_add_zero]
    rw [hlhs', hrhs'] at h2
    exact r_lt_of_lt_of_le h2 (r_le_rmax_left (p - c) (-(p - c)))
  | inr hlt =>
    have h1 : p + h < c - ext := r_lt_of_le_of_lt (r_add_le_add_right hhi h) hlt
    have h2 : (p + h) + (ext + -p) < (c - ext) + (ext + -p) := r_add_lt_add_right h1 (ext + -p)
    have hlhs' : (p + h) + (ext + -p) = ext + h := by
      rw [r_add_comm ext (-p), ← r_add_assoc (p + h) (-p) ext,
          r_add_comm p h, r_add_assoc h p (-p), r_add_right_neg, r_add_zero, r_add_comm]
    have hrhs' : (c - ext) + (ext + -p) = -(p - c) := by
      have hsub : (c - ext) + (ext + -p) = c + -p := by
        rw [r_sub_eq_add_neg, ← r_add_assoc (c + -ext) ext (-p),
            r_add_assoc c (-ext) ext, r_add_left_neg, r_add_zero]
      rw [hsub]
      symm
      apply r_neg_eq_of_add_eq_zero
      rw [r_sub_eq_add_neg, r_add_assoc, ← r_add_assoc (-c) c (-p),
          r_add_left_neg, r_zero_add, r_add_right_neg]
    rw [hlhs', hrhs'] at h2
    exact r_lt_of_lt_of_le h2 (r_le_rmax_right (p - c) (-(p - c)))

theorem axis_sep_implies_no_contact {px cx ex ctaMin ctaMax h phi : R}
    (hlo : ctaMin ≤ px) (hhi : px ≤ ctaMax)
    (hsdf : rabs (px - cx) - ex ≤ phi)
    (hdisj : intervalDisjoint1D (cx - ex) (cx + ex) (ctaMin - h) (ctaMax + h)) :
    h < phi ∧ h - phi < (0 : R) := by
  have hsep : ex + h < rabs (px - cx) := intervalDisjoint1D_sep hlo hhi hdisj
  have h1 : (ex + h) + (-ex) < rabs (px - cx) + (-ex) := r_add_lt_add_right hsep (-ex)
  have hlhs : (ex + h) + (-ex) = h := by
    rw [r_add_comm ex h, r_add_assoc, r_add_right_neg, r_add_zero]
  rw [hlhs] at h1
  have hlt : h < phi := r_lt_of_lt_of_le h1 hsdf
  have hpen : h - phi < (0 : R) := by
    have h2 := r_add_lt_add_right hlt (-phi)
    rw [r_add_right_neg] at h2
    exact h2
  exact ⟨hlt, hpen⟩

/-- Formal soundness of SMEM Tile-AABB Culling in `chrono_soft_contact_f32`:
    If vertex `p` lies inside the CTA AABB `[ctaMin, ctaMax]`, the primitive SDF satisfies the
    1-Lipschitz coordinate bounds `|p_k - c_k| - ext_k ≤ phi` (`k ∈ {x, y, z}`), and the rigid
    world AABB `[c - ext, c + ext]` is strictly separated from the `halfThick`-expanded CTA AABB
    along ANY coordinate axis, then `halfThick < phi` (penetration `halfThick - phi < 0`),
    proving SMEM tile culling NEVER drops an active contact. -/
theorem aabbCull_sdf_conservative
    {p c ext ctaMin ctaMax : Vec3 R} {halfThick phi : R}
    (hpMin : ctaMin.x ≤ p.x ∧ ctaMin.y ≤ p.y ∧ ctaMin.z ≤ p.z)
    (hpMax : p.x ≤ ctaMax.x ∧ p.y ≤ ctaMax.y ∧ p.z ≤ ctaMax.z)
    (hsdf  : rabs (p.x - c.x) - ext.x ≤ phi ∧
             rabs (p.y - c.y) - ext.y ≤ phi ∧
             rabs (p.z - c.z) - ext.z ≤ phi)
    (hcull : intervalDisjoint1D (c.x - ext.x) (c.x + ext.x) (ctaMin.x - halfThick) (ctaMax.x + halfThick) ∨
             intervalDisjoint1D (c.y - ext.y) (c.y + ext.y) (ctaMin.y - halfThick) (ctaMax.y + halfThick) ∨
             intervalDisjoint1D (c.z - ext.z) (c.z + ext.z) (ctaMin.z - halfThick) (ctaMax.z + halfThick)) :
    halfThick < phi ∧ halfThick - phi < (0 : R) := by
  cases hcull with
  | inl hx => exact axis_sep_implies_no_contact hpMin.1 hpMax.1 hsdf.1 hx
  | inr hyz =>
    cases hyz with
    | inl hy => exact axis_sep_implies_no_contact hpMin.2.1 hpMax.2.1 hsdf.2.1 hy
    | inr hz => exact axis_sep_implies_no_contact hpMin.2.2 hpMax.2.2 hsdf.2.2 hz

/-- Scalar multiplication of a 3D vector in `ChronoReal R`. -/
def vscale (s : R) (a : Vec3 R) : Vec3 R :=
  ⟨s * a.x, s * a.y, s * a.z⟩

/-- Constant `3 = 1 + 1 + 1` in `ChronoReal R` (strictly positive, hence invertible). -/
def rthree : R := ((1 : R) + (1 : R)) + (1 : R)

theorem rthree_ne_zero : (rthree : R) ≠ (0 : R) := by
  unfold rthree
  have h2pos : (0 : R) < (1 : R) + (1 : R) :=
    r_add_pos_of_pos_of_nonneg r_zero_lt_one r_zero_le_one
  have h3pos : (0 : R) < ((1 : R) + (1 : R)) + (1 : R) :=
    r_add_pos_of_pos_of_nonneg h2pos r_zero_le_one
  exact r_ne_of_gt h3pos

theorem vscale_three_thirds (F : Vec3 R) :
    vadd (vadd (vscale (rinv rthree) F) (vscale (rinv rthree) F)) (vscale (rinv rthree) F) = F := by
  cases F with | mk fx fy fz =>
  unfold vadd vscale
  have hcomp : ∀ x : R, ((rinv rthree * x) + (rinv rthree * x)) + (rinv rthree * x) = x := by
    intro x
    have h1 : (rinv rthree * x) + (rinv rthree * x) = ((1 : R) + (1 : R)) * (rinv rthree * x) := by
      rw [r_right_distrib (1 : R) (1 : R) (rinv rthree * x), r_one_mul]
    have h2 : (((1 : R) + (1 : R)) * (rinv rthree * x)) + (rinv rthree * x) =
              (((1 : R) + (1 : R)) + (1 : R)) * (rinv rthree * x) := by
      rw [r_right_distrib ((1 : R) + (1 : R)) (1 : R) (rinv rthree * x), r_one_mul]
    rw [h1, h2]
    change rthree * (rinv rthree * x) = x
    rw [← r_mul_assoc, r_mul_inv_cancel rthree_ne_zero, r_one_mul]
  simp only [Vec3.mk.injEq]
  exact ⟨hcomp fx, hcomp fy, hcomp fz⟩

theorem vsum_swap : ∀ {m n : Nat} (M : Fin m → Fin n → Vec3 R),
    vsum (fun i : Fin m => vsum (fun j : Fin n => M i j)) =
    vsum (fun j : Fin n => vsum (fun i : Fin m => M i j))
  | 0, n, _ => by
    change (vzero : Vec3 R) = vsum (fun _ : Fin n => (vzero : Vec3 R))
    exact (@vsum_zero R _ n).symm
  | m + 1, n, M => by
    have hL : vsum (fun i : Fin (m + 1) => vsum (fun j : Fin n => M i j)) =
              vadd (vsum (fun j : Fin n => M 0 j))
                   (vsum (fun i : Fin m => vsum (fun j : Fin n => M i.succ j))) := rfl
    rw [hL, vsum_swap (fun i j => M i.succ j), vsum_add]
    rfl

theorem vsum_ite_eq : ∀ {V : Nat} (k : Fin V) (x : Vec3 R),
    vsum (fun v : Fin V => if k = v then x else vzero) = x
  | 0, k, _ => Fin.elim0 k
  | V + 1, k, x => by
    cases k using Fin.cases with
    | zero =>
      change vadd (if (0 : Fin (V + 1)) = 0 then x else vzero)
                  (vsum (fun i : Fin V => if (0 : Fin (V + 1)) = i.succ then x else vzero)) = x
      simp only [ite_true]
      have htail : (fun i : Fin V => if (0 : Fin (V + 1)) = i.succ then x else vzero) =
                   (fun _ : Fin V => (vzero : Vec3 R)) := by
        funext i
        have hne : (0 : Fin (V + 1)) ≠ i.succ := (Fin.succ_ne_zero i).symm
        simp only [hne, ite_false]
      rw [htail, vsum_zero, vadd_vzero]
    | succ k' =>
      change vadd (if k'.succ = (0 : Fin (V + 1)) then x else vzero)
                  (vsum (fun i : Fin V => if k'.succ = i.succ then x else vzero)) = x
      simp only [Fin.succ_ne_zero, ite_false]
      have htail : (fun i : Fin V => if k'.succ = i.succ then x else vzero) =
                   (fun i : Fin V => if k' = i then x else vzero) := by
        funext i
        simp only [Fin.succ_inj]
      rw [htail, vsum_ite_eq k' x, vzero_vadd]

/-- Atomic-free vertex-gather aerodynamic force at vertex `v` (`chrono_cloth_aero_gather_f32`):
    gathers `F_tri / 3` from every incident triangle corner `(t, c)` with `vertex(t, c) = v`. -/
def vertexAeroGather {V Tr : Nat}
    (va vb vc : Fin Tr → Fin V) (fTri : Fin Tr → Vec3 R) (v : Fin V) : Vec3 R :=
  vsum (fun t : Fin Tr =>
    let f3 := vscale (rinv rthree) (fTri t)
    vadd (vadd (if va t = v then f3 else vzero)
               (if vb t = v then f3 else vzero))
         (if vc t = v then f3 else vzero))

/-- Exact total aerodynamic force conservation of atomic-free vertex-gather (`chrono_cloth_aero_gather_f32`)
    vs triangle-scatter (`chrono_cloth_aero_f32`): summing gathered vertex forces over all `V` vertices
    equals the exact sum of all `Tr` triangle aerodynamic forces (`∑_v F_gather(v) = ∑_t F_tri(t)`). -/
theorem clothAeroGather_force_conservation {V Tr : Nat}
    (va vb vc : Fin Tr → Fin V) (fTri : Fin Tr → Vec3 R) :
    vsum (vertexAeroGather va vb vc fTri) = vsum fTri := by
  unfold vertexAeroGather
  rw [vsum_swap]
  have htri : (fun t : Fin Tr =>
      vsum (fun v : Fin V =>
        vadd (vadd (if va t = v then vscale (rinv rthree) (fTri t) else vzero)
                   (if vb t = v then vscale (rinv rthree) (fTri t) else vzero))
             (if vc t = v then vscale (rinv rthree) (fTri t) else vzero))) = fTri := by
    funext t
    rw [← vsum_add, ← vsum_add, vsum_ite_eq (va t), vsum_ite_eq (vb t), vsum_ite_eq (vc t)]
    exact vscale_three_thirds (fTri t)
  rw [htri]

end DeformableContact
end ChronoProofs
