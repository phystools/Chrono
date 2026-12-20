/-!
# ChronoProofs.Algebra — Self-Contained Ordered Real Field Axiomatization

Zero external package dependencies (compiles in < 2s with pure Lean 4 `Init`).
Provides an abstract real number typeclass `ChronoReal` capturing the exact
ordered-field + square-root algebra used by Chrono v2.0's contact, friction,
viscoelastic, aerodynamic, and electromechanical GPU kernels.
-/

namespace ChronoProofs

class ChronoReal (R : Type) where
  zero : R
  one  : R
  add  : R → R → R
  neg  : R → R
  mul  : R → R → R
  inv  : R → R
  sqrt : R → R
  le   : R → R → Prop
  lt   : R → R → Prop
  -- Commutative ring axioms
  add_assoc : ∀ a b c : R, add (add a b) c = add a (add b c)
  add_comm  : ∀ a b : R, add a b = add b a
  zero_add  : ∀ a : R, add zero a = a
  add_left_neg : ∀ a : R, add (neg a) a = zero
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  mul_comm  : ∀ a b : R, mul a b = mul b a
  one_mul   : ∀ a : R, mul one a = a
  left_distrib : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)
  -- Field inverse
  zero_ne_one : zero ≠ one
  mul_inv_cancel : ∀ {a : R}, a ≠ zero → mul a (inv a) = one
  inv_zero : inv zero = zero
  -- Total linear order axioms
  le_refl  : ∀ a : R, le a a
  le_trans : ∀ {a b c : R}, le a b → le b c → le a c
  le_antisymm : ∀ {a b : R}, le a b → le b a → a = b
  le_total : ∀ a b : R, le a b ∨ le b a
  lt_iff_le_not_le : ∀ a b : R, lt a b ↔ (le a b ∧ ¬ le b a)
  -- Ordered ring axioms
  add_le_add_left : ∀ {a b : R}, le a b → ∀ c : R, le (add c a) (add c b)
  mul_nonneg : ∀ {a b : R}, le zero a → le zero b → le zero (mul a b)
  -- Square root axioms (for x ≥ 0)
  sqrt_nonneg : ∀ x : R, le zero (sqrt x)
  mul_self_sqrt : ∀ {x : R}, le zero x → mul (sqrt x) (sqrt x) = x
  sqrt_le_sqrt : ∀ {x y : R}, le x y → le (sqrt x) (sqrt y)
  -- Decidable order for executable max/min/clamp definitions
  decLe : DecidableRel le
  decLt : DecidableRel lt
  decEq : DecidableEq R

section Derived
variable {R : Type} [ChronoReal R]

instance : Zero R := ⟨ChronoReal.zero⟩
instance : One R := ⟨ChronoReal.one⟩
instance : Add R := ⟨ChronoReal.add⟩
instance : Neg R := ⟨ChronoReal.neg⟩
instance : Sub R := ⟨fun a b => ChronoReal.add a (ChronoReal.neg b)⟩
instance : Mul R := ⟨ChronoReal.mul⟩
instance : Div R := ⟨fun a b => ChronoReal.mul a (ChronoReal.inv b)⟩
instance : LE R := ⟨ChronoReal.le⟩
instance : LT R := ⟨ChronoReal.lt⟩
instance : DecidableRel (fun a b : R => a ≤ b) := ChronoReal.decLe
instance : DecidableRel (fun a b : R => a < b) := ChronoReal.decLt
instance : DecidableEq R := ChronoReal.decEq

def rsqrt (x : R) : R := ChronoReal.sqrt x
def rinv (x : R) : R := ChronoReal.inv x
def rmax (a b : R) : R := if a ≤ b then b else a
def rmin (a b : R) : R := if a ≤ b then a else b
def rclamp (x lo hi : R) : R := rmin hi (rmax lo x)
def rsq (x : R) : R := x * x

-- Syntactic notation bridges so `rw` matches `*`, `+`, `<`, `≤`, `rinv`, `rsqrt` directly
theorem r_zero_ne_one : (0 : R) ≠ (1 : R) := ChronoReal.zero_ne_one
theorem r_mul_inv_cancel {a : R} (ha : a ≠ 0) : a * rinv a = 1 := ChronoReal.mul_inv_cancel ha
theorem r_inv_zero : rinv (0 : R) = 0 := ChronoReal.inv_zero
theorem r_lt_iff (a b : R) : a < b ↔ (a ≤ b ∧ ¬ b ≤ a) := ChronoReal.lt_iff_le_not_le a b
theorem r_sqrt_nonneg (x : R) : (0 : R) ≤ rsqrt x := ChronoReal.sqrt_nonneg x
theorem r_mul_self_sqrt {x : R} (hx : (0 : R) ≤ x) : rsqrt x * rsqrt x = x := ChronoReal.mul_self_sqrt hx
theorem r_sq_sqrt {x : R} (hx : (0 : R) ≤ x) : rsq (rsqrt x) = x := ChronoReal.mul_self_sqrt hx
theorem r_div_eq_mul_inv (a b : R) : a / b = a * rinv b := rfl

theorem r_add_zero (a : R) : a + 0 = a := by
  change ChronoReal.add a ChronoReal.zero = a
  rw [ChronoReal.add_comm, ChronoReal.zero_add]

theorem r_zero_add (a : R) : (0 : R) + a = a := ChronoReal.zero_add a
theorem r_add_comm (a b : R) : a + b = b + a := ChronoReal.add_comm a b
theorem r_add_assoc (a b c : R) : (a + b) + c = a + (b + c) := ChronoReal.add_assoc a b c
theorem r_add_left_neg (a : R) : -a + a = 0 := ChronoReal.add_left_neg a
theorem r_add_right_neg (a : R) : a + -a = 0 := by rw [r_add_comm, r_add_left_neg]
theorem r_sub_eq_add_neg (a b : R) : a - b = a + -b := rfl
theorem r_sub_self (a : R) : a - a = 0 := r_add_right_neg a

theorem r_mul_comm (a b : R) : a * b = b * a := ChronoReal.mul_comm a b
theorem r_mul_assoc (a b c : R) : (a * b) * c = a * (b * c) := ChronoReal.mul_assoc a b c
theorem r_one_mul (a : R) : (1 : R) * a = a := ChronoReal.one_mul a
theorem r_mul_one (a : R) : a * 1 = a := by rw [r_mul_comm, r_one_mul]
theorem r_left_distrib (a b c : R) : a * (b + c) = a * b + a * c := ChronoReal.left_distrib a b c
theorem r_right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [r_mul_comm, r_left_distrib, r_mul_comm c a, r_mul_comm c b]

theorem r_add_left_cancel {a b c : R} (h : a + b = a + c) : b = c := by
  have h1 : -a + (a + b) = -a + (a + c) := congrArg (fun x => -a + x) h
  rw [← r_add_assoc, ← r_add_assoc, r_add_left_neg, r_zero_add, r_zero_add] at h1
  exact h1

theorem r_mul_zero (a : R) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = a * 0 + 0 := by
    rw [← r_left_distrib, r_add_zero, r_add_zero]
  exact r_add_left_cancel h

theorem r_zero_mul (a : R) : (0 : R) * a = 0 := by rw [r_mul_comm, r_mul_zero]

theorem r_neg_eq_of_add_eq_zero {a b : R} (h : a + b = 0) : -a = b := by
  have h1 : a + -a = a + b := by rw [r_add_right_neg, h]
  exact r_add_left_cancel h1

theorem r_neg_zero : -(0 : R) = 0 := r_neg_eq_of_add_eq_zero (r_add_zero 0)
theorem r_neg_neg (a : R) : -(-a) = a := r_neg_eq_of_add_eq_zero (r_add_left_neg a)

theorem r_mul_neg (a b : R) : a * (-b) = -(a * b) := by
  symm
  apply r_neg_eq_of_add_eq_zero
  rw [← r_left_distrib, r_add_right_neg, r_mul_zero]

theorem r_neg_mul (a b : R) : (-a) * b = -(a * b) := by
  rw [r_mul_comm, r_mul_neg, r_mul_comm]

theorem r_neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [r_neg_mul, r_mul_neg, r_neg_neg]

theorem r_le_refl (a : R) : a ≤ a := ChronoReal.le_refl a
theorem r_le_trans {a b c : R} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := ChronoReal.le_trans h1 h2
theorem r_le_antisymm {a b : R} (h1 : a ≤ b) (h2 : b ≤ a) : a = b := ChronoReal.le_antisymm h1 h2
theorem r_le_total (a b : R) : a ≤ b ∨ b ≤ a := ChronoReal.le_total a b

theorem r_le_of_lt {a b : R} (h : a < b) : a ≤ b := ((r_lt_iff a b).mp h).1

theorem r_ne_of_lt {a b : R} (h : a < b) : a ≠ b := by
  intro heq; subst heq; exact ((r_lt_iff a a).mp h).2 (r_le_refl a)

theorem r_ne_of_gt {a b : R} (h : a < b) : b ≠ a := (r_ne_of_lt h).symm

theorem r_not_le_of_lt {a b : R} (h : a < b) : ¬ (b ≤ a) := ((r_lt_iff a b).mp h).2

theorem r_lt_of_le_of_ne {a b : R} (h1 : a ≤ b) (h2 : a ≠ b) : a < b := by
  rw [r_lt_iff]
  refine ⟨h1, ?_⟩
  intro hba
  exact h2 (r_le_antisymm h1 hba)

theorem r_lt_of_not_le {a b : R} (h : ¬ (a ≤ b)) : b < a := by
  rw [r_lt_iff]
  cases r_le_total a b with
  | inl hab => exact absurd hab h
  | inr hba => exact ⟨hba, h⟩

theorem r_add_le_add_left {a b : R} (h : a ≤ b) (c : R) : c + a ≤ c + b :=
  ChronoReal.add_le_add_left h c

theorem r_add_le_add_right {a b : R} (h : a ≤ b) (c : R) : a + c ≤ b + c := by
  rw [r_add_comm a c, r_add_comm b c]
  exact r_add_le_add_left h c

theorem r_add_le_add {a b c d : R} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  r_le_trans (r_add_le_add_right h1 c) (r_add_le_add_left h2 b)

theorem r_add_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a + b := by
  have h := r_add_le_add ha hb
  rw [r_add_zero] at h
  exact h

theorem r_neg_le_neg {a b : R} (h : a ≤ b) : -b ≤ -a := by
  have h1 := r_add_le_add_left h (-a + -b)
  have lhs : (-a + -b) + a = -b := by
    rw [r_add_comm (-a) (-b), r_add_assoc, r_add_left_neg, r_add_zero]
  have rhs : (-a + -b) + b = -a := by
    rw [r_add_assoc, r_add_left_neg, r_add_zero]
  rw [lhs, rhs] at h1
  exact h1

theorem r_neg_nonneg_of_nonpos {a : R} (h : a ≤ 0) : (0 : R) ≤ -a := by
  have h1 := r_neg_le_neg h
  rw [r_neg_zero] at h1
  exact h1

theorem r_neg_nonpos_of_nonneg {a : R} (h : (0 : R) ≤ a) : -a ≤ 0 := by
  have h1 := r_neg_le_neg h
  rw [r_neg_zero] at h1
  exact h1

theorem r_sub_nonneg {a b : R} (h : b ≤ a) : (0 : R) ≤ a - b := by
  have h1 := r_add_le_add_right h (-b)
  rw [r_add_right_neg] at h1
  exact h1

theorem r_le_of_sub_nonneg {a b : R} (h : (0 : R) ≤ a - b) : b ≤ a := by
  have h1 := r_add_le_add_right h b
  rw [r_zero_add, r_sub_eq_add_neg, r_add_assoc, r_add_left_neg, r_add_zero] at h1
  exact h1

theorem r_mul_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a * b :=
  ChronoReal.mul_nonneg ha hb

theorem r_sq_nonneg (a : R) : (0 : R) ≤ rsq a := by
  unfold rsq
  cases r_le_total (0 : R) a with
  | inl h => exact r_mul_nonneg h h
  | inr h =>
    have hn : (0 : R) ≤ -a := r_neg_nonneg_of_nonpos h
    have h2 : (0 : R) ≤ (-a) * (-a) := r_mul_nonneg hn hn
    rw [r_neg_mul_neg] at h2
    exact h2

theorem r_zero_le_one : (0 : R) ≤ (1 : R) := by
  have h := r_sq_nonneg (1 : R)
  unfold rsq at h
  rw [r_one_mul] at h
  exact h

theorem r_zero_lt_one : (0 : R) < (1 : R) :=
  r_lt_of_le_of_ne r_zero_le_one r_zero_ne_one

theorem r_mul_le_mul_of_nonneg_left {a b c : R} (hab : a ≤ b) (hc : (0 : R) ≤ c) :
    c * a ≤ c * b := by
  apply r_le_of_sub_nonneg
  have h : c * b - c * a = c * (b - a) := by
    rw [r_sub_eq_add_neg, r_sub_eq_add_neg, r_left_distrib, r_mul_neg]
  rw [h]
  exact r_mul_nonneg hc (r_sub_nonneg hab)

theorem r_mul_le_mul_of_nonneg_right {a b c : R} (hab : a ≤ b) (hc : (0 : R) ≤ c) :
    a * c ≤ b * c := by
  rw [r_mul_comm a c, r_mul_comm b c]
  exact r_mul_le_mul_of_nonneg_left hab hc

theorem r_mul_pos {a b : R} (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a * b := by
  apply r_lt_of_le_of_ne (r_mul_nonneg (r_le_of_lt ha) (r_le_of_lt hb))
  intro h0
  have h1 : (a * b) * (rinv b * rinv a) = 1 := by
    rw [r_mul_assoc, ← r_mul_assoc b (rinv b) (rinv a),
        r_mul_inv_cancel (r_ne_of_gt hb), r_one_mul, r_mul_inv_cancel (r_ne_of_gt ha)]
  rw [← h0, r_zero_mul] at h1
  exact r_zero_ne_one h1

theorem r_inv_pos {a : R} (ha : (0 : R) < a) : (0 : R) < rinv a := by
  apply r_lt_of_not_le
  intro hle
  have h1 : (0 : R) ≤ -rinv a := r_neg_nonneg_of_nonpos hle
  have h2 : (0 : R) ≤ a * (-rinv a) := r_mul_nonneg (r_le_of_lt ha) h1
  rw [r_mul_neg, r_mul_inv_cancel (r_ne_of_gt ha)] at h2
  have h3 := r_add_le_add_left h2 (1 : R)
  rw [r_add_zero, r_add_right_neg] at h3
  exact r_not_le_of_lt r_zero_lt_one h3

theorem r_inv_nonneg {a : R} (ha : (0 : R) ≤ a) : (0 : R) ≤ rinv a := by
  by_cases h0 : a = 0
  · subst h0; rw [r_inv_zero]; exact r_le_refl 0
  · exact r_le_of_lt (r_inv_pos (r_lt_of_le_of_ne ha (Ne.symm h0)))

theorem r_div_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a / b :=
  r_mul_nonneg ha (r_inv_nonneg hb)

theorem r_div_pos {a b : R} (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a / b :=
  r_mul_pos ha (r_inv_pos hb)

theorem r_div_mul_cancel {a b : R} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [r_div_eq_mul_inv, r_mul_assoc, r_mul_comm (rinv b) b, r_mul_inv_cancel hb, r_mul_one]

theorem r_mul_div_cancel {a b : R} (hb : b ≠ 0) : (a * b) / b = a := by
  rw [r_div_eq_mul_inv, r_mul_assoc, r_mul_inv_cancel hb, r_mul_one]

theorem r_div_self {a : R} (ha : a ≠ 0) : a / a = 1 := r_mul_inv_cancel ha

theorem r_zero_div (a : R) : (0 : R) / a = 0 := r_zero_mul (rinv a)

theorem r_div_le_div_of_nonneg_right {a b c : R} (hab : a ≤ b) (hc : (0 : R) ≤ c) :
    a / c ≤ b / c :=
  r_mul_le_mul_of_nonneg_right hab (r_inv_nonneg hc)

theorem r_inv_le_inv_of_pos {a b : R} (ha : (0 : R) < a) (hab : a ≤ b) :
    rinv b ≤ rinv a := by
  have hb : (0 : R) < b := r_lt_of_le_of_ne (r_le_trans (r_le_of_lt ha) hab) (by
    intro h0; subst h0; exact r_not_le_of_lt ha hab)
  have h1 := r_mul_le_mul_of_nonneg_left hab (r_le_of_lt (r_inv_pos hb))
  have h2 := r_mul_le_mul_of_nonneg_right h1 (r_le_of_lt (r_inv_pos ha))
  have lhs : (rinv b * a) * rinv a = rinv b := by
    rw [r_mul_assoc, r_mul_inv_cancel (r_ne_of_gt ha), r_mul_one]
  have rhs : (rinv b * b) * rinv a = rinv a := by
    rw [r_mul_comm (rinv b) b, r_mul_inv_cancel (r_ne_of_gt hb), r_one_mul]
  rw [lhs, rhs] at h2
  exact h2

theorem r_rmax_le_iff {a b c : R} : rmax a b ≤ c ↔ a ≤ c ∧ b ≤ c := by
  unfold rmax
  split
  · rename_i h
    constructor
    · intro hbc; exact ⟨r_le_trans h hbc, hbc⟩
    · intro ⟨_, hbc⟩; exact hbc
  · rename_i h
    have hba : b ≤ a := r_le_of_lt (r_lt_of_not_le h)
    constructor
    · intro hac; exact ⟨hac, r_le_trans hba hac⟩
    · intro ⟨hac, _⟩; exact hac

theorem r_le_rmax_left (a b : R) : a ≤ rmax a b := by
  unfold rmax; split
  · assumption
  · exact r_le_refl a

theorem r_le_rmax_right (a b : R) : b ≤ rmax a b := by
  unfold rmax; split
  · exact r_le_refl b
  · rename_i h; exact r_le_of_lt (r_lt_of_not_le h)

theorem r_rmin_le_left (a b : R) : rmin a b ≤ a := by
  unfold rmin; split
  · exact r_le_refl a
  · rename_i h; exact r_le_of_lt (r_lt_of_not_le h)

theorem r_rmin_le_right (a b : R) : rmin a b ≤ b := by
  unfold rmin; split
  · assumption
  · exact r_le_refl b

theorem r_le_rmin {a b c : R} (h1 : c ≤ a) (h2 : c ≤ b) : c ≤ rmin a b := by
  unfold rmin; split
  · exact h1
  · exact h2

theorem r_clamp_le_hi (x lo hi : R) : rclamp x lo hi ≤ hi :=
  r_rmin_le_left hi (rmax lo x)

theorem r_lo_le_clamp {x lo hi : R} (h : lo ≤ hi) : lo ≤ rclamp x lo hi :=
  r_le_rmin h (r_le_rmax_left lo x)

theorem r_sq_mul (a b : R) : rsq (a * b) = rsq a * rsq b := by
  unfold rsq
  rw [r_mul_assoc, ← r_mul_assoc b a b, r_mul_comm b a, r_mul_assoc a b b, ← r_mul_assoc]

theorem r_sq_div {a b : R} : rsq (a / b) = rsq a / rsq b := by
  unfold rsq
  rw [r_div_eq_mul_inv, r_div_eq_mul_inv]
  by_cases hb : b = 0
  · subst hb
    rw [r_zero_mul, r_inv_zero, r_mul_zero, r_mul_zero, r_mul_zero]
  · have hbb : b * b ≠ 0 := by
      intro h0
      have h1 : (b * b) * (rinv b * rinv b) = 1 := by
        rw [r_mul_assoc, ← r_mul_assoc b (rinv b) (rinv b),
            r_mul_inv_cancel hb, r_one_mul, r_mul_inv_cancel hb]
      rw [h0, r_zero_mul] at h1
      exact r_zero_ne_one h1
    have hinv : rinv b * rinv b = rinv (b * b) := by
      have hprod : (b * b) * (rinv b * rinv b) = 1 := by
        rw [r_mul_assoc, ← r_mul_assoc b (rinv b) (rinv b),
            r_mul_inv_cancel hb, r_one_mul, r_mul_inv_cancel hb]
      have h2 := congrArg (fun x => rinv (b * b) * x) hprod
      rw [← r_mul_assoc, r_mul_comm (rinv (b * b)) (b * b),
          r_mul_inv_cancel hbb, r_one_mul, r_mul_one] at h2
      exact h2
    rw [r_mul_assoc, ← r_mul_assoc (rinv b) a (rinv b),
        r_mul_comm (rinv b) a, r_mul_assoc, ← r_mul_assoc a a, hinv]

theorem r_add_pos_of_pos_of_nonneg {a b : R} (ha : (0 : R) < a) (hb : (0 : R) ≤ b) : (0 : R) < a + b := by
  have hle : a ≤ a + b := by
    have h := r_add_le_add_left hb a
    rw [r_add_zero] at h
    exact h
  apply r_lt_of_le_of_ne (r_le_trans (r_le_of_lt ha) hle)
  intro h0
  rw [← h0] at hle
  exact r_not_le_of_lt ha hle

theorem r_pos_of_sq_pos {a : R} (ha : (0 : R) ≤ a) (hsq : (0 : R) < rsq a) : (0 : R) < a := by
  apply r_lt_of_le_of_ne ha
  intro h0
  subst h0
  unfold rsq at hsq
  rw [r_zero_mul] at hsq
  exact r_ne_of_lt hsq rfl

theorem r_sqrt_pos {x : R} (hx : (0 : R) < x) : (0 : R) < rsqrt x := by
  apply r_pos_of_sq_pos (r_sqrt_nonneg x)
  unfold rsq
  rw [r_mul_self_sqrt (r_le_of_lt hx)]
  exact hx

end Derived
end ChronoProofs
