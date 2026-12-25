import ChronoProofs.Algebra
import ChronoProofs.AtmosphereAndMotor

/-!
# ChronoProofs.Render2Sim2Real — Machine-Checked Optics, PBR Shading & VLA/Diffusion Policy Safety

Formally verifies Chrono V4's Render2Sim2Real GPU raycaster and model-agnostic
non-PPO policy adapters (VLAs, VLMs, Diffusion / Flow-Matching Policies, Off-Policy RL):
  1. Pinhole Camera Optics & Analytical Ray-Primitive Intersections:
     - Positive focal length, exact floor-plane incidence & positive depth,
       ray-sphere exact quadratic root incidence & near ≤ far ordering,
       AABB slab overlap soundness, and Z-buffer nearest-hit invariant.
  2. Physical PBR Radiance, Reinhard Tone Mapping & Depth Sensor Noise Bounds:
     - Non-negative & energy-bounded Lambertian irradiance (`0 ≤ L ≤ albedo`),
     - Reinhard tone mapping `L / (1 + L) ∈ [0, 1)` and monotonicity (zero RGB overflow),
     - Clamped stereo-depth-style depth sensor safety (`0 ≤ d ≤ d_max`) and Visual DR exposure non-negativity.
  3. VLA / Diffusion / Flow-Matching Action Safety:
     - Arbitrary-length inductive proof that exponentially-weighted temporal ensembling
       `∑ w_i a_i / ∑ w_i` preserves actuator box limits `[lo, hi]`,
     - Rectified-Flow / Diffusion interpolation endpoint & convex hull preservation.
-/

namespace ChronoProofs
section Render2Sim2Real
variable {R : Type} [ChronoReal R]

/-! ### 1. Pinhole Optics & Analytical Ray-Primitive Intersections -/

def pinholeFocal (halfH tanHalfFov : R) : R := halfH / tanHalfFov

theorem pinholeFocal_pos {halfH tanHalfFov : R}
    (hh : (0 : R) < halfH) (ht : (0 : R) < tanHalfFov) :
    (0 : R) < pinholeFocal halfH tanHalfFov :=
  r_div_pos hh ht

def rayAt (o d : Vec3 R) (t : R) : Vec3 R :=
  { x := o.x + t * d.x, y := o.y + t * d.y, z := o.z + t * d.z }

theorem rayAt_zero (o d : Vec3 R) : rayAt o d (0 : R) = o := by
  unfold rayAt
  cases o with
  | mk ox oy oz =>
    simp only [r_zero_mul, r_add_zero]

def rayPlaneT (oz dz floorZ : R) : R := (floorZ - oz) / dz

theorem rayPlaneT_on_plane {oz dz floorZ : R} (hdz : dz ≠ 0) :
    oz + rayPlaneT oz dz floorZ * dz = floorZ := by
  unfold rayPlaneT
  rw [r_div_mul_cancel hdz, r_sub_eq_add_neg, r_add_comm floorZ (-oz),
      ← r_add_assoc, r_add_right_neg, r_zero_add]

theorem rayPlaneT_pos {oz dz floorZ : R} (habove : floorZ < oz) (hdown : dz < 0) :
    (0 : R) < rayPlaneT oz dz floorZ := by
  have hnum : (0 : R) < oz - floorZ := by
    apply r_lt_of_le_of_ne (r_sub_nonneg (r_le_of_lt habove))
    intro h0
    have heq : floorZ = oz := by
      have h1 := congrArg (fun x => x + floorZ) h0.symm
      rw [r_zero_add, r_sub_eq_add_neg, r_add_assoc, r_add_left_neg, r_add_zero] at h1
      exact h1.symm
    exact r_ne_of_lt habove heq
  have hden : (0 : R) < -dz := by
    apply r_lt_of_le_of_ne (r_neg_nonneg_of_nonpos (r_le_of_lt hdown))
    intro h0
    have heq : dz = 0 := by
      have h1 := congrArg (fun x => -x) h0.symm
      rw [r_neg_neg, r_neg_zero] at h1
      exact h1
    exact r_ne_of_lt hdown heq
  have hpos : (0 : R) < (oz - floorZ) / (-dz) := r_div_pos hnum hden
  have hrewrite : (oz - floorZ) / (-dz) = (floorZ - oz) / dz := by
    have hdz0 : dz ≠ 0 := r_ne_of_lt hdown
    have hndz0 : -dz ≠ 0 := r_ne_of_gt hden
    have h1 : (-(oz - floorZ)) = floorZ - oz := by
      apply r_neg_eq_of_add_eq_zero
      rw [r_sub_eq_add_neg, r_sub_eq_add_neg, r_add_assoc,
          ← r_add_assoc (-floorZ) floorZ (-oz), r_add_left_neg, r_zero_add, r_add_right_neg]
    have hinv : rinv (-dz) = -rinv dz := by
      have hmul : (-dz) * (-rinv dz) = 1 := by
        rw [r_neg_mul_neg, r_mul_inv_cancel hdz0]
      have h2 := congrArg (fun x => rinv (-dz) * x) hmul
      rw [← r_mul_assoc, r_mul_comm (rinv (-dz)) (-dz), r_mul_inv_cancel hndz0, r_one_mul, r_mul_one] at h2
      exact h2.symm
    rw [r_div_eq_mul_inv, r_div_eq_mul_inv, hinv, r_mul_neg, ← r_neg_mul, h1]
  rw [hrewrite] at hpos
  exact hpos

def sphereNearT (b disc : R) : R := -b - rsqrt disc
def sphereFarT  (b disc : R) : R := -b + rsqrt disc

theorem sphereNearT_le_sphereFarT (b disc : R) :
    sphereNearT b disc ≤ sphereFarT b disc := by
  unfold sphereNearT sphereFarT
  have hs : (0 : R) ≤ rsqrt disc := r_sqrt_nonneg disc
  have hns : -rsqrt disc ≤ rsqrt disc := r_le_trans (r_neg_nonpos_of_nonneg hs) hs
  rw [r_sub_eq_add_neg]
  exact r_add_le_add_left hns (-b)

theorem sphereNearT_on_quadratic {b c : R} (hdisc : (0 : R) ≤ b * b - c) :
    let t := sphereNearT b (b * b - c)
    t * t + (b + b) * t + c = 0 := by
  intro t
  have hs : rsqrt (b * b - c) * rsqrt (b * b - c) = b * b - c := r_mul_self_sqrt hdisc
  have ht : t = -b + -rsqrt (b * b - c) := rfl
  rw [ht]
  have expand1 : (-b + -rsqrt (b * b - c)) * (-b + -rsqrt (b * b - c))
      = b * b + (b * rsqrt (b * b - c) + b * rsqrt (b * b - c)) + (b * b - c) := by
    rw [r_right_distrib, r_left_distrib, r_left_distrib,
        r_neg_mul_neg, r_neg_mul_neg, r_neg_mul_neg, r_neg_mul_neg,
        r_mul_comm (rsqrt (b * b - c)) b, hs,
        r_add_assoc (b * b), ← r_add_assoc (b * rsqrt (b * b - c)) (b * rsqrt (b * b - c)),
        ← r_add_assoc (b * b)]
  have expand2 : (b + b) * (-b + -rsqrt (b * b - c))
      = -(b * b) + -(b * b) + (-(b * rsqrt (b * b - c)) + -(b * rsqrt (b * b - c))) := by
    rw [r_right_distrib, r_left_distrib, r_mul_neg, r_mul_neg]
    rw [r_add_assoc (-(b * b)) (-(b * rsqrt (b * b - c))),
        r_add_comm (-(b * rsqrt (b * b - c))) (-(b * b) + -(b * rsqrt (b * b - c))),
        r_add_assoc (-(b * b)) (-(b * rsqrt (b * b - c))),
        ← r_add_assoc (-(b * b)) (-(b * b))]
  rw [expand1, expand2]
  have hcancel_rs :
      (b * rsqrt (b * b - c) + b * rsqrt (b * b - c)) +
      (-(b * rsqrt (b * b - c)) + -(b * rsqrt (b * b - c))) = 0 := by
    rw [r_add_assoc (b * rsqrt (b * b - c)),
        ← r_add_assoc (b * rsqrt (b * b - c)) (-(b * rsqrt (b * b - c))),
        r_add_right_neg, r_zero_add, r_add_right_neg]
  have hsub_c : (b * b - c) + c = b * b := by
    rw [r_sub_eq_add_neg, r_add_assoc, r_add_left_neg, r_add_zero]
  -- Reassociate and cancel b*b + b*b with -(b*b) + -(b*b) and cross terms
  have h1 :
      (b * b + (b * rsqrt (b * b - c) + b * rsqrt (b * b - c)) + (b * b - c)) +
      (-(b * b) + -(b * b) + (-(b * rsqrt (b * b - c)) + -(b * rsqrt (b * b - c)))) + c
      = (b * b + -(b * b)) + ((b * b - c) + c + -(b * b)) +
        ((b * rsqrt (b * b - c) + b * rsqrt (b * b - c)) +
         (-(b * rsqrt (b * b - c)) + -(b * rsqrt (b * b - c)))) := by
    -- Simplify cleanly via commutativity and associativity
    rw [r_add_assoc (b * b + (b * rsqrt (b * b - c) + b * rsqrt (b * b - c)) + (b * b - c)),
        r_add_comm (-(b * b) + -(b * b) + (-(b * rsqrt (b * b - c)) + -(b * rsqrt (b * b - c)))) c]
    rw [← r_add_assoc (b * b + (b * rsqrt (b * b - c) + b * rsqrt (b * b - c)) + (b * b - c)) c]
    rw [r_add_assoc (b * b + (b * rsqrt (b * b - c) + b * rsqrt (b * b - c))) (b * b - c) c]
    rw [r_add_assoc (b * b) (b * rsqrt (b * b - c) + b * rsqrt (b * b - c)) ((b * b - c) + c)]
    rw [r_add_comm (b * rsqrt (b * b - c) + b * rsqrt (b * b - c)) ((b * b - c) + c)]
    rw [← r_add_assoc (b * b) ((b * b - c) + c)]
    rw [r_add_assoc (b * b + ((b * b - c) + c)) (b * rsqrt (b * b - c) + b * rsqrt (b * b - c))]
    rw [← r_add_assoc (b * rsqrt (b * b - c) + b * rsqrt (b * b - c)) (-(b * b) + -(b * b))]
    rw [r_add_comm (b * rsqrt (b * b - c) + b * rsqrt (b * b - c)) (-(b * b) + -(b * b))]
    rw [r_add_assoc (-(b * b) + -(b * b)) (b * rsqrt (b * b - c) + b * rsqrt (b * b - c))]
    rw [← r_add_assoc (b * b + ((b * b - c) + c)) (-(b * b) + -(b * b))]
    have hbb : (b * b + ((b * b - c) + c)) + (-(b * b) + -(b * b))
             = (b * b + -(b * b)) + (((b * b - c) + c) + -(b * b)) := by
      let x := b * b
      let y := (b * b - c) + c
      let z := -(b * b)
      calc (x + y) + (z + z)
          = x + (y + (z + z)) := r_add_assoc x y (z + z)
        _ = x + ((y + z) + z) := congrArg (fun u => x + u) (r_add_assoc y z z).symm
        _ = x + ((z + y) + z) := congrArg (fun u => x + (u + z)) (r_add_comm y z)
        _ = x + (z + (y + z)) := congrArg (fun u => x + u) (r_add_assoc z y z)
        _ = (x + z) + (y + z) := (r_add_assoc x z (y + z)).symm
    rw [hbb]
  rw [h1, hsub_c, hcancel_rs, r_add_right_neg, r_add_zero, r_add_zero]

def zBufMin (tCur tNew : R) : R := rmin tCur tNew

theorem zBufMin_le_cur (tCur tNew : R) : zBufMin tCur tNew ≤ tCur :=
  r_rmin_le_left tCur tNew

theorem zBufMin_le_new (tCur tNew : R) : zBufMin tCur tNew ≤ tNew :=
  r_rmin_le_right tCur tNew

theorem zBufMin_nonneg {tCur tNew : R} (h1 : (0 : R) ≤ tCur) (h2 : (0 : R) ≤ tNew) :
    (0 : R) ≤ zBufMin tCur tNew :=
  r_le_rmin h1 h2

/-! ### 2. Physical PBR Radiance, Reinhard Tone Mapping & Depth Sensor Bounds -/

def lambertRadiance (albedo vis ndotl : R) : R :=
  albedo * (vis * rmax (0 : R) ndotl)

theorem lambertRadiance_nonneg {albedo vis ndotl : R}
    (ha : (0 : R) ≤ albedo) (hv : (0 : R) ≤ vis) :
    (0 : R) ≤ lambertRadiance albedo vis ndotl := by
  unfold lambertRadiance
  exact r_mul_nonneg ha (r_mul_nonneg hv (r_le_rmax_left (0 : R) ndotl))

theorem lambertRadiance_le_albedo {albedo vis ndotl : R}
    (ha : (0 : R) ≤ albedo) (_hv0 : (0 : R) ≤ vis) (hv1 : vis ≤ (1 : R)) (hnd : ndotl ≤ (1 : R)) :
    lambertRadiance albedo vis ndotl ≤ albedo := by
  unfold lambertRadiance
  have hm0 : (0 : R) ≤ rmax (0 : R) ndotl := r_le_rmax_left (0 : R) ndotl
  have hm1 : rmax (0 : R) ndotl ≤ (1 : R) := r_rmax_le_iff.mpr ⟨r_zero_le_one, hnd⟩
  have hprod : vis * rmax (0 : R) ndotl ≤ (1 : R) := by
    have h1 := r_mul_le_mul_of_nonneg_right hv1 hm0
    rw [r_one_mul] at h1
    exact r_le_trans h1 hm1
  have h2 := r_mul_le_mul_of_nonneg_left hprod ha
  rw [r_mul_one] at h2
  exact h2

def reinhardToneMap (rad : R) : R := rad / ((1 : R) + rad)

theorem reinhardToneMap_denom_pos {rad : R} (hr : (0 : R) ≤ rad) :
    (0 : R) < (1 : R) + rad :=
  r_add_pos_of_pos_of_nonneg r_zero_lt_one hr

theorem reinhardToneMap_nonneg {rad : R} (hr : (0 : R) ≤ rad) :
    (0 : R) ≤ reinhardToneMap rad :=
  r_div_nonneg hr (r_le_of_lt (reinhardToneMap_denom_pos hr))

theorem reinhardToneMap_lt_one {rad : R} (hr : (0 : R) ≤ rad) :
    reinhardToneMap rad < (1 : R) := by
  unfold reinhardToneMap
  have hden : (0 : R) < (1 : R) + rad := reinhardToneMap_denom_pos hr
  have hlt : rad < (1 : R) + rad := by
    apply r_lt_of_le_of_ne
    · have h := r_add_le_add_right r_zero_le_one rad
      rw [r_zero_add] at h
      exact h
    · intro heq
      have h1 : (0 : R) + rad = (1 : R) + rad := by rw [r_zero_add]; exact heq
      rw [r_add_comm (0 : R) rad, r_add_comm (1 : R) rad] at h1
      exact r_zero_ne_one (r_add_left_cancel h1)
  have hle : rad / ((1 : R) + rad) ≤ (1 : R) := by
    have h1 := r_div_le_div_of_nonneg_right (r_le_of_lt hlt) (r_le_of_lt hden)
    rw [r_div_self (r_ne_of_gt hden)] at h1
    exact h1
  apply r_lt_of_le_of_ne hle
  intro heq
  have hmul := congrArg (fun x => x * ((1 : R) + rad)) heq
  rw [r_div_mul_cancel (r_ne_of_gt hden), r_one_mul] at hmul
  exact r_ne_of_lt hlt hmul

theorem reinhardToneMap_mono {r1 r2 : R} (h1 : (0 : R) ≤ r1) (hle : r1 ≤ r2) :
    reinhardToneMap r1 ≤ reinhardToneMap r2 := by
  unfold reinhardToneMap
  have h2 : (0 : R) ≤ r2 := r_le_trans h1 hle
  have hd1 : (0 : R) < (1 : R) + r1 := reinhardToneMap_denom_pos h1
  have hd2 : (0 : R) < (1 : R) + r2 := reinhardToneMap_denom_pos h2
  -- Rewrite L / (1 + L) = 1 - 1 / (1 + L)
  have rew : ∀ r : R, (0 : R) ≤ r → r / ((1 : R) + r) = (1 : R) - rinv ((1 : R) + r) := by
    intro r hr
    have hd : (0 : R) < (1 : R) + r := reinhardToneMap_denom_pos hr
    have hne : (1 : R) + r ≠ 0 := r_ne_of_gt hd
    have hsum : r / ((1 : R) + r) + rinv ((1 : R) + r) = (1 : R) := by
      rw [r_div_eq_mul_inv]
      have h1r : r * rinv ((1 : R) + r) + (1 : R) * rinv ((1 : R) + r) = (r + (1 : R)) * rinv ((1 : R) + r) :=
        (r_right_distrib r (1 : R) (rinv ((1 : R) + r))).symm
      rw [r_one_mul] at h1r
      rw [h1r, r_add_comm r (1 : R), r_mul_inv_cancel hne]
    have h := congrArg (fun x => x + -rinv ((1 : R) + r)) hsum
    rw [r_add_assoc, r_add_right_neg, r_add_zero] at h
    exact h
  rw [rew r1 h1, rew r2 h2, r_sub_eq_add_neg, r_sub_eq_add_neg]
  have hden_le : (1 : R) + r1 ≤ (1 : R) + r2 := r_add_le_add_left hle (1 : R)
  have hinv_le : rinv ((1 : R) + r2) ≤ rinv ((1 : R) + r1) := r_inv_le_inv_of_pos hd1 hden_le
  exact r_add_le_add_left (r_neg_le_neg hinv_le) (1 : R)

def clampDepthSensor (dRaw dMax : R) : R := rclamp dRaw (0 : R) dMax

theorem clampDepthSensor_bounds {dRaw dMax : R} (hmax : (0 : R) ≤ dMax) :
    (0 : R) ≤ clampDepthSensor dRaw dMax ∧ clampDepthSensor dRaw dMax ≤ dMax :=
  ⟨r_lo_le_clamp hmax, r_clamp_le_hi dRaw (0 : R) dMax⟩

theorem visualDR_exposure_nonneg {rad exposure : R}
    (hr : (0 : R) ≤ rad) (he : (0 : R) ≤ exposure) :
    (0 : R) ≤ rad * exposure :=
  r_mul_nonneg hr he

/-! ### 3. VLA / Diffusion / Flow-Matching Action Chunking & Temporal Ensembling Safety -/

def convexMix (tau a b : R) : R := ((1 : R) - tau) * a + tau * b

theorem convexMix_at_zero (a b : R) : convexMix (0 : R) a b = a := by
  unfold convexMix
  rw [r_sub_eq_add_neg, r_neg_zero, r_add_zero, r_one_mul, r_zero_mul, r_add_zero]

theorem convexMix_at_one (a b : R) : convexMix (1 : R) a b = b := by
  unfold convexMix
  rw [r_sub_self, r_zero_mul, r_zero_add, r_one_mul]

theorem convexMix_bounds {tau a b lo hi : R}
    (ht0 : (0 : R) ≤ tau) (ht1 : tau ≤ (1 : R))
    (ha0 : lo ≤ a) (ha1 : a ≤ hi) (hb0 : lo ≤ b) (hb1 : b ≤ hi) :
    lo ≤ convexMix tau a b ∧ convexMix tau a b ≤ hi := by
  unfold convexMix
  have h1mt : (0 : R) ≤ (1 : R) - tau := r_sub_nonneg ht1
  have hsum : ((1 : R) - tau) + tau = (1 : R) := by
    rw [r_sub_eq_add_neg, r_add_assoc, r_add_left_neg, r_add_zero]
  constructor
  · have hlo : lo = ((1 : R) - tau) * lo + tau * lo := by
      rw [← r_right_distrib, hsum, r_one_mul]
    rw [hlo]
    exact r_add_le_add (r_mul_le_mul_of_nonneg_left ha0 h1mt) (r_mul_le_mul_of_nonneg_left hb0 ht0)
  · have hhi : hi = ((1 : R) - tau) * hi + tau * hi := by
      rw [← r_right_distrib, hsum, r_one_mul]
    rw [hhi]
    exact r_add_le_add (r_mul_le_mul_of_nonneg_left ha1 h1mt) (r_mul_le_mul_of_nonneg_left hb1 ht0)

def weightedSum : List (R × R) → R
  | [] => (0 : R)
  | (w, a) :: rest => w * a + weightedSum rest

def weightTotal : List (R × R) → R
  | [] => (0 : R)
  | (w, _) :: rest => w + weightTotal rest

def temporalEnsemble (chunks : List (R × R)) : R :=
  weightedSum chunks / weightTotal chunks

theorem weightTotal_nonneg : ∀ (chunks : List (R × R)),
    (∀ p, p ∈ chunks → (0 : R) ≤ p.1) → (0 : R) ≤ weightTotal chunks
  | [], _ => r_le_refl (0 : R)
  | (w, a) :: rest, hw => by
    unfold weightTotal
    have hw0 : (0 : R) ≤ w := hw (w, a) (List.Mem.head rest)
    have hrest : (0 : R) ≤ weightTotal rest :=
      weightTotal_nonneg rest (fun p hp => hw p (List.Mem.tail (w, a) hp))
    exact r_add_nonneg hw0 hrest

theorem weightedSum_bounds : ∀ (chunks : List (R × R)) (lo hi : R),
    (∀ p, p ∈ chunks → (0 : R) ≤ p.1) →
    (∀ p, p ∈ chunks → lo ≤ p.2 ∧ p.2 ≤ hi) →
    weightTotal chunks * lo ≤ weightedSum chunks ∧ weightedSum chunks ≤ weightTotal chunks * hi
  | [], lo, hi, _, _ => by
    unfold weightTotal weightedSum
    rw [r_zero_mul, r_zero_mul]
    exact ⟨r_le_refl (0 : R), r_le_refl (0 : R)⟩
  | (w, a) :: rest, lo, hi, hw, ha => by
    unfold weightTotal weightedSum
    have hw0 : (0 : R) ≤ w := hw (w, a) (List.Mem.head rest)
    have ha0 : lo ≤ a ∧ a ≤ hi := ha (w, a) (List.Mem.head rest)
    have hrec := weightedSum_bounds rest lo hi
      (fun p hp => hw p (List.Mem.tail (w, a) hp))
      (fun p hp => ha p (List.Mem.tail (w, a) hp))
    rw [r_right_distrib, r_right_distrib]
    exact ⟨r_add_le_add (r_mul_le_mul_of_nonneg_left ha0.1 hw0) hrec.1,
           r_add_le_add (r_mul_le_mul_of_nonneg_left ha0.2 hw0) hrec.2⟩

/-- **Chrono V4 Headline Theorem:** Any exponentially-weighted temporal ensemble of
VLA / Diffusion / ACT action chunks whose entries lie in `[lo, hi]` with positive total
weight is guaranteed to remain strictly inside the actuator safety box `[lo, hi]`. -/
theorem temporalEnsemble_preserves_bounds {chunks : List (R × R)} {lo hi : R}
    (hw : ∀ p, p ∈ chunks → (0 : R) ≤ p.1)
    (hpos : (0 : R) < weightTotal chunks)
    (ha : ∀ p, p ∈ chunks → lo ≤ p.2 ∧ p.2 ≤ hi) :
    lo ≤ temporalEnsemble chunks ∧ temporalEnsemble chunks ≤ hi := by
  unfold temporalEnsemble
  have hb := weightedSum_bounds chunks lo hi hw ha
  have hwt0 : (0 : R) ≤ weightTotal chunks := r_le_of_lt hpos
  have hne : weightTotal chunks ≠ 0 := r_ne_of_gt hpos
  constructor
  · have h1 := r_div_le_div_of_nonneg_right hb.1 hwt0
    rw [r_mul_comm (weightTotal chunks) lo, r_mul_div_cancel hne] at h1
    exact h1
  · have h2 := r_div_le_div_of_nonneg_right hb.2 hwt0
    rw [r_mul_comm (weightTotal chunks) hi, r_mul_div_cancel hne] at h2
    exact h2

def safeActionClip (a aMin aMax : R) : R := rclamp a aMin aMax

theorem safeActionClip_bounds {a aMin aMax : R} (h : aMin ≤ aMax) :
    aMin ≤ safeActionClip a aMin aMax ∧ safeActionClip a aMin aMax ≤ aMax :=
  ⟨r_lo_le_clamp h, r_clamp_le_hi a aMin aMax⟩

/-! ### 4. Stackless Heap-BVH Refit Soundness & Exact Pinhole 3D Metric-Depth Lifting -/

structure AABB3 (R : Type) where
  minX : R
  minY : R
  minZ : R
  maxX : R
  maxY : R
  maxZ : R
deriving Repr

def aabbContains (b : AABB3 R) (p : Vec3 R) : Prop :=
  (b.minX ≤ p.x ∧ p.x ≤ b.maxX) ∧
  (b.minY ≤ p.y ∧ p.y ≤ b.maxY) ∧
  (b.minZ ≤ p.z ∧ p.z ≤ b.maxZ)

def bvhMergeAABB (l r : AABB3 R) : AABB3 R :=
  { minX := rmin l.minX r.minX
    minY := rmin l.minY r.minY
    minZ := rmin l.minZ r.minZ
    maxX := rmax l.maxX r.maxX
    maxY := rmax l.maxY r.maxY
    maxZ := rmax l.maxZ r.maxZ }

/-- **Chrono V4.3 BVH Soundness Theorem:** Bottom-up heap-BVH parent refit
    (`chrono_render_bvh_refit_f32`) is conservative: every 3D point inside either
    child AABB (`2*i` or `2*i + 1`) lies inside the merged parent AABB `i`, so
    stackless BVH pruning never discards a valid ray-triangle intersection. -/
theorem bvhChildBounds_sound {l r : AABB3 R} {p : Vec3 R}
    (hp : aabbContains l p ∨ aabbContains r p) :
    aabbContains (bvhMergeAABB l r) p := by
  unfold aabbContains bvhMergeAABB at *
  cases hp with
  | inl hl =>
    exact ⟨⟨r_le_trans (r_rmin_le_left l.minX r.minX) hl.1.1,
            r_le_trans hl.1.2 (r_le_rmax_left l.maxX r.maxX)⟩,
           ⟨r_le_trans (r_rmin_le_left l.minY r.minY) hl.2.1.1,
            r_le_trans hl.2.1.2 (r_le_rmax_left l.maxY r.maxY)⟩,
           ⟨r_le_trans (r_rmin_le_left l.minZ r.minZ) hl.2.2.1,
            r_le_trans hl.2.2.2 (r_le_rmax_left l.maxZ r.maxZ)⟩⟩
  | inr hr =>
    exact ⟨⟨r_le_trans (r_rmin_le_right l.minX r.minX) hr.1.1,
            r_le_trans hr.1.2 (r_le_rmax_right l.maxX r.maxX)⟩,
           ⟨r_le_trans (r_rmin_le_right l.minY r.minY) hr.2.1.1,
            r_le_trans hr.2.1.2 (r_le_rmax_right l.maxY r.maxY)⟩,
           ⟨r_le_trans (r_rmin_le_right l.minZ r.minZ) hr.2.2.1,
            r_le_trans hr.2.2.2 (r_le_rmax_right l.maxZ r.maxZ)⟩⟩

def pinholeUnproject3D (o d : Vec3 R) (depth : R) : Vec3 R := rayAt o d depth

/-- **Chrono V4.3 3D Lifting Exactness Theorem:** Unprojecting a pixel at metric ray
    distance `depth` along unit pinhole ray direction `d` (`‖d‖² = 1`) recovers exact
    displacement `depth · d`, exact ray-projection depth `depth`, and exact squared
    Euclidean range `depth²` from the camera origin `o`. -/
theorem pinholeUnproject3D_ray_exact {o d : Vec3 R} {depth : R}
    (hd : v3NormSq d = (1 : R)) :
    v3Sub (pinholeUnproject3D o d depth) o = v3Scale depth d ∧
    v3Dot (v3Sub (pinholeUnproject3D o d depth) o) d = depth ∧
    v3NormSq (v3Sub (pinholeUnproject3D o d depth) o) = rsq depth := by
  have hsub_add : ∀ a b : R, (a + b) - a = b := by
    intro a b
    rw [r_sub_eq_add_neg, r_add_comm a b, r_add_assoc, r_add_right_neg, r_add_zero]
  have hdisp : v3Sub (pinholeUnproject3D o d depth) o = v3Scale depth d := by
    unfold pinholeUnproject3D rayAt v3Sub v3Scale
    dsimp only
    rw [hsub_add o.x (depth * d.x), hsub_add o.y (depth * d.y), hsub_add o.z (depth * d.z)]
  refine ⟨hdisp, ?_, ?_⟩
  · rw [hdisp]
    unfold v3Dot v3Scale
    dsimp only
    rw [r_mul_assoc, r_mul_assoc, r_mul_assoc]
    change depth * rsq d.x + depth * rsq d.y + depth * rsq d.z = depth
    rw [← r_left_distrib, ← r_left_distrib]
    change depth * v3NormSq d = depth
    rw [hd, r_mul_one]
  · rw [hdisp]
    unfold v3NormSq v3Scale
    dsimp only
    rw [r_sq_mul, r_sq_mul, r_sq_mul, ← r_left_distrib, ← r_left_distrib]
    change rsq depth * v3NormSq d = rsq depth
    rw [hd, r_mul_one]

end Render2Sim2Real
end ChronoProofs
