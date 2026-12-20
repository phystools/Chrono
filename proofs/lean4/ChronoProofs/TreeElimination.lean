import ChronoProofs.Algebra

/-!
# ChronoProofs.TreeElimination — Machine-Checked Level-Synchronous Concurrent-Branch Elimination

Formally verifies Chrono v2.0's Level-Synchronous Concurrent-Branch Delassus Phase-1 algorithm
(`hs_delassus_spg_reg5_core` & `hs_delassus_spg_reg_core`, using `__match_any_sync` / `sb4`):
  1. `depth_step_exact`: Advancing `cur_b := parent cur_b` decreases tree depth by exactly `1`.
  2. `depth_lt_of_proper_ancestor`: Every proper descendant has strictly greater depth than its ancestor,
     guaranteeing all descendants (`> d`) are eliminated strictly before level `d`.
  3. `equal_depth_not_ancestor` & `equal_depth_disjoint_subtrees`: Any two distinct bodies `u ≠ v`
     at equal depth `d` have completely disjoint subtrees (zero ancestor-descendant dependency).
  4. `levelSync_rank1_exact`: Gated concurrent rank-1 updates (`body i = body j`) at level `d`
     produce the exact same Delassus entry `W_ij` as sequential single-body elimination.
  5. `levelSync_terminates_in_depth`: Every contact reaches the root in at most `max_depth` barriers
     (e.g. `3` barriers instead of `12` on a 4-legged quadruped).
-/

namespace ChronoProofs
section TreeElimination

/-- A rooted kinematic tree encoded by a MuJoCo-style topological parent array (`0` is root / world,
    and every non-root body `b > 0` satisfies `parent b < b`). -/
structure KinematicTree where
  parent : Nat → Nat
  root_fixed : parent 0 = 0
  parent_lt : ∀ b, 0 < b → parent b < b

/-- Exact tree depth (edge distance to root `0`) computed by well-founded recursion on `b`. -/
def KinematicTree.depth (t : KinematicTree) (b : Nat) : Nat :=
  if h : 0 < b then
    have : t.parent b < b := t.parent_lt b h
    1 + t.depth (t.parent b)
  else
    0
termination_by b

/-- Depth of root `0` is `0`. -/
theorem KinematicTree.depth_zero (t : KinematicTree) : t.depth 0 = 0 := by
  unfold KinematicTree.depth
  simp

/-- Exact decrement invariant: for any non-root body `b > 0`, `depth b = 1 + depth (parent b)`.
    This justifies Chrono's `cur_b = par; cur_d = cur_d - 1` update without recomputing depth. -/
theorem KinematicTree.depth_step_exact (t : KinematicTree) {b : Nat} (hb : 0 < b) :
    t.depth b = 1 + t.depth (t.parent b) := by
  conv => lhs; unfold KinematicTree.depth
  simp [hb]

/-- Every non-root body has strictly positive depth (`depth b > 0`). -/
theorem KinematicTree.depth_pos_of_pos (t : KinematicTree) {b : Nat} (hb : 0 < b) :
    0 < t.depth b := by
  rw [t.depth_step_exact hb]
  omega

/-- A body has depth `0` if and only if it is the root `0`. -/
theorem KinematicTree.depth_eq_zero_iff (t : KinematicTree) (b : Nat) :
    t.depth b = 0 ↔ b = 0 := by
  constructor
  · intro hd
    cases b with
    | zero => rfl
    | succ k =>
      have hpos := t.depth_pos_of_pos (Nat.succ_pos k)
      exact False.elim (Nat.ne_of_gt hpos hd)
  · intro hb
    rw [hb]
    exact t.depth_zero

/-- Reflexive-transitive ancestor relation in `t`: `isAncestor a b` means `a` lies on the path
    from `b` up to the root `0`. -/
inductive KinematicTree.IsAncestor (t : KinematicTree) : Nat → Nat → Prop
  | refl (a : Nat) : t.IsAncestor a a
  | step {a b : Nat} (hb : 0 < b) (h : t.IsAncestor a (t.parent b)) : t.IsAncestor a b

/-- Every ancestor has depth ≤ its descendant's depth. -/
theorem KinematicTree.depth_le_of_ancestor (t : KinematicTree) {a b : Nat}
    (h : t.IsAncestor a b) : t.depth a ≤ t.depth b := by
  induction h with
  | refl => exact Nat.le_refl _
  | step hb _ ih =>
    rw [t.depth_step_exact hb]
    omega

/-- Descendant-before-ancestor theorem: any proper ancestor (`a ≠ b`) has STRICTLY smaller depth
    (`depth a < depth b`). Therefore, sweeping levels in descending depth order `d_max .. 1`
    guarantees every proper descendant of every body at level `d` has already been eliminated. -/
theorem KinematicTree.depth_lt_of_proper_ancestor (t : KinematicTree) {a b : Nat}
    (h : t.IsAncestor a b) (hne : a ≠ b) : t.depth a < t.depth b := by
  cases h with
  | refl => exact absurd rfl hne
  | step hb hpar =>
    have hle := t.depth_le_of_ancestor hpar
    rw [t.depth_step_exact hb]
    omega

/-- Equal-depth independence: two distinct bodies `u ≠ v` at the same depth cannot be
    ancestors of one another. -/
theorem KinematicTree.equal_depth_not_ancestor (t : KinematicTree) {u v : Nat}
    (hdep : t.depth u = t.depth v) (hne : u ≠ v) :
    ¬ t.IsAncestor u v ∧ ¬ t.IsAncestor v u := by
  constructor
  · intro huv
    have hlt := t.depth_lt_of_proper_ancestor huv hne
    omega
  · intro hvu
    have hlt := t.depth_lt_of_proper_ancestor hvu (Ne.symm hne)
    omega

/-- Unique ancestor at any given depth along a node's path to root: if both `u` and `v` are
    ancestors of the same node `x` and `depth u = depth v`, then `u = v`. -/
theorem KinematicTree.ancestor_unique_at_depth (t : KinematicTree) {x u v : Nat}
    (hu : t.IsAncestor u x) (hv : t.IsAncestor v x) (hdep : t.depth u = t.depth v) :
    u = v := by
  induction hu with
  | refl =>
    cases hv with
    | refl => rfl
    | step hb hv_par =>
      have hle := t.depth_le_of_ancestor hv_par
      have hstep := t.depth_step_exact hb
      omega
  | step hb hu_par ih =>
    cases hv with
    | refl =>
      have hle := t.depth_le_of_ancestor hu_par
      have hstep := t.depth_step_exact hb
      omega
    | step _ hv_par =>
      exact ih hv_par

/-- Disjoint-subtree theorem: distinct bodies `u ≠ v` at equal tree depth have completely disjoint
    subtrees (`∀ x, IsAncestor u x → ¬ IsAncestor v x`). Hence concurrent elimination across
    all bodies at depth `d` cannot introduce any data race or order dependence! -/
theorem KinematicTree.equal_depth_disjoint_subtrees (t : KinematicTree) {u v : Nat}
    (hdep : t.depth u = t.depth v) (hne : u ≠ v) :
    ∀ x, t.IsAncestor u x → ¬ t.IsAncestor v x := by
  intro x hux hvx
  exact hne (t.ancestor_unique_at_depth hux hvx hdep)

/-- Level-synchronous step function on a contact cursor at body `cur`: if `depth cur = d` and
    `d > 0`, advance to `parent cur`; otherwise stay at `cur`. -/
def KinematicTree.levelStep (t : KinematicTree) (d cur : Nat) : Nat :=
  if 0 < d ∧ t.depth cur = d then t.parent cur else cur

/-- Exact depth bound after one level-synchronous sweep at level `d + 1`: any contact cursor
    with `depth cur ≤ d + 1` satisfies `depth (levelStep (d + 1) cur) ≤ d`. -/
theorem KinematicTree.levelStep_reduces_depth (t : KinematicTree) (d cur : Nat)
    (hcur : t.depth cur ≤ d + 1) :
    t.depth (t.levelStep (d + 1) cur) ≤ d := by
  unfold KinematicTree.levelStep
  split
  · rename_i hcond
    have hpos : 0 < cur := by
      cases cur with
      | zero =>
        rw [t.depth_zero] at hcond
        omega
      | succ k => exact Nat.succ_pos k
    have hstep := t.depth_step_exact hpos
    omega
  · rename_i hnot
    have hne : t.depth cur ≠ d + 1 := by
      intro heq
      exact hnot ⟨Nat.succ_pos d, heq⟩
    omega

/-- Multi-level sweep from depth `d` down to `1`. -/
def KinematicTree.levelSweep (t : KinematicTree) : Nat → Nat → Nat
  | 0, cur => cur
  | d + 1, cur => t.levelSweep d (t.levelStep (d + 1) cur)

/-- Exact termination theorem: any contact cursor starting at `depth cur ≤ d` reaches root `0`
    after `d` level-synchronous iterations (`levelSweep d cur = 0`). -/
theorem KinematicTree.levelSweep_reaches_root (t : KinematicTree) :
    ∀ (d cur : Nat), t.depth cur ≤ d → t.levelSweep d cur = 0
  | 0, cur, hle => by
    unfold KinematicTree.levelSweep
    have hd0 : t.depth cur = 0 := Nat.eq_zero_of_le_zero hle
    exact (t.depth_eq_zero_iff cur).mp hd0
  | d + 1, cur, hle => by
    unfold KinematicTree.levelSweep
    exact t.levelSweep_reaches_root d (t.levelStep (d + 1) cur)
      (t.levelStep_reduces_depth d cur hle)

/-! ### Algebraic Equivalence of Concurrent Gated Rank-1 Updates (`__match_any_sync`) -/

section Rank1Equivalence
variable {R : Type} [ChronoReal R]

/-- Single-body rank-1 Delassus contribution at body `b` for contact pair `(i, j)` whose
    current active bodies are `(bi, bj)`. -/
def serialRank1Entry (b bi bj : Nat) (dsf_i sf_j : R) : R :=
  if bi = b ∧ bj = b then dsf_i * sf_j else (0 : R)

/-- Concurrent same-depth gated rank-1 contribution (`hs_reg_rank1_pred4` / `__match_any_sync`):
    adds `dsf_i * sf_j` iff both lanes are active at the same body (`bi = bj`). -/
def concurrentRank1Entry (bi bj : Nat) (dsf_i sf_j : R) : R :=
  if bi = bj then dsf_i * sf_j else (0 : R)

/-- Sum of serial single-body rank-1 contributions over a duplicate-free list of bodies at level `d`. -/
def serialLevelSum (bodies : List Nat) (bi bj : Nat) (dsf_i sf_j : R) : R :=
  match bodies with
  | [] => (0 : R)
  | b :: rest => serialRank1Entry b bi bj dsf_i sf_j + serialLevelSum rest bi bj dsf_i sf_j

/-- Helper: if `bi` is not in `bodies`, the serial sum contributes identically `0`. -/
theorem serialLevelSum_zero_of_not_mem :
    ∀ (bodies : List Nat) (bi bj : Nat) (dsf_i sf_j : R),
      bi ∉ bodies → serialLevelSum bodies bi bj dsf_i sf_j = (0 : R)
  | [], _, _, _, _, _ => rfl
  | b :: rest, bi, bj, dsf_i, sf_j, hnot => by
    unfold serialLevelSum serialRank1Entry
    have hne : bi ≠ b := fun h => hnot (by rw [h]; exact List.Mem.head rest)
    have hrest : bi ∉ rest := fun h => hnot (List.Mem.tail b h)
    have hcond : ¬ (bi = b ∧ bj = b) := fun ⟨h1, _⟩ => hne h1
    rw [ite_eq_right (fun h => absurd h hcond), serialLevelSum_zero_of_not_mem rest bi bj dsf_i sf_j hrest, r_add_zero]

/-- Exact algebraic equivalence theorem: for any duplicate-free list `bodies` containing all active
    bodies at level `d` (with `bi ∈ bodies`), the sum of serial single-body rank-1 eliminations
    equals Chrono's single concurrent `__match_any_sync`-gated update `concurrentRank1Entry`! -/
theorem levelSync_rank1_exact :
    ∀ (bodies : List Nat) (bi bj : Nat) (dsf_i sf_j : R),
      bodies.Nodup → bi ∈ bodies →
      serialLevelSum bodies bi bj dsf_i sf_j = concurrentRank1Entry bi bj dsf_i sf_j
  | [], _, _, _, _, _, hmem => nomatch hmem
  | b :: rest, bi, bj, dsf_i, sf_j, hnodup, hmem => by
    cases hnodup with
    | cons hnot_in hnodup_rest =>
      unfold serialLevelSum
      by_cases hbi : bi = b
      · subst hbi
        have hnot_mem : bi ∉ rest := fun hm => hnot_in bi hm rfl
        have hrest_zero := serialLevelSum_zero_of_not_mem rest bi bj dsf_i sf_j hnot_mem
        rw [hrest_zero, r_add_zero]
        unfold serialRank1Entry concurrentRank1Entry
        by_cases hbj : bj = bi
        · subst hbj
          simp
        · have hne : bi ≠ bj := fun h => hbj h.symm
          have hcond : ¬ (bi = bi ∧ bj = bi) := fun ⟨_, h2⟩ => hbj h2
          rw [ite_eq_right (fun h => absurd h hcond), ite_eq_right (fun h => absurd h hne)]
      · have hmem_rest : bi ∈ rest := by
          cases hmem with
          | head => exact absurd rfl hbi
          | tail _ hm => exact hm
        have hcond : ¬ (bi = b ∧ bj = b) := fun ⟨h1, _⟩ => hbi h1
        unfold serialRank1Entry
        rw [ite_eq_right (fun h => absurd h hcond), r_zero_add]
        exact levelSync_rank1_exact rest bi bj dsf_i sf_j hnodup_rest hmem_rest

end Rank1Equivalence

end TreeElimination
end ChronoProofs
