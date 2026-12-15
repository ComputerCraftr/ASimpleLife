theory Rust_Parent_Extinction_Traversal
  imports Rust_Parent_Extinction_Geometry
begin

text \<open>This is the functional accumulator for a successful sequence of
receiver visits. It models the joint OR slots and the unary assignments of the
Rust helper. It does not assert that the arena prefix, the neighbor traversal,
or the verifier is bound to these inputs; those are separate obligations.
Failure of a meter or cancellation is represented by refusing the traversal
before publication, not by a successful table.\<close>

type_synonym parent_factor_table = "nat \<Rightarrow> bool"
type_synonym parent_receiver_input = "nat \<times> nat \<times> bool \<times> bool"

definition parent_accumulate ::
  "nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow>
   parent_factor_table \<Rightarrow> parent_factor_table option" where
  "parent_accumulate shared fixed center right table =
    (case rust_parent_receiver_classify shared fixed center of
       ParentRefused \<Rightarrow> None
     | ParentFixed \<Rightarrow> Some table
     | ParentJoint \<Rightarrow>
         Some (\<lambda>slot. if slot < 8 \<and> slot mod 2 = (if right then 1 else 0)
           then table slot \<or> rust_parent_joint_response shared (slot div 2) fixed center
           else table slot)
     | ParentUnary0 \<Rightarrow>
         Some (table(8 := rust_parent_receiver_live fixed center,
                     9 := rust_parent_receiver_live (fixed + 1) center))
     | ParentUnary1 \<Rightarrow>
         Some (table(10 := rust_parent_receiver_live fixed center,
                     11 := rust_parent_receiver_live (fixed + 1) center)))"

fun parent_fold_receivers ::
  "parent_receiver_input list \<Rightarrow> parent_factor_table \<Rightarrow> parent_factor_table option" where
  "parent_fold_receivers [] table = Some table"
| "parent_fold_receivers ((shared,fixed,center,right) # rest) table =
    (case parent_accumulate shared fixed center right table of
       None \<Rightarrow> None
     | Some next \<Rightarrow> parent_fold_receivers rest next)"

lemma parent_accumulate_fixed_refusal:
  assumes "rust_parent_receiver_live fixed center"
  shows "parent_accumulate 0 fixed center right table = None"
  using assms by (simp add: parent_accumulate_def rust_parent_receiver_classify_def)

lemma parent_accumulate_unsupported_refusal:
  assumes "3 < shared" "shared \<noteq> 4" "shared \<noteq> 8"
  shows "parent_accumulate shared fixed center right table = None"
  using assms by (simp add: parent_accumulate_def rust_parent_receiver_classify_def)

lemma parent_accumulate_unary_values:
  "parent_accumulate 4 fixed center right table = Some
    (table(8 := rust_parent_receiver_live fixed center,
           9 := rust_parent_receiver_live (fixed + 1) center))"
  "parent_accumulate 8 fixed center right table = Some
    (table(10 := rust_parent_receiver_live fixed center,
           11 := rust_parent_receiver_live (fixed + 1) center))"
  by (simp_all add: parent_accumulate_def rust_parent_receiver_classify_def)

lemma parent_accumulate_joint_value:
  assumes "shared \<in> {1,2,3}" "bits < 4"
      and "parent_accumulate shared fixed center right table = Some next"
  shows "next (2 * bits + (if right then 1 else 0)) =
    (table (2 * bits + (if right then 1 else 0)) \<or>
      rust_parent_joint_response shared bits fixed center)"
  using assms by (auto simp: parent_accumulate_def rust_parent_receiver_classify_def)

lemma parent_fold_preserves_invariant:
  assumes initial: "P table"
      and step: "\<And>shared fixed center right before after.
        P before \<Longrightarrow> parent_accumulate shared fixed center right before = Some after
        \<Longrightarrow> P after"
      and completed: "parent_fold_receivers inputs table = Some result"
  shows "P result"
  using initial completed
proof (induction inputs arbitrary: table)
  case Nil then show ?case by simp
next
  case (Cons r rest)
  obtain shared fixed center right where r: "r = (shared,fixed,center,right)"
    by (cases r) auto
  obtain updated where update: "parent_accumulate shared fixed center right table = Some updated"
      and tail: "parent_fold_receivers rest updated = Some result"
    using Cons.prems(2) unfolding r by (auto split: option.splits)
  have maintained: "P updated" by (rule step[OF Cons.prems(1) update])
  show ?case by (rule Cons.IH[OF maintained tail])
qed


text \<open>The importer checks the Rust row, column and neighbor ranges, the
port-vs-fixed branch, and the call to the lowered receiver update. The view
below describes successful un-cancelled traversal. It does not yet connect
the two prefix words to the arena or prove Rust's imperative loop refines
this fold.\<close>

definition parent_construct_view ::
  "64 word \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow>
   (nat \<times> nat) list \<Rightarrow> parent_factor_table option" where
  "parent_construct_view w0 w1 level first upper_bound middle ports =
     parent_fold_receivers
       (rust_parent_receiver_inputs w0 w1 level first upper_bound middle ports) (\<lambda>_. False)"

lemma parent_construct_view_preserves_invariant:
  assumes initial: "P (\<lambda>_. False)"
      and step: "\<And>shared fixed center right before after.
        P before \<Longrightarrow> parent_accumulate shared fixed center right before = Some after
        \<Longrightarrow> P after"
      and completed: "parent_construct_view w0 w1 level first upper_bound middle ports = Some result"
  shows "P result"
  using parent_fold_preserves_invariant[where P=P and table="(\<lambda>_. False)", OF initial step] completed
  by (simp add: parent_construct_view_def)


theorem parent_level4_receiver_mask_is_exact:
  "(case rust_extinction_level4 of (first,upper_bound,middle,ports) \<Rightarrow>
     \<forall>y \<in> set [first..<upper_bound]. \<forall>x \<in> set [first..<upper_bound].
       rust_parent_receiver_mask x y first upper_bound middle = parent_port_mask ports (x,y))"
  by eval

theorem parent_level5_receiver_mask_is_exact:
  "(case rust_extinction_level5 of (first,upper_bound,middle,ports) \<Rightarrow>
     \<forall>y \<in> set [first..<upper_bound]. \<forall>x \<in> set [first..<upper_bound].
       rust_parent_receiver_mask x y first upper_bound middle = parent_port_mask ports (x,y))"
  by eval


theorem parent_level4_receiver_lookup_matches_fast_mask:
  "(case rust_extinction_level4 of (first,upper_bound,middle,ports) \<Rightarrow>
     \<forall>y \<in> set [first..<upper_bound]. \<forall>x \<in> set [first..<upper_bound].
       let ns = rust_parent_neighbor_positions x y;
           mask = rust_parent_receiver_mask x y first upper_bound middle
       in mask = rust_parent_shared_mask ports ns \<and>
         (mask = 0 \<longrightarrow> (\<forall>p \<in> set ns. rust_parent_find_port ports p = None)))"
  by eval

theorem parent_level5_receiver_lookup_matches_fast_mask:
  "(case rust_extinction_level5 of (first,upper_bound,middle,ports) \<Rightarrow>
     \<forall>y \<in> set [first..<upper_bound]. \<forall>x \<in> set [first..<upper_bound].
       let ns = rust_parent_neighbor_positions x y;
           mask = rust_parent_receiver_mask x y first upper_bound middle
       in mask = rust_parent_shared_mask ports ns \<and>
         (mask = 0 \<longrightarrow> (\<forall>p \<in> set ns. rust_parent_find_port ports p = None)))"
  by eval

text \<open>Both sides use the same assignment index. A successful traversal
combines every joint receiver at that index by disjunction, independently
of visit order. Fixed and corner receivers cannot overwrite those slots.\<close>

definition parent_joint_contribution :: "nat \<Rightarrow> parent_receiver_input \<Rightarrow> bool" where
  "parent_joint_contribution slot input =
     (case input of (shared, fixed, center, right) \<Rightarrow>
       0 < shared \<and> shared \<le> 3 \<and> slot mod 2 = (if right then 1 else 0) \<and>
       rust_parent_joint_response shared (slot div 2) fixed center)"

lemma parent_joint_slot_step:
  assumes "slot < 8"
    "parent_accumulate shared fixed center right table = Some updated"
  shows "updated slot = (table slot \<or> parent_joint_contribution slot (shared, fixed, center, right))"
  using assms
  by (auto simp: parent_joint_contribution_def parent_accumulate_def
      rust_parent_receiver_classify_def split: if_splits)

theorem parent_joint_slot_fold:
  assumes small: "slot < 8"
      and done_fold: "parent_fold_receivers inputs table = Some result"
  shows "result slot = (table slot \<or> (\<exists>r\<in>set inputs. parent_joint_contribution slot r))"
  using done_fold
proof (induction inputs arbitrary: table)
  case Nil then show ?case by simp
next
  case (Cons r rest)
  obtain shared fixed center right where r: "r = (shared, fixed, center, right)"
    by (cases r) auto
  obtain updated where step: "parent_accumulate shared fixed center right table = Some updated"
      and tail: "parent_fold_receivers rest updated = Some result"
    using Cons.prems unfolding r by (auto split: option.splits)
  show ?case using Cons.IH[OF tail] parent_joint_slot_step[OF small step]
    by (simp add: r disj_assoc)
qed

theorem parent_construct_joint_slot:
  assumes "slot < 8"
    "parent_construct_view w0 w1 level first upper_bound middle ports = Some result"
  shows "result slot = (\<exists>r\<in>set (rust_parent_receiver_inputs w0 w1 level first upper_bound middle ports).
       parent_joint_contribution slot r)"
  using parent_joint_slot_fold[OF assms(1) assms(2)[unfolded parent_construct_view_def]] by simp

end
