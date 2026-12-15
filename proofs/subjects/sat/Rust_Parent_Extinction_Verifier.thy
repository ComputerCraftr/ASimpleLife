theory Rust_Parent_Extinction_Verifier
  imports Rust_Parent_Extinction_Traversal Rust_Packet_Correlated
begin

definition parent_empty_discrepancy :: "parent_factor_table \<Rightarrow> nat" where
  "parent_empty_discrepancy table = rust_corr_difference False
     (rust_corr_product (rust_corr_joint (table 0, table 1) (table 2, table 3)
        (table 4, table 5) (table 6, table 7)
        (False,False) (False,False) (False,False) (False,False))
        (rust_corr_choice (table 8) (table 9) False False)
        (rust_corr_choice (table 10) (table 11) False False))"

lemma parent_empty_discrepancy_zero:
  assumes "parent_empty_discrepancy table = 0" "slot < 12"
  shows "\<not> table slot"
proof -
  have alternatives: "slot = 0 \<or> slot = 1 \<or> slot = 2 \<or> slot = 3 \<or> slot = 4 \<or> slot = 5 \<or>
      slot = 6 \<or> slot = 7 \<or> slot = 8 \<or> slot = 9 \<or> slot = 10 \<or> slot = 11"
    using assms(2) by arith
  from assms(1) alternatives show ?thesis
    by (auto simp: parent_empty_discrepancy_def rust_corr_zero_iff_all_factors_equal)
qed

theorem parent_verified_joint_dead:
  assumes completed: "parent_fold_receivers inputs table = Some result"
    and zero: "parent_empty_discrepancy result = 0"
    and member: "(shared,fixed,center,right) \<in> set inputs"
    and joint: "0 < shared" "shared \<le> 3" and bits: "bits < 4"
  shows "\<not> rust_parent_joint_response shared bits fixed center"
proof -
  let ?slot = "2 * bits + (if right then 1 else 0)"
  have small: "?slot < 8" using bits by (cases right; arith)
  have dead: "\<not> result ?slot" using parent_empty_discrepancy_zero[OF zero] small by auto
  have no_contribution: "\<not> parent_joint_contribution ?slot (shared,fixed,center,right)"
    using parent_joint_slot_fold[OF small completed] dead member by blast
  then show ?thesis using joint by (cases right; simp add: parent_joint_contribution_def)
qed

definition parent_mask_order ::
  "nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) list \<Rightarrow> nat list" where
  "parent_mask_order first upper_bound ports =
     concat (map (\<lambda>y. map (\<lambda>x. rust_parent_shared_mask ports
       (rust_parent_neighbor_positions x y)) [first..<upper_bound]) [first..<upper_bound])"

lemma parent_traversal_mask_order:
  "map fst (rust_parent_receiver_inputs w0 w1 level first upper_bound middle ports) =
    parent_mask_order first upper_bound ports"
  by (simp add: rust_parent_receiver_inputs_def parent_mask_order_def map_concat
       map_map comp_def Let_def)

theorem parent_unary_occurs_once:
  "(case rust_extinction_level4 of (first,upper_bound,middle,ports) \<Rightarrow>
     filter (\<lambda>m. m = 4 \<or> m = 8) (parent_mask_order first upper_bound ports) = [4,8])"
  "(case rust_extinction_level5 of (first,upper_bound,middle,ports) \<Rightarrow>
     filter (\<lambda>m. m = 4 \<or> m = 8) (parent_mask_order first upper_bound ports) = [4,8])"
  by eval+

text \<open>A unary receiver overwrites exactly its own pair of slots. The
physical incidence proof must separately establish that each unary shared
mask occurs at most once in the receiver list.\<close>

lemma parent_binary_cases: "(b::nat) < 2 \<Longrightarrow> b = 0 \<or> b = 1"
  by arith

lemma parent_unary_other_step:
  assumes target: "shared_target \<in> {4,8}" "bit_index < 2"
    and other: "shared \<noteq> shared_target"
    and step: "parent_accumulate shared fixed center right table = Some updated"
  shows "updated ((if shared_target = 4 then 8 else 10) + bit_index) =
    table ((if shared_target = 4 then 8 else 10) + bit_index)"
  using assms parent_binary_cases[OF target(2)]
  by (auto simp: parent_accumulate_def
      rust_parent_receiver_classify_def split: if_splits)

lemma parent_unary_absent_fold:
  assumes target: "shared_target \<in> {4,8}" "bit_index < 2"
    and absent: "\<forall>input\<in>set inputs. fst input \<noteq> shared_target"
    and done_fold: "parent_fold_receivers inputs table = Some result"
  shows "result ((if shared_target = 4 then 8 else 10) + bit_index) =
    table ((if shared_target = 4 then 8 else 10) + bit_index)"
  using absent done_fold
proof (induction inputs arbitrary: table)
  case Nil then show ?case by simp
next
  case (Cons input rest)
  obtain shared fixed center right where item: "input = (shared,fixed,center,right)"
    by (cases input) auto
  obtain updated where step: "parent_accumulate shared fixed center right table = Some updated"
    and tail: "parent_fold_receivers rest updated = Some result"
    using Cons.prems unfolding item by (auto split: option.splits)
  have other: "shared \<noteq> shared_target" using Cons.prems(1) unfolding item by simp
  have no_tail: "\<forall>input\<in>set rest. fst input \<noteq> shared_target"
    using Cons.prems(1) by simp
  have unchanged: "updated ((if shared_target = 4 then 8 else 10) + bit_index) =
      table ((if shared_target = 4 then 8 else 10) + bit_index)"
    by (rule parent_unary_other_step[OF target other step])
  show ?case using Cons.IH[OF no_tail tail] unchanged by simp
qed

theorem parent_unary_slot_fold:
  assumes unique: "distinct (filter (\<lambda>m. m = 4 \<or> m = 8) (map fst inputs))"
    and member: "(shared_target, fixed, center, right) \<in> set inputs"
    and target: "shared_target \<in> {4,8}" "bit_index < 2"
    and done_fold: "parent_fold_receivers inputs table = Some result"
  shows "result ((if shared_target = 4 then 8 else 10) + bit_index) =
    rust_parent_receiver_live (fixed + bit_index) center"
  using unique member done_fold
proof (induction inputs arbitrary: table)
  case Nil then show ?case by simp
next
  case (Cons input rest)
  obtain shared n alive side where item: "input = (shared,n,alive,side)"
    by (cases input) auto
  obtain updated where step: "parent_accumulate shared n alive side table = Some updated"
    and tail: "parent_fold_receivers rest updated = Some result"
    using Cons.prems(3) unfolding item by (auto split: option.splits)
  have tail_unique: "distinct (filter (\<lambda>m. m = 4 \<or> m = 8) (map fst rest))"
    using Cons.prems(1) unfolding item by (cases "shared = 4 \<or> shared = 8") auto
  show ?case
  proof (cases "input = (shared_target, fixed, center, right)")
    case True
    have absent: "\<forall>r\<in>set rest. fst r \<noteq> shared_target"
      using Cons.prems(1) target(1) True by (auto simp: image_iff)
    have selected: "updated ((if shared_target = 4 then 8 else 10) + bit_index) =
        rust_parent_receiver_live (fixed + bit_index) center"
      using step True item target parent_binary_cases[OF target(2)]
      by (auto simp: parent_accumulate_unary_values parent_accumulate_def rust_parent_receiver_classify_def split: if_splits)
    have unchanged: "result ((if shared_target = 4 then 8 else 10) + bit_index) =
        updated ((if shared_target = 4 then 8 else 10) + bit_index)"
      by (rule parent_unary_absent_fold[OF target absent tail])
    show ?thesis using selected unchanged by simp
  next
    case False
    have tail_member: "(shared_target, fixed, center, right) \<in> set rest"
      using Cons.prems(2) False by simp
    show ?thesis using Cons.IH[OF tail_unique tail_member tail] .
  qed
qed

corollary parent_zero_unary_receiver:
  assumes unique: "distinct (filter (\<lambda>m. m = 4 \<or> m = 8) (map fst inputs))"
    and member: "(shared_target, fixed, center, right) \<in> set inputs"
    and target: "shared_target \<in> {4,8}"
    and done_fold: "parent_fold_receivers inputs table = Some result"
    and zero_slots: "\<not> result 8" "\<not> result 9" "\<not> result 10" "\<not> result 11"
  shows "\<not> rust_parent_receiver_live fixed center \<and>
    \<not> rust_parent_receiver_live (fixed + 1) center"
  using parent_unary_slot_fold[OF unique member target, where bit_index=0, OF _ done_fold]
    parent_unary_slot_fold[OF unique member target, where bit_index=1, OF _ done_fold]
    target zero_slots by auto

lemma parent_fixed_dead_on_success:
  assumes member: "(0, fixed, center, right) \<in> set inputs"
    and done_fold: "parent_fold_receivers inputs table = Some result"
  shows "\<not> rust_parent_receiver_live fixed center"
  using member done_fold
proof (induction inputs arbitrary: table)
  case Nil then show ?case by simp
next
  case (Cons input rest)
  obtain shared n alive side where item: "input = (shared,n,alive,side)"
    by (cases input) auto
  obtain updated where step: "parent_accumulate shared n alive side table = Some updated"
    and tail: "parent_fold_receivers rest updated = Some result"
    using Cons.prems(2) unfolding item by (auto split: option.splits)
  show ?case
  proof (cases "input = (0, fixed, center, right)")
    case True
    show ?thesis using step True item by (auto simp: parent_accumulate_def rust_parent_receiver_classify_def split: if_splits)
  next
    case False
    have "(0, fixed, center, right) \<in> set rest" using Cons.prems(1) False by simp
    from Cons.IH[OF this tail] show ?thesis .
  qed
qed


theorem parent_verified_unary_dead:
  assumes completed: "parent_fold_receivers inputs table = Some result"
    and zero: "parent_empty_discrepancy result = 0"
    and member: "(shared,fixed,center,right) \<in> set inputs"
    and unique: "distinct (filter (\<lambda>m. m = 4 \<or> m = 8) (map fst inputs))"
    and unary: "shared \<in> {4,8}"
  shows "\<not> rust_parent_receiver_live fixed center \<and>
       \<not> rust_parent_receiver_live (fixed+1) center"
  by (rule parent_zero_unary_receiver[OF unique member unary completed];
      rule parent_empty_discrepancy_zero[OF zero]; simp)

end
