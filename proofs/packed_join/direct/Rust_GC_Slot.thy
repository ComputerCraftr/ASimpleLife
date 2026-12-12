theory Rust_GC_Slot
  imports Rust_GC_Reserved
begin

text \<open>One current-epoch segment, with a faithful summary of its 64 free
words. The caller starts at the row after the largest child in the first
segment and at zero thereafter. Bounds on bit positions and the exclusion
of marked nodes are properties of the supplied free bitmap.\<close>

theorem rust_slot_least_eligible:
  assumes summary: "\<And>v. summary v = (\<exists>i. free v i)"
      and pick: "rust_slot_pick free summary w k = Some (v,i)"
  shows "free v i \<and> (w < v \<or> (w = v \<and> k \<le> i)) \<and>
    (\<forall>u j. free u j \<longrightarrow> (w < u \<or> (w = u \<and> k \<le> j)) \<longrightarrow>
      (v < u \<or> (v = u \<and> i \<le> j)))"
proof (cases "\<exists>b. free w b \<and> k \<le> b")
  case True
  have equation: "Some (w, LEAST b. free w b \<and> k \<le> b) = Some (v,i)"
    using pick by (simp only: rust_slot_pick_def True if_True)
  have vi: "v = w" "i = (LEAST b. free w b \<and> k \<le> b)"
    using equation by (auto simp only: option.inject prod.inject)
  have hit: "free w i \<and> k \<le> i" unfolding vi(2) by (rule LeastI_ex[OF True])
  have bound: "\<And>j. free w j \<and> k \<le> j \<Longrightarrow> i \<le> j"
    unfolding vi(2) by (rule Least_le)
  show ?thesis using vi(1) hit bound by auto
next
  case False
  have later: "\<exists>u. summary u \<and> w < u"
    using pick False by (auto simp: rust_slot_pick_def split: if_splits)
  have vi: "v = (LEAST u. summary u \<and> w < u)" "i = (LEAST j. free v j)"
    using pick False later by (auto simp: rust_slot_pick_def Let_def)
  have group: "summary v \<and> w < v" unfolding vi(1) by (rule LeastI_ex[OF later])
  have exists: "\<exists>j. free v j" using group summary by auto
  have hit: "free v i" unfolding vi(2) by (rule LeastI_ex[OF exists])
  have wb: "\<And>u. summary u \<and> w < u \<Longrightarrow> v \<le> u"
    unfolding vi(1) by (rule Least_le)
  have ib: "\<And>j. free v j \<Longrightarrow> i \<le> j" unfolding vi(2) by (rule Least_le)
  have cmp: "\<And>u j. free u j \<Longrightarrow> w < u \<Longrightarrow> v \<le> u"
    by (rule wb, auto simp: summary)
  show ?thesis using False group hit ib cmp by (metis le_eq_less_or_eq)
qed

theorem rust_slot_miss_exact:
  assumes "\<And>v. summary v = (\<exists>i. free v i)"
  shows "rust_slot_pick free summary w k = None \<longleftrightarrow>
    (\<nexists>u j. free u j \<and> (w < u \<or> (w = u \<and> k \<le> j)))"
  using assms by (auto simp: rust_slot_pick_def Let_def split: if_splits)

theorem rust_slot_after_child:
  assumes "\<And>v. summary v = (\<exists>i. free v i)"
    "rust_slot_pick free summary w k = Some (v,i)"
    "k < 64" "child < 64*w+k"
  shows "child < 64*v+i"
  using rust_slot_least_eligible[OF assms(1,2)] assms(3,4) by arith

theorem rust_slot_probe_bound:
  assumes "b \<le> rust_gc_slice_units"
  shows "rust_slot_probe_budget b n \<le> 63"
    "min b 32 + 64 * rust_slot_probe_budget b n \<le> b"
  using assms unfolding rust_slot_probe_budget_def rust_gc_slice_units_def
  by (auto simp: min_def split: if_splits)

end
