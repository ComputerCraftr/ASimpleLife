theory Rust_Parent_Empty_Peer
  imports Rust_Parent_Extinction_Verifier
begin

text \<open>The imported decision checks an all-dead peer and all twelve local
response entries. Cancellation and budget exhaustion return None. The
connection from these entries to physical Life still depends on the source,
frame and prefix assumptions of the bounded parent sector.\<close>

lemma parent_zero_right_success:
  assumes "fst (rust_parent_zero_right xs limit cancelled work)"
  shows "\<forall>b\<in>set xs. \<not> b"
  using assms
  by (induction xs arbitrary: work) (auto split: option.splits if_splits)

lemma parent_zero_left_success:
  assumes "fst (rust_parent_zero_left xs limit cancelled work) = Some True"
  shows "\<forall>b\<in>set xs. \<not> b"
  using assms
  by (induction xs arbitrary: work) (auto split: option.splits if_splits)

lemma parent_empty_peer_success:
  assumes "fst (rust_parent_empty_check fixed right left limit cancelled) = Some True"
  shows "\<not> fixed \<and> (\<forall>b\<in>set right. \<not> b) \<and> (\<forall>b\<in>set left. \<not> b)"
proof -
  obtain initial consumed where ok: "\<not> fixed"
    and rhs: "rust_parent_zero_right right limit cancelled initial = (True, consumed)"
    and lhs: "fst (rust_parent_zero_left left limit cancelled consumed) = Some True"
    using assms unfolding rust_parent_empty_check_def
    by (auto split: option.splits prod.splits if_splits)
  have checked: "fst (rust_parent_zero_right right limit cancelled initial)" using rhs by simp
  show ?thesis using ok parent_zero_right_success[OF checked] parent_zero_left_success[OF lhs] by blast
qed

theorem parent_empty_peer_success_implies_zero:
  assumes success: "fst (rust_parent_empty_check fixed right (map table [0..<12]) limit cancelled) = Some True"
  shows "parent_empty_discrepancy table = 0"
proof -
  have dead: "\<forall>i<12. \<not> table i"
    using parent_empty_peer_success[OF success] by auto
  show ?thesis using dead
    by (auto simp: parent_empty_discrepancy_def rust_corr_zero_iff_all_factors_equal)
qed

lemma parent_empty_peer_publish_requires_success:
  assumes "rust_parent_zero_publish zero cancelled allocation_failed"
  shows "zero = Some True \<and> \<not> cancelled \<and> \<not> allocation_failed"
  using assms by (simp add: rust_parent_zero_publish_def)

lemma parent_empty_peer_refusal_uses_fallback:
  "\<not> rust_parent_zero_publish None cancelled allocation_failed"
  "\<not> rust_parent_zero_publish (Some False) cancelled allocation_failed"
  "\<not> rust_parent_zero_publish zero True allocation_failed"
  "\<not> rust_parent_zero_publish zero cancelled True"
  by (simp_all add: rust_parent_zero_publish_def)

end
