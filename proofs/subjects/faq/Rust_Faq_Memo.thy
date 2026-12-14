theory Rust_Faq_Memo
  imports Rust_Faq_Session
begin

text \<open>The payload here is the semantic forward/reverse/coefficient value;
cache-hit counters are deliberately excluded. The invariant assumes the
fresh source-linked solver supplies the stated value, equal keys denote the
same immutable source, and no unmodelled code writes the memo.\<close>

inductive_set rust_faq_memo_reachable :: "(('o,'p,'d) rust_faq_memo_key \<Rightarrow> 'a) \<Rightarrow> ((('o,'p,'d) rust_faq_memo_key \<times> 'a) option) set" for spec where
  empty: "None \<in> rust_faq_memo_reachable spec"
| publish: "memo \<in> rust_faq_memo_reachable spec \<Longrightarrow> value = spec key \<Longrightarrow> rust_faq_memo_publish memo key value epoch_ok cancelled \<in> rust_faq_memo_reachable spec"
| clear: "memo \<in> rust_faq_memo_reachable spec \<Longrightarrow> None \<in> rust_faq_memo_reachable spec"

lemma rust_faq_memo_reachable_valid:
  assumes "memo \<in> rust_faq_memo_reachable spec"
  shows "rust_faq_memo_valid spec memo"
  using assms by (induction rule: rust_faq_memo_reachable.induct)
    (auto simp: rust_faq_memo_valid_def rust_faq_memo_publish_def split: option.splits prod.splits)

lemma rust_faq_memo_hit_correct:
  assumes "memo \<in> rust_faq_memo_reachable spec"
    "rust_faq_memo_lookup memo key cancelled = Some value"
  shows "value = spec key"
  using assms(2) rust_faq_memo_reachable_valid[OF assms(1)]
  by (cases memo) (auto simp: rust_faq_memo_valid_def rust_faq_memo_lookup_def split: prod.splits if_splits)

lemma rust_faq_memo_hit_matches_all_key_fields:
  assumes "rust_faq_memo_lookup (Some (saved,value)) key cancelled = Some answer"
  shows "faq_owner saved = faq_owner key" "faq_epoch saved = faq_epoch key"
    "faq_owner_generation saved = faq_owner_generation key"
    "faq_generation saved = faq_generation key" "faq_source_origin saved = faq_source_origin key"
    "faq_chart_origin saved = faq_chart_origin key" "faq_demand saved = faq_demand key"
  using assms by (auto simp: rust_faq_memo_lookup_def split: if_splits)

lemma rust_faq_memo_rejects_recycled_owner:
  assumes "faq_owner_generation saved \<noteq> faq_owner_generation key"
  shows "rust_faq_memo_lookup (Some (saved,value)) key cancelled = None"
  using assms by (auto simp: rust_faq_memo_lookup_def)

lemma rust_faq_memo_cancelled_or_epoch_changed:
  assumes "cancelled \<or> \<not> epoch_ok"
  shows "rust_faq_memo_publish memo key value epoch_ok cancelled = memo"
  using assms by (auto simp: rust_faq_memo_publish_def)

end
