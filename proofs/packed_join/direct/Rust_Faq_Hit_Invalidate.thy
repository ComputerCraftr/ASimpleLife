theory Rust_Faq_Hit_Invalidate
  imports Rust_Faq_Memo
begin

text \<open>The memo model retains the complete marked payload as one value.
The source-checked hit copies that payload and changes only the four reported
work fields. The spec must be stable for the memo key: this does not establish
that arbitrary session mutation, collection, or ID reuse preserves a key's
meaning. The invalidation result below covers an actual call to the checked
experimental-state invalidate method, not every possible lifecycle event.\<close>

theorem rust_faq_memo_hit_payload_and_work:
  assumes reachable: "memo \<in> rust_faq_memo_reachable spec"
    and hit: "rust_faq_memo_lookup memo key False = Some value"
    and budget: "budget \<le> limit" "budget \<le> usize_max" "0 < budget"
  shows "rust_faq_session_caller True budget limit False True True True False
      level usize_max valid post_cancel epoch_ok (rust_faq_hit_response value) fresh =
    Some (spec key,0,0,1,True)"
proof -
  have payload_eq: "value = spec key" by (rule rust_faq_memo_hit_correct[OF reachable hit])
  show ?thesis using budget payload_eq
    by (simp add: rust_faq_session_caller_def rust_faq_hit_response_def)
qed

theorem rust_faq_memo_hit_second_cancel_refuses:
  "rust_faq_session_caller enabled budget limit cancelled origin_ok root_ok True True
      level usize_max valid post_cancel epoch_ok memo_value fresh = None"
  by (simp add: rust_faq_session_caller_def)

theorem rust_faq_explicit_invalidation_blocks_reused_key:
  "rust_faq_memo_lookup (rust_faq_memo_invalidate memo) key cancelled = None"
  by (simp add: rust_faq_memo_invalidate_def rust_faq_memo_lookup_def)


end
