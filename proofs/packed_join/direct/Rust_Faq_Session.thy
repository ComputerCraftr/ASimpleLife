theory Rust_Faq_Session
  imports Rust_Faq_Schedule
begin

text \<open>This payload projection checks the imported caller's guards and accounting.
It does not establish the provenance of a memo payload or the physical reader.\<close>

lemma rust_faq_session_cancelled:
  "rust_faq_session_caller enabled budget limit True origin_ok root_ok memo_match memo_cancel level usize_max valid post_cancel epoch_ok memo_value fresh_value = None"
  by (simp add: rust_faq_session_caller_def)

lemma rust_faq_session_epoch_refusal:
  assumes "\<not> memo_match" "\<not> epoch_ok"
  shows "rust_faq_session_caller enabled budget limit cancelled origin_ok root_ok memo_match memo_cancel level usize_max valid post_cancel epoch_ok memo_value fresh_value = None"
  using assms by (simp add: rust_faq_session_caller_def split: option.splits)

lemma rust_faq_session_late_cancel_refusal:
  assumes "\<not> memo_match" "post_cancel"
  shows "rust_faq_session_caller enabled budget limit cancelled origin_ok root_ok memo_match memo_cancel level usize_max valid post_cancel epoch_ok memo_value fresh_value = None"
  using assms by (simp add: rust_faq_session_caller_def split: option.splits)

lemma rust_faq_session_debit_refusal:
  assumes "\<not> memo_match" "budget < rust_faq_fixed_reads * level"
  shows "rust_faq_session_caller enabled budget limit cancelled origin_ok root_ok memo_match memo_cancel level usize_max valid post_cancel epoch_ok memo_value fresh_value = None"
  using assms by (simp add: rust_faq_session_caller_def)

lemma rust_faq_session_memo_hit:
  assumes enabled "budget \<le> limit" "budget \<le> usize_max" "budget > 0"
    "\<not> cancelled" origin_ok root_ok memo_match "\<not> memo_cancel"
  shows "rust_faq_session_caller enabled budget limit cancelled origin_ok root_ok memo_match memo_cancel level usize_max valid post_cancel epoch_ok memo_value fresh_value = Some memo_value"
  using assms by (simp add: rust_faq_session_caller_def)

lemma rust_faq_session_cold_accepts:
  assumes enabled "budget \<le> limit" "budget \<le> usize_max" "budget > 0"
    "\<not> cancelled" origin_ok root_ok "\<not> memo_match" "level \<le> usize_max"
    valid "\<not> post_cancel" epoch_ok
    "rust_faq_required_budget + rust_faq_fixed_reads * level \<le> budget"
  shows "rust_faq_session_caller enabled budget limit cancelled origin_ok root_ok memo_match memo_cancel level usize_max valid post_cancel epoch_ok memo_value fresh_value = Some fresh_value"
proof -
  have debit: "rust_faq_fixed_reads * level \<le> budget" using assms by arith
  have bounded: "rust_faq_fixed_reads * level \<le> usize_max" using debit assms by arith
  have remaining: "rust_faq_required_budget \<le> budget - rust_faq_fixed_reads * level" using assms by arith
  show ?thesis using assms debit bounded remaining
    by (simp add: rust_faq_session_caller_def rust_faq_guarded_schedule_def rust_faq_preflight_def)
qed

end
