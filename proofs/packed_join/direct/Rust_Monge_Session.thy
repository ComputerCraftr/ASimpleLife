theory Rust_Monge_Session
  imports Rust_Monge_Physical
begin

text \<open>The session projection passes the remaining budget to the already
source-linked Monge solver and adds the worst-case node-read charge to a
successful result. It assumes a stable source reader and treats the solver's
response and work count as inputs; arena access and allocator behavior are
separate contracts. The usize maximum represents the target platform.\<close>

lemma rust_monge_session_read_charge:
  "rust_monge_session_reads True = 93" "rust_monge_session_reads False = 92"
  by (simp_all add: rust_monge_session_reads_def)

lemma rust_monge_session_cancelled:
  "rust_monge_session enabled budget limit True origin_ok root_ok carry level usize_max solve post_cancel epoch_ok = None"
  by (simp add: rust_monge_session_def Let_def)

lemma rust_monge_session_debit_refusal:
  assumes "budget < rust_monge_session_node_work carry level"
  shows "rust_monge_session enabled budget limit cancelled origin_ok root_ok carry level usize_max solve post_cancel epoch_ok = None"
  using assms by (simp add: rust_monge_session_def Let_def)

lemma rust_monge_session_epoch_refusal:
  assumes "\<not> epoch_ok"
  shows "rust_monge_session enabled budget limit cancelled origin_ok root_ok carry level usize_max solve post_cancel epoch_ok = None"
  using assms by (auto simp: rust_monge_session_def Let_def split: option.splits prod.splits if_splits)

lemma rust_monge_session_solver_refusal:
  assumes "solve (budget - rust_monge_session_node_work carry level) = None"
  shows "rust_monge_session enabled budget limit cancelled origin_ok root_ok carry level usize_max solve post_cancel epoch_ok = None"
  using assms by (auto simp: rust_monge_session_def Let_def split: option.splits prod.splits if_splits)

lemma rust_monge_session_success:
  assumes "enabled" "budget \<le> limit" "budget \<le> usize_max" "\<not> cancelled"
    "origin_ok" "root_ok" "level + 1 \<le> usize_max"
    "rust_monge_session_node_work carry level \<le> usize_max"
    "rust_monge_session_node_work carry level \<le> budget"
    "solve (budget - rust_monge_session_node_work carry level) = Some (value, inner_work)"
    "inner_work + rust_monge_session_node_work carry level \<le> usize_max"
    "\<not> post_cancel" "epoch_ok"
  shows "rust_monge_session enabled budget limit cancelled origin_ok root_ok carry level usize_max solve post_cancel epoch_ok =
    Some (value, inner_work + rust_monge_session_node_work carry level)"
  using assms by (simp add: rust_monge_session_def Let_def)

lemma rust_monge_session_required_budget:
  assumes "rust_monge_session_node_work carry level + required \<le> budget"
  shows "required \<le> budget - rust_monge_session_node_work carry level"
  using assms by arith

lemma rust_monge_session_success_has_space:
  assumes "rust_monge_session enabled budget limit cancelled origin_ok root_ok carry level usize_max solve post_cancel epoch_ok = Some answer"
  shows "rust_monge_session_node_work carry level \<le> budget"
    "rust_monge_session_node_work carry level \<le> usize_max" "level + 1 \<le> usize_max"
  using assms by (auto simp: rust_monge_session_def Let_def split: option.splits prod.splits if_splits)

end
