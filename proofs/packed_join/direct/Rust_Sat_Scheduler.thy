theory Rust_Sat_Scheduler
  imports Rust_Sat_Caller
begin

text \<open>The imported root-discovery branch returns a successful packed
result and otherwise falls through to ordinary discovery. Cache publication,
allocation, task expansion, and earlier cache or H2 exits remain outside this
small control-flow model. The test-only poison can deliberately interrupt the
fall-through and is not modelled.\<close>

theorem rust_sat_scheduler_fast_exit:
  "rust_sat_scheduler_root (Some result) continuation = result"
  by (simp add: rust_sat_scheduler_root_def)

theorem rust_sat_scheduler_refusal_continues:
  "rust_sat_scheduler_root None continuation = continuation"
  by (simp add: rust_sat_scheduler_root_def)

theorem rust_sat_scheduler_caller_refusal_continues:
  assumes "\<not> before" "rust_sat_scalar_center words 4 = None"
  shows "rust_sat_scheduler_root
    (rust_sat_caller words scalar before after dead materialize) continuation = continuation"
  by (simp only: rust_sat_caller_refusal[OF assms] rust_sat_scheduler_refusal_continues)

end
