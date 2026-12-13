theory Rust_GC_Retry_Identity
  imports Rust_GC_Backoff Rust_GC_Walk Rust_GC_Pressure
begin

text \<open>The flag model distinguishes the checked pre-transaction injection
  gate from budget-denial recording. The source importer checks the current
  writer inventory in its pinned modules, but does not establish that every
  possible caller outside those pinned modules respects the same discipline,
  nor the semantics of arbitrary
  allocator failures. For root remapping, correctness of the remap function
  and preservation of the represented board remain assumptions.\<close>

theorem rust_retry_injected_gate_exits_before_transaction:
  "\<not> rust_retry_gate True"
  by (simp add: rust_retry_gate_def)

theorem rust_retry_reset_and_budget_flag:
  "\<not> rust_retry_flag False" "rust_retry_flag True"
  by (simp_all add: rust_retry_flag_def)

theorem rust_retry_recorded_denial_has_budget_guard:
  "rust_retry_budget_recorded over_limit preflight_refused \<Longrightarrow> over_limit \<or> preflight_refused"
  by (simp add: rust_retry_budget_recorded_def)

theorem rust_retry_refused_preflight_was_not_initially_fit:
  assumes "\<not> rust_pressure_preflight retained transient bytes limit word_limit releasable secondary result_bytes enabled after"
  shows "\<not> rust_pressure_fits retained transient bytes limit word_limit"
  using assms by (auto simp: rust_pressure_preflight_def)

theorem rust_retry_published_root_is_walked:
  assumes run: "gc_steps ch {} (rust_walk_roots empty_nodes (rust_retry_publish_root root) dead live) M [] k"
  shows "root \<in> M"
proof -
  have reachable: "root \<in> gc_reachable ch (set empty_nodes \<union> {root} \<union> {dead,live})"
    by (auto simp: gc_reachable_def)
  show ?thesis using rust_walk_exact_on_completion[OF run] reachable
    by (simp add: rust_retry_publish_root_def)
qed

theorem rust_retry_live_root_remap_if_present:
  assumes "remap root = Some newroot"
  shows "rust_retry_remap_root remap root = [newroot]"
  using assms by (simp add: rust_retry_remap_root_def)

theorem rust_retry_missing_root_remap_is_empty:
  assumes "remap root = None"
  shows "rust_retry_remap_root remap root = []"
  using assms by (simp add: rust_retry_remap_root_def)

end
