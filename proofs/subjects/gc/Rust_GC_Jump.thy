theory Rust_GC_Jump
  imports Rust_GC_Reserved
begin

text \<open>The new admission branch is a bounded arithmetic projection. The
  checked one-tick geometry and later stream ownership remain separate.\<close>

theorem rust_short_continuation_new_branch_bounded:
  "rust_short_continuation whole False n multiply_ok one \<Longrightarrow>
    whole \<and> 2 \<le> n \<and> n \<le> 4 \<and> multiply_ok \<and> one"
  by (auto simp: rust_short_continuation_def; linarith)

theorem rust_short_continuation_preserves_old_acceptance:
  "rust_short_continuation whole True n multiply_ok one = whole"
  by (simp add: rust_short_continuation_def)

theorem rust_short_continuation_requires_whole_generation:
  "rust_short_continuation whole old n multiply_ok one \<Longrightarrow> whole"
  by (simp add: rust_short_continuation_def)

text \<open>The imported projection concerns admission, committed boundary selection,
  and error progress. The inner synchronous jump remains opaque; these facts
  do not establish its correctness, latency, or a bound on the whole poll.\<close>

theorem rust_jump_admission_requires_root_and_no_overflow:
  "rust_jump_admit root no_overflow \<Longrightarrow> root \<and> no_overflow"
  by (simp add: rust_jump_admit_def)

theorem rust_jump_mark_requires_safe_owned_root:
  "rust_jump_mark safe root_count root_equal pressure \<Longrightarrow>
   safe \<and> root_count \<and> root_equal \<and> pressure"
  by (simp add: rust_jump_mark_def)

theorem rust_jump_failed_subrequest_preserves_reported_progress:
  "rust_jump_rebase start requested reached = (start, requested, reached - start, reached)"
  by (simp add: rust_jump_rebase_def)

text \<open>This concerns the phase field of the checked setter; retained pool
  ownership, completion of preparation, and polling liveness are separate.\<close>
theorem rust_jump_preparing_preserves_phase:
  "rust_jump_phase_after enabled prepared True owned below phase advance = phase"
  by (simp add: rust_jump_phase_after_def)

theorem rust_jump_phase_changes_only_when_unreserved:
  "rust_jump_phase_after enabled prepared preparing owned below phase advance \<noteq> phase \<Longrightarrow>
   enabled \<and> \<not> prepared \<and> \<not> preparing \<and> owned \<and> below"
  by (auto simp: rust_jump_phase_after_def split: if_splits)

end
