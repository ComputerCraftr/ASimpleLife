theory Rust_GC_Backoff
  imports Rust_GC_Reserved
begin

text \<open>This source projection checks the retry guard, two cancellation checks,
  decrement and reclamation call. The scheduler and collector remain opaque:
  their termination, allocation behaviour and preservation of the represented
  Life board are not established here. The finite descent concerns consecutive
  admitted retries, not the elapsed time or completion of a whole request.\<close>

theorem rust_backoff_admission_requires_real_safe_pressure:
  assumes "rust_backoff_admit stop positive denied safe root unique"
  shows "\<not> stop" "positive" "denied" "safe" "root" "unique"
  using assms by (simp_all add: rust_backoff_admit_def)

theorem rust_backoff_positive_decreases:
  assumes "0 < previous"
  shows "rust_backoff_next previous < previous"
  using assms by (simp add: rust_backoff_next_def)

theorem rust_backoff_retry_relation_well_founded:
  "wf {(next, previous). 0 < previous \<and> next = rust_backoff_next previous}"
  apply (rule wf_subset[OF wf_less])
  using rust_backoff_positive_decreases by auto

theorem rust_backoff_cancel_blocks_continuation:
  "cancelled_before \<or> cancelled_after \<Longrightarrow> \<not> rust_backoff_continue cancelled_before cancelled_after"
  by (simp add: rust_backoff_continue_def)

theorem rust_backoff_rollback_projection:
  "rust_gc_restore_segment root x y generation centered = (root,x,y,generation,centered,None,None)"
  by (simp add: rust_gc_restore_segment_def)

end
