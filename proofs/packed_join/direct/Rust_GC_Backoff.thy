theory Rust_GC_Backoff
  imports Rust_GC_Reserved
begin

text \<open>This source projection checks the retry guard, two cancellation checks,
  decrement and reclamation call. The scheduler and collector remain opaque:
  binding counts, assignment and macro use are checked within the imported
  method. The bound assumes the checked arithmetic inputs are the actual values;
  their termination, allocation behaviour and preservation of the represented
  Life board are not established here. The bound counts admitted retries
  across a request, assuming all other events return and preserve the cap.\<close>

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

theorem rust_backoff_actual_step_decreases_cap:
  assumes "0 < rust_backoff_step desired cap level"
  shows "rust_backoff_next (rust_backoff_step desired cap level) < cap"
proof -
  have "rust_backoff_step desired cap level \<le> cap"
    by (simp add: rust_backoff_step_def)
  then show ?thesis using assms by (simp add: rust_backoff_next_def; arith)
qed

theorem rust_backoff_varying_retry_well_founded:
  "wf {(newcap, cap). \<exists>desired level. 0 < rust_backoff_step desired cap level \<and>
     newcap = rust_backoff_next (rust_backoff_step desired cap level)}"
  apply (rule wf_subset[OF wf_less])
  using rust_backoff_actual_step_decreases_cap by auto

theorem rust_backoff_cancel_blocks_continuation:
  "cancelled_before \<or> cancelled_after \<Longrightarrow> \<not> rust_backoff_continue cancelled_before cancelled_after"
  by (simp add: rust_backoff_continue_def)

theorem rust_backoff_rollback_projection:
  "rust_gc_restore_segment root x y generation centered = (root,x,y,generation,centered,None,None)"
  by (simp add: rust_gc_restore_segment_def)


text \<open>The importer also checks that the retry cap is initialized once
  outside the request loop and that its only write is the admitted retry
  assignment. The following trace permits arbitrary non-retry events between
  retries. It bounds their count across a request provided those events return
  and preserve the cap; it does not prove scheduler or collector termination.\<close>

inductive gc_backoff_trace :: "nat \<Rightarrow> (bool \<times> nat \<times> nat) list \<Rightarrow> nat \<Rightarrow> bool" where
  empty_trace: "gc_backoff_trace cap [] cap"
| other: "gc_backoff_trace cap events final \<Longrightarrow>
    gc_backoff_trace cap ((False, desired, level) # events) final"
| retry: "0 < rust_backoff_step desired cap level \<Longrightarrow>
    gc_backoff_trace (rust_backoff_next (rust_backoff_step desired cap level)) events final \<Longrightarrow>
    gc_backoff_trace cap ((True, desired, level) # events) final"

primrec gc_retry_count :: "(bool \<times> nat \<times> nat) list \<Rightarrow> nat" where
  "gc_retry_count [] = 0"
| "gc_retry_count (event # events) =
    (if fst event then Suc (gc_retry_count events) else gc_retry_count events)"

theorem rust_backoff_request_retry_bound:
  assumes "gc_backoff_trace initial events final"
  shows "gc_retry_count events + final \<le> initial"
  using assms
proof (induction rule: gc_backoff_trace.induct)
  case (empty_trace cap)
  show ?case by simp
next
  case (other cap events final desired level)
  show ?case using other.IH by simp
next
  case (retry desired cap level events final)
  have less: "rust_backoff_next (rust_backoff_step desired cap level) < cap"
    by (rule rust_backoff_actual_step_decreases_cap[OF retry.hyps(1)])
  have bound: "Suc (gc_retry_count events + final) \<le> cap"
    using retry.IH less by arith
  show ?case using bound by simp
qed

theorem rust_backoff_request_retries_bounded:
  assumes "gc_backoff_trace initial events final"
  shows "gc_retry_count events \<le> initial"
  using rust_backoff_request_retry_bound[OF assms] by arith

end
