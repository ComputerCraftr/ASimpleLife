theory Rust_GC_Mark
  imports Rust_Import
begin

text \<open>The imported step is extracted from the checked-out Rust mark-word
clearing loop. Its address and zero value describe one array write; this
small theory does not claim an array-memory refinement, live-root traversal,
slot publication, cancellation, or epoch safety. The natural-number model
also requires Rust's segment-count multiplication and cursor update to fit
its 64-bit usize range when connected to an actual execution.\<close>

lemma rust_gc_mark_clear_step_exact:
  assumes "rust_gc_mark_clear_step segments cursor budget =
    Some (segment, word, value, cursor', budget')"
  shows "cursor < segments * 64" "budget > 0"
    "segment = cursor div 64" "word = cursor mod 64" "value = 0"
    "cursor' = cursor + 1" "budget' = budget - 1"
  using assms by (auto simp: rust_gc_mark_clear_step_def split: if_splits)

fun gc_mark_clear_trace :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat \<times> 64 word) list" where
  "gc_mark_clear_trace 0 segments cursor budget = []"
| "gc_mark_clear_trace (Suc fuel) segments cursor budget =
    (case rust_gc_mark_clear_step segments cursor budget of
      None \<Rightarrow> []
    | Some (segment, word, value, cursor', budget') \<Rightarrow>
        (segment, word, value) # gc_mark_clear_trace fuel segments cursor' budget')"

lemma gc_mark_clear_trace_budget:
  "length (gc_mark_clear_trace fuel segments cursor budget) \<le> budget"
proof (induction fuel arbitrary: cursor budget)
  case 0
  then show ?case by simp
next
  case (Suc fuel)
  show ?case
  proof (cases "cursor < segments * 64 \<and> 0 < budget")
    case False
    then show ?thesis by (simp add: rust_gc_mark_clear_step_def)
  next
    case True
    have bound: "length (gc_mark_clear_trace fuel segments (cursor + 1) (budget - 1)) \<le> budget - 1"
      by (rule Suc.IH)
    have successor: "Suc (budget - 1) \<le> budget" using True by arith
    show ?thesis using True bound successor by (simp add: rust_gc_mark_clear_step_def)
  qed
qed

theorem rust_gc_mark_clear_slice_at_most_4096_writes:
  "length (gc_mark_clear_trace fuel segments cursor rust_gc_slice_units) \<le> 4096"
  using gc_mark_clear_trace_budget[of fuel segments cursor rust_gc_slice_units]
  by (simp add: rust_gc_slice_units_def)

end
