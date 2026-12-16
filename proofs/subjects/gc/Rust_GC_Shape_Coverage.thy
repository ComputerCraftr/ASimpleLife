theory Rust_GC_Shape_Coverage
  imports Rust_Import
begin

text \<open>This is the entry guard for the actual shape-mark loop. It does
  not assert that the backing words are current or initialized, that their
  length remains unchanged, or that a completed traversal marks the closure.\<close>
theorem rust_gc_shape_guard_covers_row:
  assumes needed: "rust_gc_shape_words_needed count max_nat = Some nwords"
    and ready: "rust_gc_shape_words_proceed observed nwords"
    and row: "index < count"
  shows "index div 64 < observed"
proof -
  obtain k where count: "count = Suc k" using row by (cases count) auto
  have below: "index \<le> k" using row count by simp
  have div_bound: "index div 64 \<le> k div 64" by (rule div_le_mono[OF below])
  have ceiling: "(count + 63) div 64 = k div 64 + 1"
    using count by simp
  have nwords: "nwords = (count + 63) div 64"
    using needed by (auto simp: rust_gc_shape_words_needed_def split: if_splits)
  have observed: "observed = nwords"
    using ready by (simp add: rust_gc_shape_words_proceed_def)
  show ?thesis using div_bound ceiling nwords observed by linarith
qed

end
