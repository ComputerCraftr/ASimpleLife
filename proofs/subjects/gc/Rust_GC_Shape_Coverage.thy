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


text \<open>The active frame is local only within a single poll. At a Pending
boundary it is saved after the suspended parents. These laws assume valid,
initialized exclusive stack storage and do not establish shape-level descent,
node-to-shape correspondence, or that the complete marking traversal is correct.\<close>
lemma rust_gc_active_load_preserves_order:
  "case rust_gc_active_load stored of (parents, active) \<Rightarrow>
    rust_gc_active_materialize parents active = stored"
  by (cases stored rule: rev_cases)
     (simp_all add: rust_gc_active_load_def rust_gc_active_materialize_def)

lemma rust_gc_active_save_preserves_order:
  "rust_gc_active_materialize parents (Some frame) = parents @ [frame]"
  by (simp add: rust_gc_active_materialize_def)

lemma rust_gc_active_descent_can_be_saved:
  assumes "rust_gc_active_can_descend (length parents)"
  shows "length (rust_gc_active_materialize parents (Some child)) \<le> 256"
  using assms by (simp add: rust_gc_active_can_descend_def rust_gc_active_materialize_def)

lemma rust_gc_active_parent_then_child:
  "rust_gc_active_materialize (rust_gc_active_materialize parents active) (Some child) =
   rust_gc_active_materialize parents active @ [child]"
  by (simp add: rust_gc_active_materialize_def)


lemma rust_gc_active_descend_preserves_capacity:
  assumes "rust_gc_active_descend parents active child = Some (saved, Some child)"
  shows "saved = rust_gc_active_materialize parents active \<and>
         length (rust_gc_active_materialize saved (Some child)) \<le> 256"
  using assms
  by (auto simp: rust_gc_active_descend_def rust_gc_active_can_descend_def
      rust_gc_active_materialize_def Let_def split: if_splits option.splits)

lemma rust_gc_active_descend_refuses_full:
  assumes "256 \<le> length (rust_gc_active_materialize parents active)"
  shows "rust_gc_active_descend parents active child = None"
  using assms by (simp add: rust_gc_active_descend_def rust_gc_active_can_descend_def Let_def)


end
