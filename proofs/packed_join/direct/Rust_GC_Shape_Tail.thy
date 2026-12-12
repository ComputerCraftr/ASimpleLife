theory Rust_GC_Shape_Tail
  imports Rust_GC_Mark
begin

text \<open>The importer checks the Rust loop, driver, and its post-compaction call
position. Each capacity in this model is the actual segment capacity in bytes
(capacity times size_of::<T>); the vector directory remains allocated. The
model assumes valid Rust arithmetic, exact segment storage accounting, and that
compaction has already published all live rows and invalidated epoch-bound
state. It does not prove those preceding operations or allocator latency.\<close>

lemma rust_shape_tail_slice_budget:
  assumes "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
  shows "remaining \<le> budget"
    "length capacities - length kept \<le> budget"
  using assms by (auto simp: rust_shape_tail_slice_def Let_def)

lemma rust_shape_tail_slice_exact:
  assumes "rust_shape_tail_required live \<le> length capacities"
    "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
  shows "kept = take (length capacities - min budget (length capacities - rust_shape_tail_required live)) capacities"
    "released = sum_list (drop (length kept) capacities)"
    "remaining + (length capacities - length kept) = budget"
    "rust_shape_tail_required live \<le> length kept"
  using assms by (auto simp: rust_shape_tail_slice_def Let_def min_def split: if_splits)

lemma rust_shape_tail_slice_preserves_live_segment:
  assumes "rust_shape_tail_required live \<le> length capacities"
    "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
    "i < rust_shape_tail_required live"
  shows "kept ! i = capacities ! i"
  using rust_shape_tail_slice_exact[OF assms(1,2)] assms(3)
  by (simp add: nth_take)

lemma rust_shape_tail_preserves_live_content:
  assumes "rust_shape_tail_required live \<le> length segments"
    "i < rust_shape_tail_required live"
  shows "take (length segments - min budget (length segments - rust_shape_tail_required live)) segments ! i = segments ! i"
  using assms by (simp add: nth_take min_def split: if_splits)

lemma rust_shape_tail_bytes_conserved:
  assumes "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
  shows "sum_list kept + released = sum_list capacities"
  using assms by (auto simp: rust_shape_tail_slice_def Let_def sum_list_append[symmetric])

text \<open>The projected operation has no root or epoch argument; this frame fact
is conditional on the source-level isolation checked by the importer.\<close>
lemma rust_shape_tail_root_epoch_frame:
  assumes "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
  shows "(root, epoch, rust_shape_tail_slice live budget capacities) =
    (root, epoch, (remaining, kept, released))"
  using assms by simp

lemma rust_shape_tail_slice_4096:
  assumes "budget \<le> rust_gc_slice_units"
    "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
  shows "length capacities - length kept \<le> 4096"
  using rust_shape_tail_slice_budget[OF assms(2)] assms(1)
  by (simp add: rust_gc_slice_units_def)

end
