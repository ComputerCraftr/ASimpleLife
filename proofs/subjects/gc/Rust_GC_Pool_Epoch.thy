theory Rust_GC_Pool_Epoch
  imports Rust_Import
begin

text \<open>This law covers the checked increment used before the three pool
transfer operations. It does not prove that every possible identity mutation
uses these operations, or that an outstanding handle cannot outlive its owner.\<close>
lemma rust_gc_pool_epoch_increases:
  assumes "rust_gc_pool_next_epoch epoch = Some next_epoch"
  shows "epoch < next_epoch \<and> next_epoch \<le> 18446744073709551615"
  using assms by (auto simp: rust_gc_pool_next_epoch_def split: if_splits)

lemma rust_gc_pool_epoch_max_refuses:
  "rust_gc_pool_next_epoch 18446744073709551615 = None"
  by (simp add: rust_gc_pool_next_epoch_def)

text \<open>These are local transfer results from the checked Rust guards and
\<open>mem::take\<close>. The Boolean pair records which side owns the transferred
pool after success. It does not establish that all uses obey this protocol.\<close>

lemma rust_gc_pool_take_exclusive:
  assumes "rust_gc_pool_take epoch segments shape_claim join_published join_claim relocation_busy capacity = Some (next_epoch, owner, returned)"
  shows "epoch < next_epoch \<and> \<not> owner \<and> returned \<and> segments = 0 \<and>
    \<not> shape_claim \<and> \<not> join_published \<and> \<not> join_claim \<and>
    \<not> relocation_busy \<and> capacity > 0"
  using assms by (auto simp: rust_gc_pool_take_def rust_gc_pool_next_epoch_def split: if_splits)

lemma rust_gc_pool_install_exclusive:
  assumes "rust_gc_pool_install epoch segments shape_claim owner_capacity donor_capacity has_join legacy = Some (next_epoch, owner, donor)"
  shows "epoch < next_epoch \<and> owner \<and> \<not> donor \<and> segments = 0 \<and>
    \<not> shape_claim \<and> owner_capacity = 0 \<and> donor_capacity > 0 \<and> (has_join \<or> legacy)"
  using assms by (auto simp: rust_gc_pool_install_def rust_gc_pool_next_epoch_def split: if_splits)
end
