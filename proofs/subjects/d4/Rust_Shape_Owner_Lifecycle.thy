theory Rust_Shape_Owner_Lifecycle
  imports Rust_D4_Morton
begin

text \<open>Assume valid slots and free counts, and an index callback that leaves rows and revisions untouched. These local reuse facts follow the checked slot update. They do not
establish global reachability, prefix coherence, or absence of concurrent users.\<close>

lemma packet_reuse_failure_restores_row:
  fixes rev :: "64 word"
  shows "rust_packet_shape_reuse old new False rev = (old,rev,False)"
  by (simp add: rust_packet_shape_reuse_def)

lemma packet_reuse_success_changes_revision_or_saturates:
  fixes rev :: "64 word"
  assumes "rev \<noteq> -1"
  shows "rust_packet_shape_reuse old new True rev = (new,rev+1,True) \<and> rev+1 \<noteq> rev"
  using assms by (simp add: rust_packet_shape_reuse_def)

lemma packet_reuse_saturated_revision:
  "rust_packet_shape_reuse old new True (-1) = (new,-1,True)"
  by (simp add: rust_packet_shape_reuse_def)

lemma packet_append_failure_restores_rows:
  "rust_packet_shape_append rows meta False = rows"
  by (simp add: rust_packet_shape_append_def)

lemma packet_append_preserves_live_rows:
  assumes "i < length rows"
  shows "rust_packet_shape_append rows meta True ! i = rows ! i"
  using assms by (simp add: rust_packet_shape_append_def nth_append)

lemma packet_append_publishes_new_owner:
  "rust_packet_shape_append rows meta True ! length rows = meta"
  by (simp add: rust_packet_shape_append_def)

end
