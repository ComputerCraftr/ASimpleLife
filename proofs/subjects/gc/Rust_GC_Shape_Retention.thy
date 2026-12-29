theory Rust_GC_Shape_Retention
  imports Rust_GC_Retry_Identity
begin

text \<open>The source importer checks the three actual loop bodies. These laws
assume exact control-byte matching, disjoint live/deleted/empty_lanes lanes and an
exclusive table owner while the saved mask is live. They do not establish a
caller lifetime, the SWAR mask implementation, or that a callback is pure.\<close>

lemma rust_shape_full_group_untouched:
  "rust_shape_cleanup_mask {} deleted = {}"
  by (simp add: rust_shape_cleanup_mask_def)

lemma rust_shape_mask_only_deleted:
  "rust_shape_cleanup_mask empty_lanes deleted \<subseteq> deleted"
  by (auto simp: rust_shape_cleanup_mask_def)

lemma rust_shape_cleanup_probe_unchanged:
  assumes "lane \<in> rust_shape_cleanup_mask empty_lanes deleted"
    and "lane \<notin> matches"
  shows "rust_shape_probe matches (rust_shape_cleanup_empty empty_lanes lane) =
    rust_shape_probe matches empty_lanes"
  using assms by (auto simp: rust_shape_cleanup_mask_def rust_shape_cleanup_empty_def rust_shape_probe_def)

lemma rust_shape_cleanup_once:
  assumes "lane \<in> deleted"
  shows "lane \<notin> rust_shape_cleanup_deleted deleted lane"
    and "rust_shape_cleanup_deleted deleted lane \<subset> deleted"
  using assms by (auto simp: rust_shape_cleanup_deleted_def psubsetI)

lemma rust_shape_cleanup_budget:
  assumes "4 \<le> budget"
  shows "budget - rust_shape_cleanup_cost < budget"
  using assms by (simp add: rust_shape_cleanup_cost_def)

lemma rust_shape_chain_unchanged:
  assumes "\<And>i. i < length groups \<Longrightarrow> before (groups ! i) = after (groups ! i)"
  shows "map before groups = map after groups"
  using assms by (simp add: list_eq_iff_nth_eq)

text \<open>If an insertion changes a lane saved for later clearing, a stale
mask can erase it. The source relies on exclusive ownership and cursor discard
before release; no concurrent insert safety is claimed.\<close>
lemma rust_shape_stale_mask_unsafe:
  "rust_shape_cleanup_empty {} lane = {lane}"
  by (simp add: rust_shape_cleanup_empty_def)

lemma rust_shape_live_controls_preserved:
  assumes index: "lane < length controls" and deleted: "controls ! lane = 254"
    and live_tag: "tag \<noteq> 254" "tag \<noteq> 128"
  shows "rust_shape_matching (rust_shape_clear_lane controls lane) tag =
    rust_shape_matching controls tag"
  using assms by (auto simp: rust_shape_matching_def rust_shape_clear_lane_def nth_list_update)

lemma rust_shape_existing_empty_preserved:
  assumes "lane < length controls" "rust_shape_matching controls 128 \<noteq> {}"
  shows "rust_shape_matching (rust_shape_clear_lane controls lane) 128 \<noteq> {}"
  using assms by (auto simp: rust_shape_matching_def rust_shape_clear_lane_def nth_list_update)

lemma rust_shape_stale_insert_erased:
  assumes "lane < length controls" "tag \<noteq> 128"
  shows "lane \<in> rust_shape_matching (controls[lane := tag]) tag"
    and "lane \<notin> rust_shape_matching (rust_shape_clear_lane (controls[lane := tag]) lane) tag"
  using assms by (auto simp: rust_shape_matching_def rust_shape_clear_lane_def nth_list_update)

text \<open>These compose group observations through the same first-resolved
lookup structure. The candidate-order and callback results must remain stable;
the source's low-bit iteration and callback purity remain separate premises.\<close>
lemma rust_shape_group_result_preserved:
  assumes "lane < length controls" "controls ! lane = 254"
    "tag \<noteq> 254" "tag \<noteq> 128" "rust_shape_matching controls 128 \<noteq> {}"
  shows "rust_shape_group_result (rust_shape_matching (rust_shape_clear_lane controls lane) tag) hits
      (rust_shape_matching (rust_shape_clear_lane controls lane) 128) =
    rust_shape_group_result (rust_shape_matching controls tag) hits (rust_shape_matching controls 128)"
  using rust_shape_live_controls_preserved[OF assms(1-4)]
    rust_shape_existing_empty_preserved[OF assms(1,5)] assms(5)
  by (simp add: rust_shape_group_result_def)

lemma rust_shape_lookup_replaced_group:
  assumes "i < length groups" "groups ! i = replacement"
  shows "rust_shape_lookup_groups (groups[i := replacement]) = rust_shape_lookup_groups groups"
proof -
  have "groups[i := replacement] = groups"
    using assms by (metis list_update_id)
  then show ?thesis by simp
qed

text \<open>The owned-return source check covers the Session arm in either
shape phase. It does not by itself establish that no other owner exposes the
same table or that a stale cursor cannot be copied elsewhere.\<close>
lemma rust_shape_return_discards_cursor:
  "rust_shape_return_cursor True cursor = None"
  by (simp add: rust_shape_return_cursor_def)

text \<open>The tag bound uses the source-checked unsigned arithmetic projection.
The mask progress fact applies when the saved lane set is finite and faithfully
represents the still-pending deleted lanes; exclusive ownership is assumed.\<close>
lemma rust_shape_tag_is_live_control:
  "rust_shape_tag hash < 128"
  "rust_shape_tag hash \<noteq> 128"
  "rust_shape_tag hash \<noteq> 254"
  by (simp_all add: rust_shape_tag_def)

lemma rust_shape_mask_card_progress:
  assumes "finite lanes" "lane \<in> lanes"
  shows "card (rust_shape_cleanup_deleted lanes lane) + 1 = card lanes"
proof -
  have positive: "0 < card lanes" using assms by (auto simp: card_gt_0_iff)
  show ?thesis using assms positive
    by (simp add: rust_shape_cleanup_deleted_def card_Diff_singleton)
qed


text \<open>A pending vacancy at an admitted revision becomes stale after a
source-checked control mutation. The natural projection assumes the usual
unsigned interpretation of the Rust u64 operations. This local result does
not establish that every possible table mutation routes through touch.\<close>
lemma rust_shape_revision_touch_invalidates:
  assumes "saved < 2^64 - 1"
  shows "rust_shape_revision_current (rust_shape_revision_touch saved) \<noteq> Some saved"
  using assms
  by (auto simp: rust_shape_revision_touch_def rust_shape_revision_current_def min_def split: if_splits)

lemma rust_shape_prepared_rejects_touched_revision:
  assumes "saved < 2^64 - 1"
  shows "\<not> rust_shape_prepared_current (rust_shape_revision_touch saved) saved in_bounds vacant"
  using rust_shape_revision_touch_invalidates[OF assms]
  by (simp add: rust_shape_prepared_current_def)

lemma rust_shape_prepared_rejects_saturated_revision:
  "\<not> rust_shape_prepared_current (2^64 - 1) saved in_bounds vacant"
  by (simp add: rust_shape_prepared_current_def rust_shape_revision_current_def)

end
