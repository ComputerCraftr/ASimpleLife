theory Rust_GC_Pressure
  imports Rust_GC_Reserved
begin

text \<open>These projections assume that accounted after-release bytes are accurate,
active-table updates are transactional, and keys and cached values remain
immutable. The eight supplied byte counts denote the exact allocated bytes of
the checked non-jump tables; allocator accounting, table internals, and the
scheduler refinement remain separate obligations.\<close>

lemma rust_pressure_success_fits:
  assumes "rust_pressure_preflight retained transient bytes limit word_limit releasable secondary result_bytes enabled after"
  shows "rust_pressure_fits retained transient bytes limit word_limit \<or> rust_pressure_fits after transient bytes limit word_limit"
  using assms unfolding rust_pressure_preflight_def by (auto split: if_splits)

lemma rust_pressure_release_success_fits:
  assumes "\<not> rust_pressure_fits retained transient bytes limit word_limit"
    "rust_pressure_preflight retained transient bytes limit word_limit releasable secondary result_bytes enabled after"
  shows "after + transient + bytes \<le> limit" "after + transient + bytes \<le> word_limit"
  using rust_pressure_success_fits[OF assms(2)] assms(1) unfolding rust_pressure_fits_def by blast+

lemma rust_pressure_insufficient_refusal:
  assumes "\<not> rust_pressure_fits retained transient bytes limit word_limit"
    "\<not> (releasable \<noteq> 0 \<and> releasable \<le> retained \<and> rust_pressure_fits (retained - releasable) transient bytes limit word_limit)"
    "\<not> (secondary \<noteq> 0 \<and> releasable + secondary \<le> retained \<and> rust_pressure_fits (retained - releasable - secondary) transient bytes limit word_limit)"
    "\<not> (enabled \<and> result_bytes \<noteq> 0 \<and> releasable + result_bytes \<le> retained \<and> rust_pressure_fits (retained - releasable - result_bytes) transient bytes limit word_limit)"
  shows "\<not> rust_pressure_preflight retained transient bytes limit word_limit releasable secondary result_bytes enabled after"
  using assms by (simp add: rust_pressure_preflight_def)

lemma rust_pressure_secondary_selected:
  assumes "\<not> rust_pressure_fits retained transient bytes limit word_limit"
    "secondary \<noteq> 0" "releasable + secondary \<le> retained"
    "rust_pressure_fits (retained - releasable - secondary) transient bytes limit word_limit"
    "rust_pressure_fits after transient bytes limit word_limit"
  shows "rust_pressure_preflight retained transient bytes limit word_limit releasable secondary result_bytes enabled after"
  using assms by (simp add: rust_pressure_preflight_def)

lemma rust_pressure_secondary_exact_accounting:
  assumes "secondary \<noteq> 0" "releasable + secondary \<le> retained"
    "rust_pressure_fits (retained - releasable - secondary) transient bytes limit word_limit"
  shows "rust_pressure_preflight retained transient bytes limit word_limit releasable secondary result_bytes enabled
    (retained - releasable - secondary)"
  using assms by (auto simp: rust_pressure_preflight_def split: if_splits)

lemma rust_pressure_secondary_bytes_eight:
  "rust_pressure_secondary_bytes [root, overlap, oriented, materialized, structural, packed, shells, bounds] =
   root + overlap + oriented + materialized + structural + packed + shells + bounds"
  by (simp add: rust_pressure_secondary_bytes_def algebra_simps)

lemma rust_pressure_secondary_preserves_resident_and_active:
  "rust_pressure_secondary_release active resident secondary =
    (active, resident, map (\<lambda>_. 0) secondary)"
  by (simp add: rust_pressure_secondary_release_def)

lemma rust_pressure_secondary_releases_accounted_bytes:
  "rust_pressure_secondary_bytes (map (\<lambda>_. 0) secondary) = 0"
  by (induction secondary) (simp_all add: rust_pressure_secondary_bytes_def)

lemma rust_pressure_default_presence_survives_secondary_release:
  assumes "rust_pressure_present_default active resident future_pin_ok"
  shows "rust_pressure_present_default (fst (rust_pressure_secondary_release active resident secondary))
    (fst (snd (rust_pressure_secondary_release active resident secondary))) future_pin_ok"
  using assms by (simp add: rust_pressure_secondary_release_def)

lemma rust_pressure_active_growth_requires_budget_or_reclaim:
  assumes "rust_pressure_active_admit required permitted reclaimed reserve_ok insert_ok"
    "required \<noteq> 0" "\<not> permitted"
  shows "reclaimed" "reserve_ok" "insert_ok"
  using assms by (auto simp: rust_pressure_active_admit_def)

lemma rust_pressure_active_denial_never_publishes:
  assumes "required \<noteq> 0" "\<not> permitted" "\<not> reclaimed"
  shows "\<not> rust_pressure_active_admit required permitted reclaimed reserve_ok insert_ok"
  using assms by (simp add: rust_pressure_active_admit_def)

lemma rust_pressure_release_preserves_active:
  "fst (rust_pressure_release active resident) = active"
  by (simp add: rust_pressure_release_def)

lemma rust_pressure_presence_requires_active_or_pin:
  assumes "rust_pressure_present active resident pin_ok future_pin_ok"
  shows "active \<or> (resident \<and> pin_ok) \<or> future_pin_ok"
  using assms by (simp add: rust_pressure_present_def)

lemma rust_pressure_resident_hit_requires_pin:
  assumes "rust_pressure_present False resident pin_ok False"
  shows "resident \<and> pin_ok"
  using assms by (simp add: rust_pressure_present_def)


text \<open>The source importer binds the active-table insertion, the failure
  setter and predicate, publication ordering, and the recursive lane's check
  before notification. The delivery projection assumes table rejection sets
  the checked persistent failure flag and opaque publication callbacks do not
  clear it. Its Booleans describe attempted publication and notification,
  not their successful storage, later retention, or scheduler liveness.\<close>

theorem rust_pressure_failed_pin_blocks_delivery:
  "failed_before \<Longrightarrow> rust_pressure_delivery failed_before pin_ok resident_allowed failed_after = (False,False,False)"
  "\<not> pin_ok \<Longrightarrow> rust_pressure_delivery failed_before pin_ok resident_allowed failed_after = (False,False,False)"
  by (simp_all add: rust_pressure_delivery_def)

theorem rust_pressure_failure_blocks_notification:
  assumes "failed_after"
  shows "\<not> snd (snd (rust_pressure_delivery failed_before pin_ok resident_allowed failed_after))"
  using assms by (auto simp: rust_pressure_delivery_def split: if_splits)

theorem rust_pressure_notification_requires_active_pin:
  assumes "snd (snd (rust_pressure_delivery failed_before pin_ok resident_allowed failed_after))"
  shows "\<not> failed_before \<and> pin_ok \<and> \<not> failed_after"
  using assms by (auto simp: rust_pressure_delivery_def split: if_splits)

end
