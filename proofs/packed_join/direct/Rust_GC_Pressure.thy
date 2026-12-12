theory Rust_GC_Pressure
  imports Rust_GC_Reserved
begin

text \<open>These projections assume that accounted after-release bytes are accurate,
active-table updates are transactional, and keys and cached values remain
immutable. They do not establish allocator accounting or table internals.\<close>

lemma rust_pressure_success_fits:
  assumes "rust_pressure_preflight retained transient bytes limit word_limit releasable result_bytes enabled after"
  shows "rust_pressure_fits retained transient bytes limit word_limit \<or> rust_pressure_fits after transient bytes limit word_limit"
  using assms unfolding rust_pressure_preflight_def by (auto split: if_splits)

lemma rust_pressure_release_success_fits:
  assumes "\<not> rust_pressure_fits retained transient bytes limit word_limit"
    "rust_pressure_preflight retained transient bytes limit word_limit releasable result_bytes enabled after"
  shows "after + transient + bytes \<le> limit" "after + transient + bytes \<le> word_limit"
  using rust_pressure_success_fits[OF assms(2)] assms(1) unfolding rust_pressure_fits_def by blast+

lemma rust_pressure_insufficient_refusal:
  assumes "\<not> rust_pressure_fits retained transient bytes limit word_limit"
    "\<not> (releasable \<noteq> 0 \<and> releasable \<le> retained \<and> rust_pressure_fits (retained - releasable) transient bytes limit word_limit)"
    "\<not> (enabled \<and> result_bytes \<noteq> 0 \<and> releasable + result_bytes \<le> retained \<and> rust_pressure_fits (retained - releasable - result_bytes) transient bytes limit word_limit)"
  shows "\<not> rust_pressure_preflight retained transient bytes limit word_limit releasable result_bytes enabled after"
  using assms by (simp add: rust_pressure_preflight_def)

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

end
