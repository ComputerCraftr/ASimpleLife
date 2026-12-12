theory Rust_GC_Pressure
  imports Rust_GC_Reserved
begin

text ‹These projections assume that accounted after-release bytes are accurate,
active-table updates are transactional, and keys and cached values remain
immutable. They do not establish allocator accounting or table internals.›

lemma rust_pressure_success_fits:
  assumes "rust_pressure_preflight retained transient bytes limit max releasable result_bytes enabled after"
  shows "rust_pressure_fits retained transient bytes limit max ∨ rust_pressure_fits after transient bytes limit max"
  using assms by (auto simp: rust_pressure_preflight_def)

lemma rust_pressure_release_success_fits:
  assumes "¬ rust_pressure_fits retained transient bytes limit max"
    "rust_pressure_preflight retained transient bytes limit max releasable result_bytes enabled after"
  shows "after + transient + bytes ≤ limit" "after + transient + bytes ≤ max"
  using assms by (auto simp: rust_pressure_preflight_def rust_pressure_fits_def)

lemma rust_pressure_insufficient_refusal:
  assumes "¬ rust_pressure_fits retained transient bytes limit max"
    "¬ (releasable ≠ 0 ∧ releasable ≤ retained ∧ rust_pressure_fits (retained - releasable) transient bytes limit max)"
    "¬ (enabled ∧ result_bytes ≠ 0 ∧ releasable + result_bytes ≤ retained ∧ rust_pressure_fits (retained - releasable - result_bytes) transient bytes limit max)"
  shows "¬ rust_pressure_preflight retained transient bytes limit max releasable result_bytes enabled after"
  using assms by (simp add: rust_pressure_preflight_def)

lemma rust_pressure_release_preserves_active:
  "fst (rust_pressure_release active resident) = active"
  by (simp add: rust_pressure_release_def)

lemma rust_pressure_presence_requires_active_or_pin:
  assumes "rust_pressure_present active resident pin_ok future_pin_ok"
  shows "active ∨ (resident ∧ pin_ok) ∨ future_pin_ok"
  using assms by (simp add: rust_pressure_present_def)

lemma rust_pressure_resident_hit_requires_pin:
  assumes "rust_pressure_present False resident pin_ok False"
  shows "resident ∧ pin_ok"
  using assms by (simp add: rust_pressure_present_def)

end
