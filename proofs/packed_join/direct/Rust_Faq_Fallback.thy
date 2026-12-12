theory Rust_Faq_Fallback
  imports Rust_Faq_Response
begin

text \<open>This source-directed per-iteration decision treats the optimized
solver, physical sample, and literal evaluator as fallible parameters. It
captures refusal, error propagation, and reuse of the copied chart. It does
not assert that either evaluator returns the correct Life response.\<close>

theorem rust_faq_fallback_optimized:
  "enabled \<Longrightarrow> candidate = Some r \<Longrightarrow>
    rust_faq_fallback enabled candidate cached sample literal = Some (r,cached)"
  by (simp add: rust_faq_fallback_def)

theorem rust_faq_fallback_cached:
  assumes "\<not> enabled \<or> candidate = None" "cached = Some c"
  shows "rust_faq_fallback enabled candidate cached sample literal =
    map_option (\<lambda>r. (r,Some c)) (literal c)"
  using assms by (auto simp: rust_faq_fallback_def)

theorem rust_faq_fallback_sampled:
  assumes "\<not> enabled \<or> candidate = None" "cached = None" "sample = Some c"
  shows "rust_faq_fallback enabled candidate cached sample literal =
    map_option (\<lambda>r. (r,Some c)) (literal c)"
  using assms by (auto simp: rust_faq_fallback_def)

theorem rust_faq_fallback_refusal:
  assumes "\<not> enabled \<or> candidate = None" "cached = None" "sample = None"
  shows "rust_faq_fallback enabled candidate cached sample literal = None"
  using assms by (auto simp: rust_faq_fallback_def)

end
