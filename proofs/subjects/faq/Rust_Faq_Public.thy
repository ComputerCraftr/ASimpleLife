theory Rust_Faq_Public
  imports Rust_Faq_Caller_Exact
begin

text \<open>The borrowed context has one private memo and the Rust caller is
checked against the shared source. These theorems state only the guarded
four-tick marked query; no ordinary Life successor is implied. The fallback
is the checked literal chart and may do more work than the fast-path budget.\<close>

theorem rust_faq_public_query_fast:
  "rust_faq_public_query True True (Some value) before_ok literal after_ok = Some value"
  by (simp add: rust_faq_public_query_def)

theorem rust_faq_public_query_literal_fallback:
  "rust_faq_public_query True True None True (Some value) True = Some value"
  by (simp add: rust_faq_public_query_def)

theorem rust_faq_public_query_refuses_invalid_or_cancelled:
  "rust_faq_public_query False valid fast before_ok literal after_ok = None"
  "rust_faq_public_query origin_ok False fast before_ok literal after_ok = None"
  "rust_faq_public_query True True None False literal after_ok = None"
  "rust_faq_public_query True True None True literal False = None"
  by (simp_all add: rust_faq_public_query_def)


theorem rust_faq_public_query_exact_same_sample:
  fixes wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and words: "length words = 4"
    and input: "\<And>x y. x < 16 \<Longrightarrow> y < 16 \<Longrightarrow>
      reader (x,y) = rust_literal_initial words (x,y)"
  shows "rust_faq_public_query True True None True
      (rust_literal_checked_result frame seam marks
        (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb)) True =
    Some (faq_physical_table frame reader wa wb)"
    and "rust_faq_public_query True True (Some (faq_physical_table frame reader wa wb))
      before_ok literal after_ok = Some (faq_physical_table frame reader wa wb)"
  using rust_faq_literal_optimized_same_sample[OF valid words input, where wa=wa and wb=wb]
  by (simp_all add: rust_faq_public_query_def)

end
