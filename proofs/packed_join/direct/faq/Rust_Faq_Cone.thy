theory Rust_Faq_Cone
  imports Rust_Import
begin

text \<open>The Rust backward support construction is evaluated from its parsed
bounded loops. This certificate is a geometric specification of the support;
it does not yet establish the forward contraction, source reads, frame guard,
coefficients, or fallback.\<close>

definition faq_cone_spec :: "nat \<Rightarrow> nat \<Rightarrow> bool" where
  "faq_cone_spec tick lane \<longleftrightarrow>
    tick < 5 \<and> lane < 256 \<and>
    abs (int (lane div 16) - 7) \<le> int (4 - tick) \<and>
    (abs (int (lane mod 16) - 6) \<le> int (4 - tick) \<or>
     abs (int (lane mod 16) - 8) \<le> int (4 - tick))"

lemma rust_faq_support_certificate:
  "list_all (\<lambda>tick. list_all (\<lambda>lane.
      (lane \<in> set (rust_faq_required ! tick)) = faq_cone_spec tick lane)
      [0..<256]) [0..<5]"
  by eval

theorem rust_faq_source_support_refines:
  assumes "tick < 5" "lane < 256"
  shows "(lane \<in> set (rust_faq_required ! tick)) = faq_cone_spec tick lane"
  using rust_faq_support_certificate assms by (simp add: list_all_iff)

end
