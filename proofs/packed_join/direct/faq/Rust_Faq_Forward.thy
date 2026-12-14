theory Rust_Faq_Forward
  imports Rust_Faq_Cone
begin

text \<open>These factors are extracted from the Rust forward tick and neighbor
loops. This geometry certificate covers the inner loop only: it does not yet
bind the initialized source lanes, observation extraction, or guarded caller.\<close>

definition faq_geometric_factor :: "nat \<Rightarrow> nat \<times> nat \<times> nat option list" where
  "faq_geometric_factor lane = (lane, lane,
    map Some [lane - 17, lane - 16, lane - 15, lane - 1,
      lane + 1, lane + 15, lane + 16, lane + 17])"

lemma rust_faq_forward_geometry_certificate:
  "list_all (\<lambda>tick. rust_faq_factors ! tick =
    map faq_geometric_factor (rust_faq_required ! tick)) [1..<5]"
  by eval

theorem rust_faq_forward_factors_refine:
  assumes "1 \<le> tick" "tick < 5"
  shows "rust_faq_factors ! tick = map faq_geometric_factor (rust_faq_required ! tick)"
  using rust_faq_forward_geometry_certificate assms by (auto simp: list_all_iff)

end
