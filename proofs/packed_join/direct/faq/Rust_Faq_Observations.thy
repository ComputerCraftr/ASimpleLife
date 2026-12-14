theory Rust_Faq_Observations
  imports Rust_Faq_Forward
begin

text \<open>The source-directed selection table identifies the cells written to
both marked output arrays. This does not yet bind the guard or physical source
reader and does not by itself establish the complete caller contract.\<close>

definition faq_expected_observation_sources :: "nat \<Rightarrow> (nat \<times> nat \<times> nat) list" where
  "faq_expected_observation_sources tick =
    (if tick = 2 then [(0,0,118),(0,1,120)]
     else if tick = 4 then [(1,0,118),(1,1,120)] else [])"

lemma rust_faq_observation_sources_certificate:
  "list_all (\<lambda>tick. rust_faq_observation_sources ! tick = faq_expected_observation_sources tick) [0..<5]"
  by eval

theorem rust_faq_observation_selection_refines:
  assumes "tick < 5"
  shows "rust_faq_observation_sources ! tick = faq_expected_observation_sources tick"
  using rust_faq_observation_sources_certificate assms by (simp add: list_all_iff)

end
