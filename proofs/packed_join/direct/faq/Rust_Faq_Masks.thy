theory Rust_Faq_Masks
  imports Rust_Faq_Initialization
begin

unbundle bit_operations_syntax

text \<open>The tables are evaluated from the bounded source fold and the
count_ones guard by the typed importer. This finite certificate compares them
to an independent bit and cardinality specification; it does not establish
the mutable reader, caller fallback, or dispatcher refinement.\<close>

lemma rust_faq_masks_certificate:
  "list_all (\<lambda>p. list_all (\<lambda>a. bit (rust_faq_assignment_masks ! p) a = bit a p) [0..<64]) [0..<6]
   \<and> list_all (\<lambda>a. rust_faq_admissible_lanes ! a =
       (2 \<le> length (filter (bit a) [0..<6]) \<and> length (filter (bit a) [0..<6]) \<le> 4)) [0..<64]"
  by eval

theorem rust_faq_assignment_mask_bit:
  assumes "p < 6" "a < 64"
  shows "bit (rust_faq_assignment_masks ! p) a = bit a p"
  using rust_faq_masks_certificate assms by (auto simp: list_all_iff)

theorem rust_faq_admissible_context:
  assumes "a < 64"
  shows "rust_faq_admissible_lanes ! a =
    (2 \<le> length (filter (bit a) [0..<6]) \<and> length (filter (bit a) [0..<6]) \<le> 4)"
  using rust_faq_masks_certificate assms by (auto simp: list_all_iff)

end
