theory Rust_Faq_Response
  imports Rust_Faq_Marked
begin

text \<open>Source-directed publication takes two already computed marked
coefficients. The theorem exposes both trace orders and exact rejected-lane
sentinels. Connecting a mutable session reader, epoch and fallback to the
pure reader remains outside this theory.\<close>

theorem rust_faq_response_admitted:
  assumes "a < 64" "rust_faq_admissible_lanes ! a"
  shows "rust_faq_response_lane a c0 c1 =
    (faq_ordered_reference (unat c0) (unat c1),
     faq_ordered_reference (unat c1) (unat c0), (c0,c1))"
  using assms by (simp add: rust_faq_response_lane_def rust_faq_trace_matches_ordered_reference)

theorem rust_faq_response_rejected:
  assumes "a < 64" "\<not> rust_faq_admissible_lanes ! a"
  shows "rust_faq_response_lane a c0 c1 = (255,255,(0,0))"
  using assms by (simp add: rust_faq_response_lane_def)

theorem rust_faq_response_marked_coefficients:
  fixes n0 n1 :: "16 word"
  assumes "a < 64" "rust_faq_admissible_lanes ! a"
  shows "rust_faq_response_lane a (rust_marked_coefficient n0) (rust_marked_coefficient n1) =
    (faq_ordered_reference ((unat n0 choose 2) mod 25) ((unat n1 choose 2) mod 25),
     faq_ordered_reference ((unat n1 choose 2) mod 25) ((unat n0 choose 2) mod 25),
     (rust_marked_coefficient n0, rust_marked_coefficient n1))"
  using assms by (simp add: rust_faq_response_lane_def rust_marked_trace_both_orders)

end
