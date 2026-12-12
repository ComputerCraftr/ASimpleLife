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


definition faq_life_marked_cost :: "nat \<Rightarrow> (int \<times> int \<Rightarrow> bool) \<Rightarrow> 8 word \<Rightarrow> 8 word \<Rightarrow> nat" where
  "faq_life_marked_cost tick world w0 w1 =
    (if synchronous_ticks tick world (faq_xy 118) then unat w0 else 0) +
    (if synchronous_ticks tick world (faq_xy 120) then unat w1 else 0)"

definition faq_imported_marked_cost :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> ((nat \<times> nat) \<Rightarrow> bool) \<Rightarrow> 8 word \<Rightarrow> 8 word \<Rightarrow> nat" where
  "faq_imported_marked_cost tick frame a reader w0 w1 =
    (let src = \<lambda>j. the (rust_faq_init_value frame j rust_faq_assignment_masks None reader)
     in rust_monge_cost (faq_packed tick src 118) (faq_packed tick src 120) w0 w1 a)"

text \<open>The following composition carries the actual source mask, marked
address, coefficient and trace order through to an independently evolved Life
world. The source reader and world-agreement premises are explicit.\<close>

theorem rust_faq_response_matches_marked_life:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool" and w0 w1 :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and lane: "a < 64"
    and admissible: "rust_faq_admissible_lanes ! a"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit a p
      | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
  defines "c2 \<equiv> rust_marked_coefficient (of_nat (faq_life_marked_cost 2 world w0 w1))"
    and "c4 \<equiv> rust_marked_coefficient (of_nat (faq_life_marked_cost 4 world w0 w1))"
  shows "rust_faq_response_lane a
      (rust_marked_coefficient (of_nat (faq_imported_marked_cost 2 frame a reader w0 w1)))
      (rust_marked_coefficient (of_nat (faq_imported_marked_cost 4 frame a reader w0 w1))) =
    (faq_ordered_reference (unat c2) (unat c4),
     faq_ordered_reference (unat c4) (unat c2), (c2,c4))"
proof -
  have cost2: "faq_imported_marked_cost 2 frame a reader w0 w1 = faq_life_marked_cost 2 world w0 w1"
    using rust_faq_marked_cost_from_physical_reader[OF valid lane world, where tick=2 and w0=w0 and w1=w1]
    by (simp add: faq_imported_marked_cost_def faq_life_marked_cost_def Let_def)
  have cost4: "faq_imported_marked_cost 4 frame a reader w0 w1 = faq_life_marked_cost 4 world w0 w1"
    using rust_faq_marked_cost_from_physical_reader[OF valid lane world, where tick=4 and w0=w0 and w1=w1]
    by (simp add: faq_imported_marked_cost_def faq_life_marked_cost_def Let_def)
  show ?thesis using rust_faq_response_admitted[OF lane admissible, of c2 c4] cost2 cost4
    by (simp add: c2_def c4_def)
qed

end
