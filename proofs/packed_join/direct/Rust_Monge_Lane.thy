theory Rust_Monge_Lane
  imports Rust_Import
begin

text \<open>This is only the labelled lane-index arithmetic. It does not establish
that the caller uses this lane correctly, or verify the guarded solver.\<close>

lemma rust_monge_lane_label:
  "rust_monge_lane (of_nat r) (of_nat c) (of_nat z) =
    of_nat ((r * 4 + c) * 2 + z)"
  by (simp add: rust_monge_lane_def of_nat_add of_nat_mult)

lemma rust_monge_lane_label_bound:
  fixes r c z :: nat
  assumes "r < 4" "c < 4" "z < 2"
  shows "(r * 4 + c) * 2 + z < 32"
  using assms by arith

end
