theory Rust_Packet_Recovery
  imports Rust_Packet_Precision
begin

text \<open>The Rust source importer binds the actual modular add, multiply and
successful recovery loop. The finite monomial identity below proves the exact two-node interpolation
weights through degree 23. The recovery theorem still assumes its lift
congruence; jet construction and absence of Rust signed overflow remain open. A successful `u8::try_from`
is represented by the bounded nonnegative residue in this theorem.\<close>

lemma packet_wire_zero_is_scaled_equality:
  fixes x y :: int
  assumes "x \<in> {0,1}" "y \<in> {0,1}"
  shows "rust_packet_wire_numerator 0 x y = (if x = y then 2 else 0)"
  using assms by (auto simp: rust_packet_wire_numerator_def)

definition packet_monomial_reconstruction :: "nat \<Rightarrow> int" where
  "packet_monomial_reconstruction k =
    (\<Sum>j<12. if j \<le> k then
      int (rust_packet_weight j) * int (k choose j) * 4 ^ j *
        ((-1) ^ (k-j) + (-1) ^ j) else 0)"

lemma packet_exact_monomial_interpolation:
  assumes "k < 24"
  shows "packet_monomial_reconstruction k =
    (if k = 0 then int rust_packet_scale else 0)"
proof -
  have finite: "\<forall>i \<in> set [0..<24]. packet_monomial_reconstruction i =
      (if i = 0 then int rust_packet_scale else 0)"
    by eval
  show ?thesis using finite assms by simp
qed

lemma packet_interpolation_linear_combination:
  fixes c :: "nat \<Rightarrow> int"
  shows "(\<Sum>k<24. c k * packet_monomial_reconstruction k) =
    int rust_packet_scale * c 0"
  by (simp add: packet_exact_monomial_interpolation mult.commute)

definition packet_coefficient_jet :: "(nat \<Rightarrow> int) \<Rightarrow> int \<Rightarrow> nat \<Rightarrow> int" where
  "packet_coefficient_jet c t j =
    (\<Sum>k<24. if j \<le> k then c k * int (k choose j) * t ^ (k-j) * 4 ^ j else 0)"

definition packet_two_node_interpolate :: "(nat \<Rightarrow> int) \<Rightarrow> int" where
  "packet_two_node_interpolate c =
    (\<Sum>j<12. int (rust_packet_weight j) *
      (packet_coefficient_jet c (-1) j + (-1) ^ j * packet_coefficient_jet c 1 j))"

lemma packet_two_node_interpolate_polynomial:
  "packet_two_node_interpolate c = int rust_packet_scale * c 0"
proof -
  have rearrange: "packet_two_node_interpolate c =
      (\<Sum>k<24. c k * packet_monomial_reconstruction k)"
    unfolding packet_two_node_interpolate_def packet_coefficient_jet_def
      packet_monomial_reconstruction_def
    by (simp add: sum.distrib sum_distrib_left sum_distrib_right sum.swap algebra_simps)
  show ?thesis using rearrange packet_interpolation_linear_combination by simp
qed

lemma rust_packet_discrepancy_lift_below_modulus:
  fixes d :: nat
  assumes "d \<le> 16"
  shows "rust_packet_scale * d < rust_packet_modulus"
  using assms unfolding rust_packet_scale_def rust_packet_modulus_def by linarith

theorem rust_packet_recover_lifted_discrepancy:
  fixes d residue :: nat
  assumes bound: "d \<le> 16"
    and lift: "residue = (rust_packet_scale * d) mod rust_packet_modulus"
  shows "rust_packet_recover residue = Some d"
proof -
  have below: "rust_packet_scale * d < rust_packet_modulus"
    by (rule rust_packet_discrepancy_lift_below_modulus[OF bound])
  have exact: "residue = rust_packet_scale * d"
    using lift below by (simp add: mod_less)
  show ?thesis
    using bound exact by (simp add: rust_packet_recover_def rust_packet_scale_def)
qed

corollary rust_packet_lifted_zero_exact:
  fixes d residue :: nat
  assumes "d \<le> 16"
    and "residue = (rust_packet_scale * d) mod rust_packet_modulus"
  shows "rust_packet_recover residue = Some 0 \<longleftrightarrow> d = 0"
  using rust_packet_recover_lifted_discrepancy[OF assms] by auto

end
