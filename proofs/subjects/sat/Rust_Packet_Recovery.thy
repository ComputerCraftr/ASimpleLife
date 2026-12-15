theory Rust_Packet_Recovery
  imports Rust_Packet_Precision
begin

text \<open>The Rust source importer binds the actual modular add, multiply and
successful recovery loop. The finite monomial identity below proves the exact two-node interpolation
weights through degree 23. The recovery theorem still assumes its lift
congruence; jet construction and absence of Rust signed overflow remain open. A successful `u8::try_from`
is represented by the bounded nonnegative residue in this theorem.\<close>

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
