theory Rust_Packet_Recovery
  imports Rust_Packet_Precision "HOL-Library.Code_Target_Numeral"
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
proof -
  have finite: "\<forall>i \<in> set [0,1]. \<forall>j \<in> set [0,1].
    rust_packet_wire_numerator 0 i j = (if i = j then 2 else 0)" by eval
  show ?thesis using finite assms by auto
qed

definition packet_choose :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "packet_choose k j = (k choose j)"

lemma packet_choose_eval [code]:
  "packet_choose k j = (if j \<le> k then fact k div (fact j * fact (k-j)) else 0)"
  by (auto simp: packet_choose_def binomial_fact')

definition packet_monomial_reconstruction :: "nat \<Rightarrow> int" where
  "packet_monomial_reconstruction k =
    (\<Sum>j<12. if j \<le> k then
      int (rust_packet_weight j) * int (packet_choose k j) * 4 ^ j *
        ((-1) ^ (k-j) + (-1) ^ j) else 0)"

lemma packet_exact_monomial_interpolation:
  assumes "k < 24"
  shows "packet_monomial_reconstruction k =
    (if k = 0 then int rust_packet_scale else 0)"
proof -
  have finite: "\<forall>i \<in> set [0..<24]. packet_monomial_reconstruction i =
      (if i = 0 then int rust_packet_scale else 0)"
    by eval
  have member: "k \<in> set [0..<24]" using assms by simp
  show ?thesis by (rule bspec[OF finite member])
qed

lemma packet_interpolation_linear_combination:
  fixes c :: "nat \<Rightarrow> int"
  shows "(\<Sum>k<24. c k * packet_monomial_reconstruction k) =
    int rust_packet_scale * c 0"
proof -
  have "(\<Sum>k<24. c k * packet_monomial_reconstruction k) =
      (\<Sum>k<(24::nat). if k = 0 then c 0 * int rust_packet_scale else 0)"
    by (rule sum.cong[OF refl]) (simp add: packet_exact_monomial_interpolation split: if_splits)
  then show ?thesis by (simp add: mult.commute)
qed

definition packet_coefficient_jet :: "(nat \<Rightarrow> int) \<Rightarrow> int \<Rightarrow> nat \<Rightarrow> int" where
  "packet_coefficient_jet c t j =
    (\<Sum>k<24. if j \<le> k then c k * int (packet_choose k j) * t ^ (k-j) * 4 ^ j else 0)"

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
    apply (simp only: sum_distrib_left sum.distrib[symmetric])
    apply (subst sum.swap)
    apply (rule sum.cong[OF refl])
    apply (rule sum.cong[OF refl])
    by (simp add: algebra_simps split: if_splits)
  show ?thesis using rearrange packet_interpolation_linear_combination by simp
qed

definition packet_wire_coefficient :: "int \<Rightarrow> int \<Rightarrow> nat \<Rightarrow> int" where
  "packet_wire_coefficient x y k =
    (if k = 3 then -1 else if k = 2 then
       (if y-x = -1 then -1 else if y-x = 0 then -2 else -3)
     else if k = 1 then (if y-x = -1 then 2 else if y-x = 0 then 1 else -2)
     else if k = 0 \<and> x = y then 2 else 0)"

definition packet_wire_raw_jet :: "int \<Rightarrow> int \<Rightarrow> int \<Rightarrow> nat \<Rightarrow> int" where
  "packet_wire_raw_jet t x y =
    foldl (\<lambda>p q. if q = y-x then p else
      (\<lambda>i. p i * (t-q) + (if i=0 then 0 else 4 * p (i-1))))
      (\<lambda>i. if i=0 then 1 else 0) [-2,-1,0,1]"

lemma packet_wire_source_coefficients:
  fixes t x y :: int
  assumes "t \<in> {-1,1}" "x \<in> {0,1}" "y \<in> {0,1}" "j < 12"
  shows "- packet_wire_raw_jet t x y j = packet_coefficient_jet (packet_wire_coefficient x y) t j"
    and "packet_wire_raw_jet t x y j mod 2 = 0"
proof -
  have finite: "\<forall>t \<in> set [-1,1]. \<forall>x \<in> set [0,1]. \<forall>y \<in> set [0,1].
      \<forall>j \<in> set [0..<12].
       - packet_wire_raw_jet t x y j = packet_coefficient_jet (packet_wire_coefficient x y) t j \<and>
       packet_wire_raw_jet t x y j mod 2 = 0" by eval
  have tm: "t \<in> set [-1,1]" and xm: "x \<in> set [0,1]"
    and ym: "y \<in> set [0,1]" and jm: "j \<in> set [0..<12]"
    using assms by simp_all
  note pair = bspec[OF bspec[OF bspec[OF bspec[OF finite tm] xm] ym] jm]
  show "- packet_wire_raw_jet t x y j = packet_coefficient_jet (packet_wire_coefficient x y) t j"
    by (rule pair[THEN conjunct1])
  show "packet_wire_raw_jet t x y j mod 2 = 0" by (rule pair[THEN conjunct2])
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
