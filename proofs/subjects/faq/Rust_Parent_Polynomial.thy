theory Rust_Parent_Polynomial
  imports Rust_Import Marked_Cauchy
begin

text \<open>The row and column of an output lane name the outer boundary
  choices. The two terms select the same internal bit on the right of
  the first action and the left of the second.\<close>

lemma parent_poly_offsets:
  fixes i :: nat
  assumes "i < 4"
  shows "(i AND 2) = 2 * (i div 2) \<and> (i AND 1) = i mod 2 \<and>
    (i AND 2) + 1 < 4 \<and> (i AND 1) + 2 < 4"
proof -
  have "i = 0 \<or> i = 1 \<or> i = 2 \<or> i = 3" using assms by arith
  then show ?thesis by auto
qed

lemma parent_poly_dot_u64:
  fixes a b c d :: nat
  assumes "a < 65537" "b < 65537" "c < 65537" "d < 65537"
  shows "a * b + c * d < 18446744073709551616"
proof -
  have ab: "a * b \<le> 65536 * 65536" by (rule mult_le_mono; use assms in arith)
  have cd: "c * d \<le> 65536 * 65536" by (rule mult_le_mono; use assms in arith)
  show ?thesis using ab cd by arith
qed

lemma parent_poly_madd_u64:
  fixes a b c :: nat
  assumes "a < 65537" "b < 65537" "c < 65537"
  shows "a + b * c < 18446744073709551616"
  using parent_poly_dot_u64[OF assms(1) _ assms(2,3), of 1] by simp

lemma parent_poly_mod:
  assumes field: "(65537 :: 'a::field) = 0"
  shows "(of_nat (m mod 65537) :: 'a) = of_nat m"
proof -
  have eq: "(of_nat (m div 65537 * 65537 + m mod 65537) :: 'a) = of_nat m"
    by (simp only: div_mult_mod_eq)
  show ?thesis using eq by (simp only: of_nat_add of_nat_mult of_nat_numeral field mult_zero_right add.left_neutral)
qed

theorem rust_parent_shared_seam:
  assumes "i < 4" "length a = 4" "length b = 4"
  shows "rust_parent_poly_multiply a b i =
    (\<Sum>s<2. a ! (2 * (i div 2) + s) * b ! (2 * s + i mod 2)) mod 65537"
proof -
  have two: "\<And>f :: nat \<Rightarrow> nat. (\<Sum>s<2. f s) = f 0 + f 1"
    by (simp add: numeral_2_eq_2)
  show ?thesis using parent_poly_offsets[OF assms(1)]
    by (simp add: rust_parent_poly_multiply_def two add.commute)
qed

theorem rust_parent_jet_value:
  assumes field: "(65537 :: 'a::field) = 0"
    and "i < 4" "length a = 3" "\<forall>r\<in>set a. length r = 4"
  shows "(of_nat (rust_parent_poly_evaluate a z i) :: 'a) =
    of_nat (a ! 0 ! i) + of_nat (a ! 1 ! i) * of_nat z + of_nat (a ! 2 ! i) * (of_nat z)^2"
  unfolding rust_parent_poly_evaluate_def
  by (simp only: parent_poly_mod[OF field] of_nat_add of_nat_mult power2_eq_square; simp add: algebra_simps)

lemma parent_poly_multiply_in_range:
  fixes a b :: "nat list" and i :: nat
  assumes "i < 4" "length a = 4" "length b = 4"
    "\<forall>x\<in>set a. x < 65537" "\<forall>x\<in>set b. x < 65537"
  shows "a ! (i AND 2) * b ! (i AND 1) +
    a ! ((i AND 2)+1) * b ! ((i AND 1)+2) < 18446744073709551616"
proof -
  have bounds: "(i AND 2) < 4" "(i AND 1) < 4"
    using parent_poly_offsets[OF assms(1)] by arith+
  show ?thesis
    by (rule parent_poly_dot_u64; use bounds parent_poly_offsets[OF assms(1)] assms in
      \<open>auto intro!: bspec[OF assms(4)] bspec[OF assms(5)] nth_mem\<close>)
qed

theorem rust_parent_matrix_field:
  assumes field: "(65537 :: 'a::field) = 0" and shape: "i < 4" "length a = 4" "length b = 4"
  shows "(of_nat (rust_parent_poly_multiply a b i) :: 'a) =
    (\<Sum>s<2. of_nat (a ! (2 * (i div 2) + s)) * of_nat (b ! (2 * s + i mod 2)))"
  by (simp only: rust_parent_shared_seam[OF shape] parent_poly_mod[OF field] of_nat_sum of_nat_mult)


lemma rust_parent_mod_pow_fuel:
  fixes base n acc fuel :: nat
  assumes field: "(65537 :: 'a::field) = 0" and left: "n \<le> fuel"
  shows "(of_nat (rust_parent_mod_pow_loop fuel base n acc) :: 'a) =
    of_nat acc * of_nat base ^ n"
  using left
proof (induction fuel arbitrary: base n acc)
  case 0 then show ?case by simp
next
  case (Suc fuel)
  show ?case
  proof (cases "n = 0")
    case True then show ?thesis by simp
  next
    case False
    have smaller: "n div 2 \<le> fuel" using Suc.prems False by arith
    have bit: "(of_nat base :: 'a) ^ n =
        (if odd n then of_nat base else 1) * (of_nat base * of_nat base) ^ (n div 2)"
    proof -
      have split: "n = n mod 2 + 2 * (n div 2)" by simp
      have "(of_nat base :: 'a) ^ n = of_nat base ^ (n mod 2 + 2 * (n div 2))"
        by (simp only: split[symmetric])
      also have "... = (if odd n then of_nat base else 1) * (of_nat base * of_nat base) ^ (n div 2)"
        by (simp only: power_add power_mult power2_eq_square; cases "even n"; simp add: mod_2_eq_odd)
      finally show ?thesis .
    qed
    show ?thesis
      by (simp only: rust_parent_mod_pow_loop.simps False if_False Suc.IH[OF smaller]
        parent_poly_mod[OF field] of_nat_mult bit; cases "even n"; simp add: parent_poly_mod[OF field] mult.assoc)
  qed
qed

theorem rust_parent_mod_pow_correct:
  assumes field: "(65537 :: 'a::field) = 0"
  shows "(of_nat (rust_parent_mod_pow base n) :: 'a) = of_nat base ^ n"
  unfolding rust_parent_mod_pow_def
  by (simp only: rust_parent_mod_pow_fuel[OF field order_refl] of_nat_1 mult.left_neutral)

text \<open>One successful non-cancelled lane, with an abstract evaluator
  for the scalar entry of the ordered parent product. The evaluator need
  only agree at the actual sample points. No change of residue ring is used.\<close>

lemma rust_parent_lane_invariant:
  fixes w s :: "'a::field" and f :: "'a \<Rightarrow> 'a"
  assumes field: "(65537::'a) = 0"
    and root: "of_nat r = w" and step: "of_nat t = s"
    and samples: "\<And>z i. i < n \<Longrightarrow> of_nat z = w ^ i \<Longrightarrow> of_nat (ev z) = f (w ^ i)"
    and bound: "i \<le> n"
  shows "(case rust_parent_cauchy_lane ev r t i of (slot,z,weight) \<Rightarrow>
    of_nat slot = (\<Sum>j<i. f (w ^ j) * s ^ j) \<and> of_nat z = w ^ i \<and> of_nat weight = s ^ i)"
  using bound
proof (induction i)
  case 0 then show ?case by simp
next
  case (Suc i)
  obtain slot z weight where state: "rust_parent_cauchy_lane ev r t i = (slot,z,weight)"
    by (cases "rust_parent_cauchy_lane ev r t i") auto
  have lt: "i < n" using Suc.prems by simp
  have ih: "of_nat slot = (\<Sum>j<i. f (w ^ j) * s ^ j) \<and> of_nat z = w ^ i \<and> of_nat weight = s ^ i"
    using Suc.IH[OF less_imp_le[OF lt]] by (simp only: state case_prod_conv)
  have sample_eq: "of_nat (ev z) = f (w ^ i)" using samples[OF lt, of z] ih by blast
  show ?case using ih
    by (simp add: state Let_def rust_parent_cauchy_accumulate_def
      rust_parent_cauchy_advance_z_def rust_parent_cauchy_advance_weight_def
      parent_poly_mod[OF field] root step sample_eq power_Suc2 mult.commute)
qed

theorem rust_parent_cauchy_readout:
  fixes c :: "nat \<Rightarrow> 'a::field" and inv :: nat
  assumes field: "(65537::'a) = 0" and odd_field: "(-1::'a) \<noteq> 1"
    and size: "n = 2 * 2^k" and fits: "deg_nat < n"
    and admission: "rust_parent_cauchy_size_guard deg_nat n d"
    and roots: "rust_parent_cauchy_root_guard rust_parent_mod_pow r n inv"
    and samples: "\<And>z i. i < n \<Longrightarrow> (of_nat z :: 'a) = of_nat r ^ i \<Longrightarrow>
      of_nat (ev z) = (\<Sum>j<n. c j * (of_nat z) ^ j)"
  shows "(of_nat (rust_parent_cauchy_finish
    (fst (rust_parent_cauchy_lane ev r (rust_parent_mod_pow r (n-d)) n)) inv) :: 'a) = c d"
proof -
  let ?w = "of_nat r :: 'a"
  let ?f = "\<lambda>x::'a. \<Sum>j<n. c j * x ^ j"
  have d: "d < n" using admission fits by (auto simp: rust_parent_cauchy_size_guard_def)
  have power: "\<And>j. (of_nat (rust_parent_mod_pow r j) :: 'a) = (of_nat r) ^ j" by (rule rust_parent_mod_pow_correct[OF field])
  have full: "?w ^ n = 1" using roots power[of n] by (simp add: rust_parent_cauchy_root_guard_def)
  have neg: "(65536::'a) = -1" by (simp add: eq_neg_iff_add_eq_0 field)
  have half: "?w ^ (n div 2) = -1"
    using roots power[of "n div 2"] by (simp add: rust_parent_cauchy_root_guard_def neg)
  have unit: "(of_nat (n * inv mod 65537) :: 'a) = 1" using roots
    by (simp add: rust_parent_cauchy_root_guard_def)
  have inverse: "(of_nat n :: 'a) * of_nat inv = 1"
    using unit by (simp only: parent_poly_mod[OF field] of_nat_mult)
  have sample_law: "\<And>z i. i < n \<Longrightarrow> of_nat z = ?w ^ i \<Longrightarrow> of_nat (ev z) = ?f (?w ^ i)"
    using samples by metis
  have lane: "of_nat (fst (rust_parent_cauchy_lane ev r (rust_parent_mod_pow r (n-d)) n)) =
      (\<Sum>i<n. ?f (?w ^ i) * (?w ^ (n-d)) ^ i)"
    using rust_parent_lane_invariant[where f="?f" and ev=ev and n=n and i=n and r=r and w="?w",
        OF field refl power[of "n-d"] sample_law order_refl]
    by (simp add: case_prod_beta)
  show ?thesis
    unfolding rust_parent_cauchy_finish_def
    by (simp only: parent_poly_mod[OF field] of_nat_mult lane
      marked_checked_projection[OF odd_field size half full inverse d, of c])
qed

end
