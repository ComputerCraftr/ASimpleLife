theory Rust_Parent_Coefficient
  imports Rust_Parent_Power Parent_Polynomial_Support
begin

lemma pm_jet_degree:
  "parent_degree 2 (\<lambda>z::'a::field. pm_jet a z x y)"
proof -
  have padded: "parent_degree 2 (\<lambda>z. b * z)" for b::'a
    unfolding parent_degree_def
    by (rule exI[of _ "\<lambda>i. if i = 1 then b else 0"]) (simp add: sum.atMost_Suc eval_nat_numeral)
  have square: "parent_degree 2 (\<lambda>z. b * (z * z))" for b::'a
    unfolding parent_degree_def
    by (rule exI[of _ "\<lambda>i. if i = 2 then b else 0"]) (simp add: sum.atMost_Suc eval_nat_numeral power2_eq_square)
  show ?thesis unfolding pm_jet_def
    by (intro parent_degree_add parent_degree_const padded square)
qed

lemma pm_join_degree:
  fixes a b :: "'a::field \<Rightarrow> 'a parent_matrix"
  assumes da: "\<And>x y. parent_degree d (\<lambda>z. a z x y)"
    and db: "\<And>x y. parent_degree e (\<lambda>z. b z x y)"
  shows "parent_degree (d+e) (\<lambda>z. pm_join (a z) (b z) x y)"
  unfolding pm_join_def by (intro parent_degree_add parent_degree_mul da db)

lemma pm_repeat_degree:
  fixes a :: "'a::field \<Rightarrow> 'a parent_matrix"
  assumes da: "\<And>x y. parent_degree 4 (\<lambda>z. a z x y)"
  shows "parent_degree (4*p) (\<lambda>z. pm_repeat (a z) p x y)"
proof (induction p arbitrary: x y)
  case 0 then show ?case by (simp add: parent_degree_const)
next
  case (Suc p)
  have step: "parent_degree (4 + 4*p) (\<lambda>z. pm_join (a z) (pm_repeat (a z) p) x y)"
    by (rule pm_join_degree[OF da Suc.IH])
  show ?case using step by (simp add: add.commute)
qed

lemma pm_pair_degree:
  "parent_degree 4 (\<lambda>z::'a::field. pm_join (pm_jet a z) (pm_jet b z) x y)"
  by (rule pm_join_degree[where d=2 and e=2, OF pm_jet_degree pm_jet_degree, simplified])

text \<open>The same coefficient sequence represents the ordered product
  for every field input and supplies every supported readout. It is
  chosen before the requested order or sample roots are quantified.\<close>

theorem rust_parent_repeated_coefficient:
  fixes a b :: "nat list list"
  assumes field: "(65537::'a::field) = 0" and odd_field: "(-1::'a) \<noteq> 1"
    and size: "n = 2 * 2^k" and fits: "4*p < n"
  shows "\<exists>c::nat \<Rightarrow> 'a.
    (\<forall>z. pm_repeat (pm_join (pm_jet a z) (pm_jet b z)) p x y = (\<Sum>j<n. c j * z ^ j)) \<and>
    (\<forall>d r inv_nat. rust_parent_cauchy_size_guard (4*p) n d \<longrightarrow>
      rust_parent_cauchy_root_guard rust_parent_mod_pow r n inv_nat \<longrightarrow>
      of_nat (rust_parent_cauchy_finish (fst (rust_parent_cauchy_lane
        (\<lambda>z. rust_pm_sample a b p z ! pm_lane x y) r (rust_parent_mod_pow r (n-d)) n)) inv_nat)
        = c d)"
proof -
  let ?f = "\<lambda>z::'a. pm_repeat (pm_join (pm_jet a z) (pm_jet b z)) p x y"
  have deg: "parent_degree (4*p) ?f" by (rule pm_repeat_degree[OF pm_pair_degree])
  obtain c :: "nat \<Rightarrow> 'a" where expansion: "\<And>z. ?f z = (\<Sum>j<n. c j * z ^ j)"
    using parent_degree_coefficients[OF deg fits] by blast
  have sample: "\<And>z. (of_nat (rust_pm_sample a b p z ! pm_lane x y) :: 'a) =
      (\<Sum>j<n. c j * of_nat z ^ j)"
  proof -
    fix z
    have eq: "pm_read (rust_pm_sample a b p z) x y = ?f (of_nat z)"
      by (simp only: rust_parent_ordered_sample[OF field])
    show "(of_nat (rust_pm_sample a b p z ! pm_lane x y) :: 'a) = (\<Sum>j<n. c j * of_nat z ^ j)"
      using eq expansion[of "of_nat z"] by (simp only: pm_read_def)
  qed
  show ?thesis
    apply (rule exI[of _ c])
    apply (intro conjI allI impI)
     apply (rule expansion)
    apply (rule rust_parent_cauchy_readout[OF field odd_field size fits])
      apply assumption
     apply assumption
    apply (rule sample)
    done
qed

end
