theory Rust_Parent_Jets
  imports Rust_Parent_Coefficient
begin

text \<open>The two Boolean values at position i are the observations at tick
  six for inlet assignment i. Bits four and five of that assignment select
  the west and east ports. The four low bits are private to this child.\<close>

definition parent_observations ::
  "(bool \<times> bool) list \<Rightarrow> 'a::field \<Rightarrow> 'a parent_matrix" where
  "parent_observations obs z west east =
    (\<Sum>i<64. if (i mod 32 \<ge> 16) = west \<and> (i \<ge> 32) = east then
       (if fst (obs ! i) then 1 + z else 1) *
       (if snd (obs ! i) then 1 + z else 1)
     else 0)"

lemma parent_case_lane:
  assumes "i < 64"
  shows "(rust_parent_case_lane i = pm_lane west east) =
    ((i mod 32 \<ge> 16) = west \<and> (i \<ge> 32) = east)"
proof -
  have lo: "i mod 16 < 16" by simp
  have mid: "i div 16 mod 2 < 2" by simp
  have hi: "i div 32 < 2" using assms by (simp add: div_less_iff_less_mult)
  have upper: "(i div 32 < 1) = (i < 32)" using div_less_iff_less_mult[where m=i and n=1 and q=32] by simp
  have split: "i mod 32 = 16 * (i div 16 mod 2) + i mod 16"
    using mod_mult2_eq[of i 16 2] by simp
  have west_bit: "i div 16 mod 2 = (if i mod 32 \<ge> 16 then 1 else 0)"
    using split lo mid by (split if_splits; arith)
  have east_bit: "i div 32 = (if i \<ge> 32 then 1 else 0)"
    using upper hi by (split if_splits; arith)
  show ?thesis
    unfolding rust_parent_case_lane_def pm_lane_def west_bit east_bit
    by (cases west; cases east; simp split: if_splits)
qed

lemma parent_case_index_bound:
  assumes "i < 64"
  shows "rust_parent_case_lane i < 4"
proof -
  have eq: "rust_parent_case_lane i = pm_lane (i mod 32 \<ge> 16) (i \<ge> 32)"
    by (simp add: parent_case_lane[OF assms])
  show ?thesis by (simp add: eq pm_lane_def split: if_splits)
qed

lemma parent_case_polynomial:
  fixes z :: "'a::field"
  shows "of_nat (rust_parent_case_term 0 xy) + of_nat (rust_parent_case_term 1 xy) * z +
      of_nat (rust_parent_case_term 2 xy) * (z*z) =
    (if fst xy then 1+z else 1) * (if snd xy then 1+z else 1)"
  by (cases "fst xy"; cases "snd xy"; simp add: rust_parent_case_term_def algebra_simps)

lemma parent_jet_entry:
  assumes "k < 3" "j < 4"
  shows "rust_parent_jets obs ! k ! j =
    (\<Sum>i<length obs. if rust_parent_case_lane i = j then rust_parent_case_term k (obs ! i) else 0)"
proof -
  have idx: "[0..<3] ! k = k" using nth_upt[of 0 k 3] assms(1) by simp
  show ?thesis using assms by (simp add: rust_parent_jets_def idx cong: if_cong)
qed

lemma parent_jet_prefix_bound:
  fixes obs :: "(bool \<times> bool) list"
  assumes "n \<le> length obs" "length obs = 64"
  shows "(\<Sum>i<n. if rust_parent_case_lane i = j then rust_parent_case_term k (obs ! i) else 0) \<le> 128"
proof -
  have bound: "rust_parent_case_term k xy \<le> 2" for xy
    by (simp add: rust_parent_case_term_def split: if_splits prod.splits)
  have "(\<Sum>i<n. if rust_parent_case_lane i = j then rust_parent_case_term k (obs ! i) else 0)
       \<le> of_nat (card {..<n}) * (2::nat)"
    by (rule sum_bounded_above) (simp add: bound)
  also have "... \<le> 128" using assms by simp
  finally show ?thesis .
qed

theorem rust_parent_jet_bounds:
  assumes size: "length obs = 64"
  shows "length (rust_parent_jets obs) = 3 \<and> (\<forall>row\<in>set (rust_parent_jets obs). pm_valid row)"
proof -
  have len: "length (rust_parent_jets obs) = 3" by (simp add: rust_parent_jets_def)
  have valid: "pm_valid (rust_parent_jets obs ! k)" if k: "k < 3" for k
  proof -
    have row: "length (rust_parent_jets obs ! k) = 4" using k by (simp add: rust_parent_jets_def)
    have entry: "rust_parent_jets obs ! k ! j < 65537" if j: "j < 4" for j
      unfolding parent_jet_entry[OF k j]
      using parent_jet_prefix_bound[OF order_refl size, where j=j and k=k] by arith
    show ?thesis unfolding pm_valid_def using row entry by (auto simp: in_set_conv_nth)
  qed
  show ?thesis using len valid by (auto simp: in_set_conv_nth)
qed

theorem rust_parent_jet_observations:
  assumes size: "length obs = 64"
  shows "pm_jet (rust_parent_jets obs) z = parent_observations obs z"
proof (rule ext, rule ext)
  fix west east
  have lane: "pm_lane west east < 4" by (cases west; cases east; simp add: pm_lane_def)
  have indices: "(0::nat) < 3" "(1::nat) < 3" "(2::nat) < 3" by simp_all
  show "pm_jet (rust_parent_jets obs) z west east = parent_observations obs z west east"
    unfolding pm_jet_def pm_read_def parent_observations_def
    apply (simp only: parent_jet_entry[OF indices(1) lane] parent_jet_entry[OF indices(2) lane]
        parent_jet_entry[OF indices(3) lane]
        size of_nat_sum sum_distrib_right sum.distrib[symmetric])
    apply (rule sum.cong[OF refl])
    apply (simp add: parent_case_lane parent_case_polynomial[unfolded One_nat_def] split: if_splits)
    done
qed

theorem rust_parent_observed_coefficient:
  fixes left right :: "(bool \<times> bool) list"
  assumes field: "(65537::'a::field) = 0" and odd_field: "(-1::'a) \<noteq> 1"
    and size: "n = 2 * 2^k" and fits: "4*p < n"
    and a: "length left = 64" and b: "length right = 64"
  shows "\<exists>c::nat \<Rightarrow> 'a.
    (\<forall>z. pm_repeat (pm_join (parent_observations left z) (parent_observations right z)) p x y =
       (\<Sum>j<n. c j * z ^ j)) \<and>
    (\<forall>d r inv_nat. rust_parent_cauchy_size_guard (4*p) n d \<longrightarrow>
      rust_parent_cauchy_root_guard rust_parent_mod_pow r n inv_nat \<longrightarrow>
      of_nat (rust_parent_cauchy_finish (fst (rust_parent_cauchy_lane
        (\<lambda>z. rust_pm_sample (rust_parent_jets left) (rust_parent_jets right) p z ! pm_lane x y)
        r (rust_parent_mod_pow r (n-d)) n)) inv_nat) = c d)"
  using rust_parent_repeated_coefficient[OF field odd_field size fits,
    where a="rust_parent_jets left" and b="rust_parent_jets right" and x=x and y=y]
  by (simp only: rust_parent_jet_observations[OF a] rust_parent_jet_observations[OF b])

end
