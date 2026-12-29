theory Rust_Packet_Correlated
  imports Rust_Import
begin

text \<open>The imported successful verifier counts equal local ordered output
pairs and two independent unary factors. The physical incidence, epoch and
frame guards, the Cauchy reconstruction, and Rust allocator/callback behavior
are separate obligations.\<close>

text \<open>For one ordered receiver label and one jet component, a squarefree
monomial contributes precisely on assignments containing its mask. This
identity justifies folding the right label into the mask multiplicity before
accumulating coefficients. It assumes the supplied coefficients and leaves
wire construction and modular recovery separate.\<close>

lemma rust_corr_mask_multiplicity:
  fixes coefficient :: "'a set \<Rightarrow> int"
    and right :: "'a set \<Rightarrow> bool \<times> bool"
  assumes finite: "finite assignments"
  shows "(\<Sum>x\<in>assignments. if right x = label then
             (\<Sum>m\<in>masks. if m \<subseteq> x then coefficient m else 0) else 0) =
         (\<Sum>m\<in>masks. coefficient m *
             int (card {x \<in> assignments. right x = label \<and> m \<subseteq> x}))"
proof -
  have step: "\<And>x. (if right x = label then
             (\<Sum>m\<in>masks. if m \<subseteq> x then coefficient m else 0) else 0) =
             (\<Sum>m\<in>masks. if right x = label \<and> m \<subseteq> x then coefficient m else 0)"
    by (simp split: if_splits)
  show ?thesis
    unfolding step
    apply (subst sum.swap)
    apply (rule sum.cong[OF refl])
    by (subst sum.inter_filter[OF finite, symmetric]) (simp add: mult.commute)
qed

lemma rust_corr_joint_bounded:
  "rust_corr_joint a0 a1 a2 a3 b0 b1 b2 b3 \<le> 4"
  by (auto simp: rust_corr_joint_def split: if_splits)

lemma rust_corr_joint_full:
  "rust_corr_joint a0 a1 a2 a3 b0 b1 b2 b3 = 4 \<longleftrightarrow>
   a0=b0 \<and> a1=b1 \<and> a2=b2 \<and> a3=b3"
  by (auto simp: rust_corr_joint_def split: if_splits)

lemma rust_corr_choice_bounded:
  "rust_corr_choice a0 a1 b0 b1 \<le> 2"
  by (auto simp: rust_corr_choice_def split: if_splits)

lemma rust_corr_choice_full:
  "rust_corr_choice a0 a1 b0 b1 = 2 \<longleftrightarrow> a0=b0 \<and> a1=b1"
  by (auto simp: rust_corr_choice_def split: if_splits)

lemma rust_corr_product_full:
  assumes "j \<le> 4" "c0 \<le> 2" "c1 \<le> 2"
  shows "rust_corr_product j c0 c1 = 16 \<longleftrightarrow> j=4 \<and> c0=2 \<and> c1=2"
proof -
  have j: "j = 0 \<or> j = 1 \<or> j = 2 \<or> j = 3 \<or> j = 4" using assms by arith
  have a: "c0 = 0 \<or> c0 = 1 \<or> c0 = 2" using assms by arith
  have b: "c1 = 0 \<or> c1 = 1 \<or> c1 = 2" using assms by arith
  from j a b show ?thesis
    by (elim disjE; simp add: rust_corr_product_def)
qed

lemma rust_corr_zero_iff_full:
  assumes "j \<le> 4" "c0 \<le> 2" "c1 \<le> 2"
  shows "rust_corr_difference fixed (rust_corr_product j c0 c1) = 0 \<longleftrightarrow>
    (\<not> fixed \<and> j=4 \<and> c0=2 \<and> c1=2)"
proof -
  have j: "j = 0 \<or> j = 1 \<or> j = 2 \<or> j = 3 \<or> j = 4" using assms by arith
  have a: "c0 = 0 \<or> c0 = 1 \<or> c0 = 2" using assms by arith
  have b: "c1 = 0 \<or> c1 = 1 \<or> c1 = 2" using assms by arith
  from j a b show ?thesis
    by (elim disjE; cases fixed; simp add: rust_corr_difference_def rust_corr_product_def)
qed

theorem rust_corr_zero_iff_all_factors_equal:
  "rust_corr_difference fixed
      (rust_corr_product (rust_corr_joint a0 a1 a2 a3 b0 b1 b2 b3)
        (rust_corr_choice l00 l01 r00 r01) (rust_corr_choice l10 l11 r10 r11)) = 0
   \<longleftrightarrow> (\<not> fixed \<and> a0=b0 \<and> a1=b1 \<and> a2=b2 \<and> a3=b3 \<and>
       l00=r00 \<and> l01=r01 \<and> l10=r10 \<and> l11=r11)"
  by (simp add: rust_corr_zero_iff_full rust_corr_joint_bounded rust_corr_choice_bounded
      rust_corr_joint_full rust_corr_choice_full)

end
