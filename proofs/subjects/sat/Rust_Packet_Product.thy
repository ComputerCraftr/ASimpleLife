theory Rust_Packet_Product
  imports Rust_Packet_Precision
begin

text \<open>The importer checks the actual charged triangular jet loop, its
valuation guard, zero-factor scan and two-row bottom-up grouping. These
lemmas concern the mathematical convolution and Boolean squarefree grouping.
The source-to-model loop invariant, the trailing-zero divisibility condition,
modular arithmetic bounds and general recursive networks remain obligations.\<close>

lemma packet_pruned_convolution_sound:
  assumes zero: "\<And>i. i \<le> n \<Longrightarrow> \<not> keep i \<Longrightarrow>
    (a i * b (n-i)) mod rust_packet_modulus = 0"
  shows "rust_packet_pruned_convolution a b keep n = rust_packet_jet_convolution a b n"
proof -
  have terms: "(\<Sum>i\<le>n. (if keep i then a i * b (n-i) else 0) mod rust_packet_modulus) =
      (\<Sum>i\<le>n. (a i * b (n-i)) mod rust_packet_modulus)"
    by (rule sum.cong; auto simp: zero split: if_splits)
  show ?thesis
    unfolding rust_packet_pruned_convolution_def rust_packet_jet_convolution_def
    using arg_cong[where f="\<lambda>x. x mod rust_packet_modulus", OF terms]
    by (simp only: mod_sum_eq)
qed

lemma packet_valuation_prune_divisible:
  fixes a b :: nat
  assumes "2 ^ i dvd a" "2 ^ j dvd b" "39 \<le> i + j"
  shows "(a * b) mod rust_packet_modulus = 0"
proof -
  have factors: "2 ^ (i+j) dvd a*b"
    using mult_dvd_mono[OF assms(1,2)] by (simp only: power_add)
  have prefix: "(2::nat) ^ 39 dvd 2 ^ (i+j)"
    by (rule power_le_dvd[OF dvd_refl assms(3)])
  have "rust_packet_modulus dvd a*b"
    unfolding rust_packet_modulus_def using dvd_trans[OF prefix factors] by simp
  then show ?thesis by simp
qed

definition packet_squarefree_combine :: "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat" where
  "packet_squarefree_combine a b k =
    (\<Sum>i<4. \<Sum>j<4. if (i OR j) = k then a i * b j else 0)"

definition packet_squarefree_eval :: "(nat \<Rightarrow> nat) \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> nat" where
  "packet_squarefree_eval a x y = a 0 + (if x then a 1 else 0) +
    (if y then a 2 else 0) + (if x \<and> y then a 3 else 0)"

lemma packet_squarefree_group_preserves_product:
  "packet_squarefree_eval (packet_squarefree_combine a b) x y =
    packet_squarefree_eval a x y * packet_squarefree_eval b x y"
proof -
  have four: "{..<4::nat} = {0,1,2,3}" by (auto simp: lessThan_Suc_eq_insert numeral_eq_Suc)
  show ?thesis by (cases x; cases y; simp add: packet_squarefree_eval_def
    packet_squarefree_combine_def four; algebra)
qed

end
