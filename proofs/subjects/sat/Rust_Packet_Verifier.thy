theory Rust_Packet_Verifier
  imports Rust_Packet_Precision
begin

text \<open>The physical adapter must first establish that each variable
receiver uses its own shared bit on both sides, and all other receivers are
fixed. Under that contract, both actions see the same assignment. Checking
independent output histograms instead would lose this correlation.\<close>

lemma rust_packet_choice_exact:
  "rust_packet_choice a b c d \<le> 2"
  "(rust_packet_choice a b c d = 2) \<longleftrightarrow> (a = c \<and> b = d)"
  by (cases a; cases b; cases c; cases d; simp add: rust_packet_choice_def)+

lemma rust_packet_product_bound:
  fixes a b c d :: nat
  assumes "a \<le> 2" "b \<le> 2" "c \<le> 2" "d \<le> 2"
  shows "rust_packet_product a b c d \<le> 16 \<and>
    (rust_packet_product a b c d = 16 \<longleftrightarrow>
      a = 2 \<and> b = 2 \<and> c = 2 \<and> d = 2)"
proof -
  have a: "a = 0 \<or> a = 1 \<or> a = 2" using assms by arith
  have b: "b = 0 \<or> b = 1 \<or> b = 2" using assms by arith
  have c: "c = 0 \<or> c = 1 \<or> c = 2" using assms by arith
  have d: "d = 0 \<or> d = 1 \<or> d = 2" using assms by arith
  from a b c d show ?thesis by (elim disjE; simp add: rust_packet_product_def)
qed

definition packet_choices where
  "packet_choices L R (i::nat) =
     rust_packet_choice (L i False) (L i True) (R i False) (R i True)"

theorem rust_packet_zero_iff_joint:
  fixes L R :: "nat \<Rightarrow> bool \<Rightarrow> bool"
  shows "rust_packet_discrepancy fixed (rust_packet_product (packet_choices L R 0) (packet_choices L R 1) (packet_choices L R 2) (packet_choices L R 3)) = 0
    \<longleftrightarrow> (\<not> fixed \<and> (\<forall>x::nat \<Rightarrow> bool. \<forall>i<4. L i (x i) = R i (x i)))"
proof -
  have bound: "\<And>i. packet_choices L R i \<le> 2"
    unfolding packet_choices_def by (rule rust_packet_choice_exact(1))
  have exact: "\<And>i. packet_choices L R i = 2 \<longleftrightarrow> (\<forall>b. L i b = R i b)"
    unfolding packet_choices_def by (auto simp: rust_packet_choice_exact(2) all_bool_eq)
  have product: "rust_packet_product (packet_choices L R 0) (packet_choices L R 1) (packet_choices L R 2) (packet_choices L R 3) \<le> 16 \<and>
    (rust_packet_product (packet_choices L R 0) (packet_choices L R 1) (packet_choices L R 2) (packet_choices L R 3) = 16 \<longleftrightarrow>
    packet_choices L R 0 = 2 \<and> packet_choices L R 1 = 2 \<and> packet_choices L R 2 = 2 \<and> packet_choices L R 3 = 2)"
    by (rule rust_packet_product_bound; rule bound)
  have zero: "rust_packet_discrepancy fixed (rust_packet_product (packet_choices L R 0) (packet_choices L R 1) (packet_choices L R 2) (packet_choices L R 3)) = 0
    \<longleftrightarrow> (\<not> fixed \<and> packet_choices L R 0 = 2 \<and> packet_choices L R 1 = 2 \<and> packet_choices L R 2 = 2 \<and> packet_choices L R 3 = 2)"
    using product unfolding rust_packet_discrepancy_def by (cases fixed; auto)
  have range: "\<And>i::nat. i < 4 \<longleftrightarrow> i = 0 \<or> i = 1 \<or> i = 2 \<or> i = 3" by arith
  have common: "(\<forall>x::nat \<Rightarrow> bool. \<forall>i<4. L i (x i) = R i (x i))
      \<longleftrightarrow> (\<forall>i<4. \<forall>b. L i b = R i b)"
  proof
    assume H: "\<forall>x::nat \<Rightarrow> bool. \<forall>i<4. L i (x i) = R i (x i)"
    show "\<forall>i<4. \<forall>b. L i b = R i b"
    proof (intro allI impI)
      fix i :: nat and b :: bool
      assume index: "i < 4"
      have point: "\<forall>j<4. L j b = R j b"
        using H[THEN spec, where x="\<lambda>_. b"] by simp
      from point index show "L i b = R i b" by blast
    qed
  next
    show "(\<forall>i<4. \<forall>b. L i b = R i b) \<Longrightarrow>
      (\<forall>x::nat \<Rightarrow> bool. \<forall>i<4. L i (x i) = R i (x i))" by blast
  qed
  have four: "\<And>P::nat \<Rightarrow> bool. (\<forall>i<4. P i) \<longleftrightarrow>
      (P 0 \<and> P 1 \<and> P 2 \<and> P 3)"
  proof -
    fix P :: "nat \<Rightarrow> bool"
    show "(\<forall>i<4. P i) \<longleftrightarrow> (P 0 \<and> P 1 \<and> P 2 \<and> P 3)"
    proof
      assume h: "\<forall>i<4. P i"
      show "P 0 \<and> P 1 \<and> P 2 \<and> P 3"
        by (intro conjI; rule h[rule_format]; simp)
    next
      assume h: "P 0 \<and> P 1 \<and> P 2 \<and> P 3"
      show "\<forall>i<4. P i"
      proof (intro allI impI)
        fix i :: nat assume "i < 4"
        then have "i = 0 \<or> i = 1 \<or> i = 2 \<or> i = 3" by (simp only: range)
        then show "P i" using h by (elim disjE; simp)
      qed
    qed
  qed
  show ?thesis by (subst common; simp only: zero four exact)
qed

end
