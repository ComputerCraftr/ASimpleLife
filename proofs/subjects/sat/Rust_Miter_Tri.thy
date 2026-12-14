theory Rust_Miter_Tri
  imports Rust_Import
begin

text \<open>The Rust importer supplies the gate semantics and accepted token patterns.
The coverage theorem assumes a complete split tree and sound evaluation of its
partial assignments. The Rust stack traversal and Life encoder are separate obligations.\<close>

fun miter_compatible :: "rust_miter_tri \<Rightarrow> bool \<Rightarrow> bool" where
  "miter_compatible Miter_Zero b = (\<not> b)"
| "miter_compatible Miter_One b = b"
| "miter_compatible Miter_Maybe b = True"

lemma rust_miter_not_sound:
  assumes "miter_compatible t b"
  shows "miter_compatible (rust_miter_tri_not t) (\<not> b)"
  using assms by (cases t; cases b; simp_all)

lemma rust_miter_and_sound:
  assumes "miter_compatible left a" "miter_compatible right b"
  shows "miter_compatible (rust_miter_tri_and left right) (a \<and> b)"
  using assms by (cases left; cases right; cases a; cases b; simp_all)

lemma rust_miter_xor_sound:
  assumes "miter_compatible left a" "miter_compatible right b"
  shows "miter_compatible (rust_miter_tri_xor left right) (a \<noteq> b)"
  using assms by (cases left; cases right; cases a; cases b; simp_all)


lemma rust_miter_replay_tokens:
  "rust_miter_leaf n t \<longleftrightarrow> n = 0 \<and> t = Miter_Zero"
  "rust_miter_split n t \<longleftrightarrow> n = 1 \<and> t = Miter_Maybe"
  by (simp_all add: rust_miter_leaf_def rust_miter_split_def)

text \<open>A cube denotes a set of shared assignments. Each branch must
cover its parent, so losing a corner or skipping one branch is insufficient.
This abstracts from the order in which the bounded stack visits the children.\<close>

inductive miter_covered :: "('a set \<Rightarrow> rust_miter_tri) \<Rightarrow> 'a set \<Rightarrow> bool"
  for eval where
  leaf: "rust_miter_leaf token (eval C) \<Longrightarrow> miter_covered eval C"
| split: "rust_miter_split token (eval C) \<Longrightarrow>
    C = L \<union> R \<Longrightarrow> miter_covered eval L \<Longrightarrow> miter_covered eval R \<Longrightarrow>
    miter_covered eval C"

lemma rust_miter_zero_coverage:
  assumes tree: "miter_covered eval C"
    and sound: "\<And>D x. x \<in> D \<Longrightarrow> miter_compatible (eval D) (left x \<noteq> right x)"
  shows "\<forall>x\<in>C. left x = right x"
  using tree
proof (induction rule: miter_covered.induct)
  case (leaf token C)
  then have zero: "eval C = Miter_Zero" by (simp add: rust_miter_replay_tokens)
  show ?case
  proof
    fix x assume "x \<in> C"
    from sound[OF this] show "left x = right x" by (simp add: zero)
  qed
next
  case split
  then show ?case by blast
qed

end
