theory Rust_Miter_Tri
  imports Rust_Import
begin

text \<open>These source-linked facts cover only the three small gate helpers.
They do not establish the miter encoding, graph traversal, certificate replay,
or equality of any Life successor.\<close>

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

end
