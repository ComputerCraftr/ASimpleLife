theory Rust_D4_Composition
  imports Rust_Import "Packed_Join.Separator_Geometry"
begin

text \<open>This bridge concerns only the imported Rust composition matrix and
independent integer coordinate actions. It does not authenticate the occurrence
normalization loops, Rust coordinate implementation, GC, or the scheduler.\<close>

definition rust_d4_action :: "nat \<Rightarrow> symmetry" where
  "rust_d4_action i = [Id, R90, R180, R270, Mirror, AntiDiag, OtherMirror, Diag] ! i"

theorem rust_d4_source_codes_agree:
  assumes "i < 8"
  shows "rust_d4_all ! i = i" "rust_d4_fingerprints ! i = i"
proof -
  have "i=0 \<or> i=1 \<or> i=2 \<or> i=3 \<or> i=4 \<or> i=5 \<or> i=6 \<or> i=7"
    using assms by arith
  then show "rust_d4_all ! i = i" "rust_d4_fingerprints ! i = i"
    by (auto simp: rust_d4_all_def rust_d4_fingerprints_def)
qed

theorem rust_d4_coordinate_refines:
  fixes i :: nat and l x y :: int
  assumes "i < 8" "0 \<le> x" "x \<le> l" "0 \<le> y" "y \<le> l"
    "l < 2^64"
  shows "rust_d4_coordinate i l x y = integer_square_map (rust_d4_action i) l (x,y)"
proof -
  have "i=0 \<or> i=1 \<or> i=2 \<or> i=3 \<or> i=4 \<or> i=5 \<or> i=6 \<or> i=7"
    using assms(1) by arith
  then show ?thesis
    by (auto simp: rust_d4_action_def rust_d4_coordinate_def integer_square_map_def Let_def)
qed

theorem rust_d4_composition_matches_geometry:
  fixes a b :: nat and l x y :: int
  assumes "a < 8" "b < 8"
  shows "integer_square_map
           (rust_d4_action ((rust_d4_composition_table ! a) ! b)) l (x,y) =
         integer_square_map (rust_d4_action a) l
           (integer_square_map (rust_d4_action b) l (x,y))"
proof -
  have a: "a=0 \<or> a=1 \<or> a=2 \<or> a=3 \<or> a=4 \<or> a=5 \<or> a=6 \<or> a=7"
    using assms(1) by arith
  have b: "b=0 \<or> b=1 \<or> b=2 \<or> b=3 \<or> b=4 \<or> b=5 \<or> b=6 \<or> b=7"
    using assms(2) by arith
  show ?thesis using a b
    by (auto simp: rust_d4_action_def rust_d4_composition_table_def
        integer_square_map_def Let_def)
qed

end
