theory Rust_Eight_Crop
  imports Rust_Candidate_Four_Tick
begin

unbundle bit_operations_syntax

text \<open>The imported row function and fixed packing/schedule are linked to
the scalar Rust source. They do not by themselves establish that packed rows
at every time correspond to the independent Life grid, or authenticate the
arena loader, allocation and scheduler.\<close>

lemma eight_boolean_rule:
  "(let n = (a \<noteq> b) \<noteq> c;
        n2 = (a \<and> b) \<or> ((a \<noteq> b) \<and> c);
        s = (f \<noteq> g) \<noteq> h;
        s2 = (f \<and> g) \<or> ((f \<noteq> g) \<and> h);
        horiz = d \<and> e;
        cross = d \<noteq> e;
        ones = (n \<noteq> s) \<noteq> cross;
        carry = (n \<and> s) \<or> ((n \<noteq> s) \<and> cross);
        twos = (((n2 \<noteq> s2) \<noteq> horiz) \<noteq> carry) \<and> \<not> (n2 \<and> s2) \<and> \<not> (horiz \<and> carry)
     in twos \<and> (ones \<or> alive)) = life_rule alive [a,b,c,d,e,f,g,h]"
  by (cases a; cases b; cases c; cases d; cases e; cases f; cases g; cases h; cases alive) (simp_all add: Let_def life_rule_def)

lemma rust_eight_row_matches_life_rule:
  fixes north center south :: "32 word"
  assumes "column < 32"
  shows "bit (rust_eight_row north center south) column = life_rule (bit center column)
    [bit (push_bit 1 north) column, bit north column, bit (drop_bit 1 north) column,
     bit (push_bit 1 center) column, bit (drop_bit 1 center) column,
     bit (push_bit 1 south) column, bit south column, bit (drop_bit 1 south) column]"
  using eight_boolean_rule[of "bit (push_bit 1 north) column" "bit north column" "bit (drop_bit 1 north) column"
    "bit (push_bit 1 center) column" "bit (drop_bit 1 center) column"
    "bit (push_bit 1 south) column" "bit south column" "bit (drop_bit 1 south) column" "bit center column"] assms
  by (simp add: rust_eight_row_def rust_eight_triple_def Let_def bit_xor_iff bit_and_iff bit_or_iff bit_not_iff)

lemma rust_eight_rows_step_cell:
  assumes "0 < row" "row < 33" "column < 32"
  shows "bit (rust_eight_rows_step rows ! row) column =
    life_rule (bit (rows ! row) column)
     [bit (push_bit 1 (rows ! (row-1))) column, bit (rows ! (row-1)) column,
      bit (drop_bit 1 (rows ! (row-1))) column, bit (push_bit 1 (rows ! row)) column,
      bit (drop_bit 1 (rows ! row)) column, bit (push_bit 1 (rows ! (row+1))) column,
      bit (rows ! (row+1)) column, bit (drop_bit 1 (rows ! (row+1))) column]"
  using rust_eight_row_matches_life_rule[OF assms(3), where north="rows ! (row-1)" and center="rows ! row" and south="rows ! (row+1)"] assms
  by (simp add: rust_eight_rows_step_def)

fun eight_pairs :: "nat \<Rightarrow> 32 word list \<Rightarrow> 32 word list" where
  "eight_pairs 0 rows = rows"
| "eight_pairs (Suc n) rows = eight_pairs n (rust_eight_rows_step (rust_eight_rows_step rows))"

lemma rust_eight_ping_pong_schedule:
  "eight_pairs n rows = rust_eight_rows_ticks (2*n) rows"
  by (induction n arbitrary: rows) (simp_all add: mult_Suc)

lemma rust_eight_packing_bounds:
  assumes "q < 4" "y < 8"
  shows "9 + 8 * (q div 2) + y < 33" "1 + q mod 2 < 4" "8*y < 64"
  using assms by arith+

lemma rust_eight_input_geometry:
  assumes "x < 32" "y < 32"
  shows "4 * (y div 8) + x div 8 < 16" "x mod 8 < 8" "y mod 8 < 8"
  using assms by arith+

lemma rust_eight_center_exterior_independent:
  assumes "8 \<le> x" "x < 24" "8 \<le> y" "y < 24"
    and agreement: "\<And>q. 0 \<le> fst q \<Longrightarrow> fst q < 32 \<Longrightarrow> 0 \<le> snd q \<Longrightarrow> snd q < 32 \<Longrightarrow> a q = b q"
  shows "synchronous_ticks 8 a (x,y) = synchronous_ticks 8 b (x,y)"
proof (rule h2_ticks_locality)
  fix q assume span: "h2_span 8 (x,y) q"
  show "a q = b q" by (rule agreement) (use span assms in \<open>auto simp: h2_span_def; arith\<close>)
qed

end
