theory Rust_Eight_Refinement
  imports Rust_Eight_Crop
begin

unbundle bit_operations_syntax

text \<open>The mathematical board is indexed from the northwest corner of
the 32-by-32 input. Each scalar word represents an eight-by-eight tile in
row-major tile order. The exterior may be arbitrary in the final theorem.\<close>

definition eight_words_grid :: "64 word list \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "eight_words_grid words p = (if 0 \<le> fst p \<and> fst p < 32 \<and> 0 \<le> snd p \<and> snd p < 32 then
    bit (words ! (4 * (nat (snd p) div 8) + nat (fst p) div 8))
      (8 * (nat (snd p) mod 8) + nat (fst p) mod 8) else False)"

definition eight_rows_grid :: "32 word list \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "eight_rows_grid rows p = (if 0 \<le> fst p \<and> fst p < 32 \<and> 0 \<le> snd p \<and> snd p < 32 then
    bit (rows ! (nat (snd p) + 1)) (nat (fst p)) else False)"

lemma eight_row_input_bit:
  assumes "x < 32" "y < 32"
  shows "bit (rust_eight_row_input words y) x =
    bit (words ! (4 * (y div 8) + x div 8)) (8 * (y mod 8) + x mod 8)"
proof -
  have cases: "x = 0 \<or> x = 1 \<or> x = 2 \<or> x = 3 \<or> x = 4 \<or> x = 5 \<or> x = 6 \<or> x = 7 \<or>
    x = 8 \<or> x = 9 \<or> x = 10 \<or> x = 11 \<or> x = 12 \<or> x = 13 \<or> x = 14 \<or> x = 15 \<or>
    x = 16 \<or> x = 17 \<or> x = 18 \<or> x = 19 \<or> x = 20 \<or> x = 21 \<or> x = 22 \<or> x = 23 \<or>
    x = 24 \<or> x = 25 \<or> x = 26 \<or> x = 27 \<or> x = 28 \<or> x = 29 \<or> x = 30 \<or> x = 31"
    using assms by arith
  show ?thesis using cases
    by (elim disjE; hypsubst; simp add: rust_eight_row_input_def Let_def bit_or_iff bit_push_bit_iff bit_ucast_iff bit_drop_bit_eq)
qed

lemma eight_initial_grid:
  "eight_rows_grid (rust_eight_rows_init words) p = eight_words_grid words p"
proof (cases p)
  case (Pair x y)
  show ?thesis
  proof (cases "0 \<le> x \<and> x < 32 \<and> 0 \<le> y \<and> y < 32")
    case True
    have bounds: "nat x < 32" "nat y < 32" using True by auto
    have size: "Suc (nat y) < 34" "Suc (nat y) \<noteq> 33" using bounds by arith+
    show ?thesis using size eight_row_input_bit[OF bounds, where words=words] True
      by (simp add: Pair eight_rows_grid_def eight_words_grid_def rust_eight_rows_init_def)
  next
    case False
    then show ?thesis by (simp only: Pair eight_rows_grid_def eight_words_grid_def fst_conv snd_conv if_False)
  qed
qed

lemma eight_fold_or_bit:
  "bit (foldl (\<lambda>acc i. acc OR f i) initial indices :: 64 word) column =
    (bit initial column \<or> (\<exists>i \<in> set indices. bit (f i) column))"
  by (induction indices arbitrary: initial) (auto simp: bit_or_iff)

lemma eight_pack_bit:
  assumes "q < 4" "x < 8" "y < 8"
  shows "bit (rust_eight_pack rows q) (8*y+x) =
    bit (rows ! (9 + 8 * (q div 2) + y)) (8 * (1 + q mod 2) + x)"
proof -
  have bound: "8*y+x < 64" using assms by arith
  have idx: "\<And>i. 8*i \<le> 8*y+x \<Longrightarrow> 8*y+x-8*i < 8 \<Longrightarrow> i = y"
    using assms by arith
  have len: "LENGTH(8) = 8" "LENGTH(64) = 64" by simp_all
  have lane: "\<And>i. bit (push_bit (8*i) (ucast (ucast (drop_bit (8*(1+q mod 2))
      (rows ! (9+8*(q div 2)+i))) :: 8 word) :: 64 word)) (8*y+x) =
      (i=y \<and> bit (rows ! (9 + 8 * (q div 2) + y)) (8 * (1 + q mod 2) + x))"
  proof -
    fix i
    show "bit (push_bit (8*i) (ucast (ucast (drop_bit (8*(1+q mod 2))
      (rows ! (9+8*(q div 2)+i))) :: 8 word) :: 64 word)) (8*y+x) =
      (i=y \<and> bit (rows ! (9 + 8 * (q div 2) + y)) (8 * (1 + q mod 2) + x))"
      apply (simp only: bit_push_bit_iff possible_bit_word bit_ucast_iff bit_drop_bit_eq comp_apply len)
      using assms bound idx[of i] by (cases "i=y"; auto; arith)
  qed
  show ?thesis
    apply (simp only: rust_eight_pack_def eight_fold_or_bit lane)
    using assms by auto
qed

lemma eight_step_grid_inside:
  assumes "0 < x" "x < 31" "0 < y" "y < 31"
  shows "eight_rows_grid (rust_eight_rows_step rows) (int x,int y) =
    synchronous_step (eight_rows_grid rows) (int x,int y)"
proof -
  have row: "0 < y+1" "y+1 < 33" "x < 32" using assms by arith+
  note eq = rust_eight_rows_step_cell[OF row, where rows=rows]
  have shift: "\<And>w::32 word. bit (push_bit 1 w) x = bit w (x-1)"
    using assms by (simp only: bit_push_bit_iff possible_bit_word; simp)
  show ?thesis using eq[unfolded shift] assms
    by (simp add: eight_rows_grid_def synchronous_step_def nat_diff_distrib' nat_add_distrib
        bit_push_bit_iff bit_drop_bit_eq)
qed

lemma eight_ticks_append_step:
  "rust_eight_rows_ticks (Suc n) rows = rust_eight_rows_step (rust_eight_rows_ticks n rows)"
  by (induction n arbitrary: rows) simp_all

lemma eight_shrinking_region:
  assumes "n \<le> 8" "int n \<le> x" "x + int n < 32" "int n \<le> y" "y + int n < 32"
  shows "eight_rows_grid (rust_eight_rows_ticks n rows) (x,y) = synchronous_ticks n (eight_rows_grid rows) (x,y)"
  using assms
proof (induction n arbitrary: rows x y)
  case 0
  then show ?case by simp
next
  case (Suc n)
  have xy: "0 < x" "x < 31" "0 < y" "y < 31" using Suc.prems by arith+
  have xy_nat: "int (nat x) = x" "int (nat y) = y" using xy by simp_all
  have step: "eight_rows_grid (rust_eight_rows_step (rust_eight_rows_ticks n rows)) (x,y) =
      synchronous_step (eight_rows_grid (rust_eight_rows_ticks n rows)) (x,y)"
    using eight_step_grid_inside[where x="nat x" and y="nat y" and rows="rust_eight_rows_ticks n rows"] xy xy_nat by simp
  have equality: "synchronous_step (eight_rows_grid (rust_eight_rows_ticks n rows)) (x,y) =
      synchronous_step (synchronous_ticks n (eight_rows_grid rows)) (x,y)"
  proof (rule synchronous_locality)
    fix q assume neighbour: "q \<in> neighbourhood (x,y)"
    have tie: "chebyshev_tie (x,y) q" by (rule neighbourhood_ties[OF neighbour])
    have bounds: "int n \<le> fst q" "fst q + int n < 32" "int n \<le> snd q" "snd q + int n < 32"
      using tie Suc.prems by (auto simp: chebyshev_tie_def abs_le_iff; arith)+
    have nbound: "n \<le> 8" using Suc.prems by arith
    show "eight_rows_grid (rust_eight_rows_ticks n rows) q = synchronous_ticks n (eight_rows_grid rows) q"
      using Suc.IH[OF nbound bounds, where rows=rows] by simp
  qed
  show ?case using step equality by (simp only: eight_ticks_append_step synchronous_ticks.simps step equality)
qed

lemma eight_grid_cell:
  assumes "x < 32" "y < 32"
  shows "eight_rows_grid rows (int x,int y) = bit (rows ! Suc y) x"
  using assms by (simp add: eight_rows_grid_def)

lemma eight_result_bit:
  assumes "length words = 16" "q < 4" "x < 8" "y < 8"
  shows "bit (rust_eight_crop words ! q) (8*y+x) =
    eight_rows_grid (rust_eight_rows_ticks 8 (rust_eight_rows_init words))
      (int (8 + 8 * (q mod 2) + x), int (8 + 8 * (q div 2) + y))"
proof -
  have inside: "8 + 8 * (q mod 2) + x < 32" "8 + 8 * (q div 2) + y < 32"
    using assms by arith+
  have col: "8 * (1 + q mod 2) + x = 8 + 8 * (q mod 2) + x" by arith
  have row: "9 + 8 * (q div 2) + y = Suc (8 + 8 * (q div 2) + y)" by arith
  show ?thesis using eight_pack_bit[OF assms(2-4), where rows="rust_eight_rows_ticks 8 (rust_eight_rows_init words)", unfolded col row] inside assms
    apply (subst eight_grid_cell[OF inside])
    by (simp add: rust_eight_crop_def)
qed

theorem rust_eight_crop_refines:
  assumes len: "length words = 16"
    and exterior: "\<And>p. 0 \<le> fst p \<Longrightarrow> fst p < 32 \<Longrightarrow> 0 \<le> snd p \<Longrightarrow> snd p < 32 \<Longrightarrow> eight_words_grid words p = world p"
  shows "length (rust_eight_crop words) = 4 \<and>
    (\<forall>q<4. \<forall>x<8. \<forall>y<8. bit (rust_eight_crop words ! q) (8*y+x) =
       synchronous_ticks 8 world (int (8 + 8 * (q mod 2) + x), int (8 + 8 * (q div 2) + y)))"
proof -
  have each: "bit (rust_eight_crop words ! q) (8*y+x) = synchronous_ticks 8 world
      (int (8 + 8 * (q mod 2) + x), int (8 + 8 * (q div 2) + y))" if bounds: "q < 4" "x < 8" "y < 8" for q x y
  proof -
    let ?x = "int (8 + 8 * (q mod 2) + x)"
    let ?y = "int (8 + 8 * (q div 2) + y)"
    have safe: "8 \<le> ?x" "?x < 24" "8 \<le> ?y" "?y < 24" using bounds by arith+
    have packed: "bit (rust_eight_crop words ! q) (8*y+x) =
      eight_rows_grid (rust_eight_rows_ticks 8 (rust_eight_rows_init words)) (?x,?y)"
      by (rule eight_result_bit[OF len bounds])
    have initial: "eight_rows_grid (rust_eight_rows_init words) = eight_words_grid words"
      by (rule ext; rule eight_initial_grid)
    have halo: "8 \<le> (8::nat)" "int 8 \<le> ?x" "?x + int 8 < 32" "int 8 \<le> ?y" "?y + int 8 < 32"
      using safe by arith+
    have evolution: "eight_rows_grid (rust_eight_rows_ticks 8 (rust_eight_rows_init words)) (?x,?y) =
      synchronous_ticks 8 (eight_words_grid words) (?x,?y)"
      using eight_shrinking_region[OF halo, where rows="rust_eight_rows_init words"]
      by (simp only: initial)
    have outside: "synchronous_ticks 8 (eight_words_grid words) (?x,?y) = synchronous_ticks 8 world (?x,?y)"
      by (rule rust_eight_center_exterior_independent[OF safe exterior])
    show ?thesis using packed evolution outside by simp
  qed
  show ?thesis using each by (auto simp: rust_eight_crop_def)
qed

end
