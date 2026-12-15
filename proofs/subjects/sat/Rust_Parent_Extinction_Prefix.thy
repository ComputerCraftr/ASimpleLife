theory Rust_Parent_Extinction_Prefix
  imports Rust_Parent_Extinction_Geometry Rust_D4_Morton
begin

text \<open>The following layout lemma separates the two-word Morton lookup
from the still-unproved arena bridge. The board assumptions state exactly the
prefix, repetition and reflection facts that must be derived from the actual
canonical child identities and stabilizer; they are not assumed by the Rust
runtime itself. Coordinates are relative to the canonical parent.\<close>

definition parent_independent_morton :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "parent_independent_morton x y =
    x mod 2 + 2 * (y mod 2) + 4 * ((x div 2) mod 2) +
    8 * ((y div 2) mod 2) + 16 * ((x div 4) mod 2) +
    32 * ((y div 4) mod 2)"

definition parent_two_word_cell :: "64 word \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "parent_two_word_cell w0 w1 x y =
    bit (if x div 8 = 0 then w0 else w1)
      (63 - parent_independent_morton (x mod 8) y)"

definition parent_normalized_y :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "parent_normalized_y level y =
    (let yy = y mod 16 in if level = 4 then yy mod 8
      else if yy \<ge> 8 then 15 - yy else yy)"

lemma parent_normalized_y_bounded:
  "parent_normalized_y level y < 8"
proof -
  have yy: "y mod 16 < 16" by simp
  show ?thesis using yy unfolding parent_normalized_y_def Let_def
    by (cases "level = 4"; auto; linarith)
qed

lemma parent_morton_spread_is_independent:
  "rust_parent_spread x + 2 * rust_parent_spread y = parent_independent_morton x y"
  by (simp add: rust_parent_spread_def parent_independent_morton_def algebra_simps)

lemma parent_source_bit_reads_normalized_prefix:
  "rust_parent_source_bit w0 w1 level x y =
    parent_two_word_cell w0 w1 (x mod 16) (parent_normalized_y level y)"
  by (simp add: rust_parent_source_bit_def parent_two_word_cell_def
      parent_normalized_y_def Let_def parent_morton_spread_is_independent)

lemma parent_level4_prefix_reads_canonical_board:
  assumes top: "\<And>u v. u < 16 \<Longrightarrow> v < 8 \<Longrightarrow>
      board u v = parent_two_word_cell w0 w1 u v"
    and repeated_rows: "\<And>u v. u < 16 \<Longrightarrow> v < 16 \<Longrightarrow>
      board u v = board u (v mod 8)"
    and coordinates: "x < 16" "y < 16"
  shows "rust_parent_source_bit w0 w1 4 x y = board x y"
proof -
  have y8: "y mod 8 < 8" by simp
  have representation: "board x (y mod 8) = parent_two_word_cell w0 w1 x (y mod 8)"
    by (rule top[OF coordinates(1) y8])
  have eq: "board x y = parent_two_word_cell w0 w1 x (y mod 8)"
    by (rule trans[OF repeated_rows[OF coordinates] representation])
  show ?thesis using eq
    by (simp add: parent_source_bit_reads_normalized_prefix parent_normalized_y_def
        Let_def mod_less[OF coordinates(1)] mod_less[OF coordinates(2)])
qed

lemma parent_level5_prefix_reads_canonical_board:
  assumes top: "\<And>u v. u < 16 \<Longrightarrow> v < 8 \<Longrightarrow>
      board u v = parent_two_word_cell w0 w1 u v"
    and repeated_reflection: "\<And>u v. u < 32 \<Longrightarrow> v < 32 \<Longrightarrow>
      board u v = board (u mod 16) (parent_normalized_y 5 v)"
    and coordinates: "x < 32" "y < 32"
  shows "rust_parent_source_bit w0 w1 5 x y = board x y"
proof -
  have x16: "x mod 16 < 16" by simp
  have y8: "parent_normalized_y 5 y < 8" by (rule parent_normalized_y_bounded)
  have representation: "board (x mod 16) (parent_normalized_y 5 y) =
      parent_two_word_cell w0 w1 (x mod 16) (parent_normalized_y 5 y)"
    by (rule top[OF x16 y8])
  have eq: "board x y = parent_two_word_cell w0 w1 (x mod 16) (parent_normalized_y 5 y)"
    by (rule trans[OF repeated_reflection[OF coordinates] representation])
  show ?thesis using eq
    by (simp add: parent_source_bit_reads_normalized_prefix)
qed

text \<open>At level four the center and its one-cell halo are contained in
[3,12] squared; at level five they are contained in [7,24] squared. The two preceding
statements therefore cover every receiver, seam input and diagonal read in
those crops. Connecting top and repeated_reflection to the actual framed child
identities and root stabilizer is a separate source-linked arena obligation.\<close>

lemma parent_morton_coordinate_agrees:
  "list_all (\<lambda>x. list_all (\<lambda>y. parent_independent_morton x y = encoded_morton x y)
     [0..<8]) [0..<8]"
  by eval

theorem parent_framed_prefix_bit:
  assumes "f < 8" "x < 8" "y < 8"
  shows "bit (rust_morton_level_three f w) (63 - parent_independent_morton x y) =
    bit w (morton_address (integer_square_map (rust_d4_action f) 7 (int x,int y)))"
proof -
  have eq: "parent_independent_morton x y = encoded_morton x y"
    using parent_morton_coordinate_agrees assms by (auto simp: list_all_iff)
  show ?thesis using rust_d4_morton_coordinate[OF assms, where w=w] by (simp only: eq)
qed

text \<open>Occurrence indices denote complete framed children. The store
must give equal occurrences equal reads, and a set vertical stabilizer bit
must denote reflection of the actual parent. No converse is needed.\<close>

definition parent_join_read :: "nat \<Rightarrow> (nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool) \<Rightarrow>
  nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "parent_join_read side child nw ne sw se x y =
    child (if y < side then if x < side then nw else ne
          else if x < side then sw else se) (x mod side) (y mod side)"

theorem parent_guard_level4_read:
  assumes guard: "rust_parent_shape_guard 4 nw ne sw se vertical width"
    and tree: "\<And>u v. board u v = parent_join_read 8 child nw ne sw se u v"
    and top: "\<And>u v. u < 16 \<Longrightarrow> v < 8 \<Longrightarrow> board u v = parent_two_word_cell w0 w1 u v"
    and bounds: "x < 16" "y < 16"
  shows "rust_parent_source_bit w0 w1 4 x y = board x y"
proof -
  have rows: "u < 16 \<Longrightarrow> v < 16 \<Longrightarrow> board u v = board u (v mod 8)" for u v
    using guard by (auto simp: tree rust_parent_shape_guard_def parent_join_read_def split: if_splits)
  show ?thesis by (rule parent_level4_prefix_reads_canonical_board[OF top rows bounds])
qed

theorem parent_guard_level5_read:
  assumes guard: "rust_parent_shape_guard 5 nw ne sw se vertical width"
    and tree: "\<And>u v. board u v = parent_join_read 16 child nw ne sw se u v"
    and mirror: "\<And>u v. vertical \<Longrightarrow> u < 32 \<Longrightarrow> v < 32 \<Longrightarrow> board u v = board u (31-v)"
    and top: "\<And>u v. u < 16 \<Longrightarrow> v < 8 \<Longrightarrow> board u v = parent_two_word_cell w0 w1 u v"
    and bounds: "x < 32" "y < 32"
  shows "rust_parent_source_bit w0 w1 5 x y = board x y"
proof -
  have reflected: "vertical" using guard by (simp add: rust_parent_shape_guard_def)
  have repeat: "board u v = board (u mod 16) (v mod 16)" for u v
    using guard by (auto simp: tree rust_parent_shape_guard_def parent_join_read_def split: if_splits)
  have fold_row: "list_all (\<lambda>v. (31 - v) mod 16 = 15 - v) [0..<16]" by eval
  show ?thesis
  proof (rule parent_level5_prefix_reads_canonical_board[OF top _ bounds])
    fix u v :: nat
    assume "u < 32" "v < 32"
    let ?i = "u mod 16"
    let ?j = "v mod 16"
    have small: "?i < 16" "?j < 16" by simp_all
    show "board u v = board ?i (parent_normalized_y 5 v)"
    proof (cases "?j \<ge> 8")
      case False then show ?thesis using repeat[of u v] by (simp add: parent_normalized_y_def Let_def)
    next
      case True
      have reflected_cell: "board ?i ?j = board ?i (31 - ?j)"
        using small by (intro mirror[OF reflected]; arith)
      have index: "(31 - ?j) mod 16 = 15 - ?j"
        using fold_row small by (auto simp: list_all_iff)
      have tail: "board ?i (31-?j) = board ?i (15-?j)"
        using repeat[of ?i "31 - ?j"] by (simp add: index)
      show ?thesis using trans[OF repeat[of u v] trans[OF reflected_cell tail]] True
        by (simp add: parent_normalized_y_def Let_def)
    qed
  qed
qed

end
