theory Rust_Packed_Parent
  imports Rust_Separator_Core
begin

unbundle bit_operations_syntax

lemma shifted_nibble_at:
  fixes w :: "'a::len word"
  assumes "4 \<le> LENGTH('a)"
  shows "bit (push_bit start (ucast (drop_bit offset w AND 15) :: 'b::len word)) i =
    (start \<le> i \<and> i < LENGTH('b) \<and> i - start < 4 \<and> bit w (offset + (i - start)))"
proof -
  have mask_15: "(15 :: 'a word) = mask 4"
    by (simp add: mask_eq_exp_minus_1)
  have mask_bound: "j < min LENGTH('a) 4 \<longleftrightarrow> j < 4" for j
    by (simp only: min_absorb2[OF assms])
  have cast_bound: "i < LENGTH('b) \<Longrightarrow> i - start < LENGTH('b)" by arith
  show ?thesis
    by (auto simp only: mask_15 bit_push_bit_iff bit_ucast_iff bit_and_iff
        Word.bit_mask_iff bit_drop_bit_eq comp_apply possible_bit_word mask_bound
        intro: cast_bound)
qed

lemma pack_nibble_bit:
  fixes w :: "16 word"
  shows "bit (push_bit start (ucast (drop_bit offset w AND 15) :: 64 word)) i =
    (start \<le> i \<and> i < 64 \<and> i - start < 4 \<and> bit w (offset + (i - start)))"
  using shifted_nibble_at[where w=w and start=start and offset=offset and i=i and 'b=64, simplified]
  by assumption

lemma crop_nibble_bit:
  fixes w :: "64 word"
  shows "bit (push_bit start (ucast (drop_bit offset w AND 15) :: 16 word)) i =
    (start \<le> i \<and> i < 16 \<and> i - start < 4 \<and> bit w (offset + (i - start)))"
  using shifted_nibble_at[where w=w and start=start and offset=offset and i=i and 'b=16, simplified]
  by assumption

lemma rust_parent_tile_layout:
  assumes "x < 8" "y < 8"
  shows "bit (rust_parent_tile nw ne sw se) (y * 8 + x) =
    (if y < 4 then
       (if x < 4 then bit nw (y * 4 + x) else bit ne (y * 4 + (x - 4)))
     else
       (if x < 4 then bit sw ((y - 4) * 4 + x)
        else bit se ((y - 4) * 4 + (x - 4))))"
proof -
  have X: "x = 0 \<or> x = 1 \<or> x = 2 \<or> x = 3 \<or> x = 4 \<or> x = 5 \<or> x = 6 \<or> x = 7"
    using assms by arith
  have Y: "y = 0 \<or> y = 1 \<or> y = 2 \<or> y = 3 \<or> y = 4 \<or> y = 5 \<or> y = 6 \<or> y = 7"
    using assms by arith
  show ?thesis using X Y
    by (elim disjE; hypsubst;
      simp only: rust_parent_tile_def bit_or_iff pack_nibble_bit bit_0_eq; simp)
qed

lemma rust_parent_output_layout:
  assumes "x < 4" "y < 4"
  shows "bit (rust_parent nw ne sw se) (y * 4 + x) =
    bit (snd (snd (rust_scalar_h1 (rust_parent_tile nw ne sw se)))) ((y + 2) * 8 + (x + 2))"
proof -
  have X: "x = 0 \<or> x = 1 \<or> x = 2 \<or> x = 3" using assms by arith
  have Y: "y = 0 \<or> y = 1 \<or> y = 2 \<or> y = 3" using assms by arith
  show ?thesis using X Y
    by (elim disjE; hypsubst;
      simp only: rust_parent_def bit_or_iff crop_nibble_bit bit_0_eq; simp add: rust_parent_observation_def)
qed

definition packed_parent8_grid ::
  "16 word \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "packed_parent8_grid nw ne sw se p =
    (let x = fst p; y = snd p in
      if 0 \<le> x \<and> x < 8 \<and> 0 \<le> y \<and> y < 8 then
        (if y < 4 then
          (if x < 4 then bit nw (nat y * 4 + nat x) else bit ne (nat y * 4 + nat (x - 4)))
         else
          (if x < 4 then bit sw (nat (y - 4) * 4 + nat x)
           else bit se (nat (y - 4) * 4 + nat (x - 4))))
      else False)"

lemma rust_parent_grid_layout:
  "finite_tile_grid (rust_parent_tile nw ne sw se) = packed_parent8_grid nw ne sw se"
proof (rule ext)
  fix p :: "int \<times> int"
  let ?x = "fst p"
  let ?y = "snd p"
  show "finite_tile_grid (rust_parent_tile nw ne sw se) p = packed_parent8_grid nw ne sw se p"
  proof (cases "0 \<le> ?x \<and> ?x < 8 \<and> 0 \<le> ?y \<and> ?y < 8")
    case True
    have sizes: "nat ?x < 8" "nat ?y < 8" using True by arith+
    have x_pos: "nat ?x < 4 \<longleftrightarrow> ?x < 4" "nat ?x - 4 = nat (?x - 4)"
      using True by arith+
    have y_pos: "nat ?y < 4 \<longleftrightarrow> ?y < 4" "nat ?y - 4 = nat (?y - 4)"
      using True by arith+
    show ?thesis using True
      by (simp add: finite_tile_grid_def packed_parent8_grid_def Let_def
          rust_parent_tile_layout[OF sizes] x_pos y_pos)
  next
    case False
    have tile_empty: "\<not> finite_tile_grid (rust_parent_tile nw ne sw se) p"
      using False unfolding finite_tile_grid_def by blast
    have grid_empty: "\<not> packed_parent8_grid nw ne sw se p"
      by (simp only: packed_parent8_grid_def Let_def False if_False not_False_eq_True)
    show ?thesis using tile_empty grid_empty by blast
  qed
qed

theorem rust_packed_parent_refines:
  assumes "x < 4" "y < 4"
  shows "bit (rust_parent nw ne sw se) (y * 4 + x) =
    synchronous_step (packed_parent8_grid nw ne sw se) (int (x + 2), int (y + 2))"
proof -
  have interior: "0 < x + 2" "x + 2 < 7" "0 < y + 2" "y + 2 < 7"
    using assms by arith+
  show ?thesis
    by (simp only: rust_parent_output_layout[OF assms] imported_h1_interior_grid[OF interior]
        rust_parent_grid_layout)
qed

end
