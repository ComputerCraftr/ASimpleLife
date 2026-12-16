theory Coordinate_Layout
  imports Rust_Import
begin

text \<open>Neutral coordinate arithmetic only. Physical frame, Life evolution,
  prefix acquisition, and the validity of any source binding are separate.\<close>

definition layout_morton3 :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "layout_morton3 x y = x mod 2 + 2 * (y mod 2) + 4 * (x div 2 mod 2) +
    8 * (y div 2 mod 2) + 16 * (x div 4 mod 2) + 32 * (y div 4 mod 2)"

definition layout_morton_extended :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "layout_morton_extended x y = layout_morton3 x y + 32 * (x div 8) + 64 * (y div 8)"

definition layout_row_major :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "layout_row_major x y = 8 * y + x"

definition layout_tile_slot :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "layout_tile_slot side x y = rust_tile_slot side x y"

definition layout_tile_bit :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "layout_tile_bit x y = rust_tile_bit x y"

definition layout_reverse_morton :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "layout_reverse_morton x y = 63 - layout_morton3 x y"

definition layout_local8 :: "(int \<times> int) \<Rightarrow> (int \<times> int) \<Rightarrow> (nat \<times> nat) option" where
  "layout_local8 origin point = (let x = fst point - fst origin; y = snd point - snd origin in
    if 0 \<le> x \<and> x < 8 \<and> 0 \<le> y \<and> y < 8 then Some (nat x, nat y) else None)"

definition layout_perimeter6 :: "(nat \<times> nat) list" where
  "layout_perimeter6 = [(0,0),(1,0),(2,0),(3,0),(4,0),(5,0),
    (6,0),(6,1),(6,2),(6,3),(6,4),(6,5),(6,6),
    (5,6),(4,6),(3,6),(2,6),(1,6),(0,6),(0,5),(0,4),(0,3),(0,2),(0,1)]"

definition layout_perimeter_point :: "nat \<Rightarrow> (nat \<times> nat) option" where
  "layout_perimeter_point i = (if i < length layout_perimeter6 then Some (layout_perimeter6 ! i) else None)"

definition layout_perimeter_index :: "(nat \<times> nat) \<Rightarrow> nat option" where
  "layout_perimeter_index p = map_of (zip layout_perimeter6 [0..<24]) p"

lemma layout_imported_morton:
  "list_all (\<lambda>x. list_all (\<lambda>y. rust_morton_address x y = Some (layout_morton3 x y))
    [0..<8]) [0..<8]"
  by eval

lemma layout_imported_refusal:
  assumes "8 \<le> x \<or> 8 \<le> y"
  shows "rust_morton_address x y = None"
  using assms by (auto simp: rust_morton_address_def)

lemma layout_morton_guarded_extended:
  assumes "x < 8" "y < 8"
  shows "layout_morton_extended x y = layout_morton3 x y"
  using assms by (simp add: layout_morton_extended_def)

lemma layout_extended_legacy_formula:
  "layout_morton_extended x y = x mod 2 + 2 * (y mod 2) + 4 * (x div 2 mod 2) +
    8 * (y div 2 mod 2) + 16 * (x div 4) + 32 * (y div 4)"
proof -
  have xx: "x div 4 mod 2 + 2 * (x div 8) = x div 4"
    using div_mult_mod_eq[of "x div 4" 2] by (simp add: div_mult2_eq[symmetric] algebra_simps)
  have yy: "y div 4 mod 2 + 2 * (y div 8) = y div 4"
    using div_mult_mod_eq[of "y div 4" 2] by (simp add: div_mult2_eq[symmetric] algebra_simps)
  show ?thesis unfolding layout_morton_extended_def layout_morton3_def using xx yy by linarith
qed

lemma layout_tile_bit_chart:
  assumes "x < 8" "y < 8"
  shows "layout_tile_bit x y = layout_row_major x y"
  using assms by (simp add: layout_tile_bit_def layout_row_major_def)

lemma layout_local8_bounds:
  assumes "layout_local8 origin point = Some (x, y)"
  shows "x < 8 \<and> y < 8 \<and> fst point = fst origin + int x \<and> snd point = snd origin + int y"
  using assms by (auto simp: layout_local8_def Let_def split: if_splits prod.splits)

lemma layout_chart_coordinate_bounds:
  "list_all (\<lambda>x. list_all (\<lambda>y. layout_morton3 x y < 64 \<and>
    layout_row_major x y < 64) [0..<8]) [0..<8]"
  by eval

lemma layout_outside_chart_distinct:
  "layout_morton3 8 0 = 0 \<and> layout_morton_extended 8 0 = 32 \<and>
   layout_local8 (0,0) (8,0) = None"
  by eval

lemma layout_perimeter_roundtrip:
  "list_all (\<lambda>i. case layout_perimeter_point i of None \<Rightarrow> False
    | Some p \<Rightarrow> layout_perimeter_index p = Some i) [0..<24]"
  by eval

end
