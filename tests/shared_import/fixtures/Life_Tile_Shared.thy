theory Life_Tile_Shared imports Main begin
definition imp_life_tile_bit :: "nat list" where "imp_life_tile_bit = [99, 111, 110, 115, 116, 32, 102, 110, 32, 98, 105, 116, 40, 120, 58, 32, 117, 115, 105, 122, 101, 44, 32, 121, 58, 32, 117, 115, 105, 122, 101, 41, 32, 45, 62, 32, 117, 115, 105, 122, 101, 32, 123, 10, 32, 32, 32, 32, 40, 121, 32, 37, 32, 56, 41, 32, 42, 32, 56, 32, 43, 32, 120, 32, 37, 32, 56, 10, 125]"
definition imp_life_tile_bit_kind :: "nat list" where "imp_life_tile_bit_kind = [82, 117, 115, 116, 67, 97, 108, 108, 97, 98, 108, 101]"

abbreviation rust_tile_bit :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_tile_bit x y \<equiv> (y mod 8) * 8 + x mod 8"

lemma shared_tile_bit_range: "rust_tile_bit x y < 64"
proof -
  have x: "x mod 8 < 8" by simp
  have y: "y mod 8 < 8" by simp
  show ?thesis using x y by linarith
qed
lemma shared_tile_bit_last: "rust_tile_bit 7 7 = 63" by simp
end
