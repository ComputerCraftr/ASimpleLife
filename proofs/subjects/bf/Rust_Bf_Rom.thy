theory Rust_Bf_Rom
  imports Rust_Import
begin

text \<open>The imported row is the source-checked field-reversal expression.
This decoder is specified independently by fixed physical field offsets. These
facts address the 41-bit instruction word before its hash-table placement;
they do not prove the ROM table lookup, circuit tiling, or CPU execution.\<close>

definition bf_rom_decode :: "bool list \<Rightarrow> (bool list \<times> bool list \<times> bool list \<times> bool list \<times> bool list \<times> bool list \<times> bool list)" where
  "bf_rom_decode row =
    (rev (take 3 row), rev (take 8 (drop 3 row)),
     rev (take 2 (drop 11 row)), rev (take 16 (drop 13 row)),
     rev (take 2 (drop 29 row)), rev (take 8 (drop 31 row)),
     rev (take 2 (drop 39 row)))"

lemma rust_bf_rom_row_width:
  assumes "length op = 3" "length v1 = 8" "length m1 = 2"
    "length v2 = 16" "length m2 = 2" "length v3 = 8" "length m3 = 2"
  shows "length (rust_bf_rom_row op v1 m1 v2 m2 v3 m3) = 41"
  using assms by (simp add: rust_bf_rom_row_def)

lemma rust_bf_rom_decoder_inverse:
  assumes "length op = 3" "length v1 = 8" "length m1 = 2"
    "length v2 = 16" "length m2 = 2" "length v3 = 8" "length m3 = 2"
  shows "bf_rom_decode (rust_bf_rom_row op v1 m1 v2 m2 v3 m3) = (op,v1,m1,v2,m2,v3,m3)"
  using assms by (simp add: bf_rom_decode_def rust_bf_rom_row_def take_append drop_append)

end
