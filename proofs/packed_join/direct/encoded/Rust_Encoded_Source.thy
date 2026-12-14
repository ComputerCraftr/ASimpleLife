theory Rust_Encoded_Source
  imports Rust_Import
begin

unbundle bit_operations_syntax

text \<open>The imported writer and admission compare all sixteen 64-bit
parent_words. The source is exactly the packed union of four possible translated
copies of the imported glider seed, including its dead exterior in the 32 by
32 parent. This is a source admission result, not a claim about arbitrary
exterior evolution or a nonidentity physical seam.\<close>

lemma rust_source_patch_coordinates_in_parent:
  "length rust_glider_ports = 4 \<and> length rust_glider_seed = 5 \<and>
   list_all (\<lambda>(px,py). 0 \<le> px \<and> 0 \<le> py \<and> px + 1 < 32 \<and> py < 32 \<and>
      list_all (\<lambda>(x,y). 0 \<le> x \<and> 0 \<le> y \<and> px+x < 32 \<and> py+y < 32) rust_glider_seed) rust_glider_ports"
  by eval

lemma rust_source_admission_exact_patches:
  assumes "rust_source_authenticate parent_words = Some inlet_bits"
  shows "length parent_words = 16" "inlet_bits = rust_source_marker_mask parent_words"
    "parent_words = rust_source_pack (rust_source_cells inlet_bits)"
  using assms by (auto simp: rust_source_authenticate_def rust_source_expected_def Let_def split: if_splits)

lemma rust_source_rejects_other_packed_parents:
  assumes "length parent_words = 16" "parent_words \<noteq> rust_source_expected (rust_source_marker_mask parent_words)"
  shows "rust_source_authenticate parent_words = None"
  using assms by (simp add: rust_source_authenticate_def Let_def)

lemma rust_source_all_sixteen_patches_admitted:
  "list_all (\<lambda>inlet_bits. rust_source_authenticate (rust_source_expected (of_nat inlet_bits)) = Some (of_nat inlet_bits)) [0..<16]"
  by eval

lemma rust_source_extra_live_cell_rejected:
  "list_all (\<lambda>inlet_bits. let parent_words = rust_source_expected (of_nat inlet_bits)
    in rust_source_authenticate (parent_words[0 := parent_words ! 0 OR 1]) = None) [0..<16]"
  by eval

lemma rust_source_displaced_patch_rejected:
  "rust_source_authenticate (rust_source_pack (map (\<lambda>(x,y). (x+9,y+8)) rust_glider_seed)) = None"
  by eval

lemma rust_source_reflected_patch_rejected:
  "rust_source_authenticate (rust_source_pack (map (\<lambda>(x,y). (10-x,y+8)) rust_glider_seed)) = None"
  by eval

end
