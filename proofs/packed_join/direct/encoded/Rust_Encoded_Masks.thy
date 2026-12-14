theory Rust_Encoded_Masks
  imports Rust_Encoded_Mask_Bits
begin

unbundle bit_operations_syntax

text \<open>This source-linked result covers the two shortcut no-hit masks.
It treats the four routed channel bitsets as inputs, and does not claim the
selected scalar receipt, dispatcher, or physical seam transport. Both temporal
orders are separate applications with their own routed inputs and prior.\<close>

lemma rust_shortcut_truth_has_channel_bits:
  fixes inlet :: nat
  assumes "channel < 4" "inlet < 16"
  shows "bit (rust_shortcut_truth ! channel) inlet \<longleftrightarrow> bit inlet channel"
proof -
  have table: "list_all (\<lambda>c. list_all (\<lambda>i. bit (rust_shortcut_truth ! c) i = bit i c) [0..<16]) [0..<4]"
    by eval
  show ?thesis using assms table by (auto simp: list_all_iff)
qed

lemma rust_shortcut_first_mask_scalar:
  fixes p n p2 n2 :: "16 word"
  assumes "1 \<le> prior" "prior < 8" "inlet < 16"
  shows "bit (fst (rust_shortcut_masks prior p n p2 n2)) inlet \<longleftrightarrow>
    (int prior + (if bit p inlet then 1 else 0) - (if bit n inlet then 1 else 0)) mod 8 = 0"
proof -
  have prior_cases: "prior = 1 \<or> prior = 2 \<or> prior = 3 \<or> prior = 4 \<or> prior = 5 \<or> prior = 6 \<or> prior = 7"
    using assms by presburger
  show ?thesis using prior_cases assms(3)
    by (cases "bit p inlet"; cases "bit n inlet";
        auto simp: rust_shortcut_masks_def Let_def bit_and_iff bit_not_iff)
qed

lemma rust_shortcut_second_mask_scalar:
  fixes p n p2 n2 :: "16 word"
  assumes "inlet < 16"
  shows "bit (snd (rust_shortcut_masks prior p n p2 n2)) inlet \<longleftrightarrow>
    bit (fst (rust_shortcut_masks prior p n p2 n2)) inlet \<and>
    ((if bit p2 inlet then (1::int) else 0) - (if bit n2 inlet then 1 else 0)) mod 8 = 0"
  using assms by (cases "bit p2 inlet"; cases "bit n2 inlet";
    auto simp: rust_shortcut_masks_def Let_def bit_and_iff bit_not_iff bit_xor_iff)

theorem rust_shortcut_complete_nohit_both_orders:
  fixes p n p2 n2 rp rn rp2 rn2 :: "16 word"
  assumes prior_lower: "1 \<le> prior" and prior_upper: "prior < 8" and inlet: "inlet < 16"
  shows "bit (fst (rust_shortcut_masks prior p n p2 n2)) inlet \<longleftrightarrow>
    (int prior + (if bit p inlet then 1 else 0) - (if bit n inlet then 1 else 0)) mod 8 = 0"
    and "bit (snd (rust_shortcut_masks prior p n p2 n2)) inlet \<longleftrightarrow>
      (int prior + (if bit p inlet then 1 else 0) - (if bit n inlet then 1 else 0)) mod 8 = 0 \<and>
      ((if bit p2 inlet then (1::int) else 0) - (if bit n2 inlet then 1 else 0)) mod 8 = 0"
    and "bit (fst (rust_shortcut_masks prior rp rn rp2 rn2)) inlet \<longleftrightarrow>
    (int prior + (if bit rp inlet then 1 else 0) - (if bit rn inlet then 1 else 0)) mod 8 = 0"
    and "bit (snd (rust_shortcut_masks prior rp rn rp2 rn2)) inlet \<longleftrightarrow>
      (int prior + (if bit rp inlet then 1 else 0) - (if bit rn inlet then 1 else 0)) mod 8 = 0 \<and>
      ((if bit rp2 inlet then (1::int) else 0) - (if bit rn2 inlet then 1 else 0)) mod 8 = 0"
  by (simp_all only: rust_shortcut_second_mask_scalar[OF inlet]
        rust_shortcut_first_mask_scalar[OF prior_lower prior_upper inlet])

end
