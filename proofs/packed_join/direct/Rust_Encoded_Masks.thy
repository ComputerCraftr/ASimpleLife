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
  using assms by (interval_cases channel; interval_cases inlet; simp add: rust_shortcut_truth_def bit_simps)

lemma rust_shortcut_first_mask_scalar:
  fixes p n p2 n2 :: "16 word"
  assumes "1 \<le> prior" "prior < 8" "inlet < 16"
  shows "bit (fst (rust_shortcut_masks prior p n p2 n2)) inlet \<longleftrightarrow>
    (int prior + (if bit p inlet then 1 else 0) - (if bit n inlet then 1 else 0)) mod 8 = 0"
  using assms
  by (interval_cases prior; cases "bit p inlet"; cases "bit n inlet";
      auto simp: rust_shortcut_masks_def Let_def bit_and_iff bit_not_iff)

lemma rust_shortcut_second_mask_scalar:
  fixes p n p2 n2 :: "16 word"
  assumes "inlet < 16"
  shows "bit (snd (rust_shortcut_masks prior p n p2 n2)) inlet \<longleftrightarrow>
    bit (fst (rust_shortcut_masks prior p n p2 n2)) inlet \<and>
    ((if bit p2 inlet then (1::int) else 0) - (if bit n2 inlet then 1 else 0)) mod 8 = 0"
  using assms by (cases "bit p2 inlet"; cases "bit n2 inlet";
    auto simp: rust_shortcut_masks_def Let_def bit_and_iff bit_not_iff bit_xor_iff)

lemma rust_shortcut_both_orders_scalar:
  fixes p n p2 n2 rp rn rp2 rn2 :: "16 word"
  assumes "1 \<le> prior" "prior < 8" "inlet < 16"
  shows "bit (fst (rust_shortcut_masks prior p n p2 n2)) inlet \<longleftrightarrow>
    (int prior + (if bit p inlet then 1 else 0) - (if bit n inlet then 1 else 0)) mod 8 = 0"
    and "bit (fst (rust_shortcut_masks prior rp rn rp2 rn2)) inlet \<longleftrightarrow>
    (int prior + (if bit rp inlet then 1 else 0) - (if bit rn inlet then 1 else 0)) mod 8 = 0"
  using rust_shortcut_first_mask_scalar[OF assms] by blast+

end
