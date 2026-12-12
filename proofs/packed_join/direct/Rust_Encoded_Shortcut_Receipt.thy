theory Rust_Encoded_Shortcut_Receipt
  imports Rust_Encoded_Readout Rust_Encoded_Masks
begin

unbundle bit_operations_syntax

text \<open>This is the source-pinned selected receipt of the bounded
modulus-eight difference-covector shortcut. The two frame orders are distinct
forward-time queries. Source admission and the identity physical-seam guard
are supplied by the existing encoded caller chain; the optimization does not
assert arbitrary physical seam symmetry.\<close>

lemma rust_shortcut_selected_finite:
  "list_all (\<lambda>prior. list_all (\<lambda>inlet. list_all (\<lambda>f. list_all (\<lambda>g.
    rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 =
      Some (rust_shortcut_selected_frames prior inlet f g))
    encoded_legal_charts) encoded_legal_charts) [0..<16]) [1..<8]"
  by eval

lemma rust_shortcut_selected_matches_ordered_caller:
  assumes "1 \<le> prior" "prior < 8" "inlet < 16"
    "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
  shows "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 =
      Some (rust_shortcut_selected_frames prior inlet f g)"
    and "rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 =
      Some (rust_shortcut_selected_frames prior inlet g f)"
  using rust_shortcut_selected_finite assms by (auto simp: list_all_iff)

lemma rust_shortcut_first_hit_matches_both_orders:
  assumes prior: "1 \<le> prior" "prior < 8" and inlet: "inlet < 16"
    and f: "f \<in> set encoded_legal_charts" and g: "g \<in> set encoded_legal_charts"
  defines "fg \<equiv> rust_shortcut_selected_frames prior inlet f g"
    and "gf \<equiv> rust_shortcut_selected_frames prior inlet g f"
  shows "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some fg \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 = Some gf \<and>
    (rust_two_value_first_hit (fst fg) (snd fg) = Some 0 \<longleftrightarrow> fst fg \<noteq> 0) \<and>
    (rust_two_value_first_hit (fst fg) (snd fg) = Some 1 \<longleftrightarrow> fst fg = 0 \<and> snd fg \<noteq> 0) \<and>
    (rust_two_value_first_hit (fst fg) (snd fg) = None \<longleftrightarrow> fst fg = 0 \<and> snd fg = 0) \<and>
    (rust_two_value_first_hit (fst gf) (snd gf) = Some 0 \<longleftrightarrow> fst gf \<noteq> 0) \<and>
    (rust_two_value_first_hit (fst gf) (snd gf) = Some 1 \<longleftrightarrow> fst gf = 0 \<and> snd gf \<noteq> 0) \<and>
    (rust_two_value_first_hit (fst gf) (snd gf) = None \<longleftrightarrow> fst gf = 0 \<and> snd gf = 0)"
  using rust_shortcut_selected_matches_ordered_caller[OF prior inlet f g]
  by (auto simp: fg_def gf_def rust_two_value_first_hit_def)

lemma rust_shortcut_selected_mask_bits_finite:
  "list_all (\<lambda>prior. list_all (\<lambda>inlet. list_all (\<lambda>f. list_all (\<lambda>g.
    let values = rust_shortcut_selected_frames prior inlet f g;
        masks = rust_shortcut_masks_frames prior f g
    in (bit (fst masks) inlet \<longleftrightarrow> fst values = 0) \<and>
       (bit (snd masks) inlet \<longleftrightarrow> fst values = 0 \<and> snd values = 0))
    encoded_legal_charts) encoded_legal_charts) [0..<16]) [1..<8]"
  by eval

lemma rust_shortcut_selected_mask_bits:
  assumes "1 \<le> prior" "prior < 8" "inlet < 16"
    "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
  shows "bit (fst (rust_shortcut_masks_frames prior f g)) inlet \<longleftrightarrow>
      fst (rust_shortcut_selected_frames prior inlet f g) = 0"
    and "bit (snd (rust_shortcut_masks_frames prior f g)) inlet \<longleftrightarrow>
      fst (rust_shortcut_selected_frames prior inlet f g) = 0 \<and>
      snd (rust_shortcut_selected_frames prior inlet f g) = 0"
  using rust_shortcut_selected_mask_bits_finite assms by (auto simp: list_all_iff Let_def)

lemma rust_shortcut_encoded_power_finite:
  "list_all (\<lambda>a. list_all (\<lambda>b.
    rust_shortcut_powers (Some (of_nat a)) (Some (of_nat b)) =
      Some [of_nat a, of_nat b, of_nat ((a+b) mod 12)]) [0..<12]) [0..<12]"
  by eval

lemma rust_shortcut_encoded_powers_exact:
  assumes "a < 12" "b < 12"
  shows "rust_shortcut_powers (Some (of_nat a)) (Some (of_nat b)) =
    Some [of_nat a, of_nat b, of_nat ((a+b) mod 12)]"
  using rust_shortcut_encoded_power_finite assms by (auto simp: list_all_iff)

lemma rust_shortcut_decoded_power_transport:
  assumes "a < 12" "b < 12"
  shows "rust_encoded_chart (encoded_frame_at a) =
      Some (of_nat a, map (\<lambda>i. of_nat (encoded_channel a i)) [0..<4])"
    and "rust_encoded_chart (encoded_frame_at b) =
      Some (of_nat b, map (\<lambda>i. of_nat (encoded_channel b i)) [0..<4])"
    and "rust_shortcut_powers (Some (of_nat a)) (Some (of_nat b)) =
      Some [of_nat a, of_nat b, of_nat ((a+b) mod 12)]"
  using rust_encoded_decoder_matches_all_powers rust_shortcut_encoded_powers_exact[OF assms] assms
  by (auto simp: list_all_iff)

lemma rust_shortcut_fallback_selection:
  "rust_shortcut_fallback (Some hit) fallback = Some (hit,True)"
  "rust_shortcut_fallback None (Some hit) = Some (hit,False)"
  "rust_shortcut_fallback None None = None"
  by (simp_all add: rust_shortcut_fallback_def)

end
