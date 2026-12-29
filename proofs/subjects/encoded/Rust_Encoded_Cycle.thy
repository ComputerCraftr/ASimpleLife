theory Rust_Encoded_Cycle
  imports Rust_Import
begin

definition inverse_mod23 :: "nat \<Rightarrow> nat" where
  "inverse_mod23 d =
     (case List.find (\<lambda>u. d * u mod 23 = 1) [0..<23] of
        Some u \<Rightarrow> u
      | None \<Rightarrow> 0)"

definition projective_h :: "nat \<Rightarrow> nat" where
  "projective_h z =
     (let denominator = (8 * z + 18) mod 23 in
        if z = 23 then 1
        else if denominator = 0 then 23
        else ((8 * z + 15) * inverse_mod23 denominator) mod 23)"

lemma rust_encoded_cycle_refines_projective:
  "length rust_encoded_cycle = 12 \<and> distinct rust_encoded_cycle \<and>
    list_all (\<lambda>i. projective_h (unat (rust_encoded_cycle ! i)) =
        unat (rust_encoded_cycle ! ((Suc i) mod 12))) [0..<12]"
  by eval

definition encoded_channel :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "encoded_channel sector_power i = (sector_power + i) mod 4"

lemma encoded_lift_projects_to_order_four:
  "list_all (\<lambda>a. list_all (\<lambda>b. list_all (\<lambda>i.
      encoded_channel ((a+b) mod 12) i =
      encoded_channel a (encoded_channel b i)) [0..<4]) [0..<12]) [0..<12] \<and>
   map (\<lambda>i. encoded_channel 4 i) [0..<4] = [0,1,2,3] \<and>
   list_all (\<lambda>p. encoded_channel p 0 \<noteq> 0) [1..<4]"
  by eval

definition encoded_frame_at :: "nat \<Rightarrow> 8 word list" where
  "encoded_frame_at p = map (\<lambda>i. rust_encoded_cycle ! ((p+i) mod 12)) [0..<4]"

lemma rust_encoded_decoder_matches_all_powers:
  "list_all (\<lambda>p. rust_encoded_chart (encoded_frame_at p) =
      Some (of_nat p, map (\<lambda>i. of_nat (encoded_channel p i)) [0..<4])) [0..<12]"
  by eval

lemma rust_encoded_decoder_rejects_stale_labels:
  "list_all (\<lambda>p. list_all (\<lambda>i.
      rust_encoded_chart ((encoded_frame_at p)[i := 255]) = None) [0..<4]) [0..<12]"
  by eval

lemma rust_encoded_decode_binds_complete_frame:
  assumes "rust_encoded_chart frame = Some result"
  shows "\<exists>p<12. frame = encoded_frame_at p"
proof -
  from assms obtain p where size: "length frame = 4"
    and candidate: "List.find (\<lambda>i. rust_encoded_cycle ! i = frame ! 0)
          [0..<length rust_encoded_cycle] = Some p"
    and agrees: "list_all (\<lambda>i. frame ! i = rust_encoded_cycle ! ((p+i) mod 12)) [0..<4]"
    unfolding rust_encoded_chart_def by (auto split: option.splits if_splits)
  have "p < 12"
    using candidate rust_encoded_cycle_refines_projective
    by (auto simp: find_Some_iff)
  moreover have "frame = encoded_frame_at p"
    using size agrees
    by (auto simp: encoded_frame_at_def list_eq_iff_nth_eq list_all_iff)
  ultimately show ?thesis by blast
qed

text \<open>A successful decode determines the actual power and channel chart,
not only membership of the input frame in the finite cycle.\<close>

lemma rust_encoded_decode_exact_cycle:
  assumes decoded: "rust_encoded_chart frame = Some (sector_power,chart)"
  obtains p where "p < 12" "frame = encoded_frame_at p"
    "sector_power = of_nat p" "chart = map (\<lambda>i. of_nat (encoded_channel p i)) [0..<4]"
proof -
  obtain p where p: "p < 12" "frame = encoded_frame_at p"
    using rust_encoded_decode_binds_complete_frame[OF decoded] by blast
  have exact: "rust_encoded_chart (encoded_frame_at p) =
      Some (of_nat p, map (\<lambda>i. of_nat (encoded_channel p i)) [0..<4])"
    using rust_encoded_decoder_matches_all_powers p(1) by (auto simp: list_all_iff)
  have decoded_fields: "sector_power = of_nat p" "chart = map (\<lambda>i. of_nat (encoded_channel p i)) [0..<4]"
    using decoded exact p(2) by simp_all
  show thesis by (rule that[OF p decoded_fields])
qed

end
