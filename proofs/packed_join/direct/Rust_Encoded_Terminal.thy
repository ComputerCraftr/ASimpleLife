theory Rust_Encoded_Terminal
  imports Rust_Encoded_Source Rust_Encoded_Chronology_Exact Rust_Encoded_Mask_Bits
begin

text \<open>This theorem joins the imported full-parent source admission,
identity physical seam, source-selected ordered interval receipts, and the
no-hit mask bits. The second order is a fresh request with the same original
prior. It is not reverse-time Life and makes no claim for arbitrary exterior.\<close>

lemma rust_encoded_legal_chart_bounds_finite:
  "list_all (\<lambda>f. length f = 4 \<and> list_all (\<lambda>i. unat (f ! i) < 8) [0..<4]) encoded_legal_charts"
  by eval

lemma rust_encoded_legal_chart_bounds:
  assumes "f \<in> set encoded_legal_charts"
  shows "length f = 4" "\<And>i. i < 4 \<Longrightarrow> unat (f ! i) < 8"
  using rust_encoded_legal_chart_bounds_finite assms by (auto simp: list_all_iff)

lemma rust_encoded_sequential_values_total:
  assumes first: "f \<in> set encoded_legal_charts" and second: "g \<in> set encoded_legal_charts"
  shows "\<exists>a b. rust_sequential_interval_values inlet prior f g = Some (a,b)"
proof -
  obtain channels first_prior where first_result:
    "rust_apply_interval inlet prior f [1,-1,0,0] 8 = Some (channels,first_prior)"
    using rust_apply_interval_admitted[where input_channels=inlet and input_prior=prior and frame=f and covector="[1,-1,0,0]" and modulus=8]
      rust_encoded_legal_chart_bounds[OF first] by auto
  obtain next_channels next_prior where next_result:
    "rust_apply_interval channels first_prior g [1,-1,0,0] 8 = Some (next_channels,next_prior)"
    using rust_apply_interval_admitted[where input_channels=channels and input_prior=first_prior and frame=g and covector="[1,-1,0,0]" and modulus=8]
      rust_encoded_legal_chart_bounds[OF second] by auto
  show ?thesis using first_result next_result by (auto simp: rust_sequential_interval_values_def)
qed

lemma rust_encoded_caller_nohit_flags:
  assumes "rust_caller_values inlet prior f g covector modulus = Some (a,b)"
  shows "rust_first_nohit_flag prior f covector modulus inlet \<longleftrightarrow> a = 0"
    and "rust_second_nohit_flag prior f g covector modulus inlet \<longleftrightarrow> a = 0 \<and> b = 0"
  using assms by (auto simp: rust_caller_values_def rust_first_nohit_flag_def rust_second_nohit_flag_def Let_def
      split: option.splits prod.splits if_splits)

lemma rust_encoded_selected_mask_bits:
  assumes inlet: "inlet < 16" and first: "f \<in> set encoded_legal_charts" and second: "g \<in> set encoded_legal_charts"
    and result: "rust_caller_values (of_nat inlet) prior f g [1,-1,0,0] 8 = Some (a,b)"
  shows "\<exists>mask_a mask_b. rust_mask_fold prior f g [1,-1,0,0] 8 = Some (mask_a,mask_b) \<and>
    (bit mask_a inlet \<longleftrightarrow> a = 0) \<and> (bit mask_b inlet \<longleftrightarrow> a = 0 \<and> b = 0)"
proof -
  have left_length: "length f = 4" and left_shifts: "\<And>i. i < 4 \<Longrightarrow> unat (f ! i) < 8"
    using rust_encoded_legal_chart_bounds[OF first] by auto
  have right_length: "length g = 4" and right_shifts: "\<And>i. i < 4 \<Longrightarrow> unat (g ! i) < 8"
    using rust_encoded_legal_chart_bounds[OF second] by auto
  obtain mask_a mask_b where folded:
    "rust_mask_fold prior f g [1,-1,0,0] 8 = Some (mask_a,mask_b)"
    and bit_a: "bit mask_a inlet \<longleftrightarrow> (\<exists>v \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]). inlet = unat v \<and> rust_first_nohit_flag prior f [1,-1,0,0] 8 v)"
    and bit_b: "bit mask_b inlet \<longleftrightarrow> (\<exists>v \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]). inlet = unat v \<and> rust_second_nohit_flag prior f g [1,-1,0,0] 8 v)"
    using rust_mask_fold_admitted_mixed_bits[where position=inlet and left_frame=f and right_frame=g and covector="[1,-1,0,0]" and modulus=8 and prior=prior]
      inlet left_length right_length left_shifts right_shifts by auto
  have member: "(of_nat inlet :: 8 word) \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16])"
    using inlet by auto
  have byte_bound: "inlet < 256" using inlet by arith
  have unsigned: "unat (of_nat inlet :: 8 word) = inlet" using byte_bound by (simp add: unat_of_nat)
  have unique: "\<And>v :: 8 word. inlet = unat v \<Longrightarrow> v = of_nat inlet"
    using unsigned by (metis word_unat_eq_iff)
  have first_flag: "rust_first_nohit_flag prior f [1,-1,0,0] 8 (of_nat inlet) \<longleftrightarrow> a = 0"
    and second_flag: "rust_second_nohit_flag prior f g [1,-1,0,0] 8 (of_nat inlet) \<longleftrightarrow> a = 0 \<and> b = 0"
    using rust_encoded_caller_nohit_flags[OF result] by auto
  have pick: "(\<exists>v \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]).
         inlet = unat v \<and> P v) \<longleftrightarrow> P (of_nat inlet)" for P :: "8 word \<Rightarrow> bool"
  proof
    assume "\<exists>v \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]). inlet = unat v \<and> P v"
    then obtain v :: "8 word" where h: "inlet = unat v" "P v" by blast
    show "P (of_nat inlet)" using h(2) by (simp only: unique[OF h(1)])
  next
    assume a: "P (of_nat inlet)"
    show "\<exists>v \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]). inlet = unat v \<and> P v"
      by (rule bexI[OF _ member]) (simp only: unsigned a simp_thms)
  qed
  show ?thesis
    apply (rule exI[where x=mask_a], rule exI[where x=mask_b])
    by (simp only: folded bit_a bit_b pick first_flag second_flag simp_thms)
qed

theorem rust_encoded_admitted_two_order_first_hit:
  fixes words :: "64 word list" and seam :: "8 word list"
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and seam: "\<not> rust_encoded_seam_refuses seam"
    and inlet: "inlet < 16" and prior_lower: "1 \<le> prior" and prior_upper: "prior < 8"
    and first: "f \<in> set encoded_legal_charts" and second: "g \<in> set encoded_legal_charts"
  shows "words = rust_source_pack (rust_source_cells (of_nat inlet)) \<and> seam = [0,1,2,3] \<and>
    (\<exists>a b c d forward_a forward_b reverse_a reverse_b.
      rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some (a,b) \<and>
      rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 = Some (c,d) \<and>
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) f g = Some (a,b) \<and>
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) g f = Some (c,d) \<and>
      rust_mask_fold (of_nat prior) f g [1,-1,0,0] 8 = Some (forward_a,forward_b) \<and>
      rust_mask_fold (of_nat prior) g f [1,-1,0,0] 8 = Some (reverse_a,reverse_b) \<and>
      (bit forward_a inlet \<longleftrightarrow> a = 0) \<and> (bit forward_b inlet \<longleftrightarrow> a = 0 \<and> b = 0) \<and>
      (bit reverse_a inlet \<longleftrightarrow> c = 0) \<and> (bit reverse_b inlet \<longleftrightarrow> c = 0 \<and> d = 0) \<and>
      (rust_two_value_first_hit a b = Some 0 \<longleftrightarrow> a \<noteq> 0) \<and>
      (rust_two_value_first_hit a b = Some 1 \<longleftrightarrow> a = 0 \<and> b \<noteq> 0) \<and>
      (rust_two_value_first_hit a b = None \<longleftrightarrow> a = 0 \<and> b = 0) \<and>
      (rust_two_value_first_hit c d = Some 0 \<longleftrightarrow> c \<noteq> 0) \<and>
      (rust_two_value_first_hit c d = Some 1 \<longleftrightarrow> c = 0 \<and> d \<noteq> 0) \<and>
      (rust_two_value_first_hit c d = None \<longleftrightarrow> c = 0 \<and> d = 0))"
proof -
  have physical: "words = rust_source_pack (rust_source_cells (of_nat inlet))"
    using rust_source_admission_exact_patches[OF source] by blast
  have identity: "seam = [0,1,2,3]" using rust_encoded_admitted_physical_seam[OF seam] .
  obtain a b where forward_seq: "rust_sequential_interval_values (of_nat inlet) (of_nat prior) f g = Some (a,b)"
    using rust_encoded_sequential_values_total[OF first second, where inlet="of_nat inlet" and prior="of_nat prior"] by blast
  obtain c d where reverse_seq: "rust_sequential_interval_values (of_nat inlet) (of_nat prior) g f = Some (c,d)"
    using rust_encoded_sequential_values_total[OF second first, where inlet="of_nat inlet" and prior="of_nat prior"] by blast
  have forward: "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some (a,b)"
    and reverse: "rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 = Some (c,d)"
    using rust_encoded_selected_values_exact[OF prior_lower prior_upper inlet first second] forward_seq reverse_seq by auto
  obtain forward_a forward_b where forward_masks:
    "rust_mask_fold (of_nat prior) f g [1,-1,0,0] 8 = Some (forward_a,forward_b)"
    "bit forward_a inlet \<longleftrightarrow> a = 0" "bit forward_b inlet \<longleftrightarrow> a = 0 \<and> b = 0"
    using rust_encoded_selected_mask_bits[OF inlet first second forward] by blast
  obtain reverse_a reverse_b where reverse_masks:
    "rust_mask_fold (of_nat prior) g f [1,-1,0,0] 8 = Some (reverse_a,reverse_b)"
    "bit reverse_a inlet \<longleftrightarrow> c = 0" "bit reverse_b inlet \<longleftrightarrow> c = 0 \<and> d = 0"
    using rust_encoded_selected_mask_bits[OF inlet second first reverse] by blast
  show ?thesis using physical identity forward reverse forward_seq reverse_seq forward_masks reverse_masks
    by (auto simp: rust_two_value_first_hit_def)
qed

end
