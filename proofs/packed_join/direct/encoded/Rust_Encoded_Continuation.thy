theory Rust_Encoded_Continuation
  imports Rust_Import
begin

text \<open>
The imported interval is defined from the Rust function body. Its admitted
frame has four byte-valued source indices below eight, the covector consists
of four signed sixteen-bit words, and the modulus is a nonzero sixteen-bit
word. These lemmas concern the source-derived scalar update. No scheduler,
seam, chart identity, or temporal closure is assumed here.
\<close>

lemma rust_interval_source_bit:
  fixes input_channels :: "8 word"
  shows "(drop_bit n input_channels AND (1 :: 8 word)) =
    (if bit input_channels n then 1 else 0)"
  by (rule bit_eqI) (auto simp: bit_and_iff bit_drop_bit_eq bit_1_iff; metis add.right_neutral gr0I)

lemma rust_interval_step_source_bit:
  fixes input_channels channels :: "8 word"
  assumes "i < length frame" "i < length covector"
  shows "rust_interval_step input_channels frame covector i (channels, observation) =
    (channels OR push_bit i (if bit input_channels (unat (frame ! i)) then 1 else 0),
     observation + (if bit input_channels (unat (frame ! i)) then sint (covector ! i) else 0))"
  by (simp add: rust_interval_step_def rust_interval_source_bit Let_def)

lemma rust_interval_signed_covector_bounds:
  fixes coefficient :: "16 word"
  shows "-32768 \<le> sint coefficient" "sint coefficient < 32768"
  using sint_ge[of coefficient] sint_less[of coefficient] by simp_all

lemma rust_interval_modulus_bounds:
  fixes modulus :: "16 word"
  assumes "unat modulus > 0"
  shows "0 < int (unat modulus)" "int (unat modulus) < 65536"
proof -
  show "0 < int (unat modulus)" using assms by (simp only: of_nat_0_less_iff)
  have "unat modulus < 65536" using unsigned_less[of modulus] by simp
  then show "int (unat modulus) < 65536"
    by (simp only: of_nat_less_iff of_nat_numeral)
qed

lemma rust_interval_remainder_bounds:
  fixes modulus :: "16 word" and numerator :: int
  assumes "unat modulus > 0"
  shows "0 \<le> numerator mod int (unat modulus)"
    "numerator mod int (unat modulus) < 65536"
proof -
  have positive: "0 < int (unat modulus)"
    and upper: "int (unat modulus) < 65536"
    using rust_interval_modulus_bounds[OF assms] by auto
  show "0 \<le> numerator mod int (unat modulus)" using positive by simp
  have "numerator mod int (unat modulus) < int (unat modulus)"
    using positive by simp
  with upper show "numerator mod int (unat modulus) < 65536" by arith
qed

theorem rust_apply_interval_admitted:
  fixes input_channels :: "8 word" and input_prior modulus :: "16 word"
  assumes frame: "length frame = 4"
    and covector: "length covector = 4"
    and modulus: "unat modulus > 0"
    and shifts: "\<And>i. i < 4 \<Longrightarrow> unat (frame ! i) < 8"
  shows "\<exists>channels prior. rust_apply_interval input_channels input_prior frame covector modulus =
    Some (channels, prior)"
proof -
  obtain channels observation where folded:
    "foldl (\<lambda>accum i. rust_interval_step input_channels frame covector i accum)
      ((0 :: 8 word), (0 :: int)) [0..<4] = (channels, observation)"
    by (cases "foldl (\<lambda>accum i. rust_interval_step input_channels frame covector i accum)
      ((0 :: 8 word), (0 :: int)) [0..<4]") auto
  let ?remainder = "(int (unat input_prior) + observation) mod int (unat modulus)"
  have bounds: "0 \<le> ?remainder" "?remainder < 65536"
    using rust_interval_remainder_bounds[OF modulus, of "int (unat input_prior) + observation"]
    by auto
  have safe: "\<forall>i<4. \<not> 8 \<le> unat (frame ! i)"
    using shifts by (meson not_le)
  have result: "rust_apply_interval input_channels input_prior frame covector modulus =
    Some (channels, of_int ?remainder)"
    using frame covector modulus safe bounds folded
    by (simp add: rust_apply_interval_def Let_def)
  from result show ?thesis by blast
qed

lemma rust_nohit_branch_stops_on_prior_hit:
  fixes first_channels inlet :: "8 word"
    and first_prior modulus mask_a mask_b :: "16 word"
  assumes "unat inlet < 16" "first_prior \<noteq> 0"
  shows "rust_nohit_branch first_channels first_prior next_frame covector modulus mask_a mask_b inlet =
    Some (mask_a, mask_b, None)"
  using assms by (simp add: rust_nohit_branch_def)

lemma rust_nohit_branch_carries_prior_and_masks:
  fixes first_channels inlet :: "8 word"
    and first_prior modulus mask_a mask_b next_prior :: "16 word"
  assumes inlet: "unat inlet < 16" and nohit: "first_prior = 0"
    and next_result: "rust_apply_interval first_channels first_prior next_frame covector modulus =
      Some (next_channels, next_prior)"
  shows "rust_nohit_branch first_channels first_prior next_frame covector modulus mask_a mask_b inlet =
    Some (mask_a OR push_bit (unat inlet) (1 :: 16 word),
      (if next_prior = 0 then mask_b OR push_bit (unat inlet) (1 :: 16 word) else mask_b),
      Some next_prior)"
  using assms by (simp add: rust_nohit_branch_def)

lemma rust_encoded_seam_rejects_mismatch:
  "seam \<noteq> [0, 1, 2, 3] \<Longrightarrow> rust_encoded_seam_refuses seam"
  by (simp add: rust_encoded_seam_refuses_def)

lemma rust_first_interval_source_prior:
  "rust_first_interval inlet prior frame covector modulus =
    rust_apply_interval inlet prior frame covector modulus"
  by (simp add: rust_first_interval_def)

lemma rust_two_value_first_hit_chronological:
  "rust_two_value_first_hit first_value second_value = Some 0 \<longleftrightarrow> first_value \<noteq> 0"
  "rust_two_value_first_hit first_value second_value = Some 1 \<longleftrightarrow> first_value = 0 \<and> second_value \<noteq> 0"
  "rust_two_value_first_hit first_value second_value = None \<longleftrightarrow> first_value = 0 \<and> second_value = 0"
  by (simp_all add: rust_two_value_first_hit_def)

lemma rust_caller_values_forward_nohit:
  assumes first: "rust_apply_interval inlet prior left_frame covector modulus = Some (channels, 0)"
    and next_result: "rust_apply_interval channels 0 right_frame covector modulus = Some (next_channels, next_prior)"
  shows "rust_caller_values inlet prior left_frame right_frame covector modulus = Some (0, next_prior)"
  using assms by (simp add: rust_caller_values_def)

lemma rust_caller_values_first_hit:
  assumes first: "rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior)"
    and hit: "first_prior \<noteq> 0"
    and next_result: "rust_apply_interval inlet first_prior (map (\<lambda>i. left_frame ! unat i) right_frame) covector modulus = Some (next_channels, next_prior)"
  shows "rust_caller_values inlet prior left_frame right_frame covector modulus = Some (first_prior, next_prior)"
  using assms by (simp add: rust_caller_values_def)


definition interval_hit :: "(8 word \<times> 16 word) option \<Rightarrow> (8 word \<times> 16 word) option \<Rightarrow> 8 word option" where
  "interval_hit first second = (case first of None \<Rightarrow> None
    | Some (_,p) \<Rightarrow> if p \<noteq> 0 then Some 0 else
      (case second of None \<Rightarrow> None | Some (_,q) \<Rightarrow> if q \<noteq> 0 then Some 1 else None))"

lemma rust_caller_chronological:
  assumes result: "rust_caller_values inlet prior f g covector modulus = Some (a,b)"
  defines "first \<equiv> rust_apply_interval inlet prior f covector modulus"
  shows "rust_two_value_first_hit a b =
    interval_hit first (case first of None \<Rightarrow> None | Some (channels,p) \<Rightarrow>
      rust_apply_interval channels p g covector modulus)"
  using result unfolding first_def
  by (auto simp: rust_caller_values_def Let_def interval_hit_def rust_two_value_first_hit_def
      split: option.splits prod.splits if_splits)

lemma rust_caller_both_orders_chronological:
  assumes forward: "rust_caller_values inlet prior left_frame right_frame covector modulus = Some (a,b)"
    and reverse: "rust_caller_values inlet prior right_frame left_frame covector modulus = Some (c,d)"
  defines "first_f \<equiv> rust_apply_interval inlet prior left_frame covector modulus"
    and "first_r \<equiv> rust_apply_interval inlet prior right_frame covector modulus"
  shows "rust_two_value_first_hit a b =
    interval_hit first_f (case first_f of None \<Rightarrow> None | Some (channels,p) \<Rightarrow>
      rust_apply_interval channels p right_frame covector modulus)"
    and "rust_two_value_first_hit c d =
    interval_hit first_r (case first_r of None \<Rightarrow> None | Some (channels,p) \<Rightarrow>
      rust_apply_interval channels p left_frame covector modulus)"
  unfolding first_f_def first_r_def
  by (rule rust_caller_chronological[OF forward], rule rust_caller_chronological[OF reverse])

lemma rust_mask_step_nohit:
  fixes inlet :: "8 word" and prior modulus mask_a mask_b next_prior :: "16 word"
  assumes inlet: "unat inlet < 16"
    and first: "rust_apply_interval inlet prior left_frame covector modulus = Some (channels, 0)"
    and next_result: "rust_apply_interval channels 0 right_frame covector modulus = Some (next_channels, next_prior)"
  shows "rust_mask_step prior left_frame right_frame covector modulus (Some (mask_a, mask_b)) inlet =
    Some (mask_a OR push_bit (unat inlet) (1 :: 16 word),
      (if next_prior = 0 then mask_b OR push_bit (unat inlet) (1 :: 16 word) else mask_b))"
  using assms by (simp add: rust_mask_step_def rust_nohit_branch_def)

lemma rust_mask_step_first_hit:
  fixes inlet :: "8 word" and prior modulus mask_a mask_b first_prior :: "16 word"
  assumes inlet: "unat inlet < 16" and first_hit: "first_prior \<noteq> 0"
    and first: "rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior)"
  shows "rust_mask_step prior left_frame right_frame covector modulus (Some (mask_a, mask_b)) inlet = Some (mask_a, mask_b)"
  using assms by (simp add: rust_mask_step_def rust_nohit_branch_def)

lemma rust_mask_steps_all_first_hit:
  fixes inlets :: "8 word list" and prior modulus mask_a mask_b :: "16 word"
  assumes hits: "\<forall>inlet \<in> set inlets. unat inlet < 16 \<and>
    (\<exists>channels first_prior. first_prior \<noteq> 0 \<and>
      rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior))"
  shows "foldl (rust_mask_step prior left_frame right_frame covector modulus)
    (Some (mask_a, mask_b)) inlets = Some (mask_a, mask_b)"
  using hits
proof (induction inlets)
  case Nil
  then show ?case by simp
next
  case (Cons inlet inlets)
  then obtain channels first_prior where inlet: "unat inlet < 16" and hit: "first_prior \<noteq> 0"
    and first: "rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior)" by auto
  have one: "rust_mask_step prior left_frame right_frame covector modulus (Some (mask_a, mask_b)) inlet = Some (mask_a, mask_b)"
    using rust_mask_step_first_hit[OF inlet hit first] .
  have rest: "\<forall>inlet \<in> set inlets. unat inlet < 16 \<and>
    (\<exists>channels first_prior. first_prior \<noteq> 0 \<and>
      rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior))"
    using Cons.prems by auto
  show ?case using Cons.IH[OF rest] one by simp
qed

lemma rust_mask_fold_all_first_hit:
  fixes prior modulus :: "16 word"
  assumes hits: "\<forall>inlet \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]). unat inlet < 16 \<and>
    (\<exists>channels first_prior. first_prior \<noteq> 0 \<and>
      rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior))"
  shows "rust_mask_fold prior left_frame right_frame covector modulus = Some (0, 0)"
  unfolding rust_mask_fold_def by (rule rust_mask_steps_all_first_hit[OF hits])

end
