theory Rust_Encoded_Mask_Bits
  imports Rust_Encoded_Continuation
begin

unbundle bit_operations_syntax

text \<open>These results describe the bit-level effect of the imported mask
update. The final corollary derives totality for bounded frame shifts and a
positive modulus. Physical seam admission is a separate check.\<close>

lemma rust_mask_single_bit:
  fixes inlet :: "8 word"
  assumes "unat inlet < 16" "position < 16"
  shows "bit (push_bit (unat inlet) (1 :: 16 word)) position \<longleftrightarrow> position = unat inlet"
  proof -
  have possible: "possible_bit TYPE(16 word) position" using assms by simp
  show ?thesis by (simp only: bit_push_bit_iff bit_1_iff possible diff_is_0_eq; auto intro: antisym)
qed

lemma rust_mask_step_nohit_bits:
  fixes inlet :: "8 word" and prior modulus mask_a mask_b next_prior :: "16 word"
  assumes inlet: "unat inlet < 16" and position: "position < 16"
    and first: "rust_apply_interval inlet prior left_frame covector modulus = Some (channels, 0)"
    and next_result: "rust_apply_interval channels 0 right_frame covector modulus = Some (next_channels, next_prior)"
  shows "\<exists>next_a next_b. rust_mask_step prior left_frame right_frame covector modulus (Some (mask_a, mask_b)) inlet = Some (next_a, next_b) \<and>
    (bit next_a position \<longleftrightarrow> bit mask_a position \<or> position = unat inlet) \<and>
    (bit next_b position \<longleftrightarrow> bit mask_b position \<or> (position = unat inlet \<and> next_prior = 0))"
  using rust_mask_step_nohit[OF inlet first next_result]
    rust_mask_single_bit[OF inlet position]
  by (cases "next_prior = 0"; auto simp: bit_or_iff bit_exp_iff)

lemma rust_mask_step_hit_bits:
  fixes inlet :: "8 word" and prior modulus mask_a mask_b first_prior :: "16 word"
  assumes inlet: "unat inlet < 16" and hit: "first_prior \<noteq> 0"
    and first: "rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior)"
  shows "\<exists>next_a next_b. rust_mask_step prior left_frame right_frame covector modulus (Some (mask_a, mask_b)) inlet = Some (next_a, next_b) \<and>
    (bit next_a position \<longleftrightarrow> bit mask_a position) \<and>
    (bit next_b position \<longleftrightarrow> bit mask_b position)"
  using rust_mask_step_first_hit[OF inlet hit first] by auto

lemma rust_mask_fold_mixed_bits:
  fixes inlets :: "8 word list" and prior modulus mask_a mask_b :: "16 word"
    and flag_a flag_b :: "8 word \<Rightarrow> bool"
  assumes position: "position < 16"
    and valid: "\<forall>inlet \<in> set inlets. unat inlet < 16"
    and steps: "\<forall>inlet \<in> set inlets. \<forall>a b.
      rust_mask_step prior left_frame right_frame covector modulus (Some (a, b)) inlet =
        Some ((if flag_a inlet then a OR push_bit (unat inlet) (1 :: 16 word) else a),
              (if flag_b inlet then b OR push_bit (unat inlet) (1 :: 16 word) else b))"
  shows "\<exists>result_a result_b.
    foldl (rust_mask_step prior left_frame right_frame covector modulus) (Some (mask_a, mask_b)) inlets = Some (result_a, result_b) \<and>
    (bit result_a position \<longleftrightarrow> bit mask_a position \<or> (\<exists>inlet \<in> set inlets. position = unat inlet \<and> flag_a inlet)) \<and>
    (bit result_b position \<longleftrightarrow> bit mask_b position \<or> (\<exists>inlet \<in> set inlets. position = unat inlet \<and> flag_b inlet))"
  using valid steps
proof (induction inlets arbitrary: mask_a mask_b)
  case Nil
  then show ?case by simp
next
  case (Cons inlet inlets)
  let ?one = "push_bit (unat inlet) (1 :: 16 word)"
  let ?next_a = "if flag_a inlet then mask_a OR ?one else mask_a"
  let ?next_b = "if flag_b inlet then mask_b OR ?one else mask_b"
  have inlet: "unat inlet < 16" using Cons.prems by auto
  have valid_rest: "\<forall>inlet \<in> set inlets. unat inlet < 16" using Cons.prems by auto
  have steps_rest: "\<forall>inlet \<in> set inlets. \<forall>a b.
      rust_mask_step prior left_frame right_frame covector modulus (Some (a, b)) inlet =
        Some ((if flag_a inlet then a OR push_bit (unat inlet) (1 :: 16 word) else a),
              (if flag_b inlet then b OR push_bit (unat inlet) (1 :: 16 word) else b))"
    using Cons.prems by auto
  have one: "rust_mask_step prior left_frame right_frame covector modulus (Some (mask_a, mask_b)) inlet = Some (?next_a, ?next_b)"
    using Cons.prems by auto
  obtain result_a result_b where result:
    "foldl (rust_mask_step prior left_frame right_frame covector modulus) (Some (?next_a, ?next_b)) inlets = Some (result_a, result_b)"
    and bits_a: "bit result_a position \<longleftrightarrow> bit ?next_a position \<or> (\<exists>inlet \<in> set inlets. position = unat inlet \<and> flag_a inlet)"
    and bits_b: "bit result_b position \<longleftrightarrow> bit ?next_b position \<or> (\<exists>inlet \<in> set inlets. position = unat inlet \<and> flag_b inlet)"
    using Cons.IH[OF valid_rest steps_rest, of ?next_a ?next_b] by blast
  have single: "bit ?one position \<longleftrightarrow> position = unat inlet"
    using rust_mask_single_bit[OF inlet position] .
  show ?case using one result bits_a bits_b single by (cases "flag_a inlet"; cases "flag_b inlet"; auto simp: bit_or_iff bit_exp_iff)
qed

definition rust_first_nohit_flag :: "16 word \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> 8 word \<Rightarrow> bool" where
  "rust_first_nohit_flag prior left_frame covector modulus inlet =
    (case rust_apply_interval inlet prior left_frame covector modulus of None \<Rightarrow> False | Some (channels, first_prior) \<Rightarrow> first_prior = 0)"

definition rust_second_nohit_flag :: "16 word \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> 8 word \<Rightarrow> bool" where
  "rust_second_nohit_flag prior left_frame right_frame covector modulus inlet =
    (case rust_apply_interval inlet prior left_frame covector modulus of None \<Rightarrow> False
     | Some (channels, first_prior) \<Rightarrow> first_prior = 0 \<and>
       (case rust_apply_interval channels first_prior right_frame covector modulus of None \<Rightarrow> False | Some (next_channels, next_prior) \<Rightarrow> next_prior = 0))"

lemma rust_mask_step_flags:
  fixes inlet :: "8 word" and prior modulus mask_a mask_b first_prior next_prior :: "16 word"
  assumes inlet: "unat inlet < 16"
    and first: "rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior)"
    and next_result: "rust_apply_interval channels first_prior right_frame covector modulus = Some (next_channels, next_prior)"
  shows "rust_mask_step prior left_frame right_frame covector modulus (Some (mask_a, mask_b)) inlet =
    Some ((if rust_first_nohit_flag prior left_frame covector modulus inlet then mask_a OR push_bit (unat inlet) (1 :: 16 word) else mask_a),
      (if rust_second_nohit_flag prior left_frame right_frame covector modulus inlet then mask_b OR push_bit (unat inlet) (1 :: 16 word) else mask_b))"
  using assms by (cases "first_prior = 0")
    (simp_all add: rust_mask_step_def rust_nohit_branch_def rust_first_nohit_flag_def rust_second_nohit_flag_def)

lemma rust_mask_fold_source_mixed_bits:
  fixes inlets :: "8 word list" and prior modulus mask_a mask_b :: "16 word"
  assumes position: "position < 16"
    and total: "\<forall>inlet \<in> set inlets. unat inlet < 16 \<and>
      (\<exists>channels first_prior next_channels next_prior.
        rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior) \<and>
        rust_apply_interval channels first_prior right_frame covector modulus = Some (next_channels, next_prior))"
  shows "\<exists>result_a result_b.
    foldl (rust_mask_step prior left_frame right_frame covector modulus) (Some (mask_a, mask_b)) inlets = Some (result_a, result_b) \<and>
    (bit result_a position \<longleftrightarrow> bit mask_a position \<or> (\<exists>inlet \<in> set inlets. position = unat inlet \<and> rust_first_nohit_flag prior left_frame covector modulus inlet)) \<and>
    (bit result_b position \<longleftrightarrow> bit mask_b position \<or> (\<exists>inlet \<in> set inlets. position = unat inlet \<and> rust_second_nohit_flag prior left_frame right_frame covector modulus inlet))"
proof -
  have valid: "\<forall>inlet \<in> set inlets. unat inlet < 16" using total by blast
  have steps: "\<forall>inlet \<in> set inlets. \<forall>a b.
    rust_mask_step prior left_frame right_frame covector modulus (Some (a, b)) inlet =
      Some ((if rust_first_nohit_flag prior left_frame covector modulus inlet then a OR push_bit (unat inlet) (1 :: 16 word) else a),
        (if rust_second_nohit_flag prior left_frame right_frame covector modulus inlet then b OR push_bit (unat inlet) (1 :: 16 word) else b))"
  proof (intro ballI allI)
    fix inlet a b
    assume member: "inlet \<in> set inlets"
    obtain channels first_prior next_channels next_prior where inlet: "unat inlet < 16"
      and first: "rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior)"
      and next_result: "rust_apply_interval channels first_prior right_frame covector modulus = Some (next_channels, next_prior)"
      using total member by blast
    show "rust_mask_step prior left_frame right_frame covector modulus (Some (a, b)) inlet =
      Some ((if rust_first_nohit_flag prior left_frame covector modulus inlet then a OR push_bit (unat inlet) (1 :: 16 word) else a),
        (if rust_second_nohit_flag prior left_frame right_frame covector modulus inlet then b OR push_bit (unat inlet) (1 :: 16 word) else b))"
      using rust_mask_step_flags[OF inlet first next_result, of a b] .
  qed
  show ?thesis using rust_mask_fold_mixed_bits[OF position valid steps, of mask_a mask_b] .
qed

corollary rust_mask_fold_sixteen_mixed_bits:
  fixes prior modulus :: "16 word"
  assumes position: "position < 16"
    and total: "\<forall>inlet \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]). unat inlet < 16 \<and>
      (\<exists>channels first_prior next_channels next_prior.
        rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior) \<and>
        rust_apply_interval channels first_prior right_frame covector modulus = Some (next_channels, next_prior))"
  shows "\<exists>result_a result_b. rust_mask_fold prior left_frame right_frame covector modulus = Some (result_a, result_b) \<and>
    (bit result_a position \<longleftrightarrow> (\<exists>inlet \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]). position = unat inlet \<and> rust_first_nohit_flag prior left_frame covector modulus inlet)) \<and>
    (bit result_b position \<longleftrightarrow> (\<exists>inlet \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]). position = unat inlet \<and> rust_second_nohit_flag prior left_frame right_frame covector modulus inlet))"
  using rust_mask_fold_source_mixed_bits[OF position total, where mask_a=0 and mask_b=0]
  by (simp add: rust_mask_fold_def)

corollary rust_mask_fold_admitted_mixed_bits:
  fixes prior modulus :: "16 word"
  assumes position: "position < 16"
    and left_length: "length left_frame = 4"
    and right_length: "length right_frame = 4"
    and covector_length: "length covector = 4"
    and modulus: "unat modulus > 0"
    and left_shifts: "\<And>i. i < 4 \<Longrightarrow> unat (left_frame ! i) < 8"
    and right_shifts: "\<And>i. i < 4 \<Longrightarrow> unat (right_frame ! i) < 8"
  shows "\<exists>result_a result_b. rust_mask_fold prior left_frame right_frame covector modulus = Some (result_a, result_b) \<and>
    (bit result_a position \<longleftrightarrow> (\<exists>inlet \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]). position = unat inlet \<and> rust_first_nohit_flag prior left_frame covector modulus inlet)) \<and>
    (bit result_b position \<longleftrightarrow> (\<exists>inlet \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]). position = unat inlet \<and> rust_second_nohit_flag prior left_frame right_frame covector modulus inlet))"
proof -
  have total: "\<forall>inlet \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16]). unat inlet < 16 \<and>
      (\<exists>channels first_prior next_channels next_prior.
        rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior) \<and>
        rust_apply_interval channels first_prior right_frame covector modulus = Some (next_channels, next_prior))"
  proof (intro ballI)
    fix inlet
    assume member: "inlet \<in> set (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16])"
    then obtain i where i: "i < 16" "inlet = (of_nat i :: 8 word)" by auto
    have inlet_bound: "unat inlet < 16" using i by (simp add: unat_of_nat)
    obtain channels first_prior where first:
      "rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior)"
      using rust_apply_interval_admitted[where input_channels=inlet and input_prior=prior and frame=left_frame and covector=covector and modulus=modulus]
        left_length covector_length modulus left_shifts by blast
    obtain next_channels next_prior where next_result:
      "rust_apply_interval channels first_prior right_frame covector modulus = Some (next_channels, next_prior)"
      using rust_apply_interval_admitted[where input_channels=channels and input_prior=first_prior and frame=right_frame and covector=covector and modulus=modulus]
        right_length covector_length modulus right_shifts by blast
    show "unat inlet < 16 \<and> (\<exists>channels first_prior next_channels next_prior.
        rust_apply_interval inlet prior left_frame covector modulus = Some (channels, first_prior) \<and>
        rust_apply_interval channels first_prior right_frame covector modulus = Some (next_channels, next_prior))"
      using inlet_bound first next_result by blast
  qed
  show ?thesis using rust_mask_fold_sixteen_mixed_bits[OF position total] .
qed

end
