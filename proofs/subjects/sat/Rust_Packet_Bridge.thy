theory Rust_Packet_Bridge
  imports Rust_Packet_Source Rust_Packet_Correlated Rust_Packet_Verifier
begin

text \<open>These views describe the source factors at the bounded physical
receiver positions. The source importer checks the Rust loops that assemble
the corresponding joint and unary values. This bridge proves the mathematical
consequence of a zero verifier result; it does not establish scheduler frame,
epoch, or publication behavior.\<close>

definition packet_independent_view :: "64 word \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool" where
  "packet_independent_view word i b =
    (let r = (if i = 0 then 0 else if i = 1 then 3 else if i = 2 then 12 else 15);
         a = (if b then 2 ^ i else 0) in
      packet_source_factor word rust_packet_independent_ports (of_nat a) r)"

definition packet_independent_fixed_difference :: "64 word \<Rightarrow> 64 word \<Rightarrow> bool" where
  "packet_independent_fixed_difference left right \<longleftrightarrow>
    (\<exists>r<16. r \<notin> {0,3,12,15} \<and>
      packet_source_factor left rust_packet_independent_ports 0 r \<noteq>
      packet_source_factor right rust_packet_independent_ports 0 r)"

definition packet_independent_verifier_count :: "64 word \<Rightarrow> 64 word \<Rightarrow> nat" where
  "packet_independent_verifier_count left right =
    (let L = packet_independent_view left; R = packet_independent_view right;
         C = packet_choices L R in
      rust_packet_discrepancy (packet_independent_fixed_difference left right)
        (rust_packet_product (C 0) (C 1) (C 2) (C 3)))"

lemma packet_independent_zero_implies_agreement:
  assumes "packet_independent_verifier_count left right = 0"
  shows "packet_factor_agreement rust_packet_independent_ports packet_independent_domain left right"
proof -
  have equal: "\<not> packet_independent_fixed_difference left right \<and>
      (\<forall>x::nat \<Rightarrow> bool. \<forall>i<4.
        packet_independent_view left i (x i) = packet_independent_view right i (x i))"
    using assms unfolding packet_independent_verifier_count_def Let_def rust_packet_zero_iff_joint .
  have view_agreement: "\<And>i b. i < 4 \<Longrightarrow>
      packet_independent_view left i b = packet_independent_view right i b"
  proof -
    fix i :: nat and b :: bool
    assume i: "i < 4"
    have point: "\<forall>j<4. packet_independent_view left j b = packet_independent_view right j b"
      using equal[THEN conjunct2, THEN spec, where x="\<lambda>_. b"] by simp
    from point i show "packet_independent_view left i b = packet_independent_view right i b" by blast
  qed
  show ?thesis unfolding packet_factor_agreement_def
  proof (intro allI impI ballI)
    fix r a
    assume bounded: "r < 16" and domain: "a \<in> set (packet_independent_domain r)"
    show "packet_source_factor left rust_packet_independent_ports (of_nat a) r =
      packet_source_factor right rust_packet_independent_ports (of_nat a) r"
    proof (cases "r \<in> {0,3,12,15}")
      case True
      consider (row0) "r = 0"
        | (row3) "r = 3"
        | (row12) "r = 12"
        | (row15) "r = 15"
        using True by auto
      then show ?thesis
      proof cases
        case row0
        have inputs: "a = 0 \<or> a = 1"
          using domain row0 by (simp add: packet_independent_domain_def)
        from inputs row0 view_agreement[of 0 False] view_agreement[of 0 True]
        show ?thesis by (auto simp: packet_independent_view_def Let_def)
      next
        case row3
        have inputs: "a = 0 \<or> a = 2"
          using domain row3 by (simp add: packet_independent_domain_def)
        from inputs row3 view_agreement[of 1 False] view_agreement[of 1 True]
        show ?thesis by (auto simp: packet_independent_view_def Let_def)
      next
        case row12
        have inputs: "a = 0 \<or> a = 4"
          using domain row12 by (simp add: packet_independent_domain_def)
        from inputs row12 view_agreement[of 2 False] view_agreement[of 2 True]
        show ?thesis by (auto simp: packet_independent_view_def Let_def)
      next
        case row15
        have inputs: "a = 0 \<or> a = 8"
          using domain row15 by (simp add: packet_independent_domain_def)
        from inputs row15 view_agreement[of 3 False] view_agreement[of 3 True]
        show ?thesis by (auto simp: packet_independent_view_def Let_def)
      qed
    next
      case False
      with domain have a: "a = 0" by (auto simp: packet_independent_domain_def)
      have same: "packet_source_factor left rust_packet_independent_ports 0 r =
          packet_source_factor right rust_packet_independent_ports 0 r"
        using equal[THEN conjunct1] False bounded unfolding packet_independent_fixed_difference_def by blast
      show ?thesis by (simp add: a same)
    qed
  qed
qed

theorem packet_independent_zero_implies_life_crop:
  assumes "packet_independent_verifier_count left right = 0" "r < 16" "a < 16"
  shows "synchronous_step (packet_world left rust_packet_independent_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2)) =
    synchronous_step (packet_world right rust_packet_independent_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2))"
  using packet_independent_agreement_implies_life[OF assms(2,3)
    packet_independent_zero_implies_agreement[OF assms(1)]] .

definition packet_joint_view :: "64 word \<Rightarrow> nat \<Rightarrow> (bool \<times> bool)" where
  "packet_joint_view word a =
    (packet_source_factor word rust_packet_correlated_ports (of_nat a) 0,
     packet_source_factor word rust_packet_correlated_ports (of_nat a) 1)"

definition packet_fixed_difference :: "64 word \<Rightarrow> 64 word \<Rightarrow> bool" where
  "packet_fixed_difference left right \<longleftrightarrow>
    (\<exists>r<16. r \<notin> {0,1,12,15} \<and>
      packet_source_factor left rust_packet_correlated_ports 0 r \<noteq>
      packet_source_factor right rust_packet_correlated_ports 0 r)"

definition packet_correlated_verifier_count :: "64 word \<Rightarrow> 64 word \<Rightarrow> nat" where
  "packet_correlated_verifier_count left right =
    rust_corr_difference (packet_fixed_difference left right)
      (rust_corr_product
        (rust_corr_joint (packet_joint_view left 0) (packet_joint_view left 1)
          (packet_joint_view left 2) (packet_joint_view left 3)
          (packet_joint_view right 0) (packet_joint_view right 1)
          (packet_joint_view right 2) (packet_joint_view right 3))
        (rust_corr_choice
          (packet_source_factor left rust_packet_correlated_ports 0 12)
          (packet_source_factor left rust_packet_correlated_ports 4 12)
          (packet_source_factor right rust_packet_correlated_ports 0 12)
          (packet_source_factor right rust_packet_correlated_ports 4 12))
        (rust_corr_choice
          (packet_source_factor left rust_packet_correlated_ports 0 15)
          (packet_source_factor left rust_packet_correlated_ports 8 15)
          (packet_source_factor right rust_packet_correlated_ports 0 15)
          (packet_source_factor right rust_packet_correlated_ports 8 15)))"

lemma packet_correlated_zero_implies_agreement:
  assumes "packet_correlated_verifier_count left right = 0"
  shows "packet_factor_agreement rust_packet_correlated_ports packet_correlated_domain left right"
proof -
  have equal:
    "\<not> packet_fixed_difference left right \<and>
     packet_joint_view left 0 = packet_joint_view right 0 \<and>
     packet_joint_view left 1 = packet_joint_view right 1 \<and>
     packet_joint_view left 2 = packet_joint_view right 2 \<and>
     packet_joint_view left 3 = packet_joint_view right 3 \<and>
     packet_source_factor left rust_packet_correlated_ports 0 12 = packet_source_factor right rust_packet_correlated_ports 0 12 \<and>
     packet_source_factor left rust_packet_correlated_ports 4 12 = packet_source_factor right rust_packet_correlated_ports 4 12 \<and>
     packet_source_factor left rust_packet_correlated_ports 0 15 = packet_source_factor right rust_packet_correlated_ports 0 15 \<and>
     packet_source_factor left rust_packet_correlated_ports 8 15 = packet_source_factor right rust_packet_correlated_ports 8 15"
    using assms by (simp add: packet_correlated_verifier_count_def rust_corr_zero_iff_all_factors_equal)
  show ?thesis unfolding packet_factor_agreement_def
  proof (intro allI impI ballI)
    fix r a
    assume bounded: "r < 16" and domain: "a \<in> set (packet_correlated_domain r)"
    show "packet_source_factor left rust_packet_correlated_ports (of_nat a) r =
      packet_source_factor right rust_packet_correlated_ports (of_nat a) r"
    proof (cases "r \<in> {0,1,12,15}")
      case True
      consider (row0) "r = 0"
        | (row1) "r = 1"
        | (row12) "r = 12"
        | (row15) "r = 15"
        using True by auto
      then show ?thesis
      proof cases
        case row0
        have inputs: "a = 0 \<or> a = 1 \<or> a = 2 \<or> a = 3"
          using domain row0 by (simp add: packet_correlated_domain_def)
        consider (input0) "a = 0" | (input1) "a = 1" | (input2) "a = 2" | (input3) "a = 3"
          using inputs by blast
        then show ?thesis
        proof cases
          case input0
          show ?thesis using arg_cong[where f=fst, OF equal[THEN conjunct2, THEN conjunct1]]
            by (simp add: packet_joint_view_def input0 row0)
        next
          case input1
          show ?thesis using arg_cong[where f=fst, OF equal[THEN conjunct2, THEN conjunct2, THEN conjunct1]]
            by (simp add: packet_joint_view_def input1 row0)
        next
          case input2
          show ?thesis using arg_cong[where f=fst, OF equal[THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct1]]
            by (simp add: packet_joint_view_def input2 row0)
        next
          case input3
          show ?thesis using arg_cong[where f=fst, OF equal[THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct1]]
            by (simp add: packet_joint_view_def input3 row0)
        qed
      next
        case row1
        have inputs: "a = 0 \<or> a = 1 \<or> a = 2 \<or> a = 3"
          using domain row1 by (simp add: packet_correlated_domain_def)
        consider (input0) "a = 0" | (input1) "a = 1" | (input2) "a = 2" | (input3) "a = 3"
          using inputs by blast
        then show ?thesis
        proof cases
          case input0
          show ?thesis using arg_cong[where f=snd, OF equal[THEN conjunct2, THEN conjunct1]]
            by (simp add: packet_joint_view_def input0 row1)
        next
          case input1
          show ?thesis using arg_cong[where f=snd, OF equal[THEN conjunct2, THEN conjunct2, THEN conjunct1]]
            by (simp add: packet_joint_view_def input1 row1)
        next
          case input2
          show ?thesis using arg_cong[where f=snd, OF equal[THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct1]]
            by (simp add: packet_joint_view_def input2 row1)
        next
          case input3
          show ?thesis using arg_cong[where f=snd, OF equal[THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct1]]
            by (simp add: packet_joint_view_def input3 row1)
        qed
      next
        case row12
        have inputs: "a = 0 \<or> a = 4"
          using domain row12 by (simp add: packet_correlated_domain_def)
        consider (input0) "a = 0" | (input4) "a = 4"
          using inputs by blast
        then show ?thesis
        proof cases
          case input0
          show ?thesis using equal[THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct1]
            by (simp add: packet_joint_view_def input0 row12)
        next
          case input4
          show ?thesis using equal[THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct1]
            by (simp add: packet_joint_view_def input4 row12)
        qed
      next
        case row15
        have inputs: "a = 0 \<or> a = 8"
          using domain row15 by (simp add: packet_correlated_domain_def)
        consider (input0) "a = 0" | (input8) "a = 8"
          using inputs by blast
        then show ?thesis
        proof cases
          case input0
          show ?thesis using equal[THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct1]
            by (simp add: packet_joint_view_def input0 row15)
        next
          case input8
          show ?thesis using equal[THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2, THEN conjunct2]
            by (simp add: packet_joint_view_def input8 row15)
        qed
      qed
    next
      case False
      with domain have a: "a = 0" by (auto simp: packet_correlated_domain_def)
      have same: "packet_source_factor left rust_packet_correlated_ports 0 r =
          packet_source_factor right rust_packet_correlated_ports 0 r"
        using equal[THEN conjunct1] False bounded unfolding packet_fixed_difference_def by blast
      show ?thesis by (simp add: a same)
    qed
  qed
qed

theorem packet_correlated_zero_implies_life_crop:
  assumes "packet_correlated_verifier_count left right = 0" "r < 16" "a < 16"
  shows "synchronous_step (packet_world left rust_packet_correlated_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2)) =
    synchronous_step (packet_world right rust_packet_correlated_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2))"
  using packet_correlated_agreement_implies_life[OF assms(2,3)
    packet_correlated_zero_implies_agreement[OF assms(1)]] .

end
