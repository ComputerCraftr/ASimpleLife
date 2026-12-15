theory Rust_Packet_Bridge
  imports Rust_Packet_Source Rust_Packet_Correlated
begin

text \<open>These views describe the source factors at the bounded physical
receiver positions. The source importer checks the Rust loops that assemble
the corresponding joint and unary values. This bridge proves the mathematical
consequence of a zero verifier result; it does not establish scheduler frame,
epoch, or publication behavior.\<close>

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
    using assms by (simp only: packet_correlated_verifier_count_def rust_corr_zero_iff_all_factors_equal)
  show ?thesis unfolding packet_factor_agreement_def
  proof (intro allI impI ballI)
    fix r a
    assume "r < 16" and "a \<in> set (packet_correlated_domain r)"
    then show "packet_source_factor left rust_packet_correlated_ports (of_nat a) r =
      packet_source_factor right rust_packet_correlated_ports (of_nat a) r"
      using equal by (auto simp: packet_correlated_domain_def packet_fixed_difference_def packet_joint_view_def split: if_splits)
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
