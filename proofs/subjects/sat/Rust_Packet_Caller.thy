theory Rust_Packet_Caller
  imports Rust_Packet_Bridge
begin

text \<open>The imported decision follows the checked source and verifier arms:
missing analysis or verification, invalid verification, instability, and
inconsistent witnesses refuse. A nonzero count is reported different only
when the supplied witness passes scalar replay. This model begins after the
source and owner guards; its verifier count must still be bound to the physical
source factors, and it does not prove frame, epoch, or rollback invariants.\<close>

lemma packet_eligible_has_checked_zero:
  assumes "rust_packet_decide pkt_count pkt_verified pkt_witness pkt_stable pkt_replay = Packet_Eligible"
  shows "pkt_count = Some 0 \<and> pkt_verified = Some True \<and> pkt_witness = None \<and> pkt_stable"
  using assms by (cases pkt_count; cases pkt_verified; cases pkt_witness; auto split: if_splits)

lemma packet_unknown_refuses:
  "rust_packet_decide None pkt_verified pkt_witness pkt_stable pkt_replay = Packet_Refused"
  "rust_packet_decide (Some pkt_count) None pkt_witness pkt_stable pkt_replay = Packet_Refused"
  by simp_all

lemma packet_disagreement_needs_replayed_witness:
  assumes "rust_packet_decide pkt_count pkt_verified pkt_witness pkt_stable pkt_replay = Packet_Different"
  shows "\<exists>n w. pkt_count = Some n \<and> n \<noteq> 0 \<and> pkt_witness = Some w \<and>
    pkt_verified = Some True \<and> pkt_stable \<and> pkt_replay"
  using assms by (cases pkt_count; cases pkt_verified; cases pkt_witness; auto split: if_splits)

lemma packet_bad_witness_refuses:
  "rust_packet_decide (Some 0) (Some True) (Some w) pkt_stable pkt_replay = Packet_Refused"
  "rust_packet_decide (Some (Suc n)) (Some True) (Some w) pkt_stable False = Packet_Refused"
  by simp_all

theorem packet_independent_eligible_life_crop:
  assumes eligible: "rust_packet_decide pkt_count pkt_verified pkt_witness pkt_stable pkt_replay = Packet_Eligible"
      and binding: "pkt_count = Some (packet_independent_verifier_count left right)"
      and bounds: "r < 16" "a < 16"
  shows "synchronous_step (packet_world left rust_packet_independent_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2)) =
    synchronous_step (packet_world right rust_packet_independent_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2))"
  using packet_independent_zero_implies_life_crop[OF _ bounds]
    packet_eligible_has_checked_zero[OF eligible] binding by auto

theorem packet_correlated_eligible_life_crop:
  assumes eligible: "rust_packet_decide pkt_count pkt_verified pkt_witness pkt_stable pkt_replay = Packet_Eligible"
      and binding: "pkt_count = Some (packet_correlated_verifier_count left right)"
      and bounds: "r < 16" "a < 16"
  shows "synchronous_step (packet_world left rust_packet_correlated_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2)) =
    synchronous_step (packet_world right rust_packet_correlated_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2))"
  using packet_correlated_zero_implies_life_crop[OF _ bounds]
    packet_eligible_has_checked_zero[OF eligible] binding by auto

end
