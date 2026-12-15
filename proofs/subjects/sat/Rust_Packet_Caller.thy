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
  assumes "rust_packet_decide count verified witness stable replay = Packet_Eligible"
  shows "count = Some 0 \<and> verified = Some True \<and> witness = None \<and> stable"
  using assms by (cases count; cases verified; cases witness; auto split: if_splits)

lemma packet_unknown_refuses:
  "rust_packet_decide None verified witness stable replay = Packet_Refused"
  "rust_packet_decide (Some count) None witness stable replay = Packet_Refused"
  by simp_all

lemma packet_disagreement_needs_replayed_witness:
  assumes "rust_packet_decide count verified witness stable replay = Packet_Different"
  shows "\<exists>n w. count = Some n \<and> n \<noteq> 0 \<and> witness = Some w \<and>
    verified = Some True \<and> stable \<and> replay"
  using assms by (cases count; cases verified; cases witness; auto split: if_splits)

lemma packet_bad_witness_refuses:
  "rust_packet_decide (Some 0) (Some True) (Some w) stable replay = Packet_Refused"
  "rust_packet_decide (Some (Suc n)) (Some True) (Some w) stable False = Packet_Refused"
  by simp_all

theorem packet_independent_eligible_life_crop:
  assumes eligible: "rust_packet_decide count verified witness stable replay = Packet_Eligible"
      and binding: "count = Some (packet_independent_verifier_count left right)"
      and bounds: "r < 16" "a < 16"
  shows "synchronous_step (packet_world left rust_packet_independent_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2)) =
    synchronous_step (packet_world right rust_packet_independent_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2))"
  using packet_independent_zero_implies_life_crop[OF _ bounds]
    packet_eligible_has_checked_zero[OF eligible] binding by auto

theorem packet_correlated_eligible_life_crop:
  assumes eligible: "rust_packet_decide count verified witness stable replay = Packet_Eligible"
      and binding: "count = Some (packet_correlated_verifier_count left right)"
      and bounds: "r < 16" "a < 16"
  shows "synchronous_step (packet_world left rust_packet_correlated_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2)) =
    synchronous_step (packet_world right rust_packet_correlated_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2))"
  using packet_correlated_zero_implies_life_crop[OF _ bounds]
    packet_eligible_has_checked_zero[OF eligible] binding by auto

end
