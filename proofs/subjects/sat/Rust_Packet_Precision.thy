theory Rust_Packet_Precision
  imports Rust_Import
begin

text \<open>The constants are extracted from the Rust packet source. These facts
bound an already reconstructed residue; they do not establish jet recovery,
wire transport, the factor encoder, or verifier correctness.\<close>

lemma rust_packet_precision_constants:
  "rust_packet_q = 12 \<and> rust_packet_modulus = 2 ^ 39 \<and>
   rust_packet_scale = 2 ^ 34"
  by (simp add: rust_packet_q_def rust_packet_modulus_def rust_packet_scale_def)

lemma rust_packet_residue_quotient_bound:
  fixes n :: nat
  assumes "n < rust_packet_modulus"
  shows "n div rust_packet_scale < 32"
  using assms by (simp add: rust_packet_modulus_def rust_packet_scale_def div_less_iff_less_mult)

end
