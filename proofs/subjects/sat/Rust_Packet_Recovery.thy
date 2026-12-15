theory Rust_Packet_Recovery
  imports Rust_Packet_Precision
begin

text \<open>The Rust source importer binds the actual modular add, multiply and
successful recovery loop. This theorem assumes the required
lift congruence; it does not prove the Cauchy interpolation identity, the jet
construction, or absence of Rust signed overflow. A successful `u8::try_from`
is represented by the bounded nonnegative residue in this theorem.\<close>

lemma rust_packet_discrepancy_lift_below_modulus:
  fixes d :: nat
  assumes "d \<le> 16"
  shows "rust_packet_scale * d < rust_packet_modulus"
  using assms unfolding rust_packet_scale_def rust_packet_modulus_def by linarith

theorem rust_packet_recover_lifted_discrepancy:
  fixes d residue :: nat
  assumes bound: "d \<le> 16"
    and lift: "residue = (rust_packet_scale * d) mod rust_packet_modulus"
  shows "rust_packet_recover residue = Some d"
proof -
  have below: "rust_packet_scale * d < rust_packet_modulus"
    by (rule rust_packet_discrepancy_lift_below_modulus[OF bound])
  have exact: "residue = rust_packet_scale * d"
    using lift below by (simp add: mod_less)
  show ?thesis
    using bound exact by (simp add: rust_packet_recover_def rust_packet_scale_def)
qed

corollary rust_packet_lifted_zero_exact:
  fixes d residue :: nat
  assumes "d \<le> 16"
    and "residue = (rust_packet_scale * d) mod rust_packet_modulus"
  shows "rust_packet_recover residue = Some 0 \<longleftrightarrow> d = 0"
  using rust_packet_recover_lifted_discrepancy[OF assms] by auto

end
