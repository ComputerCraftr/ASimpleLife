theory Rust_Faq_Circuit
  imports Rust_Import Packed_Join.Packed_Join
begin

unbundle bit_operations_syntax

text \<open>The imported function is the source-level bit-sliced local factor.
Each bit lane is independent; no claim is made here about its callers,
the four-tick cone, scheduler dispatch, or frame guards.\<close>

theorem rust_faq_next_cell_life:
  fixes center n0 n1 n2 n3 n4 n5 n6 n7 :: "64 word"
  assumes "i < 64"
  shows "bit (rust_faq_next_cell center [n0,n1,n2,n3,n4,n5,n6,n7]) i =
    life_rule (bit center i) (map (\<lambda>n. bit n i) [n0,n1,n2,n3,n4,n5,n6,n7])"
  using assms
  by (cases "bit center i"; cases "bit n0 i"; cases "bit n1 i";
      cases "bit n2 i"; cases "bit n3 i"; cases "bit n4 i";
      cases "bit n5 i"; cases "bit n6 i"; cases "bit n7 i";
      simp add: rust_faq_next_cell_def rust_faq_add_planes_def life_rule_def
        Let_def bit_and_iff bit_or_iff bit_xor_iff bit_not_iff)

end
