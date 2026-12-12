theory Rust_Faq_Circuit
  imports Rust_Import Packed_Join.Packed_Join
begin

unbundle bit_operations_syntax

text \<open>The imported function is the source-level bit-sliced local factor.
Each bit lane is independent; no claim is made here about its callers,
the four-tick cone, scheduler dispatch, or frame guards.\<close>

definition faq_lane_value :: "nat \<Rightarrow> (64 word \<times> 64 word \<times> 64 word \<times> 64 word) \<Rightarrow> nat" where
  "faq_lane_value i s = (case s of (a,b,c,d) \<Rightarrow>
    (if bit a i then 1 else 0) + (if bit b i then 2 else 0) +
    (if bit c i then 4 else 0) + (if bit d i then 8 else 0))"

lemma faq_lane_increment:
  assumes "faq_lane_value i s < 15"
  shows "faq_lane_value i (rust_faq_add_planes s n) =
    faq_lane_value i s + (if bit n i then 1 else 0)"
proof -
  obtain a b c d where shape: "s = (a,b,c,d)" by (cases s) auto
  show ?thesis using assms
    by (cases "bit a i"; cases "bit b i"; cases "bit c i"; cases "bit d i"; cases "bit n i";
        simp add: shape faq_lane_value_def rust_faq_add_planes_def Let_def bit_and_iff bit_xor_iff)
qed

lemma faq_lane_fold:
  assumes "length ns \<le> 8"
  shows "faq_lane_value i (foldl rust_faq_add_planes (0,0,0,0) ns) =
    length (filter id (map (\<lambda>n. bit n i) ns))"
  using assms
proof (induction ns rule: rev_induct)
  case Nil
  show ?case by (simp add: faq_lane_value_def)
next
  case (snoc n ns)
  have ih: "faq_lane_value i (foldl rust_faq_add_planes (0,0,0,0) ns) =
    length (filter id (map (\<lambda>n. bit n i) ns))"
    by (rule snoc.IH, use snoc.prems in simp)
  have bound: "faq_lane_value i (foldl rust_faq_add_planes (0,0,0,0) ns) < 15"
    using length_filter_le[of id "map (\<lambda>n. bit n i) ns"] snoc.prems
    by (simp only: ih length_map length_append length_Cons length_Nil; arith)
  show ?case by (cases "bit n i"; simp add: faq_lane_increment[OF bound] ih comp_def)
qed

lemma faq_lane_readout:
  fixes center :: "64 word"
  assumes "i < 64"
  shows "bit (rust_faq_next_cell center ns) i =
    (faq_lane_value i (foldl rust_faq_add_planes (0,0,0,0) ns) = 3 \<or>
     (bit center i \<and> faq_lane_value i (foldl rust_faq_add_planes (0,0,0,0) ns) = 2))"
proof -
  obtain a b c d where shape: "foldl rust_faq_add_planes (0,0,0,0) ns = (a,b,c,d)"
    by (cases "foldl rust_faq_add_planes (0,0,0,0) ns") auto
  show ?thesis using assms
    by (cases "bit a i"; cases "bit b i"; cases "bit c i"; cases "bit d i"; cases "bit center i";
        simp add: rust_faq_next_cell_def shape faq_lane_value_def Let_def bit_and_iff bit_or_iff bit_not_iff)
qed

theorem rust_faq_next_cell_life:
  fixes center n0 n1 n2 n3 n4 n5 n6 n7 :: "64 word"
  assumes "i < 64"
  shows "bit (rust_faq_next_cell center [n0,n1,n2,n3,n4,n5,n6,n7]) i =
    life_rule (bit center i) (map (\<lambda>n. bit n i) [n0,n1,n2,n3,n4,n5,n6,n7])"
proof -
  have len: "length [n0,n1,n2,n3,n4,n5,n6,n7] \<le> 8" by simp
  show ?thesis by (simp only: faq_lane_readout[OF assms] faq_lane_fold[OF len] life_rule_def)
qed

end
