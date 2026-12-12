theory Rust_Faq_Trace
  imports Rust_Import
begin

text \<open>This is the source-linked two-coefficient trace alone. Its initial
state is exactly (1,2), and the first component is nonzero. It does not
establish that coefficients arise from any Life source or that an arbitrary
runtime prior is supported.\<close>

definition faq_ordered_reference :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "faq_ordered_reference c0 c1 =
    (let first = (c0 + 2) mod 25;
         second = (first * c1 + 1) mod 25
     in if first = 3 then 1 else if second = 3 then 2 else 0)"

theorem rust_faq_trace_matches_ordered_reference:
  "rust_faq_trace c0 c1 = faq_ordered_reference (unat c0) (unat c1)"
  by (simp add: rust_faq_trace_def faq_ordered_reference_def Let_def)

lemma rust_faq_trace_prior_is_nonzero:
  "(1::nat) \<noteq> 0 \<and> (2::nat) \<noteq> 0"
  by simp

lemma rust_faq_trace_order_witness:
  "rust_faq_trace (1::8 word) 0 = 1 \<and> rust_faq_trace 0 1 = 2"
  by eval


lemma rust_marked_coefficient_width:
  fixes n :: nat
  assumes "n < 2 ^ 16"
  shows "n * (n - 1) < 2 ^ 32"
proof -
  have top: "n < 65536" using assms by simp
  have left: "n \<le> 65535" and right: "n-1 \<le> 65535" using top by arith+
  have upper: "65535 * (65535::nat) < 2 ^ 32" by simp
  show ?thesis by (rule le_less_trans[OF mult_le_mono[OF left right] upper])
qed

lemma rust_marked_coefficient_choose:
  "unat (rust_marked_coefficient n) = (n choose 2) mod 25"
proof -
  have small: "(n choose 2) mod 25 < 256" by (rule less_trans[of _ 25]; simp)
  show ?thesis using small by (simp add: rust_marked_coefficient_def choose_two unat_of_nat)
qed

lemma rust_marked_trace_both_orders:
  "rust_faq_trace (rust_marked_coefficient a) (rust_marked_coefficient b) =
     faq_ordered_reference ((a choose 2) mod 25) ((b choose 2) mod 25)"
  "rust_faq_trace (rust_marked_coefficient b) (rust_marked_coefficient a) =
     faq_ordered_reference ((b choose 2) mod 25) ((a choose 2) mod 25)"
  by (simp_all add: rust_faq_trace_matches_ordered_reference rust_marked_coefficient_choose)

end
