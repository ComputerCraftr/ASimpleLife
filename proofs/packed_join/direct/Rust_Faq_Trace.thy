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

end
