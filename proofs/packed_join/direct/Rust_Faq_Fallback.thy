theory Rust_Faq_Fallback
  imports Rust_Faq_Response
begin

text \<open>This source-directed per-iteration decision treats the optimized
solver, physical sample, and literal evaluator as fallible parameters. It
captures refusal, error propagation, and reuse of the copied chart. It does
not assert that either evaluator returns the correct Life response.\<close>

text \<open>The scalar fallback computes simultaneous updates only on interior
cells. Its boundary is cleared after each step. Restrict the refinement to
cells whose dependency square remains inside the original 16 by 16 source.\<close>

definition literal_interior :: "nat \<Rightarrow> int \<times> int \<Rightarrow> bool" where
  "literal_interior n p \<longleftrightarrow> int n \<le> fst p \<and> fst p + int n < 16 \<and>
      int n \<le> snd p \<and> snd p + int n < 16"

lemma rust_literal_rule_matches:
  "rust_literal_rule alive ns = life_rule alive ns"
  by (auto simp: rust_literal_rule_def life_rule_def)

fun literal_ticks :: "nat \<Rightarrow> ((int \<times> int) \<Rightarrow> bool) \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "literal_ticks 0 board = board"
| "literal_ticks (Suc n) board = (\<lambda>p. literal_interior 1 p \<and>
    (case p of (x,y) \<Rightarrow> let g = literal_ticks n board in
       rust_literal_rule (g p) [g (x-1,y-1),g (x,y-1),g (x+1,y-1),g (x-1,y),
         g (x+1,y),g (x-1,y+1),g (x,y+1),g (x+1,y+1)]))"

theorem rust_literal_cone_exact:
  assumes "literal_interior n p"
  shows "literal_ticks n board p = synchronous_ticks n board p"
  using assms
proof (induction n arbitrary: p)
  case 0
  show ?case by simp
next
  case (Suc n)
  have inside: "literal_interior 1 p"
    using Suc.prems by (auto simp: literal_interior_def)
  have prior: "literal_ticks n board q = synchronous_ticks n board q" if "q \<in> neighbourhood p" for q
    by (rule Suc.IH, use that Suc.prems in \<open>cases p; auto simp: neighbourhood_def literal_interior_def\<close>)
  have step: "literal_ticks (Suc n) board p = synchronous_step (literal_ticks n board) p"
    using inside by (cases p) (simp add: synchronous_step_def rust_literal_rule_matches Let_def)
  show ?case unfolding step synchronous_ticks.simps by (rule synchronous_locality[OF prior])
qed

theorem rust_literal_both_marks:
  assumes "tick = 2 \<or> tick = 4" "j = 118 \<or> j = 120"
  shows "literal_ticks tick board (faq_xy j) = synchronous_ticks tick board (faq_xy j)"
  by (rule rust_literal_cone_exact, use assms in \<open>auto simp: literal_interior_def faq_xy_def\<close>)

theorem rust_faq_fallback_optimized:
  "enabled \<Longrightarrow> candidate = Some r \<Longrightarrow>
    rust_faq_fallback enabled candidate cached sample literal = Some (r,cached)"
  by (simp add: rust_faq_fallback_def)

theorem rust_faq_fallback_cached:
  assumes "\<not> enabled \<or> candidate = None" "cached = Some c"
  shows "rust_faq_fallback enabled candidate cached sample literal =
    map_option (\<lambda>r. (r,Some c)) (literal c)"
  using assms by (auto simp: rust_faq_fallback_def)

theorem rust_faq_fallback_sampled:
  assumes "\<not> enabled \<or> candidate = None" "cached = None" "sample = Some c"
  shows "rust_faq_fallback enabled candidate cached sample literal =
    map_option (\<lambda>r. (r,Some c)) (literal c)"
  using assms by (auto simp: rust_faq_fallback_def)

theorem rust_faq_fallback_refusal:
  assumes "\<not> enabled \<or> candidate = None" "cached = None" "sample = None"
  shows "rust_faq_fallback enabled candidate cached sample literal = None"
  using assms by (auto simp: rust_faq_fallback_def)

end
