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

text \<open>The literal measurement caller transforms its two marks before
reading the stencil. The two finite checks below cover every accepted frame;
the board parameter is the already assembled 16 by 16 chart with the inlet
assignment applied. Relating that chart to a mutable session sample remains
a separate obligation.\<close>
lemma rust_literal_frame_marks_interior:
  assumes frame: "frame < 8" and tick: "tick = 2 \<or> tick = 4"
  shows "literal_interior tick (map_prod int int (the (rust_chart_point frame (6,7))))"
    and "literal_interior tick (map_prod int int (the (rust_chart_point frame (8,7))))"
  using rust_chart_cases[OF frame] tick
  by (elim disjE; auto simp: literal_interior_def rust_chart_point_def Let_def upt_conv_Cons)+

definition literal_marked_weight where
  "literal_marked_weight tick frame board wa wb =
    (if literal_ticks tick board (map_prod int int (the (rust_chart_point frame (6,7)))) then unat wa else 0) +
    (if literal_ticks tick board (map_prod int int (the (rust_chart_point frame (8,7)))) then unat wb else 0)"

definition literal_life_weight where
  "literal_life_weight tick frame board wa wb =
    (if synchronous_ticks tick board (map_prod int int (the (rust_chart_point frame (6,7)))) then unat wa else 0) +
    (if synchronous_ticks tick board (map_prod int int (the (rust_chart_point frame (8,7)))) then unat wb else 0)"

theorem rust_literal_frame_weight_matches_life:
  assumes frame: "frame < 8" and tick: "tick = 2 \<or> tick = 4"
  shows "literal_marked_weight tick frame board wa wb = literal_life_weight tick frame board wa wb"
  using rust_literal_cone_exact[OF rust_literal_frame_marks_interior(1)[OF frame tick], where board=board]
    rust_literal_cone_exact[OF rust_literal_frame_marks_interior(2)[OF frame tick], where board=board]
  by (simp add: literal_marked_weight_def literal_life_weight_def)

lemma rust_literal_weight_fits_u32:
  fixes wa wb :: "8 word"
  shows "literal_marked_weight tick frame board wa wb < 2 ^ 16 \<and>
    literal_marked_weight tick frame board wa wb * (literal_marked_weight tick frame board wa wb - 1) < 2 ^ 32"
proof -
  have a: "unat wa < 256" using unsigned_less[of wa] by simp
  have b: "unat wb < 256" using unsigned_less[of wb] by simp
  have bound: "literal_marked_weight tick frame board wa wb < 2 ^ 16"
    using a b by (auto simp: literal_marked_weight_def split: if_splits; arith)
  show ?thesis using bound rust_marked_coefficient_width[OF bound] by simp
qed

lemma rust_literal_trace_u16_product_bound:
  fixes a b :: nat
  assumes "a < 25" "b < 25"
  shows "a * b + 24 < 2 ^ 16"
proof -
  have left: "a \<le> 24" and right: "b \<le> 24" using assms by arith+
  have product: "a * b \<le> 576" using mult_le_mono[OF left right] by simp
  show ?thesis by (rule le_less_trans[OF add_le_mono[OF product order_refl]]; simp)
qed

definition literal_marked_readout where
  "literal_marked_readout frame board wa wb =
    (let c2 = rust_literal_marked_coefficient (literal_marked_weight 2 frame board wa wb);
         c4 = rust_literal_marked_coefficient (literal_marked_weight 4 frame board wa wb)
     in (rust_literal_ordered_trace c2 c4, rust_literal_ordered_trace c4 c2, (c2,c4)))"

theorem rust_literal_readout_matches_life:
  fixes board :: "(int \<times> int) \<Rightarrow> bool" and wa wb :: "8 word"
  assumes frame: "frame < 8"
  defines "c2 \<equiv> rust_marked_coefficient (literal_life_weight 2 frame board wa wb)"
    and "c4 \<equiv> rust_marked_coefficient (literal_life_weight 4 frame board wa wb)"
  shows "literal_marked_readout frame board wa wb =
    (faq_ordered_reference (unat c2) (unat c4),
     faq_ordered_reference (unat c4) (unat c2), (c2,c4))"
  using rust_literal_frame_weight_matches_life[OF frame, where tick=2 and board=board and wa=wa and wb=wb]
    rust_literal_frame_weight_matches_life[OF frame, where tick=4 and board=board and wa=wa and wb=wb]
  by (simp add: literal_marked_readout_def rust_literal_marked_coefficient_def
      rust_marked_coefficient_def rust_literal_ordered_trace_def faq_ordered_reference_def c2_def c4_def Let_def)

theorem rust_faq_fallback_literal_matches_life:
  fixes wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks"
  shows "rust_faq_fallback enabled None (Some board) sample
      (\<lambda>b. Some (literal_marked_readout frame b wa wb)) =
    Some (literal_marked_readout frame board wa wb,Some board)"
    and "literal_marked_readout frame board wa wb =
      (let c2 = rust_marked_coefficient (literal_life_weight 2 frame board wa wb);
           c4 = rust_marked_coefficient (literal_life_weight 4 frame board wa wb)
       in (faq_ordered_reference (unat c2) (unat c4),
           faq_ordered_reference (unat c4) (unat c2),(c2,c4)))"
proof -
  have frame: "frame < 8" by (rule rust_valid_chart_frame_bound[OF valid])
  show "rust_faq_fallback enabled None (Some board) sample
      (\<lambda>b. Some (literal_marked_readout frame b wa wb)) =
    Some (literal_marked_readout frame board wa wb,Some board)"
    by (simp add: rust_faq_fallback_def)
  show "literal_marked_readout frame board wa wb =
      (let c2 = rust_marked_coefficient (literal_life_weight 2 frame board wa wb);
           c4 = rust_marked_coefficient (literal_life_weight 4 frame board wa wb)
       in (faq_ordered_reference (unat c2) (unat c4),
           faq_ordered_reference (unat c4) (unat c2),(c2,c4)))"
    using rust_literal_readout_matches_life[OF frame, where board=board and wa=wa and wb=wb]
    by (simp add: Let_def)
qed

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
