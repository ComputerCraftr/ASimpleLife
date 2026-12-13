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
lemma rust_literal_transform_matches_chart:
  assumes "frame < 8" "x \<le> 15" "y \<le> 15"
  shows "rust_chart_point frame (x,y) = Some (rust_literal_transform frame (x,y))"
  using assms by (simp add: rust_chart_point_def rust_literal_transform_def)

lemma rust_literal_frame_marks_interior:
  assumes frame: "frame < 8" and tick: "tick = 2 \<or> tick = 4"
  shows "literal_interior tick (map_prod int int (the (rust_chart_point frame (6,7))))"
    and "literal_interior tick (map_prod int int (the (rust_chart_point frame (8,7))))"
  using rust_chart_cases[OF frame] tick
  by (elim disjE; auto simp: literal_interior_def rust_chart_point_def Let_def upt_conv_Cons)+

definition literal_marked_weight where
  "literal_marked_weight tick frame board wa wb =
    (if literal_ticks tick board (map_prod int int (rust_literal_transform frame (6,7))) then unat wa else 0) +
    (if literal_ticks tick board (map_prod int int (rust_literal_transform frame (8,7))) then unat wb else 0)"

definition literal_life_weight where
  "literal_life_weight tick frame board wa wb =
    (if synchronous_ticks tick board (map_prod int int (the (rust_chart_point frame (6,7)))) then unat wa else 0) +
    (if synchronous_ticks tick board (map_prod int int (the (rust_chart_point frame (8,7)))) then unat wb else 0)"

theorem rust_literal_frame_weight_matches_life:
  assumes frame: "frame < 8" and tick: "tick = 2 \<or> tick = 4"
  shows "literal_marked_weight tick frame board wa wb = literal_life_weight tick frame board wa wb"
  using rust_literal_cone_exact[OF rust_literal_frame_marks_interior(1)[OF frame tick], where board=board]
    rust_literal_cone_exact[OF rust_literal_frame_marks_interior(2)[OF frame tick], where board=board]
    rust_literal_transform_matches_chart[OF frame, where x=6 and y=7]
    rust_literal_transform_matches_chart[OF frame, where x=8 and y=7]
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

lemma rust_literal_coefficient_cast_safe:
  fixes weight :: nat
  shows "(weight * (weight - 1) div 2) mod 25 < 256"
  by simp

lemma rust_literal_trace_index_cast_safe:
  fixes index :: nat
  assumes "index < 2"
  shows "index + 1 < 256"
  using assms by arith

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

text \<open>The next projection starts with the four packed source words and
applies the six source inlet writes in their checked order. The finite port
certificate checks that the eight admitted frames keep these writes distinct
and in bounds. The list of triples projects the three independent output
arrays; ordinary Rust indexing and word operations remain assumptions.\<close>
lemma rust_literal_ports_finite:
  "list_all (\<lambda>f. distinct (map fst (zip (rust_literal_ports f) [0..<6])) \<and>
     list_all (\<lambda>k. (rust_literal_ports f ! k,k) \<in> set (zip (rust_literal_ports f) [0..<6]) \<and>
       fst (rust_literal_ports f ! k) < 16 \<and> snd (rust_literal_ports f ! k) < 16) [0..<6]) [0..<8]"
  by eval

lemma literal_override_untouched:
  assumes "p \<notin> set (map fst xs)"
  shows "foldl (\<lambda>b (q,k). b(q := bit a k)) board xs p = board p"
  using assms by (induction xs arbitrary: board) (auto split: prod.splits)

lemma literal_override_selected:
  assumes "distinct (map fst xs)" "(p,k) \<in> set xs"
  shows "foldl (\<lambda>b (q,j). b(q := bit a j)) board xs p = bit a k"
  using assms
proof (induction xs arbitrary: board)
  case Nil
  then show ?case by simp
next
  case (Cons pair xs)
  obtain q j where pair: "pair = (q,j)" by (cases pair) auto
  show ?case
  proof (cases "q = p")
    case True
    have absent: "p \<notin> set (map fst xs)" using Cons.prems True by (simp add: pair)
    have missing: "(p,k) \<notin> set xs" using absent by (metis fst_conv image_eqI set_map)
    have same: "j = k" using Cons.prems missing True by (auto simp: pair)
    show ?thesis unfolding pair foldl_Cons
      using literal_override_untouched[OF absent, where board="board(p := bit a j)" and a=a] True same by simp
  next
    case False
    have rest: "distinct (map fst xs)" "(p,k) \<in> set xs"
      using Cons.prems False by (auto simp: pair)
    show ?thesis unfolding pair foldl_Cons
      by (rule Cons.IH[OF rest])
  qed
qed

theorem rust_literal_inlet_write:
  assumes frame: "frame < 8" and port: "k < 6"
  shows "rust_literal_board frame words a (map_prod int int (rust_literal_ports frame ! k)) = bit a k"
proof -
  have frame_mem: "frame \<in> set [0..<8]" using frame by simp
  have port_mem: "k \<in> set [0..<6]" using port by simp
  have cert: "distinct (map fst (zip (rust_literal_ports frame) [0..<6])) \<and>
    list_all (\<lambda>k. (rust_literal_ports frame ! k,k) \<in> set (zip (rust_literal_ports frame) [0..<6]) \<and>
      fst (rust_literal_ports frame ! k) < 16 \<and> snd (rust_literal_ports frame ! k) < 16) [0..<6]"
    using rust_literal_ports_finite[unfolded list_all_iff, THEN bspec, OF frame_mem] by (simp only: list_all_iff)
  have distinct: "distinct (map fst (zip (rust_literal_ports frame) [0..<6]))" using cert by simp
  have port_data: "(rust_literal_ports frame ! k,k) \<in> set (zip (rust_literal_ports frame) [0..<6]) \<and>
      fst (rust_literal_ports frame ! k) < 16 \<and> snd (rust_literal_ports frame ! k) < 16"
    using cert port_mem by (auto simp: list_all_iff)
  obtain x y where xy: "rust_literal_ports frame ! k = (x,y)" by (cases "rust_literal_ports frame ! k") auto
  have written: "foldl (\<lambda>b (q,j). b(q := bit a j)) (rust_literal_initial words)
      (zip (rust_literal_ports frame) [0..<6]) (x,y) = bit a k"
    by (rule literal_override_selected[OF distinct]) (use port_data xy in simp)
  show ?thesis using port_data xy written by (simp add: rust_literal_board_def Let_def)
qed

theorem rust_literal_packed_source_index_bounds:
  fixes x y :: nat
  assumes "x < 16" "y < 16"
  shows "(y div 8) * 2 + x div 8 < 4" "(y mod 8) * 8 + x mod 8 < 64"
  using assms by presburger+

theorem rust_literal_non_inlet_read:
  assumes "x < 16" "y < 16" "(x,y) \<notin> set (rust_literal_ports frame)"
  shows "rust_literal_board frame words a (int x,int y) =
    bit (words ! ((y div 8) * 2 + x div 8)) ((y mod 8) * 8 + x mod 8)"
proof -
  have absent: "(x,y) \<notin> set (map fst (zip (rust_literal_ports frame) [0..<6]))"
    using assms by (auto dest: set_zip_leftD)
  show ?thesis using assms literal_override_untouched[OF absent, where board="rust_literal_initial words" and a=a]
    by (simp add: rust_literal_board_def rust_literal_initial_def Let_def)
qed

lemma literal_lane_write_length [simp]:
  "length (rust_literal_lane_write value out a) = length out"
  by (simp add: rust_literal_lane_write_def)

lemma rust_literal_admission_matches_optimized:
  assumes "a < 64"
  shows "rust_literal_admitted a = (rust_faq_admissible_lanes ! a)"
  using rust_faq_admissible_context[OF assms] by (simp add: rust_literal_admitted_def)

lemma literal_lane_fold_length [simp]:
  "length (foldl (rust_literal_lane_write value) out xs) = length out"
  by (induction xs arbitrary: out) simp_all

lemma literal_lane_fold_nth:
  assumes "distinct xs" "k < length out"
  shows "foldl (rust_literal_lane_write value) out xs ! k =
    (if k \<in> set xs \<and> rust_literal_admitted k then value k else out ! k)"
  using assms
proof (induction xs arbitrary: out)
  case Nil
  then show ?case by simp
next
  case (Cons a xs)
  have rest: "distinct xs" using Cons.prems by simp
  have bound: "k < length (rust_literal_lane_write value out a)" using Cons.prems by simp
  show ?case unfolding foldl_Cons Cons.IH[OF rest bound]
    using Cons.prems by (cases "a = k"; auto simp: rust_literal_lane_write_def)
qed

theorem rust_literal_arrays_refine_lanes:
  "rust_literal_response_arrays value = map (\<lambda>a. if rust_literal_admitted a then value a else (255,255,(0,0))) [0..<64]"
proof (rule nth_equalityI)
  show "length (rust_literal_response_arrays value) =
      length (map (\<lambda>a. if rust_literal_admitted a then value a else (255,255,(0,0))) [0..<64])"
    by (simp add: rust_literal_response_arrays_def)
  fix k assume "k < length (rust_literal_response_arrays value)"
  then have k: "k < 64" by (simp add: rust_literal_response_arrays_def)
  show "rust_literal_response_arrays value ! k =
      map (\<lambda>a. if rust_literal_admitted a then value a else (255,255,(0,0))) [0..<64] ! k"
    using k by (simp add: rust_literal_response_arrays_def literal_lane_fold_nth)
qed

theorem rust_literal_rejected_lane_sentinel:
  assumes "a < 64" and "length (filter (bit a) [0..<6]) < 2 \<or> 4 < length (filter (bit a) [0..<6])"
  shows "rust_literal_response_arrays value ! a = (255,255,(0,0))"
  using assms by (auto simp: rust_literal_arrays_refine_lanes rust_literal_admitted_def)

definition literal_life_readout where
  "literal_life_readout frame board wa wb =
    (let c2 = rust_marked_coefficient (literal_life_weight 2 frame board wa wb);
         c4 = rust_marked_coefficient (literal_life_weight 4 frame board wa wb)
     in (faq_ordered_reference (unat c2) (unat c4), faq_ordered_reference (unat c4) (unat c2), (c2,c4)))"

theorem rust_literal_complete_lanes_match_life:
  fixes wa wb :: "8 word"
  assumes frame: "frame < 8" and words: "length words = 4"
  shows "rust_literal_response_arrays (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb) =
    map (\<lambda>a. if rust_literal_admitted a then
      literal_life_readout frame (rust_literal_board frame words a) wa wb else (255,255,(0,0))) [0..<64]"
proof -
  have lane: "literal_marked_readout frame board wa wb = literal_life_readout frame board wa wb" for board
    using rust_literal_readout_matches_life[OF frame, where board=board and wa=wa and wb=wb]
    by (simp add: literal_life_readout_def Let_def)
  show ?thesis by (simp add: rust_literal_arrays_refine_lanes lane)
qed

theorem rust_literal_checked_result_matches_life:
  fixes wa wb :: "8 word"
  assumes guard: "rust_literal_guard frame seam marks" and words: "length words = 4"
  shows "rust_literal_checked_result frame seam marks
      (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb) =
    Some (map (\<lambda>a. if rust_literal_admitted a then
      literal_life_readout frame (rust_literal_board frame words a) wa wb else (255,255,(0,0))) [0..<64])"
proof -
  have frame: "frame < 8" using guard by (simp add: rust_literal_guard_def)
  show ?thesis using rust_literal_complete_lanes_match_life[OF frame words, where wa=wa and wb=wb]
    guard by (simp add: rust_literal_checked_result_def)
qed

theorem rust_literal_bad_chart_refuses:
  assumes "\<not> rust_literal_guard frame seam marks"
  shows "rust_literal_checked_result frame seam marks value = None"
  using assms by (simp add: rust_literal_checked_result_def)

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
