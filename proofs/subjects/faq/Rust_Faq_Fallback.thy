theory Rust_Faq_Fallback
  imports Rust_Faq_Table Rust_D4_Math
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
    unfolding list_all_iff by (rule rust_literal_ports_finite[unfolded list_all_iff, THEN bspec, OF frame_mem])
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
proof -
  have xd: "x div 8 < 2" using assms(1) by (simp add: div_less_iff_less_mult)
  have yd: "y div 8 < 2" using assms(2) by (simp add: div_less_iff_less_mult)
  have xm: "x mod 8 < 8" by simp
  have ym: "y mod 8 < 8" by simp
  show "(y div 8) * 2 + x div 8 < 4" using xd yd by linarith
  show "(y mod 8) * 8 + x mod 8 < 64" using xm ym by linarith
qed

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

text \<open>The scalar input is a physical board, while the optimized cone uses a
logical chart. This finite geometry check links each logical port to the same
source-transformed physical location. The exterior of the logical chart is
chosen from the physical board so Life covariance can be applied without a
claim about cells that the caller never samples.\<close>
definition faq_literal_port_class where
  "faq_literal_port_class frame x y \<longleftrightarrow>
    (case faq_expected_port x y of
      Some k \<Rightarrow> k < 6 \<and> rust_literal_transform frame (x,y) = rust_literal_ports frame ! k
    | None \<Rightarrow> rust_literal_transform frame (x,y) \<notin> set (rust_literal_ports frame))"

lemma faq_literal_port_class_finite:
  "list_all (\<lambda>f. list_all (\<lambda>y. list_all (\<lambda>x. faq_literal_port_class f x y)
    [0..<16]) [0..<16]) [0..<8]"
  by eval

lemma rust_faq_literal_port_class:
  assumes "frame < 8" "x < 16" "y < 16"
  shows "faq_literal_port_class frame x y"
  using faq_literal_port_class_finite assms by (auto simp: list_all_iff)

lemma rust_faq_literal_chart_cell:
  assumes frame: "frame < 8" and x: "x < 16" and y: "y < 16"
  shows "rust_literal_board frame words lane (map_prod int int (rust_literal_transform frame (x,y))) =
    faq_chart_world frame lane (rust_literal_initial words) outside (int x,int y)"
proof -
  let ?p = "rust_literal_transform frame (x,y)"
  obtain px py where pair: "?p = (px,py)" by (cases ?p) auto
  have point: "rust_chart_point frame (x,y) = Some (px,py)"
    using rust_literal_transform_matches_chart[OF frame, where x=x and y=y] x y pair by simp
  have bounds: "px < 16" "py < 16"
    using rust_chart_point_bounds[OF frame _ _ point] x y by auto
  have port_kind: "faq_literal_port_class frame x y" by (rule rust_faq_literal_port_class[OF frame x y])
  show ?thesis
  proof (cases "faq_expected_port x y")
    case None
    have absent: "(px,py) \<notin> set (rust_literal_ports frame)"
      using port_kind None pair by (simp add: faq_literal_port_class_def)
    have input: "rust_literal_board frame words lane (int px,int py) = rust_literal_initial words (px,py)"
      using rust_literal_non_inlet_read[OF bounds absent, where words=words and a=lane]
      by (simp add: rust_literal_initial_def)
    show ?thesis using input None point pair x y by (simp add: faq_chart_world_def)
  next
    case (Some k)
    have k: "k < 6" and selected: "(px,py) = rust_literal_ports frame ! k"
      using port_kind Some pair by (auto simp: faq_literal_port_class_def)
    have input: "rust_literal_board frame words lane (int px,int py) = bit lane k"
      using rust_literal_inlet_write[OF frame k, where words=words and a=lane] by (simp only: selected[symmetric] map_prod_simp)
    show ?thesis using input Some point pair x y by (simp add: faq_chart_world_def)
  qed
qed

definition faq_literal_logical_world where
  "faq_literal_logical_world frame words lane =
    faq_chart_world frame lane (rust_literal_initial words)
      (\<lambda>q. rust_literal_board frame words lane (integer_square_map (rust_chart_action frame) 15 q))"

theorem rust_faq_literal_chart_transport:
  assumes frame: "frame < 8"
  shows "rust_literal_board frame words lane (integer_square_map (rust_chart_action frame) 15 p) =
    faq_literal_logical_world frame words lane p"
proof -
  obtain x y where p: "p = (x,y)" by (cases p) auto
  show ?thesis
  proof (cases "0 \<le> x \<and> x < 16 \<and> 0 \<le> y \<and> y < 16")
    case True
    have bounds: "nat x < 16" "nat y < 16" using True by auto
    have action: "map_prod int int (rust_literal_transform frame (nat x,nat y)) =
      integer_square_map (rust_chart_action frame) 15 (x,y)"
      using rust_chart_point_d4_action[OF frame, where x="nat x" and y="nat y"]
        rust_literal_transform_matches_chart[OF frame, where x="nat x" and y="nat y"] True bounds by simp
    show ?thesis using rust_faq_literal_chart_cell[OF frame bounds, where words=words and lane=lane
        and outside="\<lambda>q. rust_literal_board frame words lane (integer_square_map (rust_chart_action frame) 15 q)"]
        action True by (simp add: p faq_literal_logical_world_def)
  next
    case False
    show ?thesis using False by (auto simp: p faq_literal_logical_world_def faq_chart_world_def)
  qed
qed

lemma faq_two_element_reconstruct:
  assumes "length xs = 2"
  shows "xs = [xs ! 0,xs ! 1]"
proof (rule nth_equalityI)
  show "length xs = length [xs ! 0,xs ! 1]" using assms by simp
  fix i assume "i < length xs"
  then have "i = 0 \<or> i = 1" using assms by arith
  then show "xs ! i = [xs ! 0,xs ! 1] ! i" by auto
qed

theorem rust_faq_literal_guard_matches_optimized:
  "rust_literal_guard frame seam marks \<longleftrightarrow> rust_valid_chart frame seam marks"
proof (cases "frame < 8")
  case False
  then show ?thesis by (simp add: rust_literal_guard_def rust_valid_chart_def rust_chart_point_def)
next
  case True
  have p0: "rust_chart_point frame (6,7) = Some (rust_literal_transform frame (6,7))"
    by (rule rust_literal_transform_matches_chart[OF True]) simp_all
  have p1: "rust_chart_point frame (8,7) = Some (rust_literal_transform frame (8,7))"
    by (rule rust_literal_transform_matches_chart[OF True]) simp_all
  show ?thesis using True p0 p1 faq_two_element_reconstruct[of marks]
    by (auto simp: rust_literal_guard_def rust_valid_chart_def)
qed

theorem rust_faq_literal_cost_transport:
  fixes wa wb :: "8 word"
  assumes frame: "frame < 8"
  shows "faq_life_marked_cost tick (faq_literal_logical_world frame words lane) wa wb =
    literal_life_weight tick frame (rust_literal_board frame words lane) wa wb"
proof -
  have h0: "synchronous_ticks tick (rust_literal_board frame words lane)
      (integer_square_map (rust_chart_action frame) 15 (6,7)) =
    synchronous_ticks tick (faq_literal_logical_world frame words lane) (6,7)"
    by (rule separator_synchronous_ticks_d4, rule rust_faq_literal_chart_transport[OF frame])
  have h1: "synchronous_ticks tick (rust_literal_board frame words lane)
      (integer_square_map (rust_chart_action frame) 15 (8,7)) =
    synchronous_ticks tick (faq_literal_logical_world frame words lane) (8,7)"
    by (rule separator_synchronous_ticks_d4, rule rust_faq_literal_chart_transport[OF frame])
  have p0: "map_prod int int (the (rust_chart_point frame (6,7))) =
      integer_square_map (rust_chart_action frame) 15 (6,7)"
    using rust_chart_point_d4_action[OF frame, where x=6 and y=7] by simp
  have p1: "map_prod int int (the (rust_chart_point frame (8,7))) =
      integer_square_map (rust_chart_action frame) 15 (8,7)"
    using rust_chart_point_d4_action[OF frame, where x=8 and y=7] by simp
  show ?thesis using h0 h1 p0 p1
    by (simp add: faq_life_marked_cost_def literal_life_weight_def faq_xy_def)
qed

lemma rust_faq_literal_logical_input:
  assumes frame: "frame < 8"
    and input: "\<And>x y. x < 16 \<Longrightarrow> y < 16 \<Longrightarrow>
      reader (x,y) = rust_literal_initial words (x,y)"
    and needed: "j \<in> set (rust_faq_required ! 0)"
  shows "faq_literal_logical_world frame words lane (faq_xy j) =
    (case faq_expected_port (j mod 16) (j div 16) of
       Some p \<Rightarrow> bit lane p
     | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
proof -
  have bounds: "j mod 16 \<le> 15" "j div 16 \<le> 15"
    using faq_init_bounds needed by (auto simp: list_all_iff)
  obtain x y where point: "rust_chart_point frame (j mod 16,j div 16) = Some (x,y)"
    using rust_literal_transform_matches_chart[OF frame bounds] by (metis prod.exhaust)
  have xy: "x < 16" "y < 16"
    using rust_chart_point_bounds[OF frame bounds point] by auto
  show ?thesis using rust_faq_chart_world_required[OF needed, where frame=frame and lane=lane
      and reader="rust_literal_initial words"
      and outside="\<lambda>q. rust_literal_board frame words lane (integer_square_map (rust_chart_action frame) 15 q)"]
      input[OF xy] point by (auto simp: faq_literal_logical_world_def split: option.splits)
qed

lemma rust_faq_literal_admitted_lane_equal:
  fixes wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and lane: "a < 64"
    and admitted: "rust_faq_admissible_lanes ! a"
    and input: "\<And>x y. x < 16 \<Longrightarrow> y < 16 \<Longrightarrow>
      reader (x,y) = rust_literal_initial words (x,y)"
  shows "rust_faq_response_lane a
      (rust_marked_coefficient (faq_selected_marked_cost 2 frame a reader wa wb))
      (rust_marked_coefficient (faq_selected_marked_cost 4 frame a reader wa wb)) =
    literal_marked_readout frame (rust_literal_board frame words a) wa wb"
proof -
  have frame: "frame < 8" by (rule rust_valid_chart_frame_bound[OF valid])
  have world: "faq_literal_logical_world frame words a (faq_xy j) =
    (case faq_expected_port (j mod 16) (j div 16) of
      Some p \<Rightarrow> bit a p | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
    if "j \<in> set (rust_faq_required ! 0)" for j
    by (rule rust_faq_literal_logical_input[OF frame input that])
  note opt = rust_faq_selected_caller_matches_life[OF valid lane admitted order_refl world,
    where wa=wa and wb=wb]
  note literal = rust_literal_readout_matches_life[OF frame,
    where board="rust_literal_board frame words a" and wa=wa and wb=wb]
  note t2 = rust_faq_literal_cost_transport[OF frame, where tick=2 and words=words and lane=a and wa=wa and wb=wb]
  note t4 = rust_faq_literal_cost_transport[OF frame, where tick=4 and words=words and lane=a and wa=wa and wb=wb]
  show ?thesis using opt literal t2 t4 valid
    by (simp add: rust_faq_guarded_schedule_def rust_faq_preflight_def)
qed

theorem rust_faq_literal_optimized_same_sample:
  fixes wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and words: "length words = 4"
    and input: "\<And>x y. x < 16 \<Longrightarrow> y < 16 \<Longrightarrow>
      reader (x,y) = rust_literal_initial words (x,y)"
  shows "rust_literal_checked_result frame seam marks
      (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb) =
    Some (faq_physical_table frame reader wa wb)"
proof -
  have guard: "rust_literal_guard frame seam marks" using valid rust_faq_literal_guard_matches_optimized by blast
  have frame: "frame < 8" by (rule rust_valid_chart_frame_bound[OF valid])
  have same: "(if rust_literal_admitted a then literal_marked_readout frame (rust_literal_board frame words a) wa wb
        else (255,255,(0,0))) =
      rust_faq_response_lane a
        (rust_marked_coefficient (faq_selected_marked_cost 2 frame a reader wa wb))
        (rust_marked_coefficient (faq_selected_marked_cost 4 frame a reader wa wb))"
    if "a \<in> set [0..<64]" for a
  proof -
    have lane: "a < 64" using that by simp
    have admission: "rust_literal_admitted a = (rust_faq_admissible_lanes ! a)"
      by (rule rust_literal_admission_matches_optimized[OF lane])
    show ?thesis
    proof (cases "rust_literal_admitted a")
      case True
      then have admitted: "rust_faq_admissible_lanes ! a" using admission by simp
      show ?thesis using rust_faq_literal_admitted_lane_equal[OF valid lane admitted input, where wa=wa and wb=wb] True by simp
    next
      case False
      then have rejected: "\<not> rust_faq_admissible_lanes ! a" using admission by simp
      show ?thesis using rust_faq_response_rejected[OF lane rejected] False by simp
    qed
  qed
  show ?thesis using same guard
    by (simp add: rust_literal_checked_result_def rust_literal_arrays_refine_lanes faq_physical_table_def; rule map_cong; auto)
qed

text \<open>The joined contract assumes that the sampled four words and the
optimized reader describe the same physical chart. The checked sample loop
uses the same coordinates and bit layout, but this theorem does not establish
snapshot stability or the session's sample-cell implementation. The optimized
and literal paths retain their separate guards and failure behavior.\<close>
theorem rust_faq_literal_matches_cold_caller:
  fixes wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and words: "length words = 4"
    and input: "\<And>x y. x < 16 \<Longrightarrow> y < 16 \<Longrightarrow>
      reader (x,y) = rust_literal_initial words (x,y)"
    and space: "budget \<le> limit" "budget \<le> usize_max" "level \<le> usize_max"
      "rust_faq_required_budget + rust_faq_fixed_reads * level \<le> budget"
  shows "rust_literal_checked_result frame seam marks
      (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb) =
    rust_faq_session_caller True budget limit False True True False False level usize_max
      (rust_valid_chart frame seam marks) False True unused (faq_physical_table frame reader wa wb)"
proof -
  have positive: "0 < budget" using space(4) rust_faq_required_budget_exact by arith
  have cold: "rust_faq_session_caller True budget limit False True True False False level usize_max
      (rust_valid_chart frame seam marks) False True unused (faq_physical_table frame reader wa wb) =
    Some (faq_physical_table frame reader wa wb)"
    by (rule rust_faq_session_cold_accepts; use space valid positive in simp_all)
  show ?thesis using rust_faq_literal_optimized_same_sample[OF valid words input, where wa=wa and wb=wb]
    cold by simp
qed

theorem rust_faq_joined_fallback_same_sample:
  fixes wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and words: "length words = 4"
    and input: "\<And>x y. x < 16 \<Longrightarrow> y < 16 \<Longrightarrow>
      reader (x,y) = rust_literal_initial words (x,y)"
  defines "table \<equiv> faq_physical_table frame reader wa wb"
  shows "rust_faq_fallback enabled None (Some words) sample
      (\<lambda>w. rust_literal_checked_result frame seam marks
        (\<lambda>a. literal_marked_readout frame (rust_literal_board frame w a) wa wb)) = Some (table,Some words)"
    and "rust_faq_fallback True (Some table) (Some words) sample literal = Some (table,Some words)"
proof -
  have exact: "rust_literal_checked_result frame seam marks
      (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb) = Some table"
    using rust_faq_literal_optimized_same_sample[OF valid words input, where wa=wa and wb=wb]
    by (simp add: table_def)
  show "rust_faq_fallback enabled None (Some words) sample
      (\<lambda>w. rust_literal_checked_result frame seam marks
        (\<lambda>a. literal_marked_readout frame (rust_literal_board frame w a) wa wb)) = Some (table,Some words)"
    by (simp add: rust_faq_fallback_def exact)
  show "rust_faq_fallback True (Some table) (Some words) sample literal = Some (table,Some words)"
    by (simp add: rust_faq_fallback_def)
qed

text \<open>The sampler is modeled as the checked row-major Rust writes.  The
snapshot argument denotes one immutable root and origin during the sampled
operation.  It does not assert that unrelated mutable operations preserve an
arena root or epoch.\<close>

definition faq_sample_decode :: "nat \<Rightarrow> nat \<Rightarrow> nat \<times> nat" where
  "faq_sample_decode s b = ((s mod 2)*8 + b mod 8, (s div 2)*8 + b div 8)"

lemma faq_sample_addresses:
  "list_all (\<lambda>p. rust_faq_sample_slot p < 4 \<and> rust_faq_sample_bit p < 64 \<and>
    faq_sample_decode (rust_faq_sample_slot p) (rust_faq_sample_bit p) = p)
    rust_faq_sample_points"
  by eval

lemma faq_sample_slot_bound:
  assumes "p \<in> set rust_faq_sample_points"
  shows "rust_faq_sample_slot p < 4 \<and> rust_faq_sample_bit p < 64"
  using faq_sample_addresses[unfolded list_all_iff, THEN bspec, OF assms] by blast

lemma faq_sample_address_injective:
  assumes "p \<in> set rust_faq_sample_points" "q \<in> set rust_faq_sample_points"
    "rust_faq_sample_slot p = rust_faq_sample_slot q"
    "rust_faq_sample_bit p = rust_faq_sample_bit q"
  shows "p = q"
  using faq_sample_addresses[unfolded list_all_iff, THEN bspec, OF assms(1)]
    faq_sample_addresses[unfolded list_all_iff, THEN bspec, OF assms(2)] assms(3,4)
  by (metis)

lemma faq_sample_fold_length:
  "length (foldl (rust_faq_sample_write reader) words points) = length words"
  by (induction points arbitrary: words) (auto simp: rust_faq_sample_write_def)

lemma faq_sample_fold_bit:
  fixes words :: "64 word list"
  assumes length: "length words = 4" and slot: "slot < 4" and bit: "b < 64"
    and inside: "set points \<subseteq> set rust_faq_sample_points"
  shows "bit ((foldl (rust_faq_sample_write reader) words points) ! slot) b =
    (bit (words ! slot) b \<or> (\<exists>p \<in> set points. reader p \<and>
      rust_faq_sample_slot p = slot \<and> rust_faq_sample_bit p = b))"
  using length inside
proof (induction points arbitrary: words)
  case Nil
  then show ?case by simp
next
  case (Cons p ps)
  have member: "p \<in> set rust_faq_sample_points" and subset: "set ps \<subseteq> set rust_faq_sample_points"
    using Cons.prems by auto
  have len: "length (rust_faq_sample_write reader words p) = 4"
    using Cons.prems by (simp add: rust_faq_sample_write_def)
  have tail_result: "bit ((foldl (rust_faq_sample_write reader)
      (rust_faq_sample_write reader words p) ps) ! slot) b =
    (bit ((rust_faq_sample_write reader words p) ! slot) b \<or>
      (\<exists>q \<in> set ps. reader q \<and> rust_faq_sample_slot q = slot \<and> rust_faq_sample_bit q = b))"
    by (rule Cons.IH[OF len subset])
  have one: "bit (push_bit k (1::64 word)) b = (k=b)" for k
    using bit by (simp add: bit_exp_iff eq_commute)
  have head: "bit ((rust_faq_sample_write reader words p) ! slot) b =
      (bit (words ! slot) b \<or> (reader p \<and> rust_faq_sample_slot p = slot \<and> rust_faq_sample_bit p = b))"
    using slot bit Cons.prems(1) faq_sample_slot_bound[OF member]
    by (auto simp: rust_faq_sample_write_def nth_list_update bit_or_iff one bit_exp_iff bit split: if_splits)
  show ?case by (simp only: foldl_Cons tail_result head; auto)
qed

theorem rust_faq_sample_words_exact:
  assumes "x < 16" "y < 16"
  shows "rust_literal_initial (rust_faq_sample_words reader) (x,y) = reader (x,y)"
proof -
  let ?p = "(x,y)"
  have member: "?p \<in> set rust_faq_sample_points"
    using assms by (auto simp: rust_faq_sample_points_def image_iff)
  have bounds: "rust_faq_sample_slot ?p < 4" "rust_faq_sample_bit ?p < 64"
    using faq_sample_slot_bound[OF member] by auto
  note folded = faq_sample_fold_bit[where words="replicate 4 0" and slot="rust_faq_sample_slot ?p"
    and b="rust_faq_sample_bit ?p" and points=rust_faq_sample_points and reader=reader]
  have unique: "(\<exists>q \<in> set rust_faq_sample_points. reader q \<and>
      rust_faq_sample_slot q = rust_faq_sample_slot ?p \<and>
      rust_faq_sample_bit q = rust_faq_sample_bit ?p) = reader ?p"
    using member faq_sample_address_injective by blast
  show ?thesis using folded bounds unique
    by (simp add: rust_faq_sample_words_def rust_literal_initial_def
      rust_faq_sample_slot_def rust_faq_sample_bit_def)
qed

theorem rust_faq_public_sample_same_snapshot:
  "rust_faq_public_sample (Some root) node (ox + int x) (oy + int y) =
    Some (node root (ox + int x) (oy + int y))"
  by (simp add: rust_faq_public_sample_def)

theorem rust_faq_literal_optimized_sampled_snapshot:
  fixes wa wb :: "8 word" and root :: "'r" and ox oy :: int
    and node :: "'r \<Rightarrow> int \<Rightarrow> int \<Rightarrow> bool"
  assumes valid: "rust_valid_chart frame seam marks"
  defines "reader \<equiv> (\<lambda>(x,y). node root (ox + int x) (oy + int y))"
  defines "words \<equiv> rust_faq_sample_words reader"
  shows "rust_literal_checked_result frame seam marks
      (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb) =
    Some (faq_physical_table frame reader wa wb)"
proof -
  have len: "length words = 4"
    by (simp add: words_def rust_faq_sample_words_def faq_sample_fold_length)
  have input: "reader (x,y) = rust_literal_initial words (x,y)" if "x < 16" "y < 16" for x y
    using rust_faq_sample_words_exact[OF that, where reader=reader] by (simp add: words_def)
  show ?thesis by (rule rust_faq_literal_optimized_same_sample[OF valid len input])
qed

theorem rust_faq_joined_session_reader:
  fixes wa wb :: "8 word" and root :: "'r" and ox oy :: int
    and node :: "'r \<Rightarrow> int \<Rightarrow> int \<Rightarrow> bool"
  assumes valid: "rust_valid_chart frame seam marks"
  defines "reader \<equiv> (\<lambda>(x,y). node root (ox + int x) (oy + int y))"
  defines "words \<equiv> rust_faq_sample_words reader"
  shows "rust_literal_checked_result frame seam marks
      (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb) =
    Some (faq_physical_table frame reader wa wb)"
    and "rust_faq_public_sample (Some root) node (ox + int x) (oy + int y) = Some (reader (x,y))"
  using rust_faq_literal_optimized_sampled_snapshot[OF valid, where node=node and root=root and ox=ox and oy=oy and wa=wa and wb=wb]
  by (simp_all add: reader_def words_def rust_faq_public_sample_def)

end
