theory Rust_Monge_Literal
  imports Rust_Monge_Tree Rust_Faq_Fallback
begin

unbundle bit_operations_syntax

text \<open>The literal workload uses physical coordinates. The optimized
schedule instead places the reader in a logical frame. Both see the same
immutable sample. Each ordinary lane has one additional override after the
six port writes. The carry sector leaves that physical site untouched.\<close>

lemma rust_monge_literal_lane_bits:
  "list_all (\<lambda>carry. list_all (\<lambda>i. list_all (\<lambda>p.
    bit (rust_monge_assignment carry i) p = monge_inlet carry i p)
    [0..<6]) [0..<(if carry then 4 else 32)]) [False, True]"
  by eval

definition monge_literal_pullback where
  "monge_literal_pullback carry frame reader i p =
    rust_monge_literal_board carry frame (rust_faq_sample_words reader) i
      (integer_square_map (rust_chart_action frame) 15 p)"

lemma monge_latent_site:
  "integer_square_map s 15 (faq_xy j) = integer_square_map s 15 (6,6)
    \<longleftrightarrow> (j mod 16,j div 16) = (6,6)"
  by (cases s; simp add: integer_square_map_def faq_xy_def Let_def; arith)

lemma rust_monge_literal_input:
  assumes frame: "frame < 8" and lane: "i < (if carry then 4 else 32)"
    and mem: "j \<in> set (rust_faq_required ! 0)"
  shows "monge_literal_pullback carry frame reader i (faq_xy j) =
    monge_world carry frame reader i j"
proof -
  have packed: "reader (x,y) = rust_literal_initial (rust_faq_sample_words reader) (x,y)"
    if "x < 16" "y < 16" for x y
    by (rule rust_faq_sample_words_exact[OF that, symmetric])
  have site: "map_prod int int (rust_literal_transform frame (6,6)) =
    integer_square_map (rust_chart_action frame) 15 (6,6)"
    using rust_chart_point_d4_action[OF frame, where x=6 and y=6]
      rust_literal_transform_matches_chart[OF frame, where x=6 and y=6] by simp
  have port: "bit (rust_monge_assignment carry i) p = monge_inlet carry i p"
    if "faq_expected_port (j mod 16) (j div 16) = Some p" for p
    using rust_monge_literal_lane_bits faq_expected_port_bound[OF that] lane
    by (cases carry; auto simp: list_all_iff)
  have free: "faq_expected_port (j mod 16) (j div 16) = None"
    if "(j mod 16,j div 16) = (6,6)"
    using that by (simp add: faq_expected_port_def)
  let ?point = "integer_square_map (rust_chart_action frame) 15 (faq_xy j)"
  let ?ordinary = "rust_literal_board frame (rust_faq_sample_words reader)
      (rust_monge_assignment carry i) ?point"
  have initial: "?ordinary =
      (case faq_expected_port (j mod 16) (j div 16) of
         Some p \<Rightarrow> monge_inlet carry i p | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
  proof -
    have eq: "?ordinary = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit (rust_monge_assignment carry i) p | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
      by (subst rust_faq_literal_chart_transport[OF frame],
          rule rust_faq_literal_logical_input[OF frame packed mem])
    show ?thesis
    proof (cases "faq_expected_port (j mod 16) (j div 16)")
      case None
      show ?thesis using eq by (simp only: None option.case)
    next
      case (Some p)
      show ?thesis using eq by (simp only: Some option.case port[OF Some])
    qed
  qed
  have updated: "monge_literal_pullback carry frame reader i (faq_xy j) =
       (if \<not>carry \<and> (j mod 16,j div 16) = (6,6) then bit i 0 else ?ordinary)"
    by (cases carry; simp only: monge_literal_pullback_def rust_monge_literal_board_def
        Let_def if_True if_False site fun_upd_apply monge_latent_site not_True_eq_False
        not_False_eq_True simp_thms)
  show ?thesis
  proof (cases "(j mod 16,j div 16) = (6,6)")
    case True
    show ?thesis by (simp only: updated initial monge_world_def
        free[OF True] option.case True; simp)
  next
    case False
    show ?thesis by (simp only: updated initial monge_world_def False; simp)
  qed
qed

theorem rust_monge_scheduled_equals_literal:
  fixes u v :: "8 word" and reader :: "nat \<times> nat \<Rightarrow> bool"
  assumes valid: "rust_valid_chart frame seam marks"
    and lane: "i < (if carry then 4 else 32)" and tick: "t = 2 \<or> t = 4"
  defines "src \<equiv> monge_input carry frame reader"
    and "board \<equiv> rust_monge_literal_board carry frame (rust_faq_sample_words reader) i"
  shows "rust_monge_cost (faq_scheduled_observation t 0 src)
      (faq_scheduled_observation t 1 src) u v i = literal_marked_weight t frame board u v"
proof -
  note frame = rust_valid_chart_frame_bound[OF valid]
  let ?world = "monge_literal_pullback carry frame reader i"
  have world: "?world (faq_xy j) = monge_world carry frame reader i j"
    if "j \<in> set (rust_faq_required ! 0)" for j
    by (rule rust_monge_literal_input[OF frame lane that])
  have move: "synchronous_ticks t board (integer_square_map (rust_chart_action frame) 15 p) =
      synchronous_ticks t ?world p" for p
    by (rule separator_synchronous_ticks_d4) (simp add: board_def monge_literal_pullback_def)
  have a: "map_prod int int (the (rust_chart_point frame (6,7))) =
      integer_square_map (rust_chart_action frame) 15 (6,7)"
    using rust_chart_point_d4_action[OF frame, where x=6 and y=7] by simp
  have b: "map_prod int int (the (rust_chart_point frame (8,7))) =
      integer_square_map (rust_chart_action frame) 15 (8,7)"
    using rust_chart_point_d4_action[OF frame, where x=8 and y=7] by simp
  show ?thesis
    unfolding src_def
    by (simp only: rust_monge_scheduled_physical_cost[OF valid lane world tick]
        rust_literal_frame_weight_matches_life[OF frame tick] literal_life_weight_def a b move;
        simp add: faq_xy_def)
qed


text \<open>The source's literal loop does not merely select a board: it ORs
one observed bit into each of four packed receiver factors. The importer
checks the tick, receiver index, lane bound and shift before installing the
fold below. This link covers the actual masks for both ticks and both marks.\<close>

lemma monge_literal_or_fold_bit:
  fixes seed :: "64 word"
  shows "bit (foldl (OR) seed words) i =
    (bit seed i \<or> (\<exists>w \<in> set words. bit w i))"
  by (induction words arbitrary: seed) (auto simp: bit_or_iff)

theorem rust_monge_literal_factor_lane:
  assumes lane: "i < (if carry then 4 else 32)"
  shows "bit (rust_monge_literal_factor carry observed) i = observed i"
proof -
  have bound: "i < 64" using lane by (cases carry; auto)
  let ?piece = "\<lambda>k. if observed k then push_bit k (1::64 word) else 0"
  let ?lanes = "[0..<(if carry then 4 else 32)]"
  have bit_piece: "bit (?piece k) i \<longleftrightarrow> k = i \<and> observed i" for k
    using bound by (cases "observed k"; auto simp: bit_exp_iff)
  have member: "i \<in> set ?lanes" using lane by simp
  have present: "(\<exists>w \<in> set (map ?piece ?lanes). bit w i) \<longleftrightarrow> observed i"
    unfolding set_map image_iff using member bit_piece by blast
  have zero: "\<not> bit (0::64 word) i" by simp
  show ?thesis
    by (simp only: rust_monge_literal_factor_def monge_literal_or_fold_bit zero present simp_thms)
qed

theorem rust_monge_literal_factor_matches_schedule:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool"
  assumes valid: "rust_valid_chart frame seam marks"
    and lane: "i < (if carry then 4 else 32)"
    and tick: "t = 2 \<or> t = 4" and mark: "m < 2"
  defines "board \<equiv> \<lambda>j. rust_monge_literal_board carry frame (rust_faq_sample_words reader) j"
    and "src \<equiv> monge_input carry frame reader"
    and "markpos \<equiv> (if m = 0 then (6,7) else (8,7))"
  shows "bit (rust_monge_literal_factor carry
       (\<lambda>j. literal_ticks t (board j) (map_prod int int (rust_literal_transform frame markpos)))) i =
    bit (faq_scheduled_observation t m src) i"
proof -
  have first: "rust_monge_cost (faq_scheduled_observation t 0 src)
      (faq_scheduled_observation t 1 src) (1::8 word) 0 i =
    literal_marked_weight t frame (board i) (1::8 word) (0::8 word)"
    unfolding src_def board_def
    by (rule rust_monge_scheduled_equals_literal[OF valid lane tick])
  have second: "rust_monge_cost (faq_scheduled_observation t 0 src)
      (faq_scheduled_observation t 1 src) (0::8 word) 1 i =
    literal_marked_weight t frame (board i) (0::8 word) (1::8 word)"
    unfolding src_def board_def
    by (rule rust_monge_scheduled_equals_literal[OF valid lane tick])
  have literal: "bit (rust_monge_literal_factor carry
       (\<lambda>j. literal_ticks t (board j) (map_prod int int (rust_literal_transform frame markpos)))) i =
      literal_ticks t (board i) (map_prod int int (rust_literal_transform frame markpos))"
    by (rule rust_monge_literal_factor_lane[OF lane])
  show ?thesis using mark first second literal
    by (cases m; auto simp: markpos_def rust_monge_cost_def literal_marked_weight_def split: if_splits)
qed

theorem rust_monge_literal_pair_ties:
  fixes u v :: "8 word" and reader :: "nat \<times> nat \<Rightarrow> bool"
  assumes valid: "rust_valid_chart frame seam marks"
    and r: "r < 4" and c: "c < 4" and z: "z < 2"
  defines "cost \<equiv> rust_monge_cost (faq_scheduled_observation 4 0 (monge_input False frame reader))
        (faq_scheduled_observation 4 1 (monge_input False frame reader)) u v"
    and "physical \<equiv> \<lambda>i. literal_marked_weight 4 frame
        (rust_monge_literal_board False frame (rust_faq_sample_words reader) i) u v"
    and "k \<equiv> (r * 4 + c) * 2"
  shows "k + z \<in> rust_monge_witnesses cost \<longleftrightarrow>
    physical (k+z) = min (physical k) (physical (k+1))"
    and "(k \<in> rust_monge_witnesses cost \<and> k+1 \<in> rust_monge_witnesses cost)
      \<longleftrightarrow> physical k = physical (k+1)"
proof -
  have eq: "cost j = physical j" if "j < 32" for j
    unfolding cost_def physical_def
    by (rule rust_monge_scheduled_equals_literal[OF valid, where carry=False]; use that in simp_all)
  have b: "k < 32" "k+1 < 32" "k+z < 32" using r c z unfolding k_def by arith+
  have pair_rule: "k + n \<in> rust_monge_witnesses cost \<longleftrightarrow>
      cost (k+n) = min (cost k) (cost (k+1))" if "n < 2" for n
    using rust_monge_all_witness_bits[OF r c that, where cost=cost] by (simp add: k_def)
  show "k + z \<in> rust_monge_witnesses cost \<longleftrightarrow>
    physical (k+z) = min (physical k) (physical (k+1))"
    by (simp only: pair_rule[OF z] eq[OF b(1)] eq[OF b(2)] eq[OF b(3)])
  show "(k \<in> rust_monge_witnesses cost \<and> k+1 \<in> rust_monge_witnesses cost)
      \<longleftrightarrow> physical k = physical (k+1)"
    using pair_rule[of 0] pair_rule[of 1] eq[OF b(1)] eq[OF b(2)] by auto
qed


text \<open>One workload iteration. On refusal a saved physical chart or
a fresh sample feeds the exact summarizer. Its provenance is a separate
premise. Successful solver results are returned without sampling.\<close>

lemma rust_monge_public_routes:
  "rust_monge_public_choice True (Some value) chart sample literal exact = Some value"
  "rust_monge_public_choice requested None None None literal exact = None"
  "rust_monge_public_choice requested None (Some w) sample literal exact =
    Option.bind (literal w) exact"
  "rust_monge_public_choice False result None (Some w) literal exact =
    Option.bind (literal w) exact"
  by (simp_all add: rust_monge_public_choice_def)

text \<open>The chart starts empty on every request. A successful reply leaves
it untouched. A declined request samples the stable reader at most once,
and any failed callback terminates the replay. The list records the replies
of the actual repetitions, with no determinism assumption on the solver.\<close>

lemma rust_monge_replay_append:
  "rust_monge_replay requested sample literal exact (xs @ [reply]) =
   rust_monge_iteration requested sample literal exact
     (rust_monge_replay requested sample literal exact xs) reply"
  by (simp add: rust_monge_replay_def foldl_append)

theorem rust_monge_chart_provenance:
  assumes completed: "rust_monge_replay requested sample literal exact xs = Some (chart,previous)"
  shows "chart = (if list_all (\<lambda>r. requested \<and> r \<noteq> None) xs then None else sample)"
  using completed
proof (induction xs arbitrary: chart previous rule: rev_induct)
  case Nil
  then show ?case by (simp add: rust_monge_replay_def)
next
  case (snoc reply xs)
  obtain saved prior where prefix:
    "rust_monge_replay requested sample literal exact xs = Some (saved,prior)"
    using snoc.prems by (cases "rust_monge_replay requested sample literal exact xs";
      auto simp: rust_monge_replay_append rust_monge_iteration_def split: prod.splits)
  have chart_eq: "chart = (if requested \<and> reply \<noteq> None then saved else
      (case saved of None \<Rightarrow> sample | Some w \<Rightarrow> Some w))"
    using snoc.prems by (cases "rust_monge_public_choice requested reply saved sample literal exact";
      auto simp: rust_monge_replay_append rust_monge_iteration_def prefix)
  show ?case using chart_eq snoc.IH[OF prefix]
    by (cases sample; auto simp: list_all_iff split: if_splits option.splits)
qed

theorem rust_monge_replay_failure:
  assumes "rust_monge_replay requested sample literal exact xs = None"
  shows "rust_monge_replay requested sample literal exact (xs @ ys) = None"
proof -
  have "foldl (rust_monge_iteration requested sample literal exact) None ys = None"
    by (induction ys) (simp_all add: rust_monge_iteration_def)
  then show ?thesis using assms by (simp only: rust_monge_replay_def foldl_append)
qed

theorem rust_monge_replay_last:
  assumes completed: "rust_monge_replay requested sample literal exact xs = Some (chart,previous)"
  shows "map_option snd (rust_monge_replay requested sample literal exact (xs @ [reply])) =
    map_option Some (rust_monge_public_choice requested reply None sample literal exact)"
proof -
  have source: "(case chart of Some w \<Rightarrow> Some w | None \<Rightarrow> sample) = sample"
    using rust_monge_chart_provenance[OF completed] by (cases sample; auto split: if_splits)
  have projected: "map_option snd (map_option (\<lambda>v. (c, Some v)) r) = map_option Some r"
    for c r by (cases r) simp_all
  have same: "rust_monge_public_choice requested reply chart sample literal exact =
      rust_monge_public_choice requested reply None sample literal exact"
    by (simp only: rust_monge_public_choice_def source option.case)
  show ?thesis
    by (simp add: rust_monge_replay_append rust_monge_iteration_def completed projected same)
qed

theorem rust_monge_public_latent_fallback:
  fixes u v :: "8 word" and reader :: "nat \<times> nat \<Rightarrow> bool"
    and frame :: nat and physical :: "nat \<Rightarrow> nat"
    and cell :: "nat \<Rightarrow> nat \<Rightarrow> nat"
    and scan :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat"
  assumes rows: "rust_monge_valid_order rows" and cols: "rust_monge_valid_order cols"
  defines "physical \<equiv> \<lambda>i. literal_marked_weight 4 frame
        (rust_monge_literal_board False frame (rust_faq_sample_words reader) i) u v"
    and "cell \<equiv> rust_monge_cell physical ((!) rows) ((!) cols)"
    and "scan \<equiv> \<lambda>r lo hi. fst (rust_monge_scan cell r lo hi)"
  shows "rust_monge_public_choice requested None None (Some (rust_faq_sample_words reader))
      (\<lambda>words. Some (\<lambda>i. literal_marked_weight 4 frame
         (rust_monge_literal_board False frame words i) u v))
      (\<lambda>cost. rust_monge_exact False small (rust_monge_summary cost rows cols)) =
      Some (Min (physical ` {0..<32}), rust_monge_witnesses physical,
        map ((!) cols) (rust_monge_full scan), False)"
proof -
  have minimum: "rust_monge_row_cost cell (rust_monge_full scan) = Min (physical ` {0..<32})"
    using rust_monge_guarded_global_cost(2)[OF rows cols, where cost=physical]
    by (simp add: rust_monge_full_def cell_def scan_def)
  show ?thesis
    unfolding rust_monge_public_choice_def
    using rows cols minimum
    by (simp add: rust_monge_exact_def rust_monge_summary_def Let_def
        cell_def scan_def physical_def)
qed

theorem rust_monge_repeated_latent_fallback:
  fixes requested :: bool and small :: "bool \<Rightarrow> (nat \<times> nat set \<times> nat list \<times> bool) option" and u v :: "8 word" and reader :: "nat \<times> nat \<Rightarrow> bool"
    and frame :: nat and physical :: "nat \<Rightarrow> nat"
    and cell :: "nat \<Rightarrow> nat \<Rightarrow> nat"
    and scan :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat"
  assumes rows: "rust_monge_valid_order rows" and cols: "rust_monge_valid_order cols"
  defines "physical \<equiv> \<lambda>i. literal_marked_weight 4 frame
        (rust_monge_literal_board False frame (rust_faq_sample_words reader) i) u v"
    and "cell \<equiv> rust_monge_cell physical ((!) rows) ((!) cols)"
    and "scan \<equiv> \<lambda>r lo hi. fst (rust_monge_scan cell r lo hi)"
    and "run \<equiv> rust_monge_replay requested (Some (rust_faq_sample_words reader))
      (\<lambda>words. Some (\<lambda>i. literal_marked_weight 4 frame
         (rust_monge_literal_board False frame words i) u v))
      (\<lambda>cost. rust_monge_exact False small (rust_monge_summary cost rows cols))"
  assumes prefix: "run xs = Some (chart,previous)"
  shows "map_option snd (run (xs @ [None])) =
      Some (Some (Min (physical ` {0..<32}), rust_monge_witnesses physical,
        map ((!) cols) (rust_monge_full scan), False))"
  using rust_monge_replay_last[OF prefix[unfolded run_def], where reply=None]
        rust_monge_public_latent_fallback[OF rows cols, where requested=requested and reader=reader
          and frame=frame and u=u and v=v and small=small]
  by (simp only: run_def scan_def cell_def physical_def option.map)

theorem rust_monge_public_carry_fallback:
  "rust_monge_public_choice requested None (Some w) sample literal
      (\<lambda>cost. rust_monge_exact True (rust_monge_carry_summary cost) full) =
    Option.bind (literal w) (\<lambda>cost.
      Some (Min (cost ` {0..<4}), {i. i < 4 \<and> cost i = Min (cost ` {0..<4})}))"
  by (cases "literal w"; simp add: rust_monge_public_routes rust_monge_exact_def
       rust_monge_carry_summary_def Let_def)

text \<open>Both routes use the same immutable sample. A refused observation
or a failed curvature check preserves all labelled minima.\<close>

theorem rust_monge_carry_dispatch_physical:
  fixes u v :: "8 word" and reader :: "nat \<times> nat \<Rightarrow> bool"
    and scheduled physical :: "nat \<Rightarrow> nat"
  assumes valid: "rust_valid_chart frame seam marks"
  defines "scheduled \<equiv> rust_monge_cost
      (faq_scheduled_observation 4 0 (monge_input True frame reader))
      (faq_scheduled_observation 4 1 (monge_input True frame reader)) u v"
    and "physical \<equiv> \<lambda>i. literal_marked_weight 4 frame
      (rust_monge_literal_board True frame (rust_faq_sample_words reader) i) u v"
  shows "rust_monge_public_choice requested
      (rust_monge_caller True [0,1,2,3] [0,1,2,3]
        (if observed then Some scheduled else None) rust_monge_carry_summary)
      (if cached then Some (rust_faq_sample_words reader) else None)
      (Some (rust_faq_sample_words reader))
      (\<lambda>words. Some (\<lambda>i. literal_marked_weight 4 frame
         (rust_monge_literal_board True frame words i) u v))
      (\<lambda>cost. rust_monge_exact True (rust_monge_carry_summary cost) full) =
      Some (Min (physical ` {0..<4}), {i. i < 4 \<and> physical i = Min (physical ` {0..<4})})"
proof -
  have eq: "scheduled j = physical j" if "j < 4" for j
    unfolding scheduled_def physical_def
    by (rule rust_monge_scheduled_equals_literal[OF valid, where carry=True]; use that in simp_all)
  have costs: "scheduled ` {0..<4} = physical ` {0..<4}"
    by (rule image_cong; simp add: eq)
  have winners: "{i. i < 4 \<and> scheduled i = m} = {i. i < 4 \<and> physical i = m}" for m
    by (rule set_eqI; auto simp: eq)
  have order: "rust_monge_valid_order [0,1,2,3]" by (simp add: rust_monge_valid_order_invariant)
  have success: "rust_monge_attempt True (rust_monge_carry_summary scheduled) =
      Some (Min (physical ` {0..<4}), {i. i < 4 \<and> physical i = Min (physical ` {0..<4})})"
    by (simp only: rust_monge_carry_fallback_complete(1) costs winners)
  show ?thesis
    by (cases requested; cases observed; cases cached;
        simp add: rust_monge_public_choice_def rust_monge_caller_def order success
          rust_monge_exact_def Let_def; simp add: rust_monge_carry_summary_def Let_def physical_def)
qed

end
