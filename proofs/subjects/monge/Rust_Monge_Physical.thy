theory Rust_Monge_Physical
  imports Rust_Faq_Schedule Rust_D4_Math
begin

unbundle bit_operations_syntax

lemma rust_monge_order_loop_invariant:
  "rust_monge_order_loop order used \<longleftrightarrow>
   distinct order \<and> set order \<inter> used = {} \<and> set order \<subseteq> {0..<4}"
  by (induction order arbitrary: used) auto

theorem rust_monge_valid_order_invariant:
  "rust_monge_valid_order order \<longleftrightarrow>
   length order = 4 \<and> distinct order \<and> set order \<subseteq> {0..<4}"
  by (simp add: rust_monge_valid_order_def rust_monge_order_loop_invariant)

lemma rust_monge_valid_order_coverage:
  assumes "rust_monge_valid_order order"
  shows "set order = {0..<4}"
    and "i < 4 \<Longrightarrow> order ! i < 4"
    and "i < 4 \<Longrightarrow> \<exists>j<4. order ! j = i"
proof -
  have length: "length order = 4" and distinct: "distinct order"
    and subset: "set order \<subseteq> {0..<4}"
    using assms by (auto simp: rust_monge_valid_order_invariant)
  have set: "set order = {0..<4}"
    by (rule card_subset_eq) (use subset length distinct in \<open>auto simp: distinct_card\<close>)
  show "set order = {0..<4}" by (rule set)
  show "order ! i < 4" if "i < 4" for i
    using nth_mem[of i order] that length set by auto
  show "\<exists>j<4. order ! j = i" if "i < 4" for i
    using that set length by (auto simp: in_set_conv_nth)
qed

definition monge_inlet :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "monge_inlet carry i p =
    (if carry then [True, False, bit i 1, bit i 0, False, True] ! p
     else [bit i 3, bit i 1, bit i 4, bit i 2, False, False] ! p)"

lemma rust_monge_inlet_certificate:
  "list_all (\<lambda>c. length (rust_monge_ports c) = 6 \<and>
    list_all (\<lambda>i. list_all (\<lambda>p. bit (rust_monge_ports c ! p) i = monge_inlet c i p)
      [0..<6]) [0..<(if c then 4 else 32)]) [False,True] \<and>
   rust_monge_latent True = None \<and> rust_monge_latent False = Some ((6,6),2863311530) \<and>
   list_all (\<lambda>i. bit (2863311530 :: 64 word) i = bit i 0) [0..<32]"
  by eval

definition monge_input where
  "monge_input carry frame reader j =
    the (rust_faq_init_value frame j (rust_monge_ports carry) (rust_monge_latent carry) reader)"

definition monge_world where
  "monge_world carry frame reader i j =
    (case faq_expected_port (j mod 16) (j div 16) of
      Some p \<Rightarrow> monge_inlet carry i p
    | None \<Rightarrow> if \<not>carry \<and> (j mod 16,j div 16) = (6,6) then bit i 0
       else reader (the (rust_chart_point frame (j mod 16,j div 16))))"

lemma rust_monge_physical_input:
  assumes valid: "rust_valid_chart frame seam marks"
    and lane: "i < (if carry then 4 else 32)"
    and mem: "j \<in> set (rust_faq_required ! 0)"
  shows "bit (monge_input carry frame reader j) i = monge_world carry frame reader i j"
proof -
  have bounds: "j < 256" "j div 16 \<le> 15" "j mod 16 \<le> 15"
    using faq_init_bounds mem by (auto simp: list_all_iff)
  have frame: "frame < 8" by (rule rust_valid_chart_frame_bound[OF valid])
  obtain physical where pos: "rust_chart_point frame (j mod 16,j div 16) = Some physical"
    using bounds frame by (auto simp: rust_chart_point_def)
  have size: "length (rust_monge_ports carry) = 6"
    by (simp add: rust_monge_ports_def)
  show ?thesis
  proof (cases "faq_expected_port (j mod 16) (j div 16)")
    case None
    have low: "i < 64" using lane by (auto split: if_splits)
    have latent: "bit (2863311530 :: 64 word) i = bit i 0"
      using rust_monge_inlet_certificate lane by (auto simp: list_all_iff split: if_splits)
    show ?thesis
      unfolding monge_input_def monge_world_def rust_faq_init_value_def
      using bounds size None pos low latent faq_initial_lookup[OF mem]
      by (cases carry; auto simp: rust_monge_latent_def bit_not_iff split: if_splits)
  next
    case (Some p)
    have eq: "bit (rust_monge_ports carry ! p) i = monge_inlet carry i p"
      using rust_monge_inlet_certificate faq_expected_port_bound[OF Some] lane
      by (cases carry; auto simp: list_all_iff)
    show ?thesis unfolding monge_input_def monge_world_def
      by (simp add: rust_faq_initial_port_value[OF bounds(1) size mem Some] Some eq)
  qed
qed

theorem rust_monge_physical_cost:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool" and u v :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks"
    and lane: "i < (if carry then 4 else 32)"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = monge_world carry frame reader i j"
    and time: "tick = 2 \<or> tick = 4"
  defines "src \<equiv> monge_input carry frame reader"
  shows "rust_monge_cost (faq_packed tick src 118) (faq_packed tick src 120) u v i =
    (if synchronous_ticks tick world (faq_xy 118) then unat u else 0) +
    (if synchronous_ticks tick world (faq_xy 120) then unat v else 0)"
proof -
  have low: "i < 64" using lane by (auto split: if_splits)
  have init: "bit (src j) i = world (faq_xy j)" if "j \<in> set (rust_faq_required ! 0)" for j
    unfolding src_def by (simp only: rust_monge_physical_input[OF valid lane that] world[OF that])
  have t: "tick < 5" using time by auto
  have marks: "118 \<in> set (rust_faq_required ! tick)" "120 \<in> set (rust_faq_required ! tick)"
    using time faq_marked_source_membership by auto
  show ?thesis by (simp only: rust_monge_cost_def rust_faq_contracted_lane[where src=src and world=world, OF low init t marks(1)]
      rust_faq_contracted_lane[where src=src and world=world, OF low init t marks(2)])
qed

theorem rust_monge_carry_fallback_complete:
  fixes cost :: "nat \<Rightarrow> nat"
  defines "m \<equiv> Min (cost ` {0..<4})"
  shows "rust_monge_attempt True (rust_monge_carry_summary cost) =
    Some (m, {i. i < 4 \<and> cost i = m})"
    and "rust_monge_carry_summary cost True = None \<longleftrightarrow>
      cost 0 + cost 3 > cost 1 + cost 2"
proof -
  show "rust_monge_attempt True (rust_monge_carry_summary cost) =
    Some (m, {i. i < 4 \<and> cost i = m})"
    by (cases "rust_monge_minor cost > 0"; simp add: rust_monge_carry_summary_def rust_monge_attempt_def m_def Let_def)
  have curvature: "rust_monge_minor cost > 0 \<longleftrightarrow> cost 0 + cost 3 > cost 1 + cost 2"
    unfolding rust_monge_minor_def by linarith
  show "rust_monge_carry_summary cost True = None \<longleftrightarrow> cost 0 + cost 3 > cost 1 + cost 2"
    by (simp add: rust_monge_carry_summary_def curvature Let_def)
qed

theorem rust_monge_guard_after_elimination:
  fixes cost rows cols :: "nat \<Rightarrow> nat"
    and cell :: "nat \<Rightarrow> nat \<Rightarrow> nat"
    and scan :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat"
    and w :: "nat \<Rightarrow> nat"
  defines "cell \<equiv> rust_monge_cell cost rows cols"
    and "scan \<equiv> \<lambda>r lo hi. fst (rust_monge_scan cell r lo hi)"
    and "w \<equiv> \<lambda>r. scan r 0 3"
  shows "rust_monge_attempt False
      (\<lambda>g. if g then (if rust_monge_certify cell then Some (rust_monge_schedule scan) else None)
       else Some (rust_monge_full scan)) = Some [w 0,w 1,w 2,w 3]"
    and "\<And>r c. c < 4 \<Longrightarrow> cell r (w r) \<le> cell r c"
    and "\<And>r c. cell r c =
      min (cost ((rows r * 4 + cols c) * 2)) (cost ((rows r * 4 + cols c) * 2+1))"
proof -
  show "rust_monge_attempt False
      (\<lambda>g. if g then (if rust_monge_certify cell then Some (rust_monge_schedule scan) else None)
       else Some (rust_monge_full scan)) = Some [w 0,w 1,w 2,w 3]"
    unfolding w_def scan_def by (rule rust_monge_guarded_rows)
  show "cell r (w r) \<le> cell r c" if "c < 4" for r c
    using rust_monge_scan_leftmost[where low_col=0 and high_col=3 and cost=cell and row=r and other=c]
      that by (simp add: w_def scan_def)
  show "cell r c = min (cost ((rows r * 4 + cols c) * 2)) (cost ((rows r * 4 + cols c) * 2+1))" for r c
    by (simp add: cell_def rust_monge_cell_def rust_monge_eliminate_def Let_def)
qed

lemma rust_monge_all_lane_coordinates:
  fixes n :: nat
  assumes "n < 32"
  shows "n div 2 div 4 < 4" "n div 2 mod 4 < 4" "n mod 2 < 2"
    "((n div 2 div 4 * 4 + n div 2 mod 4) * 2 + n mod 2) = n"
proof -
  show "n div 2 div 4 < 4" using assms by (simp add: div_less_iff_less_mult)
  show "n div 2 mod 4 < 4" by simp
  show "n mod 2 < 2" by simp
  show "(n div 2 div 4 * 4 + n div 2 mod 4) * 2 + n mod 2 = n"
    by (simp only: div_mult_mod_eq)
qed

theorem rust_monge_selected_rows_global:
  fixes cost :: "nat \<Rightarrow> nat"
    and cell :: "nat \<Rightarrow> nat \<Rightarrow> nat"
    and w :: "nat \<Rightarrow> nat" and selected :: "nat list" and m :: nat
  assumes rows: "rust_monge_valid_order rows" and cols: "rust_monge_valid_order cols"
  defines "cell \<equiv> rust_monge_cell cost ((!) rows) ((!) cols)"
    and "w \<equiv> \<lambda>r. fst (rust_monge_scan cell r 0 3)"
    and "selected \<equiv> [w 0,w 1,w 2,w 3]"
    and "m \<equiv> Min (cost ` {0..<32})"
  shows "rust_monge_row_cost cell selected = m"
proof -
  have rb: "rows ! r < 4" if "r < 4" for r
    using rust_monge_valid_order_coverage(2)[OF rows that] .
  have cb: "cols ! c < 4" if "c < 4" for c
    using rust_monge_valid_order_coverage(2)[OF cols that] .
  have w: "w r < 4 \<and> cell r (w r) \<le> cell r c" if "c < 4" for r c
    using rust_monge_scan_leftmost[where low_col=0 and high_col=3 and cost=cell and row=r and other=c]
      that by (simp add: w_def)
  have lower: "m \<le> cost i" if "i < 32" for i
    unfolding m_def by (rule Min_le) (use that in auto)
  have cell_lower: "m \<le> cell r c" if "r < 4" "c < 4" for r c
  proof -
    have "(rows ! r * 4 + cols ! c) * 2 < 32"
      "(rows ! r * 4 + cols ! c) * 2 + 1 < 32"
      using rb[OF that(1)] cb[OF that(2)] by arith+
    then show ?thesis using lower unfolding cell_def rust_monge_cell_def rust_monge_eliminate_def
      by (auto simp: Let_def)
  qed
  have selected_nth: "selected ! r = w r" if "r < 4" for r
  proof -
    have "r = 0 \<or> r = 1 \<or> r = 2 \<or> r = 3" using that by arith
    then show ?thesis by (auto simp: selected_def)
  qed
  have left: "m \<le> rust_monge_row_cost cell selected"
    unfolding rust_monge_row_cost_def
    using cell_lower w selected_nth by auto
  have right_bound: "rust_monge_row_cost cell selected \<le> cost ((a*4+b)*2+z)"
    if a: "a < 4" and b: "b < 4" and z: "z < 2" for a b z
  proof -
    obtain r where r: "r < 4" "rows ! r = a"
      using rust_monge_valid_order_coverage(3)[OF rows a] by blast
    obtain c where c: "c < 4" "cols ! c = b"
      using rust_monge_valid_order_coverage(3)[OF cols b] by blast
    have best: "rust_monge_row_cost cell selected \<le> cell r (w r)"
      unfolding rust_monge_row_cost_def by (rule Min_le) (use r selected_nth in auto)
    have "cell r c \<le> cost ((a*4+b)*2+z)"
      using z c r unfolding cell_def rust_monge_cell_def rust_monge_eliminate_def
      by (cases z; auto simp: Let_def min_def; arith)
    then show ?thesis using best w[OF c(1), where r=r] by linarith
  qed
  have bound: "rust_monge_row_cost cell selected \<le> cost n" if "n < 32" for n
  proof -
    note lanes = rust_monge_all_lane_coordinates[OF that]
    show ?thesis using right_bound[OF lanes(1) lanes(2) lanes(3)]
      by (simp only: lanes(4))
  qed
  have "rust_monge_row_cost cell selected \<le> m"
    unfolding m_def using bound by auto
  then show ?thesis using left by linarith
qed

theorem rust_monge_guarded_global_cost:
  fixes cost :: "nat \<Rightarrow> nat"
    and cell :: "nat \<Rightarrow> nat \<Rightarrow> nat"
    and scan :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat"
    and w :: "nat \<Rightarrow> nat" and selected :: "nat list"
  assumes rows: "rust_monge_valid_order rows" and cols: "rust_monge_valid_order cols"
  defines "cell \<equiv> rust_monge_cell cost ((!) rows) ((!) cols)"
    and "scan \<equiv> \<lambda>r lo hi. fst (rust_monge_scan cell r lo hi)"
    and "w \<equiv> \<lambda>r. scan r 0 3"
    and "selected \<equiv> [w 0,w 1,w 2,w 3]"
  shows "rust_monge_attempt False
      (\<lambda>g. if g then (if rust_monge_certify cell then Some (rust_monge_schedule scan) else None)
       else Some (rust_monge_full scan)) = Some selected"
    and "rust_monge_row_cost cell selected = Min (cost ` {0..<32})"
proof -
  show "rust_monge_attempt False
      (\<lambda>g. if g then (if rust_monge_certify cell then Some (rust_monge_schedule scan) else None)
       else Some (rust_monge_full scan)) = Some selected"
    unfolding selected_def w_def scan_def by (rule rust_monge_guarded_rows)
  show "rust_monge_row_cost cell selected = Min (cost ` {0..<32})"
    using rust_monge_selected_rows_global[OF rows cols, where cost=cost]
    by (simp add: cell_def selected_def w_def scan_def)
qed

lemma rust_monge_caller_rejects:
  "\<not> rust_monge_valid_order rows \<or> \<not> rust_monge_valid_order cols \<Longrightarrow>
    rust_monge_caller carry rows cols observation summarize = None"
  "carry \<Longrightarrow> rows \<noteq> [0,1,2,3] \<or> cols \<noteq> [0,1,2,3] \<Longrightarrow>
    rust_monge_caller carry rows cols observation summarize = None"
  "observation = None \<Longrightarrow>
    rust_monge_caller carry rows cols observation summarize = None"
  by (auto simp: rust_monge_caller_def)

theorem rust_monge_caller_guarded_global:
  fixes cost :: "nat \<Rightarrow> nat"
    and cell :: "nat \<Rightarrow> nat \<Rightarrow> nat"
    and scan :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat"
    and w :: "nat \<Rightarrow> nat" and selected :: "nat list"
  assumes rows: "rust_monge_valid_order rows" and cols: "rust_monge_valid_order cols"
    and observed: "observation = Some values"
  defines "cell \<equiv> rust_monge_cell cost ((!) rows) ((!) cols)"
    and "scan \<equiv> \<lambda>r lo hi. fst (rust_monge_scan cell r lo hi)"
    and "w \<equiv> \<lambda>r. scan r 0 3"
    and "selected \<equiv> [w 0,w 1,w 2,w 3]"
  shows "rust_monge_caller False rows cols observation
     (\<lambda>_. \<lambda>g. if g then (if rust_monge_certify cell then Some (rust_monge_schedule scan) else None)
       else Some (rust_monge_full scan)) = Some selected"
    and "rust_monge_row_cost cell selected = Min (cost ` {0..<32})"
  unfolding rust_monge_caller_def observed cell_def scan_def w_def selected_def
  using rust_monge_guarded_global_cost[OF rows cols, where cost=cost]
  by (simp_all only: rows cols option.case if_True if_False not_True_eq_False
     simp_thms)

(* The implementation records the best completions for every cell.  A global
   witness is obtained by retaining just those whose cost is the global minimum;
   this retains both completions when they tie. *)
theorem rust_monge_global_witness_filter:
  fixes cost :: "nat \<Rightarrow> nat"
  assumes r: "r < 4" and c: "c < 4" and z: "z < 2"
  defines "k \<equiv> (r * 4 + c) * 2"
    and "m \<equiv> Min (cost ` {0..<32})"
  shows "(k + z \<in> rust_monge_witnesses cost \<and> cost (k + z) = m)
       \<longleftrightarrow> cost (k + z) = m"
proof -
  have k0: "k < 32" and k1: "k + 1 < 32"
    using r c unfolding k_def by arith+
  have lower0: "m \<le> cost k"
    unfolding m_def by (rule Min_le) (use k0 in auto)
  have lower1: "m \<le> cost (k + 1)"
    unfolding m_def by (rule Min_le) (use k1 in auto)
  have cases: "z = 0 \<or> z = 1" using z by arith
  have witness: "cost (k + z) = m \<Longrightarrow> k + z \<in> rust_monge_witnesses cost"
    using rust_monge_all_witness_bits[OF r c z, folded k_def] lower0 lower1 cases
    by (auto simp: min_def)
  show ?thesis using witness by blast
qed

theorem rust_monge_physical_global_witness:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool" and u v :: "8 word"
    and src :: "nat \<Rightarrow> 64 word" and cost :: "nat \<Rightarrow> nat" and m :: nat
  assumes valid: "rust_valid_chart frame seam marks"
    and r: "r < 4" and c: "c < 4" and z: "z < 2"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = monge_world False frame reader ((r * 4 + c) * 2 + z) j"
    and time: "tick = 2 \<or> tick = 4"
  defines "src \<equiv> monge_input False frame reader"
    and "cost \<equiv> rust_monge_cost (faq_packed tick src 118) (faq_packed tick src 120) u v"
    and "m \<equiv> Min (cost ` {0..<32})"
  shows "(((r * 4 + c) * 2 + z \<in> rust_monge_witnesses cost \<and>
       cost ((r * 4 + c) * 2 + z) = m) \<longleftrightarrow>
      (if synchronous_ticks tick world (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks tick world (faq_xy 120) then unat v else 0) = m)"
proof -
  have lane: "(r * 4 + c) * 2 + z < (if False then 4 else 32)"
    using r c z by arith
  have physical: "cost ((r * 4 + c) * 2 + z) =
      (if synchronous_ticks tick world (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks tick world (faq_xy 120) then unat v else 0)"
    unfolding cost_def src_def
    by (rule rust_monge_physical_cost[OF valid lane world time])
  show ?thesis
    using rust_monge_global_witness_filter[OF r c z, where cost=cost] physical
    unfolding m_def by simp
qed


text \<open>All supplied observations here are in the original physical lane order.
The optional minimum search changes neither the exact branch's factors nor
the ordering of tied completions.\<close>

theorem rust_monge_direct_exact:
  "rust_monge_direct carry (if carry then small else full) = rust_monge_exact carry small full"
  by (cases carry; simp add: rust_monge_direct_def rust_monge_exact_def split: option.splits)

theorem rust_monge_failed_guard_exact:
  assumes "if carry then small True = None else full True = None"
  shows "rust_monge_attempt carry (if carry then small else full) = rust_monge_exact carry small full"
  using assms by (cases carry; simp add: rust_monge_attempt_def rust_monge_exact_def)

theorem rust_monge_scheduled_physical_cost:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool" and u v :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks"
    and lane: "i < (if carry then 4 else 32)"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = monge_world carry frame reader i j"
    and time: "tick = 2 \<or> tick = 4"
  defines "src \<equiv> monge_input carry frame reader"
  shows "rust_monge_cost (faq_scheduled_observation tick 0 src)
       (faq_scheduled_observation tick 1 src) u v i =
    (if synchronous_ticks tick world (faq_xy 118) then unat u else 0) +
    (if synchronous_ticks tick world (faq_xy 120) then unat v else 0)"
proof -
  have bound: "tick < 5" using time by auto
  have marks: "118 \<in> set (rust_faq_required ! tick)" "120 \<in> set (rust_faq_required ! tick)"
    using time faq_marked_source_membership by auto
  have reads: "faq_scheduled_observation tick 0 src = faq_packed tick src 118"
      "faq_scheduled_observation tick 1 src = faq_packed tick src 120"
    using time rust_faq_sequential_arrays_match_packed[OF bound marks(1), where src=src]
      rust_faq_sequential_arrays_match_packed[OF bound marks(2), where src=src]
    by (auto simp: rust_faq_selected_observation_addresses)
  show ?thesis
    apply (subst reads(1), subst reads(2))
    by (unfold src_def, rule rust_monge_physical_cost[OF valid lane world time])
qed

text \<open>The carry sector uses the no-latent schedule. The ordinary
32-lane sector uses the separate latent-position preflight below.\<close>

theorem rust_monge_carry_scheduled_caller:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool" and u v :: "8 word"
    and src :: "nat \<Rightarrow> 64 word" and cost :: "nat \<Rightarrow> nat" and m :: nat
  assumes valid: "rust_valid_chart frame seam marks"
    and budget: "rust_faq_required_budget \<le> budget"
    and world: "\<And>i j. i < 4 \<Longrightarrow> j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      worlds i (faq_xy j) = monge_world True frame reader i j"
  defines "src \<equiv> monge_input True frame reader"
    and "cost \<equiv> \<lambda>i. rust_monge_cost (faq_scheduled_observation 4 0 src)
      (faq_scheduled_observation 4 1 src) u v i"
    and "m \<equiv> Min (cost ` {0..<4})"
  shows "rust_monge_caller True [0,1,2,3] [0,1,2,3]
      (rust_faq_guarded_schedule (rust_valid_chart frame seam marks) budget cost)
      rust_monge_carry_summary = Some (m, {i. i < 4 \<and> cost i = m})"
    and "\<And>i. i < 4 \<Longrightarrow> cost i =
      (if synchronous_ticks 4 (worlds i) (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks 4 (worlds i) (faq_xy 120) then unat v else 0)"
proof -
  have observed: "rust_faq_guarded_schedule (rust_valid_chart frame seam marks) budget cost = Some cost"
    using valid budget by (simp add: rust_faq_guarded_schedule_def rust_faq_preflight_def)
  have order: "rust_monge_valid_order [0,1,2,3]"
    by (simp add: rust_monge_valid_order_invariant)
  show "rust_monge_caller True [0,1,2,3] [0,1,2,3]
      (rust_faq_guarded_schedule (rust_valid_chart frame seam marks) budget cost)
      rust_monge_carry_summary = Some (m, {i. i < 4 \<and> cost i = m})"
    using rust_monge_carry_fallback_complete(1)[where cost=cost] observed order
    by (simp add: rust_monge_caller_def m_def)
  show "cost i =
      (if synchronous_ticks 4 (worlds i) (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks 4 (worlds i) (faq_xy 120) then unat v else 0)" if "i < 4" for i
    using rust_monge_scheduled_physical_cost[OF valid, where carry=True and i=i and world="worlds i"
        and tick=4 and u=u and v=v] that world
    by (simp add: src_def cost_def)
qed


theorem rust_monge_ordinary_scheduled_caller:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool" and u v :: "8 word"
    and src :: "nat \<Rightarrow> 64 word" and cost :: "nat \<Rightarrow> nat"
    and cell :: "nat \<Rightarrow> nat \<Rightarrow> nat"
    and scan :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat"
    and w :: "nat \<Rightarrow> nat" and selected :: "nat list"
  assumes valid: "rust_valid_chart frame seam marks"
    and budget: "rust_faq_required_budget \<le> budget"
    and rows: "rust_monge_valid_order rows" and cols: "rust_monge_valid_order cols"
    and world: "\<And>i j. i < 32 \<Longrightarrow> j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      worlds i (faq_xy j) = monge_world False frame reader i j"
  defines "src \<equiv> monge_input False frame reader"
    and "cost \<equiv> \<lambda>i. rust_monge_cost (faq_scheduled_observation 4 0 src)
      (faq_scheduled_observation 4 1 src) u v i"
    and "cell \<equiv> rust_monge_cell cost ((!) rows) ((!) cols)"
    and "scan \<equiv> \<lambda>r lo hi. fst (rust_monge_scan cell r lo hi)"
    and "w \<equiv> \<lambda>r. scan r 0 3"
    and "selected \<equiv> [w 0,w 1,w 2,w 3]"
  shows "rust_monge_caller False rows cols
      (rust_faq_latent_schedule (rust_valid_chart frame seam marks) budget (6,6) cost)
      (\<lambda>_. \<lambda>g. if g then (if rust_monge_certify cell then Some (rust_monge_schedule scan) else None)
         else Some (rust_monge_full scan)) = Some selected"
    and "rust_monge_row_cost cell selected = Min (cost ` {0..<32})"
    and "\<And>i. i < 32 \<Longrightarrow> cost i =
      (if synchronous_ticks 4 (worlds i) (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks 4 (worlds i) (faq_xy 120) then unat v else 0)"
    and "\<And>r c z. r < 4 \<Longrightarrow> c < 4 \<Longrightarrow> z < 2 \<Longrightarrow>
      (((r*4+c)*2+z \<in> rust_monge_witnesses cost \<and>
          cost ((r*4+c)*2+z) = Min (cost ` {0..<32})) \<longleftrightarrow>
       (if synchronous_ticks 4 (worlds ((r*4+c)*2+z)) (faq_xy 118) then unat u else 0) +
       (if synchronous_ticks 4 (worlds ((r*4+c)*2+z)) (faq_xy 120) then unat v else 0) =
         Min (cost ` {0..<32}))"
proof -
  have observed: "rust_faq_latent_schedule (rust_valid_chart frame seam marks) budget (6,6) cost = Some cost"
    by (rule rust_faq_monge_latent_schedule(1)[OF valid budget])
  show "rust_monge_caller False rows cols
      (rust_faq_latent_schedule (rust_valid_chart frame seam marks) budget (6,6) cost)
      (\<lambda>_. \<lambda>g. if g then (if rust_monge_certify cell then Some (rust_monge_schedule scan) else None)
         else Some (rust_monge_full scan)) = Some selected"
    unfolding selected_def w_def scan_def cell_def
    by (rule rust_monge_caller_guarded_global(1)[OF rows cols observed, where cost=cost])
  show "rust_monge_row_cost cell selected = Min (cost ` {0..<32})"
    unfolding selected_def w_def scan_def cell_def
    by (rule rust_monge_caller_guarded_global(2)[OF rows cols observed, where cost=cost])
  have physical: "cost i =
      (if synchronous_ticks 4 (worlds i) (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks 4 (worlds i) (faq_xy 120) then unat v else 0)" if "i < 32" for i
    using rust_monge_scheduled_physical_cost[OF valid, where carry=False and i=i and world="worlds i"
        and tick=4 and u=u and v=v] that world
    by (simp add: src_def cost_def)
  show "cost i =
      (if synchronous_ticks 4 (worlds i) (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks 4 (worlds i) (faq_xy 120) then unat v else 0)" if "i < 32" for i
    by (rule physical[OF that])
  show "(((r*4+c)*2+z \<in> rust_monge_witnesses cost \<and>
          cost ((r*4+c)*2+z) = Min (cost ` {0..<32})) \<longleftrightarrow>
       (if synchronous_ticks 4 (worlds ((r*4+c)*2+z)) (faq_xy 118) then unat u else 0) +
       (if synchronous_ticks 4 (worlds ((r*4+c)*2+z)) (faq_xy 120) then unat v else 0) =
         Min (cost ` {0..<32}))" if r: "r < 4" and c: "c < 4" and z: "z < 2" for r c z
  proof -
    have lane: "(r*4+c)*2+z < 32" using r c z by arith
    show ?thesis using rust_monge_global_witness_filter[OF r c z, where cost=cost]
        physical[OF lane] by simp
  qed
qed


text \<open>The Rust result's witness set retains both locally cheapest latent
completions for every physical inlet pair. Filtering that set by the returned
minimum yields all global minimizers, including ties. The row labels in the
result are transported back through the supplied column order.\<close>

theorem rust_monge_summary_attempt_exact:
  fixes cost :: "nat \<Rightarrow> nat"
    and cell :: "nat \<Rightarrow> nat \<Rightarrow> nat"
    and scan :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat"
    and w :: "nat \<Rightarrow> nat" and selected :: "nat list"
  assumes rows: "rust_monge_valid_order rows" and cols: "rust_monge_valid_order cols"
  defines "cell \<equiv> rust_monge_cell cost ((!) rows) ((!) cols)"
    and "scan \<equiv> \<lambda>r lo hi. fst (rust_monge_scan cell r lo hi)"
    and "w \<equiv> \<lambda>r. scan r 0 3"
    and "selected \<equiv> [w 0,w 1,w 2,w 3]"
  shows "rust_monge_attempt False (rust_monge_summary cost rows cols) =
    Some (Min (cost ` {0..<32}), rust_monge_witnesses cost,
          map ((!) cols) selected, rust_monge_certify cell)"
proof -
  have full: "rust_monge_full scan = selected"
    by (simp add: rust_monge_full_def selected_def w_def)
  have fast: "rust_monge_schedule scan = selected" if "rust_monge_certify cell"
    using rust_monge_certified_matches_full_scan[OF that] by (simp add: scan_def w_def selected_def)
  have minimum: "rust_monge_row_cost cell selected = Min (cost ` {0..<32})"
    using rust_monge_guarded_global_cost(2)[OF rows cols, where cost=cost]
    by (simp add: cell_def scan_def w_def selected_def)
  show ?thesis using rows cols full fast minimum
    by (cases "rust_monge_certify cell"; simp add: rust_monge_attempt_def rust_monge_summary_def
        cell_def scan_def Let_def)
qed

theorem rust_monge_physical_summary_caller:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool" and u v :: "8 word"
    and src :: "nat \<Rightarrow> 64 word" and cost :: "nat \<Rightarrow> nat"
    and cell :: "nat \<Rightarrow> nat \<Rightarrow> nat"
    and scan :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat"
    and w :: "nat \<Rightarrow> nat" and selected :: "nat list"
  assumes valid: "rust_valid_chart frame seam marks"
    and budget: "rust_faq_required_budget \<le> budget"
    and rows: "rust_monge_valid_order rows" and cols: "rust_monge_valid_order cols"
    and world: "\<And>i j. i < 32 \<Longrightarrow> j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      worlds i (faq_xy j) = monge_world False frame reader i j"
  defines "src \<equiv> monge_input False frame reader"
    and "cost \<equiv> \<lambda>i. rust_monge_cost (faq_scheduled_observation 4 0 src)
      (faq_scheduled_observation 4 1 src) u v i"
    and "cell \<equiv> rust_monge_cell cost ((!) rows) ((!) cols)"
    and "scan \<equiv> \<lambda>r lo hi. fst (rust_monge_scan cell r lo hi)"
    and "w \<equiv> \<lambda>r. scan r 0 3"
    and "selected \<equiv> [w 0,w 1,w 2,w 3]"
  shows "rust_monge_caller False rows cols
       (rust_faq_latent_schedule (rust_valid_chart frame seam marks) budget (6,6) cost)
       (\<lambda>values. rust_monge_summary values rows cols) =
    Some (Min (cost ` {0..<32}), rust_monge_witnesses cost,
          map ((!) cols) selected, rust_monge_certify cell)"
    and "\<And>r c z. r < 4 \<Longrightarrow> c < 4 \<Longrightarrow> z < 2 \<Longrightarrow>
      (((r*4+c)*2+z \<in> rust_monge_witnesses cost \<and>
          cost ((r*4+c)*2+z) = Min (cost ` {0..<32})) \<longleftrightarrow>
       (if synchronous_ticks 4 (worlds ((r*4+c)*2+z)) (faq_xy 118) then unat u else 0) +
       (if synchronous_ticks 4 (worlds ((r*4+c)*2+z)) (faq_xy 120) then unat v else 0) =
         Min (cost ` {0..<32}))"
proof -
  have observed: "rust_faq_latent_schedule (rust_valid_chart frame seam marks) budget (6,6) cost = Some cost"
    by (rule rust_faq_monge_latent_schedule(1)[OF valid budget])
  show "rust_monge_caller False rows cols
       (rust_faq_latent_schedule (rust_valid_chart frame seam marks) budget (6,6) cost)
       (\<lambda>values. rust_monge_summary values rows cols) =
    Some (Min (cost ` {0..<32}), rust_monge_witnesses cost,
          map ((!) cols) selected, rust_monge_certify cell)"
    using rust_monge_summary_attempt_exact[OF rows cols, where cost=cost] rows cols observed
    by (simp add: rust_monge_caller_def cell_def scan_def w_def selected_def)
  show "(((r*4+c)*2+z \<in> rust_monge_witnesses cost \<and>
          cost ((r*4+c)*2+z) = Min (cost ` {0..<32})) \<longleftrightarrow>
       (if synchronous_ticks 4 (worlds ((r*4+c)*2+z)) (faq_xy 118) then unat u else 0) +
       (if synchronous_ticks 4 (worlds ((r*4+c)*2+z)) (faq_xy 120) then unat v else 0) =
         Min (cost ` {0..<32}))" if "r < 4" "c < 4" "z < 2" for r c z
    using rust_monge_ordinary_scheduled_caller(4)[OF valid budget rows cols world, where r=r and c=c and z=z and u=u and v=v]
      that by (simp add: src_def cost_def)
qed


text \<open>The carry receiver reports two signed minors. Only the second
controls the fast path. The four cost operands come from the same chart at
the same time, including the fixed carry; moving a port changes the world
and does not license reuse of an earlier certificate.\<close>

lemma rust_monge_signed_intermediates:
  fixes cost :: "nat \<Rightarrow> nat"
  assumes bounds: "\<And>i. i < 4 \<Longrightarrow> cost i \<le> 510"
  defines "sum03 \<equiv> int (cost 0) + int (cost 3)"
  shows "0 \<le> sum03 \<and> sum03 \<le> 1020"
    and "-510 \<le> sum03 - int (cost 1) \<and> sum03 - int (cost 1) \<le> 1020"
    and "-1020 \<le> rust_monge_minor cost \<and> rust_monge_minor cost \<le> 1020"
proof -
  have upper: "int (cost 0) \<le> 510" "int (cost 1) \<le> 510"
      "int (cost 2) \<le> 510" "int (cost 3) \<le> 510"
    using bounds[of 0] bounds[of 1] bounds[of 2] bounds[of 3] by simp_all
  have lower: "0 \<le> int (cost 0)" "0 \<le> int (cost 1)"
      "0 \<le> int (cost 2)" "0 \<le> int (cost 3)" by simp_all
  show "0 \<le> sum03 \<and> sum03 \<le> 1020"
    unfolding sum03_def using upper lower by linarith
  show "-510 \<le> sum03 - int (cost 1) \<and> sum03 - int (cost 1) \<le> 1020"
    unfolding sum03_def using upper lower by linarith
  show "-1020 \<le> rust_monge_minor cost \<and> rust_monge_minor cost \<le> 1020"
    unfolding rust_monge_minor_def using upper lower by linarith
qed

theorem rust_monge_carry_physical_minors:
  fixes u v :: "8 word" and reader :: "nat \<times> nat \<Rightarrow> bool"
    and worlds :: "nat \<Rightarrow> int \<times> int \<Rightarrow> bool"
    and src :: "nat \<Rightarrow> 64 word" and cost :: "nat \<Rightarrow> nat \<Rightarrow> nat"
    and life :: "nat \<Rightarrow> nat \<Rightarrow> nat"
  assumes valid: "rust_valid_chart frame seam marks"
    and chart: "\<And>i j. i < 4 \<Longrightarrow> j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      worlds i (faq_xy j) = monge_world True frame reader i j"
  defines "src \<equiv> monge_input True frame reader"
    and "cost \<equiv> \<lambda>t i. rust_monge_cost (faq_scheduled_observation t 0 src)
      (faq_scheduled_observation t 1 src) u v i"
    and "life \<equiv> \<lambda>t i. faq_life_marked_cost t (worlds i) u v"
  shows "map (\<lambda>t. rust_monge_minor (cost t)) [2,4] =
      map (\<lambda>t. int (life t 0) + int (life t 3) - int (life t 1) - int (life t 2)) [2,4]"
    and "rust_monge_carry_summary (cost 4) True = None \<longleftrightarrow>
      life 4 0 + life 4 3 > life 4 1 + life 4 2"
    and "rust_monge_attempt True (rust_monge_carry_summary (cost 4)) =
      Some (Min (life 4 ` {0..<4}), {i. i < 4 \<and> life 4 i = Min (life 4 ` {0..<4})})"
proof -
  have eq: "cost t i = life t i" if t: "t = 2 \<or> t = 4" and i: "i < 4" for t i
    unfolding cost_def life_def src_def faq_life_marked_cost_def
    by (rule rust_monge_scheduled_physical_cost[OF valid, where carry=True]; use chart i t in auto)
  show "map (\<lambda>t. rust_monge_minor (cost t)) [2,4] =
      map (\<lambda>t. int (life t 0) + int (life t 3) - int (life t 1) - int (life t 2)) [2,4]"
    by (simp add: rust_monge_minor_def eq)
  show "rust_monge_carry_summary (cost 4) True = None \<longleftrightarrow>
      life 4 0 + life 4 3 > life 4 1 + life 4 2"
    by (simp add: rust_monge_carry_fallback_complete(2) eq)
  have image: "cost 4 ` {0..<4} = life 4 ` {0..<4}"
    by (rule image_cong[OF refl]; simp add: eq)
  show "rust_monge_attempt True (rust_monge_carry_summary (cost 4)) =
      Some (Min (life 4 ` {0..<4}), {i. i < 4 \<and> life 4 i = Min (life 4 ` {0..<4})})"
    by (subst rust_monge_carry_fallback_complete(1), auto simp: image eq)
qed


text \<open>One tick, four variable inlets. The two packed response words
are parameters, independent of how the source produced them. Both the
guarded scan and the fallback use the physical binary order.\<close>

lemma monge_packed_min:
  fixes f :: "nat \<Rightarrow> nat"
  shows "rust_monge_packed_minimum f = Min (f ` {0..<16})"
proof -
  let ?cell = "\<lambda>r c. f (r*4+c)"
  let ?scan = "\<lambda>r lo hi. fst (rust_monge_scan ?cell r lo hi)"
  let ?w = "\<lambda>r. ?scan r 0 3"
  let ?rows = "[?w 0, ?w 1, ?w 2, ?w 3]"
  let ?value = "rust_monge_row_cost ?cell ?rows"
  have selected: "rust_monge_packed_minimum f = ?value"
    by (cases "rust_monge_certify ?cell";
        simp add: rust_monge_packed_minimum_def Let_def rust_monge_full_def
          rust_monge_certified_matches_full_scan)
  have nth: "?rows ! r = ?w r" if "r < 4" for r
  proof -
    have "r = 0 \<or> r = 1 \<or> r = 2 \<or> r = 3" using that by arith
    then show ?thesis by auto
  qed
  have best: "?w r < 4 \<and> ?cell r (?w r) \<le> ?cell r c" if "c < 4" for r c
    using rust_monge_scan_leftmost[where low_col=0 and high_col=3 and cost="?cell"
      and row=r and other=c] that by simp
  have lower: "Min (f ` {0..<16}) \<le> f (r*4 + ?rows ! r)" if r: "r < 4" for r
  proof -
    have "r*4 + ?rows ! r < 16" using best[of 0 r] nth[OF r] r by arith
    then show ?thesis by (intro Min_le) auto
  qed
  have upper: "?value \<le> f i" if "i < 16" for i
  proof -
    have r: "i div 4 < 4" using that by arith
    have "?value \<le> ?cell (i div 4) (?w (i div 4))"
      unfolding rust_monge_row_cost_def by (rule Min_le) (use r nth in auto)
    also have "... \<le> ?cell (i div 4) (i mod 4)" using best[of "i mod 4" "i div 4"] by simp
    finally show ?thesis by (simp only: div_mult_mod_eq)
  qed
  show ?thesis unfolding selected
    by (rule antisym; use upper lower in \<open>auto simp: rust_monge_row_cost_def\<close>)
qed

lemma monge_packed_membership:
  assumes "i < 16"
  shows "bit (rust_monge_packed_winners a b u v m) i =
    (rust_monge_packed_lane a b u v i = m)"
  using assms by (cases "bit a i"; cases "bit b i";
    auto simp: rust_monge_packed_winners_def rust_monge_packed_lane_def
      bit_or_iff bit_and_iff bit_not_iff split: if_splits)

theorem rust_monge_packed_all_minimizers:
  fixes a b :: "16 word" and u v :: "8 word" and i :: nat
  defines "f \<equiv> rust_monge_packed_lane a b (unat u) (unat v)"
  assumes index: "i < 16"
  shows "bit (rust_monge_packed_winners a b (unat u) (unat v)
          (rust_monge_packed_minimum f)) i \<longleftrightarrow> f i = Min (f ` {0..<16})"
    and "f i < 65536"
proof -
  show "bit (rust_monge_packed_winners a b (unat u) (unat v)
          (rust_monge_packed_minimum f)) i \<longleftrightarrow> f i = Min (f ` {0..<16})"
    by (simp only: monge_packed_membership[OF index] monge_packed_min f_def)
  have bounds: "unat u < 2 ^ LENGTH(8)" "unat v < 2 ^ LENGTH(8)" by (rule unsigned_less)+
  have "unat u < 256" "unat v < 256" using bounds by simp_all
  then show "f i < 65536" by (auto simp: f_def rust_monge_packed_lane_def split: if_splits; arith)
qed


text \<open>The bounded one-tick donor uses a six-bit vector of the physical
fixed reads and four row/column inlet bits. The two remaining inlets are dead.
This independent world is specified directly by positions, not by the packed
adder. Only cells in the two receiver neighbourhoods affect the theorem.\<close>
definition monge_one_tick_world :: "6 word \<Rightarrow> nat \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "monge_one_tick_world fixed lane p =
    (if p = (9,6) then bit fixed 0 else if p = (6,7) then bit fixed 1
     else if p = (7,7) then bit fixed 2 else if p = (8,7) then bit fixed 3
     else if p = (6,8) then bit fixed 4 else if p = (9,8) then bit fixed 5
     else if p = (6,6) then bit lane 2 else if p = (7,6) then bit lane 0
     else if p = (7,8) then bit lane 1 else if p = (9,7) then bit lane 3
     else False)"

definition monge_one_tick_mark :: "nat \<Rightarrow> int \<times> int" where
  "monge_one_tick_mark mark = (if mark = 0 then (7,7) else (8,7))"

lemma rust_monge_one_tick_source_geometry:
  "rust_one_tick_marks = [(7,7),(8,7)] \<and>
   rust_one_tick_inlets = [(6,6),(7,6),(7,8),(8,6),(8,8),(9,7)] \<and>
   rust_one_tick_fixed = [(9,6),(6,7),(7,7),(8,7),(6,8),(9,8)]"
  by (simp add: rust_one_tick_marks_def rust_one_tick_inlets_def rust_one_tick_fixed_def)

text \<open>This guard is the intersection of the checked source binding and
the one-tick solver's live-range guard. It is not the separate four-tick guard.\<close>
lemma rust_monge_one_tick_guard_requirements:
  "rust_one_tick_guard frame seam marks lo hi \<Longrightarrow>
    frame < 8 \<and> seam = [0,1,2,3,4,5] \<and> lo = 0 \<and> hi = 6 \<and>
    marks = [the (rust_chart_point frame (7,7)), the (rust_chart_point frame (8,7))]"
  by (simp add: rust_one_tick_guard_def)

lemma monge_one_tick_exhaustive:
  "list_all (\<lambda>f. list_all (\<lambda>i. list_all (\<lambda>mark.
    bit (rust_one_tick_factor (of_nat f) mark) i =
      synchronous_step (monge_one_tick_world (of_nat f) i) (monge_one_tick_mark mark))
      [0..<2]) [0..<16]) [0..<64]"
  by eval

theorem rust_monge_one_tick_factor_life:
  fixes fixed :: "6 word"
  assumes "i < 16" "mark < 2"
  shows "bit (rust_one_tick_factor fixed mark) i =
    synchronous_step (monge_one_tick_world fixed i) (monge_one_tick_mark mark)"
proof -
  have bound: "unat fixed < 64" using unsigned_less[of fixed] by simp
  have fixed_in: "unat fixed \<in> set [0..<64]" using bound by simp
  have lane_in: "i \<in> set [0..<16]" using assms by simp
  have mark_in: "mark \<in> set [0..<2]" using assms by simp
  have "bit (rust_one_tick_factor (of_nat (unat fixed)) mark) i =
    synchronous_step (monge_one_tick_world (of_nat (unat fixed)) i) (monge_one_tick_mark mark)"
    by (rule monge_one_tick_exhaustive[unfolded list_all_iff,
        THEN bspec, OF fixed_in, THEN bspec, OF lane_in, THEN bspec, OF mark_in])
  then show ?thesis by simp
qed

theorem rust_monge_one_tick_factor_local:
  fixes fixed :: "6 word"
  assumes lane: "i < 16" and mark: "mark < 2"
    and local: "\<And>p. p \<in> neighbourhood (monge_one_tick_mark mark) \<Longrightarrow>
      world p = monge_one_tick_world fixed i p"
  shows "bit (rust_one_tick_factor fixed mark) i = synchronous_step world (monge_one_tick_mark mark)"
  using rust_monge_one_tick_factor_life[OF lane mark, where fixed=fixed]
    synchronous_locality[OF local] by simp

theorem rust_monge_one_tick_factor_transport:
  fixes fixed :: "6 word"
  assumes lane: "i < 16" and mark: "mark < 2"
    and physical: "\<And>q. q = monge_one_tick_mark mark \<or>
      q \<in> set (separator_neighbours (monge_one_tick_mark mark)) \<Longrightarrow>
      moved (integer_square_map s 15 q) = monge_one_tick_world fixed i q"
  shows "bit (rust_one_tick_factor fixed mark) i =
    synchronous_step moved (integer_square_map s 15 (monge_one_tick_mark mark))"
  using rust_monge_one_tick_factor_life[OF lane mark, where fixed=fixed]
    separator_synchronous_step_d4[where moved=moved and s=s and l=15
      and p="monge_one_tick_mark mark" and original="monge_one_tick_world fixed i",
      OF physical] by simp


definition monge_one_tick_life_cost :: "6 word \<Rightarrow> 8 word \<Rightarrow> 8 word \<Rightarrow> nat \<Rightarrow> nat" where
  "monge_one_tick_life_cost fixed u v i =
    (if synchronous_step (monge_one_tick_world fixed i) (7,7) then unat u else 0) +
    (if synchronous_step (monge_one_tick_world fixed i) (8,7) then unat v else 0)"

theorem rust_monge_one_tick_all_life_minimizers:
  fixes fixed :: "6 word" and u v :: "8 word"
  assumes lane: "i < 16"
  defines "f \<equiv> rust_monge_packed_lane (rust_one_tick_factor fixed 0)
    (rust_one_tick_factor fixed 1) (unat u) (unat v)"
  shows "bit (rust_monge_packed_winners (rust_one_tick_factor fixed 0)
      (rust_one_tick_factor fixed 1) (unat u) (unat v) (rust_monge_packed_minimum f)) i
    \<longleftrightarrow> monge_one_tick_life_cost fixed u v i =
      Min (monge_one_tick_life_cost fixed u v ` {0..<16})"
proof -
  have eq: "f j = monge_one_tick_life_cost fixed u v j" if "j < 16" for j
    using rust_monge_one_tick_factor_life[OF that, where mark=0 and fixed=fixed]
      rust_monge_one_tick_factor_life[OF that, where mark=1 and fixed=fixed]
    by (simp add: f_def rust_monge_packed_lane_def monge_one_tick_life_cost_def monge_one_tick_mark_def)
  have image: "f ` {0..<16} = monge_one_tick_life_cost fixed u v ` {0..<16}"
    using eq by (auto simp: image_iff)
  show ?thesis using rust_monge_packed_all_minimizers(1)[where
      a="rust_one_tick_factor fixed 0" and b="rust_one_tick_factor fixed 1"
      and u=u and v=v and i=i, OF lane] eq[OF lane] image
    by (simp add: f_def)
qed


text \<open>The six-bit word below is a logical projection of the six reads,
not a new runtime representation. The inlet premise describes the hypothetical
assignment applied to the source before the tick. The reader must be stable and
the supplied physical chart must agree with those reads and inlet overrides.\<close>
lemma rust_monge_one_tick_mask_lanes:
  "list_all (\<lambda>i. bit (rust_one_tick_port_masks ! 0) i = bit i 2 \<and>
    bit (rust_one_tick_port_masks ! 1) i = bit i 0 \<and>
    bit (rust_one_tick_port_masks ! 2) i = bit i 1 \<and>
    \<not> bit (rust_one_tick_port_masks ! 3) i \<and>
    \<not> bit (rust_one_tick_port_masks ! 4) i \<and>
    bit (rust_one_tick_port_masks ! 5) i = bit i 3) [0..<16]"
  by eval

theorem rust_monge_one_tick_reader_transport:
  fixes fixed :: "6 word" and moved :: "int \<times> int \<Rightarrow> bool"
  assumes guard: "rust_one_tick_guard frame seam marks lo hi"
    and lane: "i < 16" and mark: "mark < 2"
    and fixed: "\<And>k. k < 6 \<Longrightarrow> bit fixed k =
      reader (the (rust_chart_point frame (rust_one_tick_fixed ! k)))"
    and reads: "\<And>k. k < 6 \<Longrightarrow>
      moved (map_prod int int (the (rust_chart_point frame (rust_one_tick_fixed ! k)))) =
      reader (the (rust_chart_point frame (rust_one_tick_fixed ! k)))"
    and inlets: "\<And>k. k < 6 \<Longrightarrow>
      moved (map_prod int int (the (rust_chart_point frame (rust_one_tick_inlets ! k)))) =
      bit (rust_one_tick_port_masks ! k) i"
  shows "bit (rust_one_tick_factor fixed mark) i = synchronous_step moved
    (integer_square_map (rust_chart_action frame) 15 (monge_one_tick_mark mark))"
proof -
  have frame: "frame < 8" using rust_monge_one_tick_guard_requirements[OF guard] by simp
  have masks: "bit (rust_one_tick_port_masks ! 0) i = bit i 2"
    "bit (rust_one_tick_port_masks ! 1) i = bit i 0"
    "bit (rust_one_tick_port_masks ! 2) i = bit i 1"
    "\<not> bit (rust_one_tick_port_masks ! 3) i"
    "\<not> bit (rust_one_tick_port_masks ! 4) i"
    "bit (rust_one_tick_port_masks ! 5) i = bit i 3"
    using rust_monge_one_tick_mask_lanes lane by (auto simp: list_all_iff)
  have f0: "moved (integer_square_map (rust_chart_action frame) 15 (9,6)) = bit fixed 0"
    using fixed[of 0] reads[of 0] rust_chart_point_d4_action[OF frame, where x=9 and y=6]
    by (simp add: rust_one_tick_fixed_def)
  have f1: "moved (integer_square_map (rust_chart_action frame) 15 (6,7)) = bit fixed 1"
    using fixed[of 1] reads[of 1] rust_chart_point_d4_action[OF frame, where x=6 and y=7]
    by (simp add: rust_one_tick_fixed_def)
  have f2: "moved (integer_square_map (rust_chart_action frame) 15 (7,7)) = bit fixed 2"
    using fixed[of 2] reads[of 2] rust_chart_point_d4_action[OF frame, where x=7 and y=7]
    by (simp add: rust_one_tick_fixed_def)
  have f3: "moved (integer_square_map (rust_chart_action frame) 15 (8,7)) = bit fixed 3"
    using fixed[of 3] reads[of 3] rust_chart_point_d4_action[OF frame, where x=8 and y=7]
    by (simp add: rust_one_tick_fixed_def)
  have f4: "moved (integer_square_map (rust_chart_action frame) 15 (6,8)) = bit fixed 4"
    using fixed[of 4] reads[of 4] rust_chart_point_d4_action[OF frame, where x=6 and y=8]
    by (simp add: rust_one_tick_fixed_def)
  have f5: "moved (integer_square_map (rust_chart_action frame) 15 (9,8)) = bit fixed 5"
    using fixed[of 5] reads[of 5] rust_chart_point_d4_action[OF frame, where x=9 and y=8]
    by (simp add: rust_one_tick_fixed_def)
  have p0: "moved (integer_square_map (rust_chart_action frame) 15 (6,6)) = bit i 2"
    using inlets[of 0] masks rust_chart_point_d4_action[OF frame, where x=6 and y=6]
    by (simp add: rust_one_tick_inlets_def)
  have p1: "moved (integer_square_map (rust_chart_action frame) 15 (7,6)) = bit i 0"
    using inlets[of 1] masks rust_chart_point_d4_action[OF frame, where x=7 and y=6]
    by (simp add: rust_one_tick_inlets_def)
  have p2: "moved (integer_square_map (rust_chart_action frame) 15 (7,8)) = bit i 1"
    using inlets[of 2] masks rust_chart_point_d4_action[OF frame, where x=7 and y=8]
    by (simp add: rust_one_tick_inlets_def)
  have p3: "moved (integer_square_map (rust_chart_action frame) 15 (8,6)) = False"
    using inlets[of 3] masks rust_chart_point_d4_action[OF frame, where x=8 and y=6]
    by (simp add: rust_one_tick_inlets_def)
  have p4: "moved (integer_square_map (rust_chart_action frame) 15 (8,8)) = False"
    using inlets[of 4] masks rust_chart_point_d4_action[OF frame, where x=8 and y=8]
    by (simp add: rust_one_tick_inlets_def)
  have p5: "moved (integer_square_map (rust_chart_action frame) 15 (9,7)) = bit i 3"
    using inlets[of 5] masks rust_chart_point_d4_action[OF frame, where x=9 and y=7]
    by (simp add: rust_one_tick_inlets_def)
  have physical: "moved (integer_square_map (rust_chart_action frame) 15 q) = monge_one_tick_world fixed i q"
    if "q = monge_one_tick_mark mark \<or> q \<in> set (separator_neighbours (monge_one_tick_mark mark))" for q
  proof -
    let ?sites = "[(6,6),(7,6),(8,6),(9,6),(6,7),(7,7),(8,7),(9,7),
      (6,8),(7,8),(8,8),(9,8)] :: (int \<times> int) list"
    have cover: "set (monge_one_tick_mark mark # separator_neighbours (monge_one_tick_mark mark))
        \<subseteq> set ?sites"
    proof -
      have "mark = 0 \<or> mark = 1" using mark by arith
      then show ?thesis
        by (elim disjE; simp add: monge_one_tick_mark_def separator_neighbours_def)
    qed
    have here: "q \<in> set (monge_one_tick_mark mark # separator_neighbours (monge_one_tick_mark mark))"
      using that by simp
    have sites: "q = (6,6) \<or> q = (7,6) \<or> q = (8,6) \<or> q = (9,6) \<or>
      q = (6,7) \<or> q = (7,7) \<or> q = (8,7) \<or> q = (9,7) \<or>
      q = (6,8) \<or> q = (7,8) \<or> q = (8,8) \<or> q = (9,8)"
      using subsetD[OF cover here] by simp
    from sites show ?thesis
      by (elim disjE; simp add: monge_one_tick_world_def f0 f1 f2 f3 f4 f5 p0 p1 p2 p3 p4 p5)
  qed
  show ?thesis by (rule rust_monge_one_tick_factor_transport[OF lane mark physical])
qed


definition monge_one_tick_physical_cost where
  "monge_one_tick_physical_cost frame moved u v i =
    (if synchronous_step (moved i) (integer_square_map (rust_chart_action frame) 15 (7,7)) then unat u else 0) +
    (if synchronous_step (moved i) (integer_square_map (rust_chart_action frame) 15 (8,7)) then unat v else 0)"

theorem rust_monge_one_tick_reader_all_minimizers:
  fixes fixed :: "6 word" and u v :: "8 word"
  assumes guard: "rust_one_tick_guard frame seam marks lo hi" and lane: "i < 16"
    and fixed: "\<And>k. k < 6 \<Longrightarrow> bit fixed k = reader (the (rust_chart_point frame (rust_one_tick_fixed ! k)))"
    and reads: "\<And>j k. j < 16 \<Longrightarrow> k < 6 \<Longrightarrow>
      moved j (map_prod int int (the (rust_chart_point frame (rust_one_tick_fixed ! k)))) =
      reader (the (rust_chart_point frame (rust_one_tick_fixed ! k)))"
    and inlets: "\<And>j k. j < 16 \<Longrightarrow> k < 6 \<Longrightarrow>
      moved j (map_prod int int (the (rust_chart_point frame (rust_one_tick_inlets ! k)))) =
      bit (rust_one_tick_port_masks ! k) j"
  defines "f \<equiv> rust_monge_packed_lane (rust_one_tick_factor fixed 0)
    (rust_one_tick_factor fixed 1) (unat u) (unat v)"
  shows "bit (rust_monge_packed_winners (rust_one_tick_factor fixed 0)
      (rust_one_tick_factor fixed 1) (unat u) (unat v) (rust_monge_packed_minimum f)) i
    \<longleftrightarrow> monge_one_tick_physical_cost frame moved u v i =
      Min (monge_one_tick_physical_cost frame moved u v ` {0..<16})"
proof -
  have eq: "monge_one_tick_life_cost fixed u v j = monge_one_tick_physical_cost frame moved u v j"
    if j: "j < 16" for j
  proof -
    have a: "bit (rust_one_tick_factor fixed 0) j =
      synchronous_step (moved j) (integer_square_map (rust_chart_action frame) 15 (7,7))"
      using rust_monge_one_tick_reader_transport[OF guard j, where mark=0 and fixed=fixed and
          reader=reader and moved="moved j"] fixed reads[OF j] inlets[OF j]
      by (simp add: monge_one_tick_mark_def)
    have b: "bit (rust_one_tick_factor fixed 1) j =
      synchronous_step (moved j) (integer_square_map (rust_chart_action frame) 15 (8,7))"
      using rust_monge_one_tick_reader_transport[OF guard j, where mark=1 and fixed=fixed and
          reader=reader and moved="moved j"] fixed reads[OF j] inlets[OF j]
      by (simp add: monge_one_tick_mark_def)
    show ?thesis using a b rust_monge_one_tick_factor_life[OF j, where mark=0 and fixed=fixed]
        rust_monge_one_tick_factor_life[OF j, where mark=1 and fixed=fixed]
      by (simp add: monge_one_tick_life_cost_def monge_one_tick_physical_cost_def monge_one_tick_mark_def)
  qed
  have image: "monge_one_tick_life_cost fixed u v ` {0..<16} = monge_one_tick_physical_cost frame moved u v ` {0..<16}"
    by (rule image_cong) (simp_all add: eq)
  show ?thesis using rust_monge_one_tick_all_life_minimizers[OF lane, where fixed=fixed and u=u and v=v]
    eq[OF lane] image by (simp add: f_def)
qed

end
