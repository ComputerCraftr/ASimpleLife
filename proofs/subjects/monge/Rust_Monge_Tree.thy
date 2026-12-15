theory Rust_Monge_Tree
  imports Rust_Faq_Chart_World Rust_Monge_Session
begin

text \<open>Use the same physical tree for every choice of inlet and latent bit.
The only changes to the input are the specified local port overrides.
The mathematical exterior may vary even between different lanes.\<close>

definition monge_chart_from_tree where
  "monge_chart_from_tree carry frame pop child level root ox oy cx cy outside i (p::int \<times> int) =
    (if 0 \<le> fst p \<and> fst p < 16 \<and> 0 \<le> snd p \<and> snd p < 16 then
       monge_world carry frame
          (\<lambda>q. faq_tree_world pop child level root ox oy (cx + int (fst q)) (cy + int (snd q)))
          i (16 * nat (snd p) + nat (fst p))
     else outside i p)"

lemma rust_monge_tree_required:
  assumes level: "level < 127"
    and empty: "\<And>l node x y. pop node = 0 \<Longrightarrow> \<not> faq_tree_cell pop child l node x y"
    and mem: "j \<in> set (rust_faq_required ! 0)"
  shows "monge_chart_from_tree carry frame pop child level root ox oy cx cy outside i (faq_xy j) =
      monge_world carry frame
        (\<lambda>q. rust_faq_node_sample pop child level root ox oy (cx + int (fst q)) (cy + int (snd q))) i j"
proof -
  have bounds: "j div 16 \<le> 15" "j mod 16 \<le> 15"
    using faq_init_bounds mem by (auto simp: list_all_iff)
  have index: "16 * (j div 16) + (j mod 16) = j" by arith
  show ?thesis using bounds
    by (simp add: monge_chart_from_tree_def faq_xy_def index rust_faq_physical_reader_refines[OF level empty])
qed

lemma rust_monge_tree_lanes:
  assumes level: "level < 127"
    and empty: "\<And>l node x y. pop node = 0 \<Longrightarrow> \<not> faq_tree_cell pop child l node x y"
    and lane: "i < n"
    and mem: "j \<in> set (rust_faq_required ! 0)"
  shows "monge_chart_from_tree carry frame pop child level root ox oy cx cy outside i (faq_xy j) =
      monge_world carry frame
        (\<lambda>q. rust_faq_node_sample pop child level root ox oy (cx + int (fst q)) (cy + int (snd q))) i j"
  by (rule rust_monge_tree_required[OF level empty mem])

lemmas rust_monge_carry_tree_cost =
  rust_monge_carry_scheduled_caller(2)[OF _ _ rust_monge_tree_lanes]
lemmas rust_monge_latent_tree_witness =
  rust_monge_physical_summary_caller(2)[OF _ _ _ _ rust_monge_tree_lanes]


text \<open>Compose the actual charged session and the two imported solver
branches. The work field copied by solve is the bound computed by observe,
including for a latent input, where only the number of tree reads changes.
The independent worlds use the same immutable arena for all lanes.\<close>

lemma monge_session_publish:
  assumes space: "budget \<le> limit" "budget \<le> usize_max"
    "level + 1 \<le> usize_max"
    "rust_monge_session_node_work carry level + rust_faq_required_budget \<le> budget"
    and solved: "solve (budget - rust_monge_session_node_work carry level) = Some value"
  shows "rust_monge_session True budget limit False True True carry level usize_max
         (\<lambda>b. map_option (\<lambda>x. (x,rust_faq_required_budget)) (solve b)) False True =
      Some (value,rust_faq_required_budget + rust_monge_session_node_work carry level)"
  by (rule rust_monge_session_success; use space solved in \<open>simp_all; arith\<close>)

definition monge_tree_cost where
  "monge_tree_cost carry frame pop child level root ox oy cx cy u v i =
    (let src = monge_input carry frame
       (\<lambda>q. rust_faq_node_sample pop child level root ox oy (cx + int (fst q)) (cy + int (snd q)))
     in rust_monge_cost (faq_scheduled_observation 4 0 src)
      (faq_scheduled_observation 4 1 src) u v i)"

theorem rust_monge_tree_session_carry:
  fixes root :: nat and ox oy cx cy :: int
    and u v :: "8 word" and cost :: "nat \<Rightarrow> nat"
  assumes level: "level < 127"
    and children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
    and valid: "rust_valid_chart frame seam marks"
    and space: "budget \<le> limit" "budget \<le> usize_max" "level + 1 \<le> usize_max"
      "rust_monge_session_node_work True level + rust_faq_required_budget \<le> budget"
  defines "cost \<equiv> monge_tree_cost True frame pop child level root ox oy cx cy u v"
  shows "rust_monge_session True budget limit False True True True level usize_max
    (\<lambda>b. map_option (\<lambda>x. (x,rust_faq_required_budget))
      (rust_monge_caller True [0,1,2,3] [0,1,2,3]
        (rust_faq_guarded_schedule (rust_valid_chart frame seam marks) b cost)
        rust_monge_carry_summary)) False True =
    Some ((Min (cost ` {0..<4}), {i. i < 4 \<and> cost i = Min (cost ` {0..<4})}),
      rust_faq_required_budget + rust_monge_session_node_work True level)"
    and "\<And>i. i < 4 \<Longrightarrow> cost i =
      (if synchronous_ticks 4 (monge_chart_from_tree True frame pop child level root ox oy cx cy outside i)
        (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks 4 (monge_chart_from_tree True frame pop child level root ox oy cx cy outside i)
        (faq_xy 120) then unat v else 0)"
proof -
  note room = rust_monge_session_required_budget[OF space(4)]
  have empty: "\<And>l n a b. pop n = 0 \<Longrightarrow> \<not> faq_tree_cell pop child l n a b"
    apply (rule faq_tree_empty_from_child_populations)
     apply (rule children)
      apply assumption
     apply assumption
    apply assumption
    done
  have order: "rust_monge_valid_order [0,1,2,3]" by (simp add: rust_monge_valid_order_invariant)
  show "rust_monge_session True budget limit False True True True level usize_max
    (\<lambda>b. map_option (\<lambda>x. (x,rust_faq_required_budget))
      (rust_monge_caller True [0,1,2,3] [0,1,2,3]
        (rust_faq_guarded_schedule (rust_valid_chart frame seam marks) b cost)
        rust_monge_carry_summary)) False True =
    Some ((Min (cost ` {0..<4}), {i. i < 4 \<and> cost i = Min (cost ` {0..<4})}),
      rust_faq_required_budget + rust_monge_session_node_work True level)"
    apply (rule monge_session_publish[OF space])
    using rust_monge_carry_fallback_complete(1)[where cost=cost] order valid room
    by (simp add: rust_monge_caller_def rust_faq_guarded_schedule_def rust_faq_preflight_def)
  show "cost i =
      (if synchronous_ticks 4 (monge_chart_from_tree True frame pop child level root ox oy cx cy outside i)
        (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks 4 (monge_chart_from_tree True frame pop child level root ox oy cx cy outside i)
        (faq_xy 120) then unat v else 0)" if "i < 4" for i
    unfolding cost_def monge_tree_cost_def Let_def
    by (rule rust_monge_scheduled_physical_cost[OF valid, where carry=True];
        use that rust_monge_tree_required[OF level empty] in auto)
qed

theorem rust_monge_tree_session_latent:
  fixes root :: nat and ox oy cx cy :: int
    and u v :: "8 word" and cost :: "nat \<Rightarrow> nat"
    and cell :: "nat \<Rightarrow> nat \<Rightarrow> nat"
    and w :: "nat \<Rightarrow> nat" and selected :: "nat list"
  assumes level: "level < 127"
    and children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
    and valid: "rust_valid_chart frame seam marks"
    and rows: "rust_monge_valid_order rows" and cols: "rust_monge_valid_order cols"
    and space: "budget \<le> limit" "budget \<le> usize_max" "level + 1 \<le> usize_max"
      "rust_monge_session_node_work False level + rust_faq_required_budget \<le> budget"
  defines "cost \<equiv> monge_tree_cost False frame pop child level root ox oy cx cy u v"
    and "cell \<equiv> rust_monge_cell cost ((!) rows) ((!) cols)"
    and "w \<equiv> \<lambda>r. fst (rust_monge_scan cell r 0 3)"
    and "selected \<equiv> [w 0,w 1,w 2,w 3]"
  shows "rust_monge_session True budget limit False True True False level usize_max
    (\<lambda>b. map_option (\<lambda>x. (x,rust_faq_required_budget))
      (rust_monge_caller False rows cols
        (rust_faq_latent_schedule (rust_valid_chart frame seam marks) b (6,6) cost)
        (\<lambda>values. rust_monge_summary values rows cols))) False True =
    Some ((Min (cost ` {0..<32}), rust_monge_witnesses cost,
      map ((!) cols) selected, rust_monge_certify cell),
      rust_faq_required_budget + rust_monge_session_node_work False level)"
    and "\<And>i. i < 32 \<Longrightarrow> cost i =
      (if synchronous_ticks 4 (monge_chart_from_tree False frame pop child level root ox oy cx cy outside i)
        (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks 4 (monge_chart_from_tree False frame pop child level root ox oy cx cy outside i)
        (faq_xy 120) then unat v else 0)"
proof -
  note room = rust_monge_session_required_budget[OF space(4)]
  have empty: "\<And>l n a b. pop n = 0 \<Longrightarrow> \<not> faq_tree_cell pop child l n a b"
    apply (rule faq_tree_empty_from_child_populations)
     apply (rule children)
      apply assumption
     apply assumption
    apply assumption
    done
  show "rust_monge_session True budget limit False True True False level usize_max
    (\<lambda>b. map_option (\<lambda>x. (x,rust_faq_required_budget))
      (rust_monge_caller False rows cols
        (rust_faq_latent_schedule (rust_valid_chart frame seam marks) b (6,6) cost)
        (\<lambda>values. rust_monge_summary values rows cols))) False True =
    Some ((Min (cost ` {0..<32}), rust_monge_witnesses cost,
      map ((!) cols) selected, rust_monge_certify cell),
      rust_faq_required_budget + rust_monge_session_node_work False level)"
    apply (rule monge_session_publish[OF space])
    using rust_monge_summary_attempt_exact[OF rows cols, where cost=cost] rows cols
    by (simp add: rust_faq_monge_latent_schedule(1)[OF valid room]
        rust_monge_caller_def cell_def w_def selected_def)
  show "cost i =
      (if synchronous_ticks 4 (monge_chart_from_tree False frame pop child level root ox oy cx cy outside i)
        (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks 4 (monge_chart_from_tree False frame pop child level root ox oy cx cy outside i)
        (faq_xy 120) then unat v else 0)" if "i < 32" for i
    unfolding cost_def monge_tree_cost_def Let_def
    by (rule rust_monge_scheduled_physical_cost[OF valid, where carry=False];
        use that rust_monge_tree_required[OF level empty] in auto)
qed


text \<open>Unlike a global-minimum filter, the stored witness set records the
minimum latent completion for every physical inlet pair. The following
refinement exposes the exact four-tick Life comparison, including both flags
on a tie, for one immutable tree and the guarded chart.\<close>

theorem rust_monge_tree_pair_witness_life:
  fixes outside :: "nat \<Rightarrow> int \<times> int \<Rightarrow> bool"
    and root :: nat and ox oy cx cy :: int and u v :: "8 word"
    and cost :: "nat \<Rightarrow> nat" and physical :: "nat \<Rightarrow> nat" and k :: nat
  assumes level: "level < 127"
    and children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
    and valid: "rust_valid_chart frame seam marks"
    and r: "r < 4" and c: "c < 4" and z: "z < 2"
  defines "cost \<equiv> monge_tree_cost False frame pop child level root ox oy cx cy u v"
    and "physical \<equiv> \<lambda>i.
      (if synchronous_ticks 4 (monge_chart_from_tree False frame pop child level root ox oy cx cy outside i)
        (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks 4 (monge_chart_from_tree False frame pop child level root ox oy cx cy outside i)
        (faq_xy 120) then unat v else 0)"
    and "k \<equiv> (r * 4 + c) * 2"
  shows "k + z \<in> rust_monge_witnesses cost \<longleftrightarrow>
    physical (k + z) = min (physical k) (physical (k + 1))"
    and "(k \<in> rust_monge_witnesses cost \<and> k + 1 \<in> rust_monge_witnesses cost) \<longleftrightarrow>
      physical k = physical (k + 1)"
proof -
  have empty: "\<And>l n a b. pop n = 0 \<Longrightarrow> \<not> faq_tree_cell pop child l n a b"
    apply (rule faq_tree_empty_from_child_populations)
     apply (rule children)
      apply assumption
     apply assumption
    apply assumption
    done
  have physical: "cost i = physical i" if "i < 32" for i
    unfolding cost_def physical_def monge_tree_cost_def Let_def
    by (rule rust_monge_scheduled_physical_cost[OF valid, where carry=False];
        use that rust_monge_tree_required[OF level empty] in auto)
  have bounds: "k < 32" "k + 1 < 32" "k + z < 32"
    using r c z unfolding k_def by arith+
  have witness: "k + z \<in> rust_monge_witnesses cost \<longleftrightarrow>
      cost (k + z) = min (cost k) (cost (k + 1))"
    using rust_monge_all_witness_bits[OF r c z, where cost=cost]
    by (simp add: k_def)
  show "k + z \<in> rust_monge_witnesses cost \<longleftrightarrow>
      physical (k + z) = min (physical k) (physical (k + 1))"
    using witness physical[OF bounds(1)] physical[OF bounds(2)] physical[OF bounds(3)] by simp
  have left: "k \<in> rust_monge_witnesses cost \<longleftrightarrow> cost k = min (cost k) (cost (k + 1))"
    using rust_monge_all_witness_bits[OF r c, where z=0 and cost=cost] by (simp add: k_def)
  have right: "k + 1 \<in> rust_monge_witnesses cost \<longleftrightarrow> cost (k + 1) = min (cost k) (cost (k + 1))"
    using rust_monge_all_witness_bits[OF r c, where z=1 and cost=cost] by (simp add: k_def)
  show "(k \<in> rust_monge_witnesses cost \<and> k + 1 \<in> rust_monge_witnesses cost) \<longleftrightarrow>
      physical k = physical (k + 1)"
    using left right physical[OF bounds(1)] physical[OF bounds(2)] by (auto simp: min_def)
qed

text \<open>The one-tick chart uses four independent inlet bits and two dead
inlets. Apply them to the same tree in physical coordinates. Compare this
placement with the imported Rust tables independently of the tree contents.\<close>
definition monge_one_tick_override :: "nat \<Rightarrow> nat \<Rightarrow> int \<times> int \<Rightarrow> bool option" where
  "monge_one_tick_override frame j p =
    (let move = integer_square_map (rust_chart_action frame) 15 in
       if p = move (6,6) then Some (bit j 2)
       else if p = move (7,6) then Some (bit j 0)
       else if p = move (7,8) then Some (bit j 1)
       else if p = move (8,6) \<or> p = move (8,8) then Some False
       else if p = move (9,7) then Some (bit j 3)
       else None)"

lemma monge_one_tick_override_sites:
  "list_all (\<lambda>frame. list_all (\<lambda>j. list_all (\<lambda>k.
    monge_one_tick_override frame j (map_prod int int
      (the (rust_chart_point frame (rust_one_tick_fixed ! k)))) = None \<and>
    monge_one_tick_override frame j (map_prod int int
      (the (rust_chart_point frame (rust_one_tick_inlets ! k)))) =
        Some (bit (rust_one_tick_port_masks ! k) j)) [0..<6]) [0..<16]) [0..<8]"
  by eval

definition monge_one_tick_tree_world where
  "monge_one_tick_tree_world frame pop child level root ox oy cx cy j p =
    (case monge_one_tick_override frame j p of
       Some b \<Rightarrow> b
     | None \<Rightarrow> faq_tree_world pop child level root ox oy (cx + fst p) (cy + snd p))"

definition monge_one_tick_tree_reads where
  "monge_one_tick_tree_reads frame pop child level root ox oy cx cy =
    (horner_sum of_bool 2 (map (\<lambda>q.
       let p = the (rust_chart_point frame q)
       in rust_faq_node_sample pop child level root ox oy (cx + int (fst p)) (cy + int (snd p)))
      rust_one_tick_fixed) :: 6 word)"

theorem rust_monge_one_tick_tree_cost:
  fixes u v :: "8 word" and ox oy cx cy :: int and root :: nat
  assumes guard: "rust_one_tick_guard frame seam marks lo hi" and lane: "j < 16"
    and level: "level < 127"
    and children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
  defines "fixed \<equiv> monge_one_tick_tree_reads frame pop child level root ox oy cx cy"
    and "world \<equiv> monge_one_tick_tree_world frame pop child level root ox oy cx cy"
  shows "rust_monge_packed_lane (rust_one_tick_factor fixed 0) (rust_one_tick_factor fixed 1)
    (unat u) (unat v) j = monge_one_tick_physical_cost frame world u v j"
proof -
  let ?read = "\<lambda>p. rust_faq_node_sample pop child level root ox oy (cx + int (fst p)) (cy + int (snd p))"
  have frame: "frame < 8" using rust_monge_one_tick_guard_requirements[OF guard] by simp
  have sites: "monge_one_tick_override frame j (map_prod int int
      (the (rust_chart_point frame (rust_one_tick_fixed ! k)))) = None \<and>
    monge_one_tick_override frame j (map_prod int int
      (the (rust_chart_point frame (rust_one_tick_inlets ! k)))) =
        Some (bit (rust_one_tick_port_masks ! k) j)" if k: "k < 6" for k
  proof -
    have a: "frame \<in> set [0..<8]" and b: "j \<in> set [0..<16]" and c: "k \<in> set [0..<6]"
      using frame lane k by simp_all
    show ?thesis by (rule monge_one_tick_override_sites[unfolded list_all_iff,
      THEN bspec, OF a, THEN bspec, OF b, THEN bspec, OF c])
  qed
  have len: "length rust_one_tick_fixed = 6" by (simp add: rust_one_tick_fixed_def)
  have bits: "bit fixed k = ?read (the (rust_chart_point frame (rust_one_tick_fixed ! k)))"
    if "k < 6" for k using that
    by (simp add: fixed_def monge_one_tick_tree_reads_def bit_horner_sum_bit_word_iff len Let_def)
  have reads: "world j (map_prod int int (the (rust_chart_point frame (rust_one_tick_fixed ! k)))) =
    ?read (the (rust_chart_point frame (rust_one_tick_fixed ! k)))" if "k < 6" for k
    using sites[OF that] by (simp add: world_def monge_one_tick_tree_world_def
      rust_faq_physical_reader_local_population[where pop=pop and child=child, OF level children])
  have ports: "world j (map_prod int int (the (rust_chart_point frame (rust_one_tick_inlets ! k)))) =
    bit (rust_one_tick_port_masks ! k) j" if "k < 6" for k
    using sites[OF that] by (simp add: world_def monge_one_tick_tree_world_def)
  have mark: "bit (rust_one_tick_factor fixed m) j =
    synchronous_step (world j) (integer_square_map (rust_chart_action frame) 15 (monge_one_tick_mark m))"
    if "m < 2" for m
    by (rule rust_monge_one_tick_reader_transport[where reader="?read" and moved="world j" and fixed=fixed, OF guard lane that bits reads ports])
  show ?thesis using mark[of 0] mark[of 1]
    by (simp add: rust_monge_packed_lane_def monge_one_tick_physical_cost_def monge_one_tick_mark_def)
qed

theorem rust_monge_one_tick_tree_minimizers:
  fixes u v :: "8 word" and ox oy cx cy :: int and root :: nat
  assumes guard: "rust_one_tick_guard frame seam marks lo hi" and lane: "i < 16"
    and level: "level < 127"
    and children: "\<And>node k. pop node = 0 \<Longrightarrow> k < 4 \<Longrightarrow> pop (child node k) = 0"
  defines "fixed \<equiv> monge_one_tick_tree_reads frame pop child level root ox oy cx cy"
    and "world \<equiv> monge_one_tick_tree_world frame pop child level root ox oy cx cy"
  defines "f \<equiv> rust_monge_packed_lane (rust_one_tick_factor fixed 0)
    (rust_one_tick_factor fixed 1) (unat u) (unat v)"
  shows "rust_monge_packed_minimum f = Min (monge_one_tick_physical_cost frame world u v ` {0..<16})"
    and "bit (rust_monge_packed_winners (rust_one_tick_factor fixed 0)
      (rust_one_tick_factor fixed 1) (unat u) (unat v) (rust_monge_packed_minimum f)) i
      \<longleftrightarrow> monge_one_tick_physical_cost frame world u v i = rust_monge_packed_minimum f"
proof -
  have eq: "f j = monge_one_tick_physical_cost frame world u v j" if "j < 16" for j
    unfolding f_def fixed_def world_def
    by (rule rust_monge_one_tick_tree_cost[where pop=pop and child=child, OF guard that level children])
  have image: "f ` {0..<16} = monge_one_tick_physical_cost frame world u v ` {0..<16}"
    by (rule image_cong) (simp_all add: eq)
  show "rust_monge_packed_minimum f = Min (monge_one_tick_physical_cost frame world u v ` {0..<16})"
    by (simp only: monge_packed_min image)
  show "bit (rust_monge_packed_winners (rust_one_tick_factor fixed 0)
      (rust_one_tick_factor fixed 1) (unat u) (unat v) (rust_monge_packed_minimum f)) i
      \<longleftrightarrow> monge_one_tick_physical_cost frame world u v i = rust_monge_packed_minimum f"
    by (simp only: monge_packed_membership[OF lane] eq[OF lane, symmetric] f_def)
qed

text \<open>The retained key authenticates only the stored coordinates and
owner token. Equality between stored factors and the live physical source,
slot liveness and the scheduler's transfer remain separate obligations.\<close>

lemma rust_monge_retained_key_components:
  assumes "rust_monge_retained_key saved_root saved_epoch saved_origin saved_frame saved_carry
    root epoch origin frame carry"
  shows "saved_root = root \<and> saved_epoch = epoch \<and> saved_origin = origin \<and>
    saved_frame = frame \<and> saved_carry = carry"
  using assms by (simp add: rust_monge_retained_key_def)

end
