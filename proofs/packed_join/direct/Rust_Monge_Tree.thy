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
      rust_faq_monge_latent_schedule(1)[OF valid room, where output=cost]
    by (simp add: rust_monge_caller_def cell_def w_def selected_def)
  show "cost i =
      (if synchronous_ticks 4 (monge_chart_from_tree False frame pop child level root ox oy cx cy outside i)
        (faq_xy 118) then unat u else 0) +
      (if synchronous_ticks 4 (monge_chart_from_tree False frame pop child level root ox oy cx cy outside i)
        (faq_xy 120) then unat v else 0)" if "i < 32" for i
    unfolding cost_def monge_tree_cost_def Let_def
    by (rule rust_monge_scheduled_physical_cost[OF valid, where carry=False];
        use that rust_monge_tree_required[OF level empty] in auto)
qed

end
