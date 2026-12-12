theory Rust_Monge_Tree
  imports Rust_Faq_Chart_World Rust_Monge_Physical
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

end
