theory Rust_Faq_Reader
  imports Rust_Faq_Schedule
begin

text \<open>The independent tree specification recursively selects northwest,
northeast, southwest or southeast. Arena child reads and populations are
abstract; the theorem assumes an immutable valid tree and that a zero
population certifies an empty subtree. Integer arithmetic models the Rust
reader only when the node level and coordinate conversions fit i128.\<close>

fun faq_tree_cell :: "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> int \<Rightarrow> int \<Rightarrow> bool" where
  "faq_tree_cell pop child 0 node x y = (pop node \<noteq> 0)"
| "faq_tree_cell pop child (Suc level) node x y =
    (let half = (2::int)^level in
      if x < half then
        (if y < half then faq_tree_cell pop child level (child node 0) x y
         else faq_tree_cell pop child level (child node 2) x (y-half))
      else if y < half then faq_tree_cell pop child level (child node 1) (x-half) y
      else faq_tree_cell pop child level (child node 3) (x-half) (y-half))"

definition faq_tree_world :: "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> int \<Rightarrow> int \<Rightarrow> int \<Rightarrow> int \<Rightarrow> bool" where
  "faq_tree_world pop child level node ox oy x y =
    (if x < ox \<or> y < oy \<or> x - ox \<ge> (2::int)^level \<or> y - oy \<ge> (2::int)^level then False
     else faq_tree_cell pop child level node (x-ox) (y-oy))"

text \<open>A local arena invariant suffices for the zero-population shortcut:
zero population must propagate to each of the four children. This still
assumes that the arena supplies immutable, correctly linked nodes.\<close>

lemma faq_tree_empty_from_child_populations:
  assumes children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
    and zero: "pop node = 0"
  shows "\<not> faq_tree_cell pop child level node x y"
  using zero
proof (induction level arbitrary: node x y)
  case 0
  then show ?case by simp
next
  case (Suc level)
  have child_empty: "\<And>i a b. i < 4 \<Longrightarrow> \<not> faq_tree_cell pop child level (child node i) a b"
  proof -
    fix i :: nat and a b :: int
    assume bound: "i < 4"
    have "pop (child node i) = 0" by (rule children[OF Suc.prems bound])
    then show "\<not> faq_tree_cell pop child level (child node i) a b"
      by (rule Suc.IH)
  qed
  show ?case using child_empty by (auto simp: Let_def split: if_splits)
qed

lemma rust_faq_reader_i64_difference_fits_i128:
  fixes coordinate origin :: int
  assumes "- (2^63) \<le> coordinate" "coordinate < 2^63"
    "- (2^63) \<le> origin" "origin < 2^63"
  shows "- (2^127) \<le> coordinate - origin" "coordinate - origin < 2^127"
  proof -
  have room: "2 * (2::int)^63 < 2^127" by eval
  show "- (2^127) \<le> coordinate - origin" using room assms by linarith
  show "coordinate - origin < 2^127" using room assms by linarith
qed

lemma rust_faq_node_walk_refines_tree:
  assumes empty: "\<And>level node x y. pop node = 0 \<Longrightarrow> \<not> faq_tree_cell pop child level node x y"
  shows "rust_faq_node_walk pop child level node x y = faq_tree_cell pop child level node x y"
proof (induction level arbitrary: node x y)
  case 0
  then show ?case by simp
next
  case (Suc level)
  show ?case using Suc.IH empty[where level="Suc level" and node=node and x=x and y=y]
    by (auto simp: Let_def split: if_splits)
qed

lemma rust_faq_physical_reader_refines:
  assumes "level < 127"
    and empty: "\<And>level node x y. pop node = 0 \<Longrightarrow> \<not> faq_tree_cell pop child level node x y"
  shows "rust_faq_node_sample pop child level node ox oy x y = faq_tree_world pop child level node ox oy x y"
  using rust_faq_node_walk_refines_tree[OF empty, of level node "x-ox" "y-oy"]
  by (auto simp: rust_faq_node_sample_def faq_tree_world_def Let_def)

theorem rust_faq_physical_reader_local_population:
  assumes level: "level < 127"
    and children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
  shows "rust_faq_node_sample pop child level node ox oy x y = faq_tree_world pop child level node ox oy x y"
proof (rule rust_faq_physical_reader_refines[OF level])
  fix l n a b assume "pop n = 0"
  then show "\<not> faq_tree_cell pop child l n a b"
    by (rule faq_tree_empty_from_child_populations[where pop=pop and child=child, OF children])
qed

theorem rust_faq_selected_physical_caller_matches_life:
  fixes wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and lane: "a < 64"
    and admissible: "rust_faq_admissible_lanes ! a"
    and budget: "rust_faq_required_budget \<le> budget"
    and level: "level < 127"
    and empty: "\<And>level node x y. pop node = 0 \<Longrightarrow> \<not> faq_tree_cell pop child level node x y"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit a p
      | None \<Rightarrow> faq_tree_world pop child level root ox oy
           (chart_x + int (fst (the (rust_chart_point frame (j mod 16,j div 16)))))
           (chart_y + int (snd (the (rust_chart_point frame (j mod 16,j div 16))))))"
  defines "reader \<equiv> \<lambda>p. rust_faq_node_sample pop child level root ox oy (chart_x + int (fst p)) (chart_y + int (snd p))"
  shows "rust_faq_guarded_schedule (rust_valid_chart frame seam marks) budget
    (rust_faq_response_lane a
      (rust_marked_coefficient (faq_selected_marked_cost 2 frame a reader wa wb))
      (rust_marked_coefficient (faq_selected_marked_cost 4 frame a reader wa wb))) =
    Some (faq_ordered_reference (unat (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb)))
            (unat (rust_marked_coefficient (faq_life_marked_cost 4 world wa wb))),
          faq_ordered_reference (unat (rust_marked_coefficient (faq_life_marked_cost 4 world wa wb)))
            (unat (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb))),
          (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb),
           rust_marked_coefficient (faq_life_marked_cost 4 world wa wb)))"
proof (rule rust_faq_selected_caller_matches_life[OF valid lane admissible budget])
  fix j assume "j \<in> set (rust_faq_required ! 0)"
  then show "world (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit a p
      | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
    using world rust_faq_physical_reader_refines[OF level empty]
    by (auto simp: reader_def split: option.splits)
qed

end
