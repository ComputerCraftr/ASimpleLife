theory Rust_Faq_Chart_World
  imports Rust_Faq_Reader
begin

text \<open>Build a logical chart from the stable physical tree reader and six
independent port values. The caller's source-pinned origin guards make all
charted i64 coordinate additions safe. The constructed world is a
counterfactual input for the selected lane; it is not a claim that mutable
physical ports are written to the arena.\<close>

definition faq_chart_world :: "nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat \<Rightarrow> bool) \<Rightarrow> ((int \<times> int) \<Rightarrow> bool) \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "faq_chart_world frame lane reader outside p =
    (if 0 \<le> fst p \<and> fst p < 16 \<and> 0 \<le> snd p \<and> snd p < 16 then
      (case faq_expected_port (nat (fst p)) (nat (snd p)) of
         Some port \<Rightarrow> bit lane port
       | None \<Rightarrow> reader (the (rust_chart_point frame (nat (fst p),nat (snd p)))))
     else outside p)"

lemma rust_faq_chart_world_required:
  assumes "j \<in> set (rust_faq_required ! 0)"
  shows "faq_chart_world frame lane reader outside (faq_xy j) =
    (case faq_expected_port (j mod 16) (j div 16) of
       Some port \<Rightarrow> bit lane port
     | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
proof -
  have bounds: "j div 16 \<le> 15" "j mod 16 \<le> 15"
    using faq_init_bounds assms by (auto simp: list_all_iff)
  show ?thesis using bounds
    by (auto simp: faq_chart_world_def faq_xy_def split: option.splits)
qed

lemma rust_faq_guarded_origin_coordinate:
  assumes "rust_faq_origin_valid origin" "offset \<le> 15"
  shows "-(2^63) \<le> origin + int offset" "origin + int offset < (2::int)^63"
  using assms by (auto simp: rust_faq_origin_valid_def; arith)+

theorem rust_faq_guarded_chart_coordinate:
  assumes valid: "rust_valid_chart frame seam marks"
    and source: "j \<in> set (rust_faq_required ! 0)"
    and xorigin: "rust_faq_origin_valid chart_x"
    and yorigin: "rust_faq_origin_valid chart_y"
  obtains x y where "rust_chart_point frame (j mod 16,j div 16) = Some (x,y)"
    "-(2^63) \<le> chart_x + int x" "chart_x + int x < (2::int)^63"
    "-(2^63) \<le> chart_y + int y" "chart_y + int y < (2::int)^63"
proof -
  have frame: "frame < 8" by (rule rust_valid_chart_frame_bound[OF valid])
  have bounds: "j mod 16 \<le> 15" "j div 16 \<le> 15"
    using faq_init_bounds source by (auto simp: list_all_iff)
  obtain xy where mapped: "rust_chart_point frame (j mod 16,j div 16) = Some xy"
    using frame bounds by (auto simp: rust_chart_point_def)
  obtain x y where pair: "xy = (x,y)" by (cases xy) auto
  note point = mapped[unfolded pair]
  have xy: "x \<le> 15" "y \<le> 15"
    using rust_chart_point_bounds[OF frame bounds point] by auto
  show thesis by (rule that[OF point rust_faq_guarded_origin_coordinate[OF xorigin xy(1)]
      rust_faq_guarded_origin_coordinate[OF yorigin xy(2)]])
qed

theorem rust_faq_constructed_physical_chart_matches_life:
  fixes wa wb :: "8 word" and root :: nat and ox oy chart_x chart_y :: int
    and outside :: "int \<times> int \<Rightarrow> bool"
  assumes valid: "rust_valid_chart frame seam marks" and lane: "a < 64"
    and admissible: "rust_faq_admissible_lanes ! a"
    and budget: "rust_faq_required_budget \<le> budget"
    and level: "level < 127"
    and empty: "\<And>level node x y. pop node = 0 \<Longrightarrow> \<not> faq_tree_cell pop child level node x y"
  defines "reader \<equiv> \<lambda>p. rust_faq_node_sample pop child level root ox oy (chart_x + int (fst p)) (chart_y + int (snd p))"
    and "chart \<equiv> faq_chart_world frame a (\<lambda>p. faq_tree_world pop child level root ox oy (chart_x + int (fst p)) (chart_y + int (snd p))) outside"
  shows "rust_faq_guarded_schedule (rust_valid_chart frame seam marks) budget
    (rust_faq_response_lane a
      (rust_marked_coefficient (faq_selected_marked_cost 2 frame a reader wa wb))
      (rust_marked_coefficient (faq_selected_marked_cost 4 frame a reader wa wb))) =
    Some (faq_ordered_reference (unat (rust_marked_coefficient (faq_life_marked_cost 2 chart wa wb)))
            (unat (rust_marked_coefficient (faq_life_marked_cost 4 chart wa wb))),
          faq_ordered_reference (unat (rust_marked_coefficient (faq_life_marked_cost 4 chart wa wb)))
            (unat (rust_marked_coefficient (faq_life_marked_cost 2 chart wa wb))),
          (rust_marked_coefficient (faq_life_marked_cost 2 chart wa wb),
           rust_marked_coefficient (faq_life_marked_cost 4 chart wa wb)))"
proof (rule rust_faq_selected_caller_matches_life[OF valid lane admissible budget])
  fix j assume mem: "j \<in> set (rust_faq_required ! 0)"
  show "chart (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
    Some p \<Rightarrow> bit a p | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
    using rust_faq_chart_world_required[OF mem, where frame=frame and lane=a
      and reader="\<lambda>p. faq_tree_world pop child level root ox oy (chart_x + int (fst p)) (chart_y + int (snd p))" and outside=outside]
      rust_faq_physical_reader_refines[OF level empty]
    by (auto simp: chart_def reader_def split: option.splits)
qed

end
