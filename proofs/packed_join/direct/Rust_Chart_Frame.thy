theory Rust_Chart_Frame
  imports Rust_Import Rust_D4_Composition
begin

text \<open>The imported donor uses bytes for frames and coordinates. The
point model is asserted only on coordinates within the 16 by 16 source grid;
outside that domain Rust subtraction and build-mode overflow behavior are not
claimed here. The FAQ chart guard is a statement about mark placement and an
identity-labelled seam, not a proof of complete Life transport.\<close>

definition rust_chart_action :: "nat \<Rightarrow> symmetry" where
  "rust_chart_action frame = [Id, Mirror, R90, AntiDiag, R180, OtherMirror, R270, Diag] ! frame"

lemma rust_chart_rejects_out_of_range_frame:
  "frame \<ge> 8 \<Longrightarrow> rust_chart_point frame xy = None"
  by (simp add: rust_chart_point_def)

lemma rust_valid_chart_seam:
  "rust_valid_chart frame seam marks \<Longrightarrow> seam = [0,1,2,3,4,5]"
  by (simp add: rust_valid_chart_def)

lemma rust_valid_chart_marks:
  assumes "rust_valid_chart frame seam marks"
  shows "length marks = 2"
    "rust_chart_point frame (6,7) = Some (marks ! 0)"
    "rust_chart_point frame (8,7) = Some (marks ! 1)"
  using assms by (simp_all add: rust_valid_chart_def)

lemma rust_valid_chart_frame_bound:
  "rust_valid_chart frame seam marks \<Longrightarrow> frame < 8"
  by (auto simp: rust_valid_chart_def rust_chart_point_def split: if_splits)

lemma rust_chart_cases:
  fixes i :: nat
  assumes "i < 8"
  shows "i=0 \<or> i=1 \<or> i=2 \<or> i=3 \<or> i=4 \<or> i=5 \<or> i=6 \<or> i=7"
  using assms by arith

lemma rust_chart_point_bounds:
  assumes frame: "frame < 8" and x: "x \<le> 15" and y: "y \<le> 15"
    and result: "rust_chart_point frame (x,y) = Some (u,v)"
  shows "u \<le> 15 \<and> v \<le> 15"
  using rust_chart_cases[OF frame] assms by (elim disjE; auto simp: rust_chart_point_def Let_def upt_conv_Cons)

theorem rust_chart_point_d4_action:
  assumes frame: "frame < 8" and x: "x \<le> 15" and y: "y \<le> 15"
  shows "map_prod int int (the (rust_chart_point frame (x,y))) =
    integer_square_map (rust_chart_action frame) 15 (int x,int y)"
  using rust_chart_cases[OF frame] x y by (elim disjE; simp add: rust_chart_point_def rust_chart_action_def integer_square_map_def Let_def of_nat_diff upt_conv_Cons)

end
