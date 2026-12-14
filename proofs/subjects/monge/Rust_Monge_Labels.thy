theory Rust_Monge_Labels
  imports Rust_Monge_Tree Rust_Faq_Fallback
begin

text \<open>The caller supplies world coordinates. Compare the ordered
  labels to the transformed literal Life inlets and both marked cells.
  No sorting or unlabelled set comparison is allowed.\<close>

definition cost_world :: "int \<Rightarrow> int \<Rightarrow> nat \<times> nat \<Rightarrow> int \<times> int" where
  "cost_world x y p = (x + int (fst p), y + int (snd p))"

definition cost_labelled where
  "cost_labelled x y ports marks f =
    (ports = map (cost_world x y) (rust_literal_ports f) \<and>
     marks = map (cost_world x y) [rust_literal_transform f (6,7), rust_literal_transform f (8,7)])"

lemma rust_cost_labels:
  assumes "f < 8"
  shows "rust_cost_matches x y ports marks f = cost_labelled x y ports marks f"
proof -
  have pair: "(\<lambda>(a,b). (x + int a, y + int b)) = cost_world x y"
    by (rule ext) (simp add: cost_world_def split: prod.splits)
  let ?world = "\<lambda>p. map_option (cost_world x y) (rust_chart_point f p)"
  have ports_eq: "map ?world [(5,4),(9,4),(5,7),(9,7),(5,10),(9,10)] =
      map Some (map (cost_world x y) (rust_literal_ports f))"
    using assms by (simp add: rust_literal_ports_def rust_literal_transform_matches_chart)
  have marks_eq: "map ?world [(6,7),(8,7)] =
      map Some (map (cost_world x y) [rust_literal_transform f (6,7),rust_literal_transform f (8,7)])"
    using assms by (simp add: rust_literal_transform_matches_chart)
  have same: "map Some a = map Some b \<longleftrightarrow> b = a" for a b :: "(int \<times> int) list"
    by (subst inj_map_eq_map) (auto simp: inj_def)
  show ?thesis
    unfolding rust_cost_matches_def cost_labelled_def Let_def
    by (simp only: pair ports_eq marks_eq same)
qed

theorem rust_cost_frame_admission:
  assumes found: "rust_cost_frame x y ports marks = Some f"
  shows "x + 15 \<le> 9223372036854775807 \<and> y + 15 \<le> 9223372036854775807 \<and>
    f < 8 \<and> cost_labelled x y ports marks f"
proof -
  have "f < 8 \<and> rust_cost_matches x y ports marks f"
    using found by (auto simp: rust_cost_frame_def find_Some_iff split: if_splits)
  then show ?thesis using found
    by (auto simp: rust_cost_frame_def rust_cost_labels split: if_splits)
qed

theorem rust_cost_frame_refusal:
  "rust_cost_frame x y ports marks = None \<longleftrightarrow>
     x + 15 > 9223372036854775807 \<or> y + 15 > 9223372036854775807 \<or>
     (\<forall>f<8. \<not> cost_labelled x y ports marks f)"
  by (auto simp: rust_cost_frame_def find_None_iff rust_cost_labels split: if_splits)

end
