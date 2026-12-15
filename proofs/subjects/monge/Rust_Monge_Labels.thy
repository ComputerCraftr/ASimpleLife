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

text \<open>Each binary completion costs one of 0, a, b, a+b. A
  comparison of two sums of two such costs (including after selecting
  latent winners) uses signed differences from -2 to 2. Comparing
  both ways also preserves ties. This is an arithmetic lemma, with
  the same labelled factors and order assumed on both calls.\<close>

theorem rust_cost_class_bounds:
  fixes a b :: int
  assumes "0 \<le> a" "a \<le> 255" "0 \<le> b" "b \<le> 255"
  shows "2*a \<le> 65535 \<and> 2*b \<le> 65535 \<and> a+b \<le> 65535 \<and> rust_cost_class a b < 10"
  using assms by (auto simp: rust_cost_class_def split: if_splits; linarith)

lemma cost_class_signs:
  fixes a b c d :: int
  assumes "0 \<le> a" "0 \<le> b" "0 \<le> c" "0 \<le> d"
      "rust_cost_class a b = rust_cost_class c d"
  shows "(a = 0 \<longleftrightarrow> c = 0) \<and> (b = 0 \<longleftrightarrow> d = 0) \<and>
    (a \<le> b \<longleftrightarrow> c \<le> d) \<and> (b \<le> a \<longleftrightarrow> d \<le> c) \<and>
    (2*a \<le> b \<longleftrightarrow> 2*c \<le> d) \<and> (b \<le> 2*a \<longleftrightarrow> d \<le> 2*c) \<and>
    (a \<le> 2*b \<longleftrightarrow> c \<le> 2*d) \<and> (2*b \<le> a \<longleftrightarrow> 2*d \<le> c)"
  using assms unfolding rust_cost_class_def
  by (simp split: if_splits; clarify; linarith)

theorem rust_cost_class_comparison:
  fixes a b c d i j :: int
  assumes pos: "0 \<le> a" "0 \<le> b" "0 \<le> c" "0 \<le> d"
      and same: "rust_cost_class a b = rust_cost_class c d"
      and delta: "-2 \<le> i" "i \<le> 2" "-2 \<le> j" "j \<le> 2"
  shows "i*a+j*b \<le> 0 \<longleftrightarrow> i*c+j*d \<le> 0"
proof -
  have I: "i = -2 \<or> i = -1 \<or> i = 0 \<or> i = 1 \<or> i = 2" using delta by presburger
  have J: "j = -2 \<or> j = -1 \<or> j = 0 \<or> j = 1 \<or> j = 2" using delta by presburger
  have signs: "a = 0 \<longleftrightarrow> c = 0" "b = 0 \<longleftrightarrow> d = 0"
    "a \<le> b \<longleftrightarrow> c \<le> d" "b \<le> a \<longleftrightarrow> d \<le> c"
    "2*a \<le> b \<longleftrightarrow> 2*c \<le> d" "b \<le> 2*a \<longleftrightarrow> d \<le> 2*c"
    "a \<le> 2*b \<longleftrightarrow> c \<le> 2*d" "2*b \<le> a \<longleftrightarrow> 2*d \<le> c"
    using cost_class_signs[OF pos same] by blast+
  have axes: "a = 0 \<and> b = 0 \<longleftrightarrow> c = 0 \<and> d = 0"
    using signs(1,2) by blast
  from I J pos show ?thesis
    by (elim disjE; simp;
        (linarith | (insert axes, linarith) |
          (insert signs(1), linarith) | (insert signs(2), linarith) |
          (insert signs(3), linarith) | (insert signs(4), linarith) |
          (insert signs(5), linarith) | (insert signs(6), linarith) |
          (insert signs(7), linarith) | (insert signs(8), linarith)))
qed

end
