theory Separator_Circuit
  imports Boundary_Context
begin

text \<open>Reusable mathematical obligations only.  This theory does not yet
import a Rust separator, model port geometry, or establish a join result.\<close>

definition two_step_neighbourhood :: "(int \<times> int) \<Rightarrow> (int \<times> int) set" where
  "two_step_neighbourhood p = (\<Union>q \<in> neighbourhood p. neighbourhood q)"

lemma centre_in_neighbourhood: "p \<in> neighbourhood p"
  by (cases p) (auto simp: neighbourhood_def)

lemma one_step_neighbourhood_in_two:
  "neighbourhood p \<subseteq> two_step_neighbourhood p"
  unfolding two_step_neighbourhood_def
  using centre_in_neighbourhood by blast

lemma synchronous_two_step_locality:
  assumes "\<And>q. q \<in> two_step_neighbourhood p \<Longrightarrow> g q = h q"
  shows "synchronous_step (synchronous_step g) p =
         synchronous_step (synchronous_step h) p"
proof (rule synchronous_locality)
  fix q
  assume q: "q \<in> neighbourhood p"
  show "synchronous_step g q = synchronous_step h q"
  proof (rule synchronous_locality)
    fix r
    assume "r \<in> neighbourhood q"
    with q have "r \<in> two_step_neighbourhood p"
      unfolding two_step_neighbourhood_def by blast
    then show "g r = h r" by (rule assms)
  qed
qed

fun synchronous_ticks :: "nat \<Rightarrow> ((int \<times> int) \<Rightarrow> bool) \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "synchronous_ticks 0 g = g"
| "synchronous_ticks (Suc n) g = synchronous_step (synchronous_ticks n g)"

lemma guarded_one_or_two_ticks:
  assumes "ticks = 1 \<or> ticks = 2"
    and "\<And>q. q \<in> two_step_neighbourhood p \<Longrightarrow> g q = h q"
  shows "synchronous_ticks ticks g p = synchronous_ticks ticks h p"
proof -
  have one: "synchronous_step g p = synchronous_step h p"
  proof (rule synchronous_locality)
    fix q
    assume "q \<in> neighbourhood p"
    then have "q \<in> two_step_neighbourhood p"
      using one_step_neighbourhood_in_two by blast
    then show "g q = h q" by (rule assms(2))
  qed
  have two: "synchronous_step (synchronous_step g) p =
      synchronous_step (synchronous_step h) p"
    by (rule synchronous_two_step_locality[OF assms(2)])
  have ticks_one: "synchronous_ticks 1 g p = synchronous_ticks 1 h p"
    using one by (simp only: One_nat_def synchronous_ticks.simps)
  have ticks_two: "synchronous_ticks 2 g p = synchronous_ticks 2 h p"
    using two by (simp only: numeral_2_eq_2 synchronous_ticks.simps)
  from assms(1) ticks_one ticks_two show ?thesis by auto
qed

lemma saturate_then_add:
  fixes inside external :: nat
  shows "min 4 (min 4 inside + external) = min 4 (inside + external)"
  by (simp add: min_def; presburger)

lemma saturated_word_external_neighbours:
  fixes inside external :: "64 word list"
  assumes "i < 64"
  shows "decode_planes
    (plane_at i (foldl add_word (foldl add_word (0,0,0) inside) external)) =
    min 4 (length (filter id (map (\<lambda>n. bit n i) inside)) +
      length (filter id (map (\<lambda>n. bit n i) external)))"
proof -
  have "decode_planes
      (plane_at i (foldl add_word (foldl add_word (0,0,0) inside) external)) =
    min 4 (decode_planes (plane_at i (foldl add_word (0,0,0) inside)) +
      length (filter id (map (\<lambda>n. bit n i) external)))"
    by (simp only: fold_word_bits[OF assms] decode_fold_plane)
  then show ?thesis
    by (simp only: saturated_word_neighbour_count[OF assms] saturate_then_add)
qed

lemma saturated_plane_rule:
  "(case s of (a,b,c) \<Rightarrow> \<not> c \<and> b \<and> (a \<or> alive)) =
    (decode_planes s = 3 \<or> (alive \<and> decode_planes s = 2))"
proof -
  obtain a b c where "s = (a,b,c)" by (cases s) auto
  then show ?thesis by (cases a; cases b; cases c; cases alive)
    (simp_all add: decode_planes_def)
qed

definition valid_saturated_planes :: "bool \<times> bool \<times> bool \<Rightarrow> bool" where
  "valid_saturated_planes s \<longleftrightarrow>
    (case s of (a,b,c) \<Rightarrow> c \<longrightarrow> \<not> a \<and> \<not> b)"

lemma add_plane_valid:
  "valid_saturated_planes (add_plane s n)"
proof -
  obtain a b c where "s = (a,b,c)" by (cases s) auto
  then show ?thesis by (cases a; cases b; cases c; cases n)
    (simp_all add: add_plane_def valid_saturated_planes_def Let_def)
qed

lemma add_plane_false_valid:
  assumes "valid_saturated_planes s"
  shows "add_plane s False = s"
proof -
  obtain a b c where "s = (a,b,c)" by (cases s) auto
  with assms show ?thesis by (cases a; cases b; cases c)
    (simp_all add: add_plane_def valid_saturated_planes_def Let_def)
qed

lemma fold_plane_valid:
  assumes "valid_saturated_planes s"
  shows "valid_saturated_planes (foldl add_plane s ns)"
  using assms by (induction ns arbitrary: s) (simp_all add: add_plane_valid)

lemma zero_word_fold_valid:
  assumes "i < 64"
  shows "valid_saturated_planes (plane_at i (foldl add_word (0,0,0) ns))"
proof -
  have zero: "valid_saturated_planes (False,False,False)"
    by (simp add: valid_saturated_planes_def)
  have "valid_saturated_planes
      (foldl add_plane (False,False,False) (map (\<lambda>n. bit n i) ns))"
    by (rule fold_plane_valid[OF zero])
  moreover have "plane_at i (foldl add_word (0,0,0) ns) =
      foldl add_plane (False,False,False) (map (\<lambda>n. bit n i) ns)"
    using fold_word_bits[OF assms, where s="(0,0,0)" and ns=ns]
    by (simp add: plane_at_def)
  ultimately show ?thesis by simp
qed

lemma saturated_word_external_rule:
  fixes inside external :: "64 word list" and alive :: "64 word"
  assumes "i < 64"
  defines "planes \<equiv> foldl add_word (foldl add_word (0,0,0) inside) external"
  shows "bit (case planes of (a,b,c) \<Rightarrow> (NOT c AND b) AND (a OR alive)) i =
    life_rule (bit alive i)
      (map (\<lambda>n. bit n i) inside @ map (\<lambda>n. bit n i) external)"
proof -
  have count: "decode_planes (plane_at i planes) =
    min 4 (length (filter id (map (\<lambda>n. bit n i) inside)) +
      length (filter id (map (\<lambda>n. bit n i) external)))"
    unfolding planes_def by (rule saturated_word_external_neighbours[OF assms(1)])
  have result: "bit (case planes of (a,b,c) \<Rightarrow> (NOT c AND b) AND (a OR alive)) i =
    (decode_planes (plane_at i planes) = 3 \<or>
      (bit alive i \<and> decode_planes (plane_at i planes) = 2))"
    using word_result_bit[OF assms(1), where alive=alive and s=planes]
      saturated_plane_rule[where s="plane_at i planes" and alive="bit alive i"]
    by simp
  show ?thesis using result count
    by (auto simp: life_rule_def filter_append min_def; arith)
qed

lemma disjoint_neighbour_counts:
  assumes "length inside = length outside"
    and "\<forall>(a,b) \<in> set (zip inside outside). \<not> (a \<and> b)"
  shows "length (filter id (map (\<lambda>(a,b). a \<or> b) (zip inside outside))) =
    length (filter id inside) + length (filter id outside)"
  using assms
proof (induction inside arbitrary: outside)
  case Nil
  then show ?case by (cases outside) simp_all
next
  case (Cons a inside)
  then obtain b rest where outside: "outside = b # rest" by (cases outside) auto
  have lengths: "length inside = length rest" using Cons.prems outside by simp
  have disjoint: "\<forall>(x,y) \<in> set (zip inside rest). \<not> (x \<and> y)"
    using Cons.prems outside by simp
  have head: "\<not> (a \<and> b)" using Cons.prems outside by simp
  have tail: "length (filter id (map (\<lambda>(x,y). x \<or> y) (zip inside rest))) =
      length (filter id inside) + length (filter id rest)"
    by (rule Cons.IH[OF lengths disjoint])
  show ?case using head tail unfolding outside
    by (cases a; cases b; simp_all add: comp_def id_def)
qed

lemma life_rule_disjoint_neighbours:
  assumes "length inside = length outside"
    and "\<forall>(a,b) \<in> set (zip inside outside). \<not> (a \<and> b)"
  shows "life_rule alive (inside @ replicate (length (filter id outside)) True) =
    life_rule alive (map (\<lambda>(a,b). a \<or> b) (zip inside outside))"
  using disjoint_neighbour_counts[OF assms]
  by (simp add: life_rule_def filter_append)

lemma saturated_partial_count_rule:
  fixes inside external :: nat
  shows "(min 4 inside + external = 3 \<or>
          (alive \<and> min 4 inside + external = 2)) \<longleftrightarrow>
         (inside + external = 3 \<or> (alive \<and> inside + external = 2))"
  by (rule saturated_count_preserves_boundary_step)

end
