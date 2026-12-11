theory H2_Factored
  imports "Packed_Join.Separator_Circuit"
begin

definition h2_hole :: "(int \<times> int) \<Rightarrow> bool" where
 "h2_hole p \<longleftrightarrow> p = (2,2) \<or> p = (3,3) \<or> p = (4,4) \<or> p = (5,2)"

definition h2_tile :: "(int \<times> int) \<Rightarrow> bool" where
 "h2_tile p \<longleftrightarrow> 0 \<le> fst p \<and> fst p < 8 \<and> 0 \<le> snd p \<and> snd p < 8"

definition h2_interior :: "(int \<times> int) \<Rightarrow> bool" where
 "h2_interior p \<longleftrightarrow> 0 < fst p \<and> fst p < 7 \<and> 0 < snd p \<and> snd p < 7"

definition h2_world :: "((int \<times> int) \<Rightarrow> bool) \<Rightarrow> ((int \<times> int) \<Rightarrow> bool) \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
 "h2_world exterior free p \<longleftrightarrow> (if h2_tile p then h2_hole p \<and> free p else exterior p)"

lemma h2_first_1_1:
  "\<not> synchronous_step (h2_world exterior free) (1,1)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_1_2:
  "\<not> synchronous_step (h2_world exterior free) (1,2)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_1_3:
  "\<not> synchronous_step (h2_world exterior free) (1,3)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_1_4:
  "\<not> synchronous_step (h2_world exterior free) (1,4)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_1_5:
  "\<not> synchronous_step (h2_world exterior free) (1,5)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_1_6:
  "\<not> synchronous_step (h2_world exterior free) (1,6)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_2_1:
  "\<not> synchronous_step (h2_world exterior free) (2,1)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_2_2:
  "\<not> synchronous_step (h2_world exterior free) (2,2)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_2_3:
  "\<not> synchronous_step (h2_world exterior free) (2,3)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_2_4:
  "\<not> synchronous_step (h2_world exterior free) (2,4)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_2_5:
  "\<not> synchronous_step (h2_world exterior free) (2,5)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_2_6:
  "\<not> synchronous_step (h2_world exterior free) (2,6)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_3_1:
  "\<not> synchronous_step (h2_world exterior free) (3,1)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_3_2:
  "\<not> synchronous_step (h2_world exterior free) (3,2)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_3_4:
  "\<not> synchronous_step (h2_world exterior free) (3,4)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_3_5:
  "\<not> synchronous_step (h2_world exterior free) (3,5)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_3_6:
  "\<not> synchronous_step (h2_world exterior free) (3,6)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_4_1:
  "\<not> synchronous_step (h2_world exterior free) (4,1)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_4_2:
  "\<not> synchronous_step (h2_world exterior free) (4,2)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_4_4:
  "\<not> synchronous_step (h2_world exterior free) (4,4)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_4_5:
  "\<not> synchronous_step (h2_world exterior free) (4,5)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_4_6:
  "\<not> synchronous_step (h2_world exterior free) (4,6)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_5_1:
  "\<not> synchronous_step (h2_world exterior free) (5,1)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_5_2:
  "\<not> synchronous_step (h2_world exterior free) (5,2)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_5_3:
  "\<not> synchronous_step (h2_world exterior free) (5,3)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_5_4:
  "\<not> synchronous_step (h2_world exterior free) (5,4)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_5_5:
  "\<not> synchronous_step (h2_world exterior free) (5,5)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_5_6:
  "\<not> synchronous_step (h2_world exterior free) (5,6)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_6_1:
  "\<not> synchronous_step (h2_world exterior free) (6,1)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_6_2:
  "\<not> synchronous_step (h2_world exterior free) (6,2)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_6_3:
  "\<not> synchronous_step (h2_world exterior free) (6,3)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_6_4:
  "\<not> synchronous_step (h2_world exterior free) (6,4)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_6_5:
  "\<not> synchronous_step (h2_world exterior free) (6,5)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_6_6:
  "\<not> synchronous_step (h2_world exterior free) (6,6)"
  by (auto simp: synchronous_step_def h2_world_def h2_tile_def h2_hole_def life_rule_def split: if_splits)

lemma h2_first_shape:
  assumes "h2_interior p"
  shows "synchronous_step (h2_world exterior free) p =
    ((p = (3,3) \<and> synchronous_step (h2_world exterior free) (3,3)) \<or>
     (p = (4,3) \<and> synchronous_step (h2_world exterior free) (4,3)))"
proof -
  obtain x y where p: "p = (x,y)" by (cases p) auto
  have xs: "x = 1 \<or> x = 2 \<or> x = 3 \<or> x = 4 \<or> x = 5 \<or> x = 6" using assms unfolding p h2_interior_def by (auto; arith)
  have ys: "y = 1 \<or> y = 2 \<or> y = 3 \<or> y = 4 \<or> y = 5 \<or> y = 6" using assms unfolding p h2_interior_def by (auto; arith)
  show ?thesis using xs ys unfolding p
    by (elim disjE; hypsubst; simp only: h2_first_1_1 h2_first_1_2 h2_first_1_3 h2_first_1_4 h2_first_1_5 h2_first_1_6 h2_first_2_1 h2_first_2_2 h2_first_2_3 h2_first_2_4 h2_first_2_5 h2_first_2_6 h2_first_3_1 h2_first_3_2 h2_first_3_4 h2_first_3_5 h2_first_3_6 h2_first_4_1 h2_first_4_2 h2_first_4_4 h2_first_4_5 h2_first_4_6 h2_first_5_1 h2_first_5_2 h2_first_5_3 h2_first_5_4 h2_first_5_5 h2_first_5_6 h2_first_6_1 h2_first_6_2 h2_first_6_3 h2_first_6_4 h2_first_6_5 h2_first_6_6 simp_thms; simp)
qed

lemma h2_first_outside_agrees:
  assumes "\<not> h2_interior p"
  shows "synchronous_step (h2_world exterior a) p = synchronous_step (h2_world exterior b) p"
proof (rule synchronous_locality)
  fix q assume q: "q \<in> neighbourhood p"
  have "\<not> h2_hole q" using assms q
    by (cases p; cases q) (auto simp: h2_hole_def h2_interior_def neighbourhood_def; arith)
  then show "h2_world exterior a q = h2_world exterior b q" by (simp add: h2_world_def)
qed

lemma h2_first_equal_off_special:
  assumes "p \<noteq> (3,3)" "p \<noteq> (4,3)"
  shows "synchronous_step (h2_world exterior a) p = synchronous_step (h2_world exterior b) p"
proof (cases "h2_interior p")
  case True
  show ?thesis using h2_first_shape[OF True, where exterior=exterior and free=a] h2_first_shape[OF True, where exterior=exterior and free=b] assms by simp
next
  case False
  show ?thesis by (rule h2_first_outside_agrees[OF False])
qed

lemma h2_second_2_2:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (2,2)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_2_3:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (2,3)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_2_4:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (2,4)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_3_2:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (3,2)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_3_3:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (3,3)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_3_4:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (3,4)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_4_2:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (4,2)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_4_3:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (4,3)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_4_4:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (4,4)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_5_2:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (5,2)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_5_3:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (5,3)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_5_4:
  assumes dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> F q"
  shows "\<not> synchronous_step F (5,4)"
  by (cases "F (3,3)"; cases "F (4,3)"; simp add: synchronous_step_def life_rule_def h2_interior_def dead)

lemma h2_second_near_dead:
  assumes near: "(3,3) \<in> neighbourhood p \<or> (4,3) \<in> neighbourhood p"
  shows "\<not> synchronous_step (synchronous_step (h2_world exterior free)) p"
proof -
  obtain x y where p: "p = (x,y)" by (cases p) auto
  have bounds: "2 \<le> x" "x \<le> 5" "2 \<le> y" "y \<le> 4"
    using near unfolding p neighbourhood_def by (auto; arith)+
  have xs: "x = 2 \<or> x = 3 \<or> x = 4 \<or> x = 5" using bounds by arith
  have ys: "y = 2 \<or> y = 3 \<or> y = 4" using bounds by arith
  have dead: "\<And>q. h2_interior q \<Longrightarrow> q \<noteq> (3,3) \<Longrightarrow> q \<noteq> (4,3) \<Longrightarrow> \<not> synchronous_step (h2_world exterior free) q"
    using h2_first_shape[where exterior=exterior and free=free] by auto
  show ?thesis using xs ys unfolding p
    by (elim disjE; hypsubst; simp only: h2_second_2_2[OF dead] h2_second_2_3[OF dead] h2_second_2_4[OF dead] h2_second_3_2[OF dead] h2_second_3_3[OF dead] h2_second_3_4[OF dead] h2_second_4_2[OF dead] h2_second_4_3[OF dead] h2_second_4_4[OF dead] h2_second_5_2[OF dead] h2_second_5_3[OF dead] h2_second_5_4[OF dead] simp_thms)
qed

theorem h2_base_global_two_step:
  "synchronous_ticks 2 (h2_world exterior a) p = synchronous_ticks 2 (h2_world exterior b) p"
proof (cases "(3,3) \<in> neighbourhood p \<or> (4,3) \<in> neighbourhood p")
  case True
  show ?thesis using h2_second_near_dead[OF True, where exterior=exterior and free=a]
      h2_second_near_dead[OF True, where exterior=exterior and free=b]
    by (simp only: numeral_2_eq_2 synchronous_ticks.simps)
next
  case False
  have agree: "synchronous_step (h2_world exterior a) q = synchronous_step (h2_world exterior b) q"
    if "q \<in> neighbourhood p" for q
  proof (rule h2_first_equal_off_special)
    show "q \<noteq> (3,3)" "q \<noteq> (4,3)" using False that by auto
  qed
  have "synchronous_step (synchronous_step (h2_world exterior a)) p =
      synchronous_step (synchronous_step (h2_world exterior b)) p"
    by (rule synchronous_locality[OF agree])
  then show ?thesis by (simp only: numeral_2_eq_2 synchronous_ticks.simps)
qed

end
