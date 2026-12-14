theory H2_Halo
  imports "Packed_Join.Separator_Circuit"
begin

type_synonym h2_cell = "int \<times> int"
type_synonym h2_grid = "h2_cell \<Rightarrow> bool"

lemma h2_ticks_add:
  "synchronous_ticks (m + n) g = synchronous_ticks m (synchronous_ticks n g)"
  by (induction m) simp_all

lemma h2_two_ticks_persist:
  assumes "synchronous_ticks 2 g = synchronous_ticks 2 h" "2 \<le> n"
  shows "synchronous_ticks n g = synchronous_ticks n h"
proof -
  have eq: "synchronous_ticks (n - 2 + 2) g = synchronous_ticks (n - 2 + 2) h"
    using assms(1) by (simp only: h2_ticks_add)
  have horizon: "n - 2 + 2 = n" using assms(2) by arith
  show ?thesis using eq by (simp only: horizon)
qed

definition h2_span :: "nat \<Rightarrow> h2_cell \<Rightarrow> h2_cell \<Rightarrow> bool" where
  "h2_span n p q \<longleftrightarrow>
    fst p - int n \<le> fst q \<and> fst q \<le> fst p + int n \<and>
    snd p - int n \<le> snd q \<and> snd q \<le> snd p + int n"

lemma h2_span_step:
  assumes "q \<in> neighbourhood p" "h2_span n q r"
  shows "h2_span (Suc n) p r"
  using assms by (cases p; cases q) (auto simp: neighbourhood_def h2_span_def; arith)

lemma h2_ticks_locality:
  assumes "\<And>q. h2_span n p q \<Longrightarrow> g q = h q"
  shows "synchronous_ticks n g p = synchronous_ticks n h p"
  using assms
proof (induction n arbitrary: p)
  case 0
  show ?case using "0.prems"[of p] by (simp add: h2_span_def)
next
  case (Suc n)
  have "synchronous_step (synchronous_ticks n g) p =
      synchronous_step (synchronous_ticks n h) p"
  proof (rule synchronous_locality)
    fix q assume along: "q \<in> neighbourhood p"
    show "synchronous_ticks n g q = synchronous_ticks n h q"
    proof (rule Suc.IH)
      fix r assume rest: "h2_span n q r"
      show "g r = h r" by (rule Suc.prems, rule h2_span_step[OF along rest])
    qed
  qed
  then show ?case by simp
qed

definition h2_clear :: "h2_cell set \<Rightarrow> h2_grid \<Rightarrow> h2_grid" where
  "h2_clear A g p \<longleftrightarrow> p \<notin> A \<and> g p"

definition h2_replace :: "h2_cell set \<Rightarrow> h2_grid \<Rightarrow> h2_grid \<Rightarrow> h2_grid" where
  "h2_replace A g exterior p \<longleftrightarrow> (if p \<in> A then g p else exterior p)"

definition h2_certificate :: "h2_cell set \<Rightarrow> h2_grid \<Rightarrow> bool" where
  "h2_certificate A g \<longleftrightarrow> (\<forall>exterior.
    synchronous_ticks 2 (h2_replace A g exterior) =
    synchronous_ticks 2 (h2_clear A exterior))"

lemma h2_certificate_depends_only_inside:
  assumes "h2_certificate A g" "\<And>p. p \<in> A \<Longrightarrow> g p = h p"
  shows "h2_certificate A h"
proof -
  have equal: "h2_replace A g exterior = h2_replace A h exterior" for exterior
    by (rule ext) (auto simp: h2_replace_def assms(2))
  show ?thesis using assms(1) equal unfolding h2_certificate_def by metis
qed

lemma h2_certified_clear:
  assumes "h2_certificate A g"
  shows "synchronous_ticks 2 g = synchronous_ticks 2 (h2_clear A g)"
proof -
  have same: "h2_replace A g g = g"
    by (rule ext) (simp add: h2_replace_def)
  show ?thesis using assms unfolding h2_certificate_def
    by (metis same)
qed

definition h2_shift :: "h2_cell \<Rightarrow> h2_cell \<Rightarrow> h2_cell" where
  "h2_shift s p = (fst s + fst p, snd s + snd p)"

lemma h2_step_shift:
  "synchronous_step (g \<circ> h2_shift s) p = synchronous_step g (h2_shift s p)"
proof -
  have plus: "a + (b + 1) = a + b + 1" for a b :: int by arith
  have minus: "a + (b - 1) = a + b - 1" for a b :: int by arith
  show ?thesis by (cases p)
    (simp only: synchronous_step_def h2_shift_def fst_conv snd_conv prod.case comp_apply plus minus)
qed

lemma h2_ticks_shift:
  "synchronous_ticks n (g \<circ> h2_shift s) p =
    synchronous_ticks n g (h2_shift s p)"
proof (induction n arbitrary: p)
  case 0
  then show ?case by simp
next
  case (Suc n)
  have "synchronous_ticks n (g \<circ> h2_shift s) = synchronous_ticks n g \<circ> h2_shift s"
    by (rule ext) (simp only: Suc.IH comp_apply)
  then show ?case by (simp only: synchronous_ticks.simps h2_step_shift)
qed

lemma h2_certificate_shift:
  assumes "h2_certificate A (g \<circ> h2_shift s)"
  shows "h2_certificate (h2_shift s ` A) g"
  unfolding h2_certificate_def
proof (intro allI ext)
  fix exterior p
  let ?shift = "h2_shift s"
  let ?q = "(fst p - fst s, snd p - snd s)"
  let ?B = "?shift ` A"
  have image: "?shift ?q = p" by (cases p) (simp add: h2_shift_def)
  have inj: "inj ?shift" by (rule injI) (auto simp: h2_shift_def prod_eq_iff)
  have placed: "h2_replace ?B g exterior \<circ> ?shift =
      h2_replace A (g \<circ> ?shift) (exterior \<circ> ?shift)"
    using inj by (auto simp: fun_eq_iff h2_replace_def inj_def)
  have cleared: "h2_clear ?B exterior \<circ> ?shift = h2_clear A (exterior \<circ> ?shift)"
    using inj by (auto simp: fun_eq_iff h2_clear_def inj_def)
  have same: "synchronous_ticks 2 (h2_replace A (g \<circ> ?shift) (exterior \<circ> ?shift)) ?q =
      synchronous_ticks 2 (h2_clear A (exterior \<circ> ?shift)) ?q"
    using assms unfolding h2_certificate_def by metis
  show "synchronous_ticks 2 (h2_replace ?B g exterior) p =
      synchronous_ticks 2 (h2_clear ?B exterior) p"
    using same by (simp only: placed[symmetric] cleared[symmetric] h2_ticks_shift image)
qed

fun h2_disjoint_tiles :: "h2_cell set list \<Rightarrow> bool" where
  "h2_disjoint_tiles [] = True"
| "h2_disjoint_tiles (A # rest) =
    ((\<forall>B \<in> set rest. A \<inter> B = {}) \<and> h2_disjoint_tiles rest)"

lemma h2_disjoint_substitution:
  assumes "\<forall>A \<in> set tiles. h2_certificate A g" "h2_disjoint_tiles tiles"
  shows "synchronous_ticks 2 g = synchronous_ticks 2 (h2_clear (\<Union>(set tiles)) g)"
  using assms
proof (induction tiles arbitrary: g)
  case Nil
  have "h2_clear {} g = g" by (rule ext) (simp add: h2_clear_def)
  then show ?case by simp
next
  case (Cons A rest)
  let ?next = "h2_clear A g"
  have "h2_certificate A g" using Cons.prems(1) by simp
  then have head: "synchronous_ticks 2 g = synchronous_ticks 2 ?next"
    by (rule h2_certified_clear)
  have tail_certs: "\<forall>B \<in> set rest. h2_certificate B ?next"
  proof (intro ballI)
    fix B assume within: "B \<in> set rest"
    have cert: "h2_certificate B g" using Cons.prems(1) within by simp
    have same: "\<And>p. p \<in> B \<Longrightarrow> g p = ?next p"
      using Cons.prems(2) within by (auto simp: h2_clear_def)
    show "h2_certificate B ?next" by (rule h2_certificate_depends_only_inside[OF cert same])
  qed
  have disjoint: "h2_disjoint_tiles rest" using Cons.prems(2) by simp
  have clear: "h2_clear (\<Union>(set rest)) ?next = h2_clear (\<Union>(set (A # rest))) g"
    by (rule ext) (auto simp: h2_clear_def)
  show ?case using head Cons.IH[OF tail_certs disjoint] clear by simp
qed

definition h2_parent_box :: "int \<Rightarrow> h2_cell \<Rightarrow> bool" where
  "h2_parent_box m p \<longleftrightarrow>
    0 \<le> fst p \<and> fst p < 4*m \<and> 0 \<le> snd p \<and> snd p < 4*m"

definition h2_centered_crop :: "int \<Rightarrow> h2_cell \<Rightarrow> bool" where
  "h2_centered_crop m p \<longleftrightarrow>
    m \<le> fst p \<and> fst p < 3*m \<and> m \<le> snd p \<and> snd p < 3*m"

lemma h2_centered_halo:
  assumes "h2_centered_crop m p" "int n \<le> m" "h2_span n p q"
  shows "h2_parent_box m q"
  using assms unfolding h2_centered_crop_def h2_span_def h2_parent_box_def
  by (auto; arith)

lemma h2_zero_world:
  "synchronous_ticks n (\<lambda>_. False) = (\<lambda>_. False)"
proof (induction n)
  case 0
  show ?case by simp
next
  case (Suc n)
  show ?case using Suc.IH
    by (auto simp: fun_eq_iff synchronous_step_def life_rule_def split: prod.splits)
qed

theorem h2_disjoint_certified_empty_crop:
  assumes certs: "\<forall>A \<in> set tiles. h2_certificate A g"
    and disjoint: "h2_disjoint_tiles tiles"
    and cover: "\<And>q. h2_parent_box m q \<Longrightarrow> q \<in> \<Union>(set tiles)"
    and time: "2 \<le> n" "int n \<le> m"
    and center: "h2_centered_crop m p"
  shows "\<not> synchronous_ticks n g p"
proof -
  let ?cleared = "h2_clear (\<Union>(set tiles)) g"
  have same: "synchronous_ticks n g = synchronous_ticks n ?cleared"
    by (rule h2_two_ticks_persist[OF h2_disjoint_substitution[OF certs disjoint] time(1)])
  have zero: "synchronous_ticks n ?cleared p = synchronous_ticks n (\<lambda>_. False) p"
  proof (rule h2_ticks_locality)
    fix q assume near: "h2_span n p q"
    have "q \<in> \<Union>(set tiles)" by (rule cover, rule h2_centered_halo[OF center time(2) near])
    then show "?cleared q = False" by (simp add: h2_clear_def)
  qed
  show ?thesis using same zero by (simp add: h2_zero_world)
qed


lemma h2_disjoint_parent_certificate:
  assumes certs: "\<forall>A \<in> set tiles. h2_certificate A g"
    and disjoint: "h2_disjoint_tiles tiles"
  shows "h2_certificate (\<Union>(set tiles)) g"
  unfolding h2_certificate_def
proof
  fix exterior
  let ?A = "\<Union>(set tiles)"
  let ?parent = "h2_replace ?A g exterior"
  have children: "\<forall>B \<in> set tiles. h2_certificate B ?parent"
  proof (intro ballI)
    fix B assume within: "B \<in> set tiles"
    have child: "h2_certificate B g" using certs within by auto
    have "B \<subseteq> ?A" using within by blast
    then have agrees: "\<And>p. p \<in> B \<Longrightarrow> g p = ?parent p"
      by (auto simp: h2_replace_def)
    show "h2_certificate B ?parent" by (rule h2_certificate_depends_only_inside[OF child agrees])
  qed
  have clear: "h2_clear ?A ?parent = h2_clear ?A exterior"
    by (rule ext) (auto simp: h2_clear_def h2_replace_def)
  show "synchronous_ticks 2 ?parent = synchronous_ticks 2 (h2_clear ?A exterior)"
    using h2_disjoint_substitution[OF children disjoint] clear by simp
qed

lemma h2_four_child_certificates:
  assumes "h2_certificate A g" "h2_certificate B g" "h2_certificate C g" "h2_certificate D g"
    and "h2_disjoint_tiles [A,B,C,D]"
  shows "h2_certificate (A \<union> B \<union> C \<union> D) g"
  using h2_disjoint_parent_certificate[of "[A,B,C,D]" g] assms
  by (auto simp: Un_assoc)

definition h2_square :: "int \<Rightarrow> int \<Rightarrow> int \<Rightarrow> h2_cell set" where
  "h2_square x y w = {p. x \<le> fst p \<and> fst p < x + w \<and>
    y \<le> snd p \<and> snd p < y + w}"

lemma h2_square_shift:
  "h2_shift (x,y) ` h2_square 0 0 w = h2_square x y w"
proof (rule set_eqI, rule iffI)
  fix p
  assume "p \<in> h2_shift (x,y) ` h2_square 0 0 w"
  then show "p \<in> h2_square x y w" by (auto simp: h2_square_def h2_shift_def)
next
  fix p
  assume "p \<in> h2_square x y w"
  then have inside: "(fst p - x, snd p - y) \<in> h2_square 0 0 w"
    by (auto simp: h2_square_def; arith)
  have image: "h2_shift (x,y) (fst p - x, snd p - y) = p"
    by (cases p) (simp add: h2_shift_def)
  have "h2_shift (x,y) (fst p - x, snd p - y) \<in> h2_shift (x,y) ` h2_square 0 0 w"
    by (rule imageI[OF inside])
  then show "p \<in> h2_shift (x,y) ` h2_square 0 0 w"
    by (simp only: image)
qed

lemma h2_quadrant_certificate:
  assumes "h2_certificate (h2_square x y w) g"
    "h2_certificate (h2_square (x+w) y w) g"
    "h2_certificate (h2_square x (y+w) w) g"
    "h2_certificate (h2_square (x+w) (y+w) w) g"
  shows "h2_certificate (h2_square x y (2*w)) g"
proof -
  let ?A = "h2_square x y w"
  let ?B = "h2_square (x+w) y w"
  let ?C = "h2_square x (y+w) w"
  let ?D = "h2_square (x+w) (y+w) w"
  have disjoint: "h2_disjoint_tiles [?A,?B,?C,?D]"
    by (auto simp: h2_square_def)
  have tiles: "?A \<union> ?B \<union> ?C \<union> ?D = h2_square x y (2*w)"
    by (auto simp: h2_square_def; arith)
  show ?thesis using h2_four_child_certificates[OF assms disjoint] tiles by simp
qed

lemma h2_power_horizon:
  fixes level k :: nat
  assumes "3 \<le> level" "1 \<le> k" "k \<le> level - 2"
  shows "2 \<le> (2::nat)^k" "int ((2::nat)^k) \<le> int ((2::nat)^(level - 2))"
proof -
  have "(2::nat)^(1::nat) \<le> (2::nat)^k" by (rule power_increasing[OF assms(2)]) simp
  then show "2 \<le> (2::nat)^k" by simp
  have "(2::nat)^k \<le> (2::nat)^(level - 2)" by (rule power_increasing[OF assms(3)]) simp
  then show "int ((2::nat)^k) \<le> int ((2::nat)^(level - 2))" by simp
qed

theorem h2_certified_power_crop:
  fixes level k :: nat
  assumes "3 \<le> level" "1 \<le> k" "k \<le> level - 2"
    and cert: "h2_certificate {q. h2_parent_box (int (2 ^ (level - 2) :: nat)) q} g"
    and center: "h2_centered_crop (int (2 ^ (level - 2) :: nat)) p"
  shows "\<not> synchronous_ticks (2 ^ k) g p"
proof -
  let ?m = "int (2 ^ (level - 2) :: nat)"
  let ?A = "{q. h2_parent_box ?m q}"
  show ?thesis
    by (rule h2_disjoint_certified_empty_crop[where tiles="[?A]" and m="?m"])
       (use cert h2_power_horizon[OF assms(1-3)] center in auto)
qed

end
