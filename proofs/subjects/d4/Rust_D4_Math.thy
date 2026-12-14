theory Rust_D4_Math
  imports "Packed_Join.Separator_Circuit" "Packed_Join.Separator_Geometry"
begin

fun separator_inverse_symmetry :: "symmetry \<Rightarrow> symmetry" where
  "separator_inverse_symmetry R90 = R270"
| "separator_inverse_symmetry R270 = R90"
| "separator_inverse_symmetry s = s"

definition separator_neighbours :: "(int \<times> int) \<Rightarrow> (int \<times> int) list" where
  "separator_neighbours p = (case p of (x,y) \<Rightarrow>
    [(x-1,y-1), (x,y-1), (x+1,y-1), (x-1,y),
     (x+1,y), (x-1,y+1), (x,y+1), (x+1,y+1)])"

lemma separator_neighbours_set:
  "set (separator_neighbours p) = {q. chebyshev_tie p q \<and> q \<noteq> p}"
proof (rule set_eqI)
  fix q :: "int \<times> int"
  obtain x y :: int where p: "p = (x,y)" by (cases p) auto
  obtain u v :: int where q: "q = (u,v)" by (cases q) auto
  have horizontal: "abs (x-u) \<le> 1 \<longleftrightarrow>
      (u = x-1 \<or> u = x \<or> u = x+1)"
  proof
    assume "abs (x-u) \<le> 1"
    then have "-1 \<le> x-u" "x-u \<le> 1" by (simp_all add: abs_le_iff)
    then show "u = x-1 \<or> u = x \<or> u = x+1" by arith
  next
    assume "u = x-1 \<or> u = x \<or> u = x+1"
    then show "abs (x-u) \<le> 1" by (auto simp: abs_le_iff; arith)
  qed
  have vertical: "abs (y-v) \<le> 1 \<longleftrightarrow>
      (v = y-1 \<or> v = y \<or> v = y+1)"
  proof
    assume "abs (y-v) \<le> 1"
    then have "-1 \<le> y-v" "y-v \<le> 1" by (simp_all add: abs_le_iff)
    then show "v = y-1 \<or> v = y \<or> v = y+1" by arith
  next
    assume "v = y-1 \<or> v = y \<or> v = y+1"
    then show "abs (y-v) \<le> 1" by (auto simp: abs_le_iff; arith)
  qed
  have x_centre: "u = x-1 \<or> u = x+1 \<Longrightarrow> u \<noteq> x" by arith
  have y_centre: "v = y-1 \<or> v = y+1 \<Longrightarrow> v \<noteq> y" by arith
  show "q \<in> set (separator_neighbours p) \<longleftrightarrow>
      q \<in> {q. chebyshev_tie p q \<and> q \<noteq> p}"
    unfolding p q separator_neighbours_def chebyshev_tie_def
    using x_centre y_centre
    by (simp only: case_prod_conv fst_conv snd_conv mem_Collect_eq
        set_simps insert_iff empty_iff prod.inject horizontal vertical; blast)
qed

lemma separator_neighbours_distinct: "distinct (separator_neighbours p)"
  by (cases p) (simp add: separator_neighbours_def)

lemma separator_step_as_card:
  "synchronous_step g p =
    (card {q \<in> set (separator_neighbours p). g q} = 3 \<or>
      (g p \<and> card {q \<in> set (separator_neighbours p). g q} = 2))"
proof -
  have distinct: "distinct (filter g (separator_neighbours p))"
    using separator_neighbours_distinct[of p] by simp
  have count: "card {q \<in> set (separator_neighbours p). g q} =
      length (filter g (separator_neighbours p))"
    using distinct_card[OF distinct] by simp
  show ?thesis using count
    by (cases p) (simp add: synchronous_step_def life_rule_def separator_neighbours_def)
qed

lemma separator_integer_action_inverse:
  "integer_square_map (separator_inverse_symmetry s) l (integer_square_map s l p) = p"
  "integer_square_map s l (integer_square_map (separator_inverse_symmetry s) l p) = p"
  by (cases s; cases p; simp add: integer_square_map_def Let_def)+

lemma separator_integer_action_injective:
  "inj (integer_square_map s l)"
  by (rule injI) (metis separator_integer_action_inverse(1))

lemma separator_neighbours_transport:
  "integer_square_map s l ` set (separator_neighbours p) =
    set (separator_neighbours (integer_square_map s l p))"
proof (rule set_eqI, rule iffI)
  fix q
  assume "q \<in> integer_square_map s l ` set (separator_neighbours p)"
  then obtain r where r: "r \<in> set (separator_neighbours p)"
    and q: "q = integer_square_map s l r" by blast
  have tie: "chebyshev_tie p r" and unequal: "r \<noteq> p"
    using r by (auto simp: separator_neighbours_set)
  have moved_tie: "chebyshev_tie (integer_square_map s l p) (integer_square_map s l r)"
    using tie square_map_preserves_ties[where s=s and l=l and p=p and q=r] by blast
  have moved_unequal: "integer_square_map s l r \<noteq> integer_square_map s l p"
    using unequal separator_integer_action_injective[of s l] by (meson injD)
  show "q \<in> set (separator_neighbours (integer_square_map s l p))"
    using q moved_tie moved_unequal by (simp add: separator_neighbours_set)
next
  fix q
  assume q: "q \<in> set (separator_neighbours (integer_square_map s l p))"
  let ?r = "integer_square_map (separator_inverse_symmetry s) l q"
  have image: "integer_square_map s l ?r = q"
    by (rule separator_integer_action_inverse(2))
  have moved_tie: "chebyshev_tie (integer_square_map s l p) (integer_square_map s l ?r)"
    and moved_unequal: "integer_square_map s l ?r \<noteq> integer_square_map s l p"
    using q image by (auto simp: separator_neighbours_set)
  have tie: "chebyshev_tie p ?r"
    using moved_tie square_map_preserves_ties[where s=s and l=l and p=p and q="?r"] by blast
  have unequal: "?r \<noteq> p" using moved_unequal by auto
  have preimage: "?r \<in> set (separator_neighbours p)"
    using tie unequal by (simp add: separator_neighbours_set)
  have "integer_square_map s l ?r \<in> integer_square_map s l ` set (separator_neighbours p)"
    by (rule imageI[OF preimage])
  then show "q \<in> integer_square_map s l ` set (separator_neighbours p)"
    by (simp only: image)
qed

lemma separator_synchronous_step_d4:
  assumes action: "\<And>q. q = p \<or> q \<in> set (separator_neighbours p) \<Longrightarrow>
    moved (integer_square_map s l q) = original q"
  shows "synchronous_step moved (integer_square_map s l p) = synchronous_step original p"
proof -
  let ?f = "integer_square_map s l"
  let ?source = "{q \<in> set (separator_neighbours p). original q}"
  have inj: "inj ?f" by (rule separator_integer_action_injective)
  have selected: "{q \<in> set (separator_neighbours (?f p)). moved q} = ?f ` ?source"
  proof (rule set_eqI, rule iffI)
    fix q
    assume q: "q \<in> {q \<in> set (separator_neighbours (?f p)). moved q}"
    have "q \<in> ?f ` set (separator_neighbours p)"
      using q separator_neighbours_transport[where s=s and l=l and p=p] by blast
    then obtain r where r: "r \<in> set (separator_neighbours p)" and qeq: "q = ?f r" by blast
    have "moved (?f r) = original r" by (rule action) (use r in simp)
    with q r qeq show "q \<in> ?f ` ?source" by blast
  next
    fix q
    assume "q \<in> ?f ` ?source"
    then obtain r where r: "r \<in> set (separator_neighbours p)" "original r"
      and qeq: "q = ?f r" by blast
    have "moved (?f r) = original r" by (rule action) (use r in simp)
    moreover have "?f r \<in> set (separator_neighbours (?f p))"
      using r(1) separator_neighbours_transport[where s=s and l=l and p=p] by blast
    ultimately show "q \<in> {q \<in> set (separator_neighbours (?f p)). moved q}"
      using r(2) qeq by simp
  qed
  have inj_on: "inj_on ?f ?source" by (rule inj_on_subset[OF inj]) simp
  have count: "card {q \<in> set (separator_neighbours (?f p)). moved q} = card ?source"
    using selected card_image[OF inj_on] by simp
  have center: "moved (?f p) = original p" by (rule action) simp
  show ?thesis using count center by (simp only: separator_step_as_card)
qed

lemma separator_square8_coordinates:
  assumes "x < 8" "y < 8"
  shows "integer_square_map s 7 (int x,int y) =
    (int (fst (square_map s 8 (x,y))), int (snd (square_map s 8 (x,y))))"
proof -
  have bounds: "x \<le> 7" "y \<le> 7" using assms by arith+
  show ?thesis using bounds
    by (cases s; simp add: integer_square_map_def square_map_def Let_def of_nat_diff)
qed

lemma separator_square8_bounds:
  assumes "x < 8" "y < 8"
  shows "fst (square_map s 8 (x,y)) < 8"
    and "snd (square_map s 8 (x,y)) < 8"
  using assms by (cases s; auto simp: square_map_def Let_def; arith)+

lemma separator_halo_coordinates:
  assumes "x < 10" "y < 10"
  shows "integer_square_map s 7 (int x - 1,int y - 1) =
    (int (fst (square_map s 10 (x,y))) - 1,
     int (snd (square_map s 10 (x,y))) - 1)"
proof -
  have bounds: "x \<le> 9" "y \<le> 9" using assms by arith+
  show ?thesis using bounds
    by (cases s; simp add: integer_square_map_def square_map_def Let_def of_nat_diff; arith)
qed

lemma separator_synchronous_ticks_d4:
  assumes world_action: "\<And>q. moved_world (integer_square_map s l q) = world q"
  shows "synchronous_ticks ticks moved_world (integer_square_map s l p) =
    synchronous_ticks ticks world p"
  using world_action
proof (induction ticks arbitrary: p)
  case 0
  then show ?case by simp
next
  case (Suc ticks)
  have step: "synchronous_step (synchronous_ticks ticks moved_world)
      (integer_square_map s l p) = synchronous_step (synchronous_ticks ticks world) p"
  proof (rule separator_synchronous_step_d4)
    fix q
    assume "q = p \<or> q \<in> set (separator_neighbours p)"
    show "synchronous_ticks ticks moved_world (integer_square_map s l q) =
        synchronous_ticks ticks world q"
      by (rule Suc.IH) (rule Suc.prems)
  qed
  show ?case using step by simp
qed

lemma separator_center_d4_alignment:
  assumes x: "x < 8" and y: "y < 8"
  shows "integer_square_map s 15 (int (x + 4), int (y + 4)) =
    (int (fst (square_map s 8 (x,y)) + 4),
     int (snd (square_map s 8 (x,y)) + 4))"
proof -
  have bounds: "x \<le> 7" "y \<le> 7" using x y by arith+
  show ?thesis using bounds
    by (cases s; simp add: integer_square_map_def square_map_def Let_def of_nat_diff; arith)
qed

end
