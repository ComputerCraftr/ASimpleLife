theory Boundary_Context
  imports Packed_Join
begin

definition parent_tile :: "(int \<times> int) \<Rightarrow> bool" where
  "parent_tile p \<longleftrightarrow> (case p of (x,y) \<Rightarrow> 0 \<le> x \<and> x < 8 \<and> 0 \<le> y \<and> y < 8)"

definition parent_interior :: "(int \<times> int) \<Rightarrow> bool" where
  "parent_interior p \<longleftrightarrow> (case p of (x,y) \<Rightarrow> 0 < x \<and> x < 7 \<and> 0 < y \<and> y < 7)"

lemma interior_reads_only_tile:
  assumes "parent_interior p" "q \<in> neighbourhood p"
  shows "parent_tile q"
  using assms by (cases p; cases q)
    (auto simp: neighbourhood_def parent_interior_def parent_tile_def)

lemma exterior_does_not_read_interior:
  assumes "\<not> parent_tile p" "q \<in> neighbourhood p"
  shows "\<not> parent_interior q"
  using assms by (cases p; cases q)
    (auto simp: neighbourhood_def parent_interior_def parent_tile_def)

lemma interior_ignores_exterior:
  assumes "parent_interior p"
    and "\<And>q. parent_tile q \<Longrightarrow> g q = h q"
  shows "synchronous_step g p = synchronous_step h p"
  by (rule synchronous_locality, rule assms(2), rule interior_reads_only_tile[OF assms(1)])

lemma exterior_reads_only_common_exterior_and_ring:
  assumes outside: "\<not> parent_tile p"
    and same: "\<And>q. \<not> parent_interior q \<Longrightarrow> g q = h q"
  shows "synchronous_step g p = synchronous_step h p"
  by (rule synchronous_locality, rule same, rule exterior_does_not_read_interior[OF outside])

lemma saturated_count_preserves_boundary_step:
  fixes inside external :: nat
  shows "(min 4 inside + external = 3 \<or> (alive \<and> min 4 inside + external = 2))
    \<longleftrightarrow> (inside + external = 3 \<or> (alive \<and> inside + external = 2))"
  by (cases "inside < 4") (auto simp: min_def)

definition decode_planes :: "bool \<times> bool \<times> bool \<Rightarrow> nat" where
  "decode_planes s = (case s of (a,b,c) \<Rightarrow> if c then 4 else
     (if a then 1 else 0) + (if b then 2 else 0))"

lemma decode_add_plane:
  "decode_planes (add_plane s n) =
   min 4 (decode_planes s + (if n then 1 else 0))"
proof -
  obtain a b c where "s = (a,b,c)" by (cases s) auto
  then show ?thesis by (cases a; cases b; cases c; cases n)
    (simp_all add: add_plane_def decode_planes_def Let_def)
qed

lemma decode_fold_plane:
  "decode_planes (foldl add_plane s ns) =
   min 4 (decode_planes s + length (filter id ns))"
proof (induction ns arbitrary: s)
  case Nil
  then show ?case by (cases s) (auto simp: decode_planes_def split: prod.splits)
next
  case (Cons n ns)
  then show ?case by (cases n) (auto simp: decode_add_plane min_def)
qed

lemma saturated_word_neighbour_count:
  assumes "i < 64"
  shows "decode_planes (plane_at i (foldl add_word (0,0,0) ns)) =
         min 4 (length (filter id (map (\<lambda>n. bit n i) ns)))"
proof -
  have zero: "plane_at i (0,0,0) = (False,False,False)"
    by (simp add: plane_at_def)
  show ?thesis
    by (simp only: fold_word_bits[OF assms] zero decode_fold_plane;
        simp add: decode_planes_def)
qed

end
