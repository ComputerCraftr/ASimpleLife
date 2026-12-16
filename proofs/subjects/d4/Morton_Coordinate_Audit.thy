theory Morton_Coordinate_Audit
  imports H2_Source_Bridge Rust_Parent_Extinction_Prefix Rust_Through_Session_Total Rust_D4_Morton
begin

text \<open>These bounded equalities compare the existing independently stated
coordinate functions. They do not identify an arbitrary arena prefix with a
physical tile; that remains a separate caller and frame obligation.\<close>

lemma audit_h2_parent_encoded_coordinates:
  "list_all (\<lambda>y. list_all (\<lambda>x.
     h2_morton x y = parent_independent_morton x y \<and>
     h2_morton x y = encoded_morton x y) [0..<8]) [0..<8]"
  by eval

lemma audit_sampler_and_morton_are_distinct_layouts:
  "list_all (\<lambda>y. list_all (\<lambda>x.
    through_sample_slot (y,x) = 0 \<and>
    through_sample_bit (y,x) = y * 8 + x \<and>
    h2_morton x y < 64) [0..<8]) [0..<8]"
  by eval

lemma audit_outside_chart_is_not_equivalent:
  "h2_morton 8 0 = 0 \<and> parent_independent_morton 8 0 = 0 \<and>
   encoded_morton 8 0 = 32"
  by eval

lemma audit_asymmetric_physical_coordinate:
  "h2_morton 1 2 = 9 \<and> h2_morton 2 1 = 6 \<and>
   through_sample_slot (2,1) = 0 \<and> through_sample_bit (2,1) = 17 \<and>
   through_sample_bit (1,2) = 10 \<and> 63 - h2_morton 1 2 = 54"
  by eval

lemma packet_physical_tree_quadrant:
  fixes x y :: nat
  assumes bx: "x < 2 * 2^level" and y_bound: "y < 2 * 2^level"
  shows "faq_tree_cell pop child (Suc level) node (int x) (int y) =
    faq_tree_cell pop child level
      (child node ((if x < 2^level then 0 else 1) + (if y < 2^level then 0 else 2)))
      (int (x mod 2^level)) (int (y mod 2^level))"
proof -
  have positive: "0 < (2::nat)^level" by simp
  have xm: "x mod 2^level = (if x < 2^level then x else x - 2^level)"
    using bx positive by (simp add: mod_if)
  have ym: "y mod 2^level = (if y < 2^level then y else y - 2^level)"
    using y_bound positive by (simp add: mod_if)
  show ?thesis using bx y_bound positive
    by (auto simp: Let_def xm ym of_nat_diff split: if_splits)
qed

lemma packet_morton_parent_routes:
  "list_all (\<lambda>level. list_all (\<lambda>y. list_all (\<lambda>x.
      let side = 2^level;
          q = (if x < side then 0 else 1) + (if y < side then 0 else 2)
      in encoded_morton x y = q * 4^level + encoded_morton (x mod side) (y mod side))
    [0..<2 * 2^level]) [0..<2 * 2^level]) [0,1,2]"
  by eval

lemma packet_morton_parent_route:
  assumes "level \<in> {0,1,2}" "x < 2 * 2^level" "y < 2 * 2^level"
  shows "encoded_morton x y =
    ((if x < 2^level then 0 else 1) + (if y < 2^level then 0 else 2)) * 4^level +
      encoded_morton (x mod 2^level) (y mod 2^level)"
proof -
  have l: "level \<in> set [0,1,2]" using assms(1) by simp
  have xx: "x \<in> set [0..<2 * 2^level]" using assms(2) by simp
  have yy: "y \<in> set [0..<2 * 2^level]" using assms(3) by simp
  have all: "\<forall>level\<in>set [0,1,2]. \<forall>y\<in>set [0..<2 * 2^level]. \<forall>x\<in>set [0..<2 * 2^level].
    (let side = 2^level; q = (if x < side then 0 else 1) + (if y < side then 0 else 2)
     in encoded_morton x y = q * 4^level + encoded_morton (x mod side) (y mod side))"
    using packet_morton_parent_routes by (simp only: list_all_iff)
  from all l yy xx show ?thesis by (simp only: Let_def; blast)
qed

lemma packet_morton_child_bounds:
  "list_all (\<lambda>level. list_all (\<lambda>y. list_all (\<lambda>x.
      encoded_morton x y < 4^level) [0..<2^level]) [0..<2^level]) [0,1,2]"
  by eval

lemma packet_parent_prefix_preserves_tree:
  fixes x y :: nat and words :: "128 word list"
  assumes level: "level \<in> {0,1,2}" and bx: "x < 2 * 2^level" and y_bound: "y < 2 * 2^level"
      and children: "\<And>q u v. q < 4 \<Longrightarrow> u < 2^level \<Longrightarrow> v < 2^level \<Longrightarrow>
        bit (words ! q) (127 - encoded_morton u v) = faq_tree_cell pop child level (child node q) (int u) (int v)"
  shows "bit (rust_equal_prefix_parent (4^level) words) (127 - encoded_morton x y) =
    faq_tree_cell pop child (Suc level) node (int x) (int y)"
proof -
  let ?s = "(2::nat)^level"
  let ?q = "((if x < ?s then 0 else 1) + (if y < ?s then 0 else 2) :: nat)"
  let ?u = "x mod ?s"
  let ?v = "y mod ?s"
  have q: "?q < 4" by (auto split: if_splits)
  have s: "0 < ?s" by simp
  have u: "?u < ?s" and v: "?v < ?s" using s by simp_all
  have w: "(4::nat)^level \<in> {1,4,16}" using level by auto
  have i: "encoded_morton ?u ?v < 4^level"
  proof -
    have l: "level \<in> set [0,1,2]" using level by simp
    have uu: "?u \<in> set [0..<?s]" using u by simp
    have vv: "?v \<in> set [0..<?s]" using v by simp
    have all: "\<forall>level\<in>set [0,1,2]. \<forall>y\<in>set [0..<2^level]. \<forall>x\<in>set [0..<2^level]. encoded_morton x y < 4^level"
      using packet_morton_child_bounds by (simp only: list_all_iff)
    from all l vv uu show ?thesis by blast
  qed
  have route: "encoded_morton x y = ?q * 4^level + encoded_morton ?u ?v"
    using packet_morton_parent_route[OF level bx y_bound] .
  have bit: "bit (rust_equal_prefix_parent (4^level) words) (127 - encoded_morton x y) =
      bit (words ! ?q) (127 - encoded_morton ?u ?v)"
    using packet_equal_prefix_parent_bit[OF w q i, where words=words] by (simp only: route)
  show ?thesis using bit children[OF q u v] packet_physical_tree_quadrant[OF bx y_bound] by metis
qed


corollary audit_prefix_assembly_preserves_tree:
  fixes x y :: nat and words :: "128 word list"
  assumes level: "level \<in> {0,1,2}"
    and x: "x < 2 * 2^level" and y: "y < 2 * 2^level"
    and children: "\<And>q u v. q < 4 \<Longrightarrow> u < 2^level \<Longrightarrow> v < 2^level \<Longrightarrow>
      bit (words ! q) (127 - encoded_morton u v) = faq_tree_cell pop child level (child node q) (int u) (int v)"
  shows "bit (fst (rust_prefix_assembly (4^level) words)) (127 - encoded_morton x y) =
      faq_tree_cell pop child (Suc level) node (int x) (int y)"
proof -
  have width: "(4::nat)^level \<in> {1,4,16}" using level by auto
  show ?thesis using packet_parent_prefix_preserves_tree[OF level x y children]
    by (simp only: rust_prefix_assembly_small[OF width] fst_conv)
qed

text \<open>The following is the identity-frame tree recurrence. It proves the
mathematical prefix assembled from actual tree leaves and children; linking
canonical owner slots and relative child frames to those children remains a
separate arena invariant.\<close>

fun packet_physical_tree_prefix ::
  "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 128 word" where
  "packet_physical_tree_prefix pop child 0 node =
    rust_semantic_prefix_leaf (pop node \<noteq> 0)"
| "packet_physical_tree_prefix pop child (Suc level) node =
    rust_equal_prefix_parent (4^level)
      (map (\<lambda>q. packet_physical_tree_prefix pop child level (child node q)) [0,1,2,3])"

theorem packet_physical_tree_prefix_bit:
  fixes x y :: nat
  assumes depth: "level \<le> 3" and x: "x < 2^level" and y: "y < 2^level"
  shows "bit (packet_physical_tree_prefix pop child level node) (127 - encoded_morton x y) =
    faq_tree_cell pop child level node (int x) (int y)"
  using depth x y
proof (induction level arbitrary: node x y)
  case 0
  then have "x = 0" "y = 0" by auto
  then show ?case by (simp add: rust_semantic_prefix_leaf_def encoded_morton_def layout_morton_extended_def layout_morton3_def bit_push_bit_iff bit_exp_iff)
next
  case (Suc level)
  have level: "level \<in> {0,1,2}" using Suc.prems(1) by auto
  have bx: "x < 2 * 2^level" and by_: "y < 2 * 2^level"
    using Suc.prems(2,3) by (simp_all add: power_Suc)
  have child_prefix: "\<And>q u v. q < 4 \<Longrightarrow> u < 2^level \<Longrightarrow> v < 2^level \<Longrightarrow>
     bit ((map (\<lambda>q. packet_physical_tree_prefix pop child level (child node q)) [0,1,2,3]) ! q)
       (127 - encoded_morton u v) = faq_tree_cell pop child level (child node q) (int u) (int v)"
  proof -
    fix q u v :: nat
    assume q: "q < 4" and u: "u < 2^level" and v: "v < 2^level"
    have level_bound: "level \<le> 3" using Suc.prems(1) by simp
    have child_bit: "bit (packet_physical_tree_prefix pop child level (child node q))
        (127 - encoded_morton u v) = faq_tree_cell pop child level (child node q) (int u) (int v)"
      by (rule Suc.IH[OF level_bound u v])
    have cases: "q = 0 \<or> q = 1 \<or> q = 2 \<or> q = 3" using q by presburger
    show "bit ((map (\<lambda>q. packet_physical_tree_prefix pop child level (child node q)) [0,1,2,3]) ! q)
        (127 - encoded_morton u v) = faq_tree_cell pop child level (child node q) (int u) (int v)"
      using child_bit cases by auto
  qed
  note parent = packet_parent_prefix_preserves_tree[OF level bx by_ child_prefix]
  show ?case using parent by simp
qed

lemma packet_prefix_high_bit:
  fixes prefix :: "128 word"
  assumes "j < 64"
  shows "bit (ucast (drop_bit 64 prefix) :: 64 word) (63-j) = bit prefix (127-j)"
proof -
  have index: "64 + (63-j) = 127-j" using assms by presburger
  have bound: "63-j < 64" using assms by presburger
  show ?thesis using bound by (simp add: bit_ucast_iff bit_drop_bit_eq index)
qed

theorem packet_physical_tree_prefix_frame:
  fixes x y :: nat
  assumes frame: "f < 8" and x: "x < 8" and y: "y < 8"
  defines "p \<equiv> integer_square_map (rust_d4_action f) 7 (int x,int y)"
  shows "bit (rust_morton_level_three f
      (ucast (drop_bit 64 (packet_physical_tree_prefix pop child 3 node))))
      (63 - encoded_morton x y) = faq_tree_cell pop child 3 node (fst p) (snd p)"
proof -
  have bound: "0 \<le> fst p" "fst p < 8" "0 \<le> snd p" "snd p < 8"
    unfolding p_def using x y
    by (cases "rust_d4_action f"; auto simp: integer_square_map_def Let_def; linarith)+
  have ux: "nat (fst p) < 2^3" and uy: "nat (snd p) < 2^3"
    using bound by simp_all
  have address: "encoded_morton (nat (fst p)) (nat (snd p)) < 64"
  proof -
    have all: "\<forall>x\<in>set [0..<8]. \<forall>y\<in>set [0..<8]. encoded_morton x y < 64"
      using morton_small by (simp only: list_all_iff)
    have xm: "nat (fst p) \<in> set [0..<8]" using ux by simp
    have ym: "nat (snd p) \<in> set [0..<8]" using uy by simp
    from all xm ym show ?thesis by blast
  qed
  note transport = rust_d4_morton_coordinate[OF frame x y,
    where w="ucast (drop_bit 64 (packet_physical_tree_prefix pop child 3 node))"]
  note high = packet_prefix_high_bit[OF address,
    where prefix="packet_physical_tree_prefix pop child 3 node"]
  note tree = packet_physical_tree_prefix_bit[where level=3 and x="nat (fst p)" and y="nat (snd p)" and pop=pop and child=child and node=node, OF _ ux uy]
  show ?thesis using transport high tree bound
    by (simp add: p_def[symmetric] morton_address_def)
qed


end
