theory Rust_D4_Packed_Join
  imports Morton_Coordinate_Audit Rust_D4_Tie_Bridge
begin

text \<open>The checked construction consumes the reversed source in sixteen
  nibbles in physical NW, NE, SW, SE order at both join levels. Live arena
  slots, cache reuse and successful publication remain separate obligations.\<close>

definition packed_join_quadrant :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "packed_join_quadrant x y = x div 4 + 2 * (y div 4)"
definition packed_join_piece :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "packed_join_piece x y = (x div 2 mod 2) + 2 * (y div 2 mod 2)"
definition packed_join_leaf :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "packed_join_leaf x y = x mod 2 + 2 * (y mod 2)"

lemma packed_join_all_routes:
  "list_all (\<lambda>x. list_all (\<lambda>y.
     4 * (4 * packed_join_quadrant x y + packed_join_piece x y) + packed_join_leaf x y =
        encoded_morton x y \<and>
     packed_join_leaf x y < 4 \<and> encoded_morton x y < 64)
     [0..<8]) [0..<8]"
  by eval

theorem packed_join_source_bit:
  fixes word :: "64 word"
  assumes x: "x < 8" and y: "y < 8"
  shows "rust_packed_join_leaf word (packed_join_quadrant x y)
      (packed_join_piece x y) (packed_join_leaf x y) =
    bit word (63 - encoded_morton x y)"
proof -
  have route: "4 * (4 * packed_join_quadrant x y + packed_join_piece x y) + packed_join_leaf x y = encoded_morton x y"
    and leaf: "packed_join_leaf x y < 4" and bound: "encoded_morton x y < 64"
    using packed_join_all_routes x y by (auto simp: list_all_iff)
  have mask: "bit (15::64 word) (packed_join_leaf x y)"
  proof -
    have "packed_join_leaf x y = 0 \<or> packed_join_leaf x y = 1 \<or>
      packed_join_leaf x y = 2 \<or> packed_join_leaf x y = 3" using leaf by arith
    then show ?thesis by (elim disjE; simp add: bit_simps)
  qed
  show ?thesis using route bound mask
    by (simp add: rust_packed_join_leaf_def rust_packed_join_digit_def bit_and_iff
        bit_drop_bit_eq bit_word_reverse_iff)
qed

theorem packed_join_physical_tree:
  fixes word :: "64 word"
  assumes x: "x < 8" and y: "y < 8"
    and physical: "\<And>u v. u < 8 \<Longrightarrow> v < 8 \<Longrightarrow>
      faq_tree_cell pop child 3 root (int u) (int v) =
        rust_packed_join_leaf word (packed_join_quadrant u v)
          (packed_join_piece u v) (packed_join_leaf u v)"
  shows "faq_tree_cell pop child 3 root (int x) (int y) =
    bit word (63 - encoded_morton x y)"
  using physical[OF x y] packed_join_source_bit[OF x y, where word=word] by simp

lemma packed_join_tree_routes:
  "list_all (\<lambda>x. list_all (\<lambda>y.
    (if x < 4 then 0 else 1) + (if y < 4 then 0 else 2) = packed_join_quadrant x y \<and>
    (if x mod 4 < 2 then 0 else 1) + (if y mod 4 < 2 then 0 else 2) = packed_join_piece x y \<and>
    (if x mod 2 < 1 then 0 else 1) + (if y mod 2 < 1 then 0 else 2) = packed_join_leaf x y \<and>
    packed_join_quadrant x y < 4 \<and> packed_join_piece x y < 4 \<and> packed_join_leaf x y < 4)
    [0..<8]) [0..<8]"
  by eval

text \<open>For a successfully interned parent, these are the individual
  leaves under its physical child links. The premise is the remaining arena
  publication and cached-slot invariant, not an assertion that a debug check
  enforces it in release builds.\<close>

theorem packed_join_linked_leaves_tree:
  fixes word :: "64 word"
  assumes x: "x < 8" and y: "y < 8"
    and leaves: "\<And>q k b. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> b < 4 \<Longrightarrow>
      (pop (child (child (child root q) k) b) \<noteq> 0) =
        rust_packed_join_leaf word q k b"
  shows "faq_tree_cell pop child 3 root (int x) (int y) =
    bit word (63 - encoded_morton x y)"
proof -
  have routes:
    "(if x < 4 then 0 else 1) + (if y < 4 then 0 else 2) = packed_join_quadrant x y"
    "(if x mod 4 < 2 then 0 else 1) + (if y mod 4 < 2 then 0 else 2) = packed_join_piece x y"
    "(if x mod 2 < 1 then 0 else 1) + (if y mod 2 < 1 then 0 else 2) = packed_join_leaf x y"
    "packed_join_quadrant x y < 4" "packed_join_piece x y < 4" "packed_join_leaf x y < 4"
    using packed_join_tree_routes x y by (auto simp: list_all_iff)
  have bx: "x < 2 * 2^2" and by_: "y < 2 * 2^2" using x y by simp_all
  have mx: "x mod 4 < 2 * 2^1" and my: "y mod 4 < 2 * 2^1" by simp_all
  have lx: "x mod 2 < 2 * 2^0" and ly: "y mod 2 < 2 * 2^0" by simp_all
  note first = packet_physical_tree_quadrant[OF bx by_, where node=root and pop=pop and child=child]
  note second = packet_physical_tree_quadrant[OF mx my, where node="child root (packed_join_quadrant x y)" and pop=pop and child=child]
  note third = packet_physical_tree_quadrant[OF lx ly, where node="child (child root (packed_join_quadrant x y)) (packed_join_piece x y)" and pop=pop and child=child]
  have first': "faq_tree_cell pop child 3 root (int x) (int y) =
      faq_tree_cell pop child 2 (child root (packed_join_quadrant x y)) (int (x mod 4)) (int (y mod 4))"
    using first routes(1) by (simp del: faq_tree_cell.simps)
  have second': "faq_tree_cell pop child 2 (child root (packed_join_quadrant x y)) (int (x mod 4)) (int (y mod 4)) =
      faq_tree_cell pop child 1 (child (child root (packed_join_quadrant x y)) (packed_join_piece x y)) (int (x mod 2)) (int (y mod 2))"
    using second routes(2)
    by (simp add: mod_mod_cancel del: faq_tree_cell.simps; metis numeral_2_eq_2)
  have third': "faq_tree_cell pop child 1 (child (child root (packed_join_quadrant x y)) (packed_join_piece x y)) (int (x mod 2)) (int (y mod 2)) =
      (pop (child (child (child root (packed_join_quadrant x y)) (packed_join_piece x y)) (packed_join_leaf x y)) \<noteq> 0)"
    using third routes(3) by simp
  have cell: "faq_tree_cell pop child 3 root (int x) (int y) =
      rust_packed_join_leaf word (packed_join_quadrant x y)
        (packed_join_piece x y) (packed_join_leaf x y)"
    using first' second' third' leaves[OF routes(4-6)] by metis
  show ?thesis using cell packed_join_source_bit[OF x y, where word=word] by simp
qed


text \<open>The checked level-three parent-prefix caller combines the four
  ordered child prefixes. If each already denotes its physical child, and
  the packed constructor's linked leaves are live and correct, the resulting
  canonical key prefix is the actual packed source. This is the release-mode
  fact needed by the debug assertion; the premises still require an arena and
  owner invariant for each child.\<close>

theorem packed_join_source_is_parent_prefix:
  fixes word :: "64 word" and words :: "128 word list"
  assumes children: "\<And>q u v. q < 4 \<Longrightarrow> u < 4 \<Longrightarrow> v < 4 \<Longrightarrow>
    bit (words ! q) (127 - encoded_morton u v) =
      faq_tree_cell pop child 2 (child root q) (int u) (int v)"
    and leaves: "\<And>q k b. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> b < 4 \<Longrightarrow>
      (pop (child (child (child root q) k) b) \<noteq> 0) = rust_packed_join_leaf word q k b"
  shows "(ucast (drop_bit 64 (rust_equal_prefix_parent 16 words)) :: 64 word) = word"
proof (rule bit_eqI)
  fix i
  show "bit (ucast (drop_bit 64 (rust_equal_prefix_parent 16 words)) :: 64 word) i = bit word i"
  proof (cases "i < 64")
    case False
    then show ?thesis by (auto dest: bit_imp_le_length)
  next
    case True
    obtain x y where x: "x < 8" and y: "y < 8" and index: "63 - encoded_morton x y = i"
      using tile_morton_address_complete[OF True] by blast
    have bound: "encoded_morton x y < 64"
      using morton_small x y by (auto simp: list_all_iff)
    have bx: "x < 2 * 2^2" and by_: "y < 2 * 2^2" using x y by simp_all
    have child_prefix: "\<And>q u v. q < 4 \<Longrightarrow> u < 2^2 \<Longrightarrow> v < 2^2 \<Longrightarrow>
      bit (words ! q) (127 - encoded_morton u v) = faq_tree_cell pop child 2 (child root q) (int u) (int v)"
      using children by simp
    have level: "(2::nat) \<in> {0,1,2}" by simp
    note prefix = packet_parent_prefix_preserves_tree[OF level bx by_ child_prefix]
    note high = packet_prefix_high_bit[OF bound, where prefix="rust_equal_prefix_parent 16 words"]
    note physical = packed_join_linked_leaves_tree[OF x y leaves]
    have equal: "bit (ucast (drop_bit 64 (rust_equal_prefix_parent 16 words)) :: 64 word)
        (63 - encoded_morton x y) = bit word (63 - encoded_morton x y)"
      using high prefix physical by simp
    show ?thesis using equal index by simp
  qed
qed

end
