theory Rust_D4_Prefix_Publication
  imports Morton_Coordinate_Audit Rust_Shape_Owner_Lifecycle
begin

text \<open>This is the identity-frame level-three establishment step. The
source checks bind the child-prefix constructor, metadata projection and
transactional append or reuse. It assumes each supplied child prefix already
represents its physical child. It does not establish that premise, lookup
correctness, later mutations or GC ownership.\<close>

lemma packet_level_three_published_word:
  fixes x y :: nat and words :: "128 word list"
  assumes x: "x < 8" and y: "y < 8"
    and children: "\<And>q u v. q < 4 \<Longrightarrow> u < 4 \<Longrightarrow> v < 4 \<Longrightarrow>
      bit (words ! q) (127 - encoded_morton u v) =
        faq_tree_cell pop child 2 (child node q) (int u) (int v)"
  shows "bit (ucast (drop_bit 64 (rust_equal_prefix_parent 16 words)) :: 64 word)
      (63 - encoded_morton x y) = faq_tree_cell pop child 3 node (int x) (int y)"
proof -
  have bound: "encoded_morton x y < 64"
    using morton_small x y by (auto simp: list_all_iff)
  have child: "\<And>q u v. q < 4 \<Longrightarrow> u < 2^2 \<Longrightarrow> v < 2^2 \<Longrightarrow>
      bit (words ! q) (127 - encoded_morton u v) =
        faq_tree_cell pop child 2 (child node q) (int u) (int v)"
    using children by simp
  have level: "(2::nat) \<in> {0,1,2}" by simp
  have bx: "x < 2 * 2^2" and by_: "y < 2 * 2^2" using x y by simp_all
  note parent = packet_parent_prefix_preserves_tree[OF level bx by_ child]
  note high = packet_prefix_high_bit[OF bound, where prefix="rust_equal_prefix_parent 16 words"]
  show ?thesis using parent high by simp
qed

theorem packet_shape_append_establishes_level_three_prefix:
  fixes x y :: nat and words :: "128 word list"
  assumes x: "x < 8" and y: "y < 8"
    and children: "\<And>q u v. q < 4 \<Longrightarrow> u < 4 \<Longrightarrow> v < 4 \<Longrightarrow>
      bit (words ! q) (127 - encoded_morton u v) =
        faq_tree_cell pop child 2 (child node q) (int u) (int v)"
  defines "word \<equiv> (ucast (drop_bit 64 (rust_equal_prefix_parent 16 words)) :: 64 word)"
  shows "bit (snd (rust_packet_shape_append rows (key,word) True ! length rows))
      (63 - encoded_morton x y) = faq_tree_cell pop child 3 node (int x) (int y)"
  using packet_level_three_published_word[OF x y children, where words=words]
  by (simp add: word_def rust_packet_shape_append_def)

theorem packet_shape_reuse_establishes_level_three_prefix:
  fixes x y :: nat and words :: "128 word list" and revision :: "64 word"
  assumes x: "x < 8" and y: "y < 8"
    and children: "\<And>q u v. q < 4 \<Longrightarrow> u < 4 \<Longrightarrow> v < 4 \<Longrightarrow>
      bit (words ! q) (127 - encoded_morton u v) =
        faq_tree_cell pop child 2 (child node q) (int u) (int v)"
  defines "word \<equiv> (ucast (drop_bit 64 (rust_equal_prefix_parent 16 words)) :: 64 word)"
  shows "bit (snd (fst (rust_packet_shape_reuse old (key,word) True revision)))
      (63 - encoded_morton x y) = faq_tree_cell pop child 3 node (int x) (int y)"
  using packet_level_three_published_word[OF x y children, where words=words]
  by (simp add: word_def rust_packet_shape_reuse_def)

end
