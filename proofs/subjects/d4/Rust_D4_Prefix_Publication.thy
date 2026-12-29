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
  using packet_level_three_published_word[OF x y children]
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
  using packet_level_three_published_word[OF x y children]
  by (simp add: word_def rust_packet_shape_reuse_def)

text \<open>On the identity-frame append path, the source-imported reverse-bit
read can discharge the local-prefix premise when the selected live metadata
row is the just-published row. Child-prefix correctness and the selection of
that row remain explicit premises. This does not cover framed references,
reuse, stale owners, cancellation, or the source of the child prefixes.\<close>

theorem packet_shape_append_supplies_encoded_parent_read:
  fixes prefix :: "nat \<Rightarrow> 64 word" and words :: "nat \<Rightarrow> 128 word list"
    and rows :: "nat \<Rightarrow> ('a \<times> 64 word) list" and key :: "nat \<Rightarrow> 'a"
  assumes x: "x < 32" and y: "y < 32"
    and reverse: "\<And>q k i. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> i < 64 \<Longrightarrow>
      (let n = child (child root q) k;
           word = (ucast (drop_bit 64 (rust_equal_prefix_parent 16 (words n))) :: 64 word)
       in bit (prefix n) i =
          bit (snd (rust_packet_shape_append (rows n) (key n,word) True ! length (rows n))) (63-i))"
    and children: "\<And>q k r u v. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> r < 4 \<Longrightarrow>
      u < 4 \<Longrightarrow> v < 4 \<Longrightarrow>
      (let n = child (child root q) k in
       bit (words n ! r) (127 - encoded_morton u v) =
         faq_tree_cell pop child 2 (child n r) (int u) (int v))"
  shows "encoded_parent_read (rust_encoded_assembled_words (encoded_tree_prefixes child root prefix)) x y =
    faq_tree_cell pop child 5 root (int x) (int y)"
proof (rule rust_encoded_tree_read[OF _ x y])
  fix q k u v :: nat
  assume q: "q < 4" and k: "k < 4" and u: "u < 8" and v: "v < 8"
  let ?n = "child (child root q) k"
  have bound: "encoded_morton u v < 64"
    using morton_small u v by (auto simp: list_all_iff)
  have child: "\<And>r a b. r < 4 \<Longrightarrow> a < 4 \<Longrightarrow> b < 4 \<Longrightarrow>
      bit (words ?n ! r) (127 - encoded_morton a b) =
        faq_tree_cell pop child 2 (child ?n r) (int a) (int b)"
    using children[OF q k] by (simp only: Let_def)
  have stored: "bit (ucast (drop_bit 64 (rust_equal_prefix_parent 16 (words ?n))) :: 64 word)
      (63 - encoded_morton u v) = faq_tree_cell pop child 3 ?n (int u) (int v)"
    by (rule packet_level_three_published_word[OF u v child])
  show "bit (prefix ?n) (encoded_morton u v) = faq_tree_cell pop child 3 ?n (int u) (int v)"
    using reverse[OF q k bound] stored
    by (simp add: Let_def rust_packet_shape_append_def)
qed

text \<open>The framed path applies the source-bound Morton permutation before
the encoded reader reverses its bits. The node-to-live-owner selection and the
physical-to-owner frame relation remain explicit premises, as does child-prefix
correctness. This does not establish reuse, GC liveness or cancellation.\<close>

theorem packet_shape_append_framed_encoded_parent_read:
  fixes prefix :: "nat \<Rightarrow> 64 word" and words :: "nat \<Rightarrow> 128 word list"
    and rows :: "nat \<Rightarrow> ('a \<times> 64 word) list" and key :: "nat \<Rightarrow> 'a"
    and owner frame :: "nat \<Rightarrow> nat"
  assumes x: "x < 32" and y: "y < 32"
    and frames: "\<And>n. frame n < 8"
    and reverse: "\<And>n i. i < 64 \<Longrightarrow>
      (let own = owner n;
           word = (ucast (drop_bit 64 (rust_equal_prefix_parent 16 (words own))) :: 64 word);
           stored = snd (rust_packet_shape_append (rows own) (key own,word) True ! length (rows own))
       in bit (prefix n) i = bit (rust_morton_level_three (frame n) stored) (63-i))"
    and children: "\<And>q k r u v. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> r < 4 \<Longrightarrow>
      u < 4 \<Longrightarrow> v < 4 \<Longrightarrow>
      (let own = owner (child (child root q) k) in
       bit (words own ! r) (127 - encoded_morton u v) =
         faq_tree_cell pop child 2 (child own r) (int u) (int v))"
    and physical: "\<And>q k u v. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> u < 8 \<Longrightarrow> v < 8 \<Longrightarrow>
      (let n = child (child root q) k;
           p = integer_square_map (rust_d4_action (frame n)) 7 (int u,int v)
       in faq_tree_cell pop child 3 (owner n) (fst p) (snd p) =
          faq_tree_cell pop child 3 n (int u) (int v))"
  shows "encoded_parent_read (rust_encoded_assembled_words (encoded_tree_prefixes child root prefix)) x y =
    faq_tree_cell pop child 5 root (int x) (int y)"
proof -
  let ?stored = "\<lambda>n. snd (rust_packet_shape_append (rows (owner n))
    (key (owner n), ucast (drop_bit 64 (rust_equal_prefix_parent 16 (words (owner n))) ) :: 64 word)
    True ! length (rows (owner n)))"
  have reverse': "\<And>n i. i < 64 \<Longrightarrow> bit (prefix n) i =
      bit (rust_morton_level_three (frame n) (?stored n)) (63-i)"
    using reverse by (simp only: Let_def)
  have canonical: "\<And>q k u v. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> u < 8 \<Longrightarrow> v < 8 \<Longrightarrow>
      (let n = child (child root q) k in
       bit (?stored n) (morton_address (integer_square_map (rust_d4_action (frame n)) 7 (int u,int v))) =
         faq_tree_cell pop child 3 n (int u) (int v))"
  proof -
    fix q k u v :: nat
    assume q: "q < 4" and k: "k < 4" and u: "u < 8" and v: "v < 8"
    let ?n = "child (child root q) k"
    let ?o = "owner ?n"
    let ?p = "integer_square_map (rust_d4_action (frame ?n)) 7 (int u,int v)"
    have bound: "0 \<le> fst ?p" "fst ?p < 8" "0 \<le> snd ?p" "snd ?p < 8"
      using u v by (cases "rust_d4_action (frame ?n)"; auto simp: integer_square_map_def Let_def; linarith)+
    have ux: "nat (fst ?p) < 8" and uy: "nat (snd ?p) < 8" using bound by simp_all
    have child: "\<And>r a b. r < 4 \<Longrightarrow> a < 4 \<Longrightarrow> b < 4 \<Longrightarrow>
        bit (words ?o ! r) (127 - encoded_morton a b) =
          faq_tree_cell pop child 2 (child ?o r) (int a) (int b)"
      using children[OF q k] by (simp only: Let_def)
    note published = packet_level_three_published_word[OF ux uy child]
    show "(let n = child (child root q) k in
       bit (?stored n) (morton_address (integer_square_map (rust_d4_action (frame n)) 7 (int u,int v))) =
         faq_tree_cell pop child 3 n (int u) (int v))"
      using published physical[OF q k u v] bound
      by (simp add: Let_def rust_packet_shape_append_def morton_address_def)
  qed
  show ?thesis by (rule rust_encoded_framed_tree_read[OF frames reverse' canonical x y])
qed

end
