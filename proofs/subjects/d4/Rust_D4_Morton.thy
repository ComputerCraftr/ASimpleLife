theory Rust_D4_Morton
  imports Rust_Encoded_Leaf_Refinement Rust_D4_Uniform
begin

text \<open>Trace the bits read by each of the four contributions to one digit.
The certificate checks their union is a singleton, independently of the
contents of the stored canonical word. Indices count from the low end here.\<close>

definition digit_origins :: "nat \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat list" where
  "digit_origins s m f i =
    map (\<lambda>q. (3-(rust_uniform_quad_perms ! f ! q))*s + (i-(3-q)*s))
      (filter (\<lambda>q. i < 64 \<and> (3-q)*s \<le> i \<and> bit m (i-(3-q)*s)) [0,1,2,3])"

lemma digit_fold_bit:
  fixes w m :: "64 word" and a b :: "nat \<Rightarrow> nat"
  shows "bit (foldr (\<lambda>q acc. push_bit (a q) (drop_bit (b q) w AND m) OR acc) qs 0) i =
    (\<exists>j\<in>set (map (\<lambda>q. b q + (i-a q))
      (filter (\<lambda>q. i < 64 \<and> a q \<le> i \<and> bit m (i-a q)) qs)). bit w j)"
proof (induction qs)
  case Nil
  then show ?case by simp
next
  case (Cons q qs)
  have lane: "bit (push_bit (a q) (drop_bit (b q) w AND m)) i =
       ((i < 64 \<and> a q \<le> i \<and> bit m (i - a q)) \<and> bit w (b q + (i - a q)))"
    by (simp add: bit_push_bit_iff bit_and_iff bit_drop_bit_eq conj_ac)
  show ?case
    apply (simp only: foldr_Cons comp_apply bit_or_iff lane Cons.IH filter.simps)
    by (cases "i < 64 \<and> a q \<le> i \<and> bit m (i - a q)"; simp; blast)
qed

lemma digit_origins_bit:
  "bit (rust_morton_digit s m f w) i =
    (\<exists>j\<in>set (digit_origins s m f i). bit w j)"
  unfolding rust_morton_digit_def digit_origins_def
  by (rule digit_fold_bit)

definition morton_origins :: "nat \<Rightarrow> nat \<Rightarrow> nat list" where
  "morton_origins f i = (if f=0 then [i] else
    concat (map (\<lambda>k. concat (map (digit_origins 1 0x1111111111111111 f)
      (digit_origins 4 0x000f000f000f000f f k))) (digit_origins 16 0xffff f i)))"

lemma morton_origins_bit:
  "bit (rust_morton_level_three f w) i =
    (\<exists>j\<in>set (morton_origins f i). bit w j)"
  unfolding rust_morton_level_three_def morton_origins_def
  by (cases "f=0"; simp add: digit_origins_bit set_concat)

definition morton_address :: "int \<times> int \<Rightarrow> nat" where
  "morton_address p = 63 - encoded_morton (nat (fst p)) (nat (snd p))"

lemma morton_small:
  "list_all (\<lambda>x. list_all (\<lambda>y. encoded_morton x y < 64) [0..<8]) [0..<8]"
  by eval

lemma morton_all_routes:
  "list_all (\<lambda>f. list_all (\<lambda>x. list_all (\<lambda>y.
      morton_origins f (63 - encoded_morton x y) =
      [morton_address (rust_d4_coordinate f 7 (int x) (int y))])
    [0..<8]) [0..<8]) [0..<8]"
  by eval

theorem rust_d4_morton_coordinate:
  assumes f: "f < 8" and x: "x < 8" and y: "y < 8"
  shows "bit (rust_morton_level_three f w) (63 - encoded_morton x y) =
    bit w (morton_address (integer_square_map (rust_d4_action f) 7 (int x,int y)))"
proof -
  have route: "morton_origins f (63 - encoded_morton x y) =
      [morton_address (rust_d4_coordinate f 7 (int x) (int y))]"
    using morton_all_routes f x y by (auto simp: list_all_iff)
  have coord: "rust_d4_coordinate f 7 (int x) (int y) =
      integer_square_map (rust_d4_action f) 7 (int x,int y)"
    using x y by (intro rust_d4_coordinate_refines[OF f]; simp; presburger)
  show ?thesis by (simp add: morton_origins_bit route coord)
qed

text \<open>Use the stored orientation and word directly at each grandchild.
The store must represent its canonical tree, and the caller must return the
reversed prefix. No materialized oriented copy is required.\<close>

theorem rust_encoded_framed_tree_read:
  fixes stored prefix :: "nat \<Rightarrow> 64 word" and frame :: "nat \<Rightarrow> nat"
  assumes frame: "\<And>n. frame n < 8"
    and reverse: "\<And>n i. i < 64 \<Longrightarrow> bit (prefix n) i =
      bit (rust_morton_level_three (frame n) (stored n)) (63-i)"
    and canonical: "\<And>q k u v. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> u < 8 \<Longrightarrow> v < 8 \<Longrightarrow>
      (let n = child (child root q) k in
        bit (stored n) (morton_address (integer_square_map (rust_d4_action (frame n)) 7 (int u,int v))) =
        faq_tree_cell pop child 3 n (int u) (int v))"
    and x: "x < 32" and y: "y < 32"
  shows "encoded_parent_read (rust_encoded_assembled_words (encoded_tree_prefixes child root prefix)) x y =
    faq_tree_cell pop child 5 root (int x) (int y)"
proof (rule rust_encoded_tree_read[OF _ x y])
  fix q k u v :: nat
  assume bounds: "q < 4" "k < 4" "u < 8" "v < 8"
  have small: "encoded_morton u v < 64" using bounds morton_small by (auto simp: list_all_iff)
  show "bit (prefix (child (child root q) k)) (encoded_morton u v) =
    faq_tree_cell pop child 3 (child (child root q) k) (int u) (int v)"
    by (simp only: reverse[OF small] rust_d4_morton_coordinate[OF frame bounds(3,4)]
      canonical[OF bounds, unfolded Let_def])
qed


text \<open>The importer traces each XOR swap backwards to its unique input bit.
The first check compares all stored-frame reads with the existing packed
Morton implementation. The second checks that the reflected partner reads
the same corner with the two local axes transposed.\<close>

lemma rust_corner_all_routes:
  "list_all (\<lambda>f. list_all (\<lambda>i. morton_origins f i =
      [rust_corner_routes ! f ! i]) [0..<64]) [0..<8]"
  by eval

lemma rust_corner_pair_routes:
  "list_all (\<lambda>r. list_all (\<lambda>f. list_all (\<lambda>i.
    rust_corner_routes ! (rust_d4_composition_table ! f ! (7 - r)) ! i =
    rust_corner_routes ! (rust_d4_composition_table ! f ! rust_d4_inverse_code r)
       ! (rust_corner_routes ! 7 ! i)) [0..<64]) [0..<8]) [0..<4]"
  by eval

text \<open>In the source-pinned large-parent branch, the first stored word is
always the leading physical child's first word. This does not establish that
the child's prefix is correct or that the shape and frame are live.\<close>

theorem rust_large_parent_first_word:
  "fst (rust_large_parent_prefix_words level left right) = fst left"
  by (simp add: rust_large_parent_prefix_words_def)

text \<open>For complete children of 1, 4, or 16 bits, the source-checked
concatenation places each child's bits in one disjoint Morton quadrant. This
covers parent levels one through three, before the 128-bit cutoff.\<close>

definition packet_prefix_sources :: "nat \<Rightarrow> nat \<Rightarrow> nat list" where
  "packet_prefix_sources n k = filter (\<lambda>r. k + r*n < 128 \<and> 128-n \<le> k + r*n) [0,1,2,3]"

lemma packet_equal_prefix_parent_union:
  assumes "k < 128"
  shows "bit (rust_equal_prefix_parent n words) k =
    (\<exists>r\<in>set (packet_prefix_sources n k). bit (words ! r) (k + r*n))"
  using assms unfolding rust_equal_prefix_parent_def packet_prefix_sources_def
  by (auto simp: bit_or_iff bit_and_iff bit_not_iff bit_mask_iff bit_drop_bit_eq bit_push_bit_iff add.commute)

lemma packet_equal_prefix_parent_routes:
  "list_all (\<lambda>n. list_all (\<lambda>q. list_all (\<lambda>i.
    packet_prefix_sources n (127-(q*n+i)) = [q] \<and>
    127-(q*n+i) < 128 \<and> 127-(q*n+i) + q*n = 127-i)
      [0..<n]) [0..<4]) [1,4,16]"
  by eval

lemma packet_equal_prefix_parent_bit:
  assumes width: "n \<in> {1,4,16}" and quadrant: "q < 4" and offset: "i < n"
  shows "bit (rust_equal_prefix_parent n words) (127 - (q*n+i)) =
    bit (words ! q) (127-i)"
proof -
  have route: "packet_prefix_sources n (127-(q*n+i)) = [q]"
      "127-(q*n+i) < 128" "127-(q*n+i) + q*n = 127-i"
    using packet_equal_prefix_parent_routes width quadrant offset
    by (auto simp: list_all_iff)
  show ?thesis using packet_equal_prefix_parent_union[OF route(2), where words=words] route
    by simp
qed

text \<open>After saturation every remaining step has zero count, so the fold
models the early break without evaluating a shift by 128 in the Rust path.
The last two widths cover the first two 64-bit children, or the first
128-bit child alone. No completeness is inferred from a truncated prefix.\<close>

lemma rust_prefix_stopped:
  "rust_prefix_append n child (prefix,128) = (prefix,128)"
  by (simp add: rust_prefix_append_def)

lemma rust_prefix_assembly_small:
  assumes "n \<in> {1,4,16}"
  shows "rust_prefix_assembly n words = (rust_equal_prefix_parent n words, 4*n)"
proof -
  consider "n = 1" | "n = 4" | "n = 16" using assms by auto
  then show ?thesis
    apply cases
    apply (simp_all add: rust_prefix_assembly_def rust_prefix_append_def
      rust_equal_prefix_parent_def Let_def)
    by (simp_all only: numeral_2_eq_2 numeral_3_eq_3 One_nat_def)
qed

lemma rust_prefix_assembly_saturated:
  "rust_prefix_assembly 64 words =
    ((words ! 0 AND push_bit 64 (-1::128 word)) OR
      drop_bit 64 (words ! 1 AND push_bit 64 (-1::128 word)), 128)"
  "rust_prefix_assembly 128 words = (words ! 0, 128)"
  by (simp_all add: rust_prefix_assembly_def rust_prefix_append_def Let_def)

lemma rust_prefix_assembly_large:
  assumes "n = 64 \<or> n = 128"
  shows "fst (rust_prefix_assembly n words) = rust_equal_prefix_parent n words"
  using assms by (elim disjE; hypsubst;
    simp add: rust_prefix_assembly_saturated rust_equal_prefix_parent_def)

lemma rust_prefix_large_routes:
  "list_all (\<lambda>n. list_all (\<lambda>q. list_all (\<lambda>i.
    q*n+i < 128 \<longrightarrow> packet_prefix_sources n (127-(q*n+i)) = [q] \<and>
    127-(q*n+i) < 128 \<and> 127-(q*n+i) + q*n = 127-i)
      [0..<n]) [0..<4]) [64,128]"
  by eval

lemma rust_prefix_assembly_bit:
  assumes width: "n \<in> {1,4,16,64,128}" and quadrant: "q < 4" and offset: "i < n"
      and kept: "q*n+i < 128"
  shows "bit (fst (rust_prefix_assembly n words)) (127 - (q*n+i)) =
    bit (words ! q) (127-i)"
proof (cases "n \<in> {1,4,16}")
  case True
  show ?thesis using packet_equal_prefix_parent_bit[OF True quadrant offset, where words=words]
    by (simp only: rust_prefix_assembly_small[OF True] fst_conv)
next
  case False
  have large: "n = 64 \<or> n = 128" using width False by auto
  have ns: "n \<in> set [64,128]" using large by simp
  have qs: "q \<in> set [0..<4]" using quadrant by simp
  have iset: "i \<in> set [0..<n]" using offset by simp
  note nr = bspec[OF rust_prefix_large_routes[unfolded list_all_iff] ns]
  note qr = bspec[OF nr qs]
  note route = mp[OF bspec[OF qr iset] kept]
  have bound: "127-(q*n+i) < 128" using route by blast
  show ?thesis using packet_equal_prefix_parent_union[OF bound, where words=words and n=n] route
    by (simp add: rust_prefix_assembly_large[OF large])
qed

end
