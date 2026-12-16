theory Rust_D4_Packed_Join_GC
  imports Rust_D4_Packed_Join Rust_GC_Retry_Identity
begin

text \<open>The claim model is limited to one exclusive, nonmoving claim
  window. The physical row carries its ordered children and population;
  constructing the initial occupied tree and linking its canonical owner
  are separate obligations.\<close>

definition packed_row_child :: "(nat \<Rightarrow> nat list \<times> nat) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "packed_row_child rows node q = fst (rows node) ! q"

theorem packed_join_local_cache_hit:
  fixes word :: "64 word"
  assumes valid: "gc_crop_valid live read cache"
    and hit: "cache (ucast (rust_packed_join_digit word (4*q+k))) = Some node"
    and leaf: "i < 4"
  shows "live node \<and> read node i = rust_packed_join_leaf word q k i"
  using valid hit leaf
  by (auto simp: gc_crop_valid_def rust_packed_join_leaf_def bit_ucast_iff)

theorem packed_join_claims_preserve_tree:
  fixes word :: "64 word"
  assumes claims: "gc_claims g rows g' rows'"
    and root_live: "g root < 2147483648"
    and child_live: "\<And>q. q < 4 \<Longrightarrow> g (packed_row_child rows root q) < 2147483648"
    and piece_live: "\<And>q k. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow>
      g (packed_row_child rows (packed_row_child rows root q) k) < 2147483648"
    and leaf_live: "\<And>q k b. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> b < 4 \<Longrightarrow>
      g (packed_row_child rows (packed_row_child rows (packed_row_child rows root q) k) b) < 2147483648"
    and leaf: "\<And>q k b. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> b < 4 \<Longrightarrow>
      (snd (rows (packed_row_child rows (packed_row_child rows (packed_row_child rows root q) k) b)) \<noteq> 0) =
        rust_packed_join_leaf word q k b"
    and x: "x < 8" and y: "y < 8"
  shows "faq_tree_cell (\<lambda>n. snd (rows' n)) (packed_row_child rows') 3 root (int x) (int y) =
    bit word (63 - encoded_morton x y)"
proof -
  have root: "rows' root = rows root"
    using gc_claims_preserve_occupied[OF claims root_live] by simp
  have linked: "\<And>q k b. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> b < 4 \<Longrightarrow>
    (snd (rows' (packed_row_child rows' (packed_row_child rows' (packed_row_child rows' root q) k) b)) \<noteq> 0) =
      rust_packed_join_leaf word q k b"
  proof -
    fix q k b :: nat assume q: "q < 4" and k: "k < 4" and b: "b < 4"
    have c: "rows' (packed_row_child rows root q) = rows (packed_row_child rows root q)"
      using gc_claims_preserve_occupied[OF claims child_live[OF q]] by simp
    have p: "rows' (packed_row_child rows (packed_row_child rows root q) k) =
      rows (packed_row_child rows (packed_row_child rows root q) k)"
      using gc_claims_preserve_occupied[OF claims piece_live[OF q k]] by simp
    have l: "rows' (packed_row_child rows (packed_row_child rows (packed_row_child rows root q) k) b) =
      rows (packed_row_child rows (packed_row_child rows (packed_row_child rows root q) k) b)"
      using gc_claims_preserve_occupied[OF claims leaf_live[OF q k b]] by simp
    show "(snd (rows' (packed_row_child rows' (packed_row_child rows' (packed_row_child rows' root q) k) b)) \<noteq> 0) =
      rust_packed_join_leaf word q k b"
      using leaf[OF q k b] root c p l by (simp add: packed_row_child_def)
  qed
  show ?thesis by (rule packed_join_linked_leaves_tree[OF x y linked])
qed

corollary packed_join_claims_from_closed_root:
  fixes word :: "64 word"
  assumes claims: "gc_claims g rows g' rows'"
    and root: "g root < 2147483648"
    and closed: "\<And>n q. g n < 2147483648 \<Longrightarrow> q < 4 \<Longrightarrow>
      g (packed_row_child rows n q) < 2147483648"
    and leaf: "\<And>q k b. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> b < 4 \<Longrightarrow>
      (snd (rows (packed_row_child rows (packed_row_child rows (packed_row_child rows root q) k) b)) \<noteq> 0) =
        rust_packed_join_leaf word q k b"
    and x: "x < 8" and y: "y < 8"
  shows "faq_tree_cell (\<lambda>n. snd (rows' n)) (packed_row_child rows') 3 root (int x) (int y) =
    bit word (63 - encoded_morton x y)"
proof (rule packed_join_claims_preserve_tree[OF claims root _ _ _ leaf x y])
  fix q :: nat assume q: "q < 4"
  show "g (packed_row_child rows root q) < 2147483648" by (rule closed[OF root q])
next
  fix q k :: nat assume q: "q < 4" and k: "k < 4"
  show "g (packed_row_child rows (packed_row_child rows root q) k) < 2147483648"
    by (rule closed[OF closed[OF root q] k])
next
  fix q k b :: nat assume q: "q < 4" and k: "k < 4" and b: "b < 4"
  show "g (packed_row_child rows (packed_row_child rows (packed_row_child rows root q) k) b) < 2147483648"
    by (rule closed[OF closed[OF closed[OF root q] k] b])
qed

end
