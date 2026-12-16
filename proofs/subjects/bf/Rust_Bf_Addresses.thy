theory Rust_Bf_Addresses
  imports Rust_Bf_Rom "HOL-Library.Multiset"
begin

text \<open>The two sorts may reorder whole groups. The following results use
  the permutation contract of the library sorts, without assuming an address
  result, uniqueness of writes, or enough space in the hash field.\<close>

lemma bf_group_occurrences:
  "mset (concat (map snd (rust_bf_group p gs))) =
    add_mset (fst p) (mset (concat (map snd gs)))"
  by (induction gs) (auto simp: ac_simps split: if_splits)

lemma bf_group_occurrences_fold:
  "mset (concat (map snd (foldl (\<lambda>gs p. rust_bf_group p gs) gs ps))) =
    mset (map fst ps) + mset (concat (map snd gs))"
  by (induction ps arbitrary: gs) (simp_all add: bf_group_occurrences ac_simps)

lemma rust_bf_rom_writes_once:
  assumes perm: "mset gs = mset (rust_bf_groups rows)"
  shows "mset (concat (map snd gs)) = mset [0..<length rows]"
proof -
  have "mset (concat (map snd gs)) = mset (concat (map snd (rust_bf_groups rows)))"
    by (simp only: mset_concat sum_mset_sum_list[symmetric] mset_map perm)
  then show ?thesis by (simp add: rust_bf_groups_def bf_group_occurrences_fold map_fst_zip)
qed

lemma bf_group_length_step:
  "length (rust_bf_group p gs) \<le> Suc (length gs)"
  by (induction gs) (auto split: if_splits)

lemma bf_group_length_fold:
  "length (foldl (\<lambda>gs p. rust_bf_group p gs) gs ps) \<le> length gs + length ps"
proof (induction ps arbitrary: gs)
  case Nil then show ?case by simp
next
  case (Cons p ps)
  show ?case using Cons.IH[of "rust_bf_group p gs"] bf_group_length_step[of p gs]
    by (simp; arith)
qed

lemma rust_bf_rom_hash_fits:
  assumes perm: "mset gs = mset (rust_bf_groups rows)" and size: "length rows \<le> 72"
  shows "length gs \<le> 1024"
proof -
  have "length (rust_bf_groups rows) \<le> length rows"
    using bf_group_length_fold[of "[]" "zip [0..<length rows] (map rust_bf_blank rows)"]
    by (simp add: rust_bf_groups_def)
  with mset_eq_length[OF perm] size show ?thesis by arith
qed

lemma bf_fill_length [simp]:
  "length (foldl (\<lambda>v i. v[i := b]) a indices) = length a"
  by (induction indices arbitrary: a) simp_all

lemma bf_fill_at:
  assumes "pc < length a"
  shows "foldl (\<lambda>v i. v[i := b]) a indices ! pc =
    (if pc \<in> set indices then b else a ! pc)"
  using assms by (induction indices arbitrary: a) (auto simp: nth_list_update)

lemma bf_scatter_at:
  assumes "pc < length a"
  shows "rust_bf_scatter gs h a ! pc =
    (case rust_bf_address gs pc of None \<Rightarrow> a ! pc
      | Some k \<Rightarrow> Some (rust_bf_lsb 10 (h+k)))"
  using assms
  by (induction gs arbitrary: h a) (auto simp: bf_fill_at split: option.splits if_splits)

theorem rust_bf_addresses_refine:
  assumes "pc < n"
  shows "rust_bf_addresses n gs ! pc = rust_bf_addr_bits gs pc"
  using assms by (simp add: rust_bf_addresses_def bf_scatter_at rust_bf_addr_bits_def
    split: option.splits)

lemma bf_scatter_length:
  "length (rust_bf_scatter gs h a) = length a"
  by (induction gs arbitrary: h a) simp_all

theorem rust_bf_entire_address_vector:
  "rust_bf_addresses n gs = map (rust_bf_addr_bits gs) [0..<n]"
proof (rule nth_equalityI)
  show "length (rust_bf_addresses n gs) = length (map (rust_bf_addr_bits gs) [0..<n])"
    by (simp add: rust_bf_addresses_def bf_scatter_length)
  fix i assume "i < length (rust_bf_addresses n gs)"
  then have valid: "i < n" by (simp add: rust_bf_addresses_def bf_scatter_length)
  show "rust_bf_addresses n gs ! i = map (rust_bf_addr_bits gs) [0..<n] ! i"
    using valid by (simp add: rust_bf_addresses_refine)
qed

theorem rust_bf_scattered_fetch:
  assumes perm: "mset gs = mset (rust_bf_groups rows)"
    and size: "length rows \<le> 72" and valid: "pc < length rows"
  shows "\<exists>bits. rust_bf_addresses (length rows) gs ! pc = Some bits \<and>
    bf_read_lsb bits < length gs \<and>
    bf_read_columns (rust_bf_word_at gs (bf_read_lsb bits)) = rows ! pc"
  unfolding rust_bf_addresses_refine[OF valid]
  by (rule rust_bf_rom_two_table_lookup[OF mset_eq_setD[OF perm] rust_bf_rom_hash_fits[OF perm size] valid])

end
