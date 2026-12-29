theory Rust_D4_Tile_Minimum
  imports Rust_D4_Tile_Kernel Rust_D4_Packed_Physical
begin

lemma tile_candidate_actions:
  assumes "i < 8"
  shows "rust_tile_candidates w ! i = rust_morton_level_three i w"
proof -
  have cases: "i=0 \<or> i=1 \<or> i=2 \<or> i=3 \<or> i=4 \<or> i=5 \<or> i=6 \<or> i=7" using assms by arith
  show ?thesis using cases
    by (auto simp: rust_tile_candidates_def Let_def tile_mirror_is_morton tile_transpose_is_morton tile_reverse_is_morton tile_morton_composition rust_d4_composition_table_def tile_morton_identity)
qed


abbreviation tile_scan_step where "tile_scan_step \<equiv> rust_tile_scan_step"

definition tile_scan_valid :: "(nat \<times> 64 word) list \<Rightarrow> (64 word \<times> 8 word) \<Rightarrow> bool" where
  "tile_scan_valid entries state \<longleftrightarrow>
    (\<forall>e\<in>set entries. fst state \<le> snd e) \<and>
    (entries=[] \<longrightarrow> fst state = -1) \<and>
    (entries\<noteq>[] \<longrightarrow> (\<exists>e\<in>set entries. snd e=fst state)) \<and>
    (\<forall>i<8. bit (snd state) i \<longleftrightarrow> (\<exists>v. (i,v)\<in>set entries \<and> v=fst state))"

lemma tile_scan_empty: "tile_scan_valid [] ((-1::64 word), (0::8 word))"
  by (simp add: tile_scan_valid_def)

lemma tile_scan_step_preserves:
  fixes entries :: "(nat \<times> 64 word) list" and state :: "64 word \<times> 8 word"
  assumes valid: "tile_scan_valid entries state" and fresh: "i \<notin> fst ` set entries" and ib: "i < 8"
  shows "tile_scan_valid (entries @ [(i,c)]) (tile_scan_step state (i,c))"
proof (cases "c < fst state")
  case True
  have lower: "\<forall>e\<in>set entries. c < snd e"
    using valid True unfolding tile_scan_valid_def by (meson order_less_le_trans)
  show ?thesis using valid fresh ib True lower
    by (auto simp: tile_scan_valid_def rust_tile_scan_step_def Let_def bit_push_bit_iff bit_exp_iff)
next
  case False
  note not_less = False
  have le: "fst state \<le> c" using not_less by simp
  show ?thesis
  proof (cases "c = fst state")
    case True
    show ?thesis using valid fresh ib not_less True
      by (auto simp: tile_scan_valid_def rust_tile_scan_step_def Let_def bit_or_iff bit_push_bit_iff bit_exp_iff)
  next
    case False
    have less: "fst state < c" using le False by simp
    have nonempty: "entries \<noteq> []"
      using valid less by (auto simp: tile_scan_valid_def top_word_eq[symmetric])
    show ?thesis using valid fresh ib not_less False less nonempty
      by (auto simp: tile_scan_valid_def rust_tile_scan_step_def Let_def)
  qed
qed

lemma tile_scan_valid_fold:
  assumes distinct: "distinct (map fst entries)" and bounded: "\<And>e. e \<in> set entries \<Longrightarrow> fst e < 8"
  shows "tile_scan_valid entries (foldl tile_scan_step ((-1::64 word),(0::8 word)) entries)"
  using assms
proof (induction entries rule: rev_induct)
  case Nil
  show ?case by (simp add: tile_scan_empty)
next
  case (snoc entry entries)
  obtain i c where entry: "entry = (i,c)" by (cases entry) auto
  have prior_distinct: "distinct (map fst entries)" and fresh: "i \<notin> fst ` set entries"
    using snoc.prems(1) by (auto simp: entry)
  have prior_bounded: "\<And>e. e \<in> set entries \<Longrightarrow> fst e < 8" using snoc.prems(2) by auto
  have ib: "i < 8" using snoc.prems(2)[of entry] by (simp add: entry)
  have prior: "tile_scan_valid entries (foldl tile_scan_step ((-1::64 word),(0::8 word)) entries)"
    by (rule snoc.IH[OF prior_distinct prior_bounded])
  show ?case using tile_scan_step_preserves[OF prior fresh ib, where c=c] by (simp add: entry)
qed

abbreviation tile_scalar_scan where "tile_scalar_scan \<equiv> rust_tile_scalar_scan"

theorem tile_scalar_scan_complete_ties:
  assumes "length candidates = 8" "i < 8"
  shows "bit (snd (tile_scalar_scan candidates)) i \<longleftrightarrow> candidates ! i = fst (tile_scalar_scan candidates)"
proof -
  let ?entries = "map (\<lambda>i. (i,candidates ! i)) [0..<8]"
  have distinct: "distinct (map fst ?entries)" by (simp add: map_map comp_def)
  have bounded: "\<And>e. e \<in> set ?entries \<Longrightarrow> fst e < 8" by auto
  have valid: "tile_scan_valid ?entries (tile_scalar_scan candidates)"
    using tile_scan_valid_fold[OF distinct bounded] by (simp add: rust_tile_scalar_scan_def)
  have im: "i \<in> set [0..<8]" using assms(2) by simp
  have entry: "(i, candidates ! i) \<in> set ?entries" using im by (simp only: set_map; blast)
  have unique: "\<And>v. (i,v) \<in> set ?entries \<Longrightarrow> v = candidates ! i" by (simp only: set_map; blast)
  have bits: "bit (snd (tile_scalar_scan candidates)) i \<longleftrightarrow>
      (\<exists>v. (i,v)\<in>set ?entries \<and> v=fst (tile_scalar_scan candidates))"
    using valid assms(2) unfolding tile_scan_valid_def by blast
  show ?thesis
  proof
    assume selected: "bit (snd (tile_scalar_scan candidates)) i"
    then obtain v where iv: "(i,v) \<in> set ?entries" and minimum: "v=fst (tile_scalar_scan candidates)"
      using bits by blast
    show "candidates ! i = fst (tile_scalar_scan candidates)" using unique[OF iv] minimum by simp
  next
    assume equal: "candidates ! i = fst (tile_scalar_scan candidates)"
    have exists: "\<exists>v. (i,v)\<in>set ?entries \<and> v=fst (tile_scalar_scan candidates)"
    proof (rule exI[where x="candidates ! i"], rule conjI)
      show "(i,candidates ! i) \<in> set ?entries" by (rule entry)
      show "candidates ! i = fst (tile_scalar_scan candidates)" by (rule equal)
    qed
    show "bit (snd (tile_scalar_scan candidates)) i" using bits exists by simp
  qed
qed

end
