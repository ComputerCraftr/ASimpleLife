theory Rust_Candidate_Geometry
  imports Rust_Import
begin

unbundle bit_operations_syntax

text \<open>This finite certificate compares the source-derived seven neighbor
wires with cross-quadrant geometry on every one-hot source. It does not yet
prove the saturating fold, joined step, or centered candidate crop.\<close>

definition candidate_onehot :: "nat \<Rightarrow> nat \<Rightarrow> 64 word list" where
  "candidate_onehot source lane = (replicate 4 0)[source := push_bit lane 1]"

definition candidate_onehot_count :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "candidate_onehot_count receiver lane source source_lane =
     (let wire = rust_candidate_wiring (candidate_onehot source source_lane) ! receiver;
          neighbors = rust_candidate_neighbors (wire ! 1) (wire ! 2) (wire ! 3)
      in length (filter (\<lambda>w. bit w lane) neighbors))"

definition candidate_external_neighbour :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "candidate_external_neighbour receiver lane source source_lane \<longleftrightarrow>
    (let x = int ((receiver mod 2) * 8 + lane mod 8);
         y = int ((receiver div 2) * 8 + lane div 8);
         u = int ((source mod 2) * 8 + source_lane mod 8);
         v = int ((source div 2) * 8 + source_lane div 8)
     in receiver \<noteq> source \<and> abs (x-u) \<le> 1 \<and> abs (y-v) \<le> 1)"

lemma rust_candidate_onehot_certificate:
  "list_all (\<lambda>q. list_all (\<lambda>p. list_all (\<lambda>s. list_all (\<lambda>k.
    candidate_onehot_count q p s k = (if candidate_external_neighbour q p s k then 1 else 0))
    [0..<64]) [0..<4]) [0..<64]) [0..<4]"
  by eval

theorem rust_candidate_onehot_external_count:
  assumes "receiver < 4" "lane < 64" "source < 4" "source_lane < 64"
  shows "candidate_onehot_count receiver lane source source_lane =
    (if candidate_external_neighbour receiver lane source source_lane then 1 else 0)"
  using rust_candidate_onehot_certificate assms by (auto simp: list_all_iff)

text \<open>The imported neighbor moves preserve bitwise unions. This is a
building block for lifting the one-hot certificate to arbitrary source words.\<close>

lemma rust_candidate_neighbors_union:
  "rust_candidate_neighbors (h OR h') (v OR v') (d OR d') =
   map2 (OR) (rust_candidate_neighbors h v d) (rust_candidate_neighbors h' v' d')"
  by (simp add: rust_candidate_neighbors_def; intro conjI; rule bit_eqI; simp add: bit_simps; blast)

lemma rust_candidate_wiring_union:
  assumes "length xs = 4" "length ys = 4"
  shows "rust_candidate_wiring (map2 (OR) xs ys) =
    map2 (map2 (OR)) (rust_candidate_wiring xs) (rust_candidate_wiring ys)"
proof -
  have xlen: "length xs = Suc (Suc (Suc (Suc 0)))" using assms(1) by simp
  then obtain a b c d where xs: "xs = [a,b,c,d]"
    by (auto simp only: length_Suc_conv length_0_conv)
  have ylen: "length ys = Suc (Suc (Suc (Suc 0)))" using assms(2) by simp
  then obtain e f g h where ys: "ys = [e,f,g,h]"
    by (auto simp only: length_Suc_conv length_0_conv)
  show ?thesis
    by (simp add: xs ys rust_candidate_wiring_def; intro conjI; rule bit_eqI; simp add: bit_simps; blast)
qed

lemma candidate_bit_fold_union:
  "bit (foldl (OR) seed words) i =
    (bit seed i \<or> (\<exists>word \<in> set words. bit word i))"
  for seed :: "64 word"
  by (induction words arbitrary: seed) (auto simp: bit_or_iff)

lemma candidate_word_as_onehot_union:
  fixes w :: "64 word"
  shows "w = foldl (OR) 0 (map (\<lambda>i. if bit w i then push_bit i 1 else 0) [0..<64])"
proof (rule bit_eqI)
  fix n assume possible: "possible_bit TYPE(64 word) n"
  have bound: "n < 64" using possible by simp
  let ?pieces = "(map (\<lambda>i. if bit w i then push_bit i 1 else 0) [0..<64] :: 64 word list)"
  show "bit w n = bit (foldl (OR) 0 ?pieces) n"
  proof (cases "bit w n")
    case True
    have "(if bit w n then push_bit n 1 else 0) \<in> set ?pieces"
      by (simp only: set_map; rule imageI; use bound in simp)
    then have member: "push_bit n (1 :: 64 word) \<in> set ?pieces" using True by simp
    have bit: "bit (push_bit n (1 :: 64 word)) n" using possible by (simp add: bit_exp_iff)
    have exists: "\<exists>word \<in> set ?pieces. bit word n"
      using bit member by blast
    have folded: "bit (foldl (OR) 0 ?pieces) n"
      using exists by (simp only: candidate_bit_fold_union bit_0 simp_thms)
    show ?thesis using True folded by simp
  next
    case False
    have "\<not> (\<exists>word \<in> set ?pieces. bit word n)"
      using False possible by (auto simp: bit_push_bit_iff bit_1_iff bit_exp_iff)
    with False show ?thesis by (simp add: candidate_bit_fold_union)
  qed
qed

definition candidate_onehot_contributions :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat list" where
  "candidate_onehot_contributions receiver lane source source_lane =
    (let wire = rust_candidate_wiring (candidate_onehot source source_lane) ! receiver;
         neighbors = rust_candidate_neighbors (wire ! 1) (wire ! 2) (wire ! 3)
     in map fst (filter (\<lambda>(index, word). bit word lane) (zip [0..<7] neighbors)))"

definition candidate_contribution_sources :: "nat \<Rightarrow> nat \<Rightarrow> nat list" where
  "candidate_contribution_sources receiver lane =
    concat (map (\<lambda>source. concat (map (\<lambda>source_lane.
      candidate_onehot_contributions receiver lane source source_lane) [0..<64])) [0..<4])"

lemma rust_candidate_contributions_injective_certificate:
  "list_all (\<lambda>receiver. list_all (\<lambda>lane.
     distinct (candidate_contribution_sources receiver lane)) [0..<64]) [0..<4]"
  by eval

theorem rust_candidate_contributions_injective:
  assumes "receiver < 4" "lane < 64"
  shows "distinct (candidate_contribution_sources receiver lane)"
  using rust_candidate_contributions_injective_certificate assms by (auto simp: list_all_iff)

lemma candidate_nth_fold_union:
  assumes seed: "length seed = 4" and pieces: "\<And>piece. piece \<in> set pieces \<Longrightarrow> length piece = 4"
    and index: "i < 4"
  shows "foldl (map2 (OR)) seed pieces ! i = foldl (OR) (seed ! i) (map (\<lambda>piece. piece ! i) pieces)"
  using seed pieces
proof (induction pieces arbitrary: seed)
  case Nil
  then show ?case by simp
next
  case (Cons piece rest)
  have plen: "length piece = 4" by (rule Cons.prems(2)) simp
  have rest: "\<And>p. p \<in> set rest \<Longrightarrow> length p = 4"
    by (rule Cons.prems(2)) simp
  have next_len: "length (map2 (OR) seed piece) = 4"
    using Cons.prems(1) plen by simp
  have nth_eq: "map2 (OR) seed piece ! i = (seed ! i) OR (piece ! i)"
    using Cons.prems(1) plen index by (simp add: nth_map)
  show ?case using Cons.IH[OF next_len rest] nth_eq by simp
qed

definition candidate_input_pieces :: "64 word list \<Rightarrow> 64 word list list" where
  "candidate_input_pieces children = concat (map (\<lambda>source.
     map (\<lambda>lane. if bit (children ! source) lane then candidate_onehot source lane else replicate 4 0)
       [0..<64]) [0..<4])"

lemma candidate_fold_zero_words:
  fixes initial :: "64 word"
  shows "foldl (OR) initial (map (\<lambda>_. 0) indexes) = initial"
  by (induction indexes arbitrary: initial) simp_all

lemma candidate_fold_union_length:
  assumes "length seed = 4" "\<And>piece. piece \<in> set pieces \<Longrightarrow> length piece = 4"
  shows "length (foldl (map2 (OR)) seed pieces) = 4"
  using assms
proof (induction pieces arbitrary: seed)
  case Nil
  then show ?case by simp
next
  case (Cons piece rest)
  have plen: "length piece = 4" by (rule Cons.prems(2)) simp
  have rest: "\<And>p. p \<in> set rest \<Longrightarrow> length p = 4" by (rule Cons.prems(2)) simp
  have next_len: "length (map2 (OR) seed piece) = 4" using Cons.prems(1) plen by simp
  show ?case using Cons.IH[OF next_len rest] by simp
qed

lemma candidate_piece_nth:
  fixes w :: "64 word"
  assumes "source < 4" "index < 4"
  shows "(if bit w lane then candidate_onehot source lane else replicate 4 0) ! index =
    (if source = index \<and> bit w lane then push_bit lane 1 else 0)"
  using assms by (cases "bit w lane"; simp add: candidate_onehot_def nth_list_update)

lemma candidate_input_pieces_reconstruct:
  assumes len: "length children = 4"
  shows "foldl (map2 (OR)) (replicate 4 0) (candidate_input_pieces children) = children"
proof (rule nth_equalityI)
  have pieces: "\<And>piece. piece \<in> set (candidate_input_pieces children) \<Longrightarrow> length piece = 4"
    by (auto simp: candidate_input_pieces_def candidate_onehot_def)
  have total: "length (foldl (map2 (OR)) (replicate 4 0) (candidate_input_pieces children)) = 4"
    by (rule candidate_fold_union_length) (simp_all add: pieces)
  show "length (foldl (map2 (OR)) (replicate 4 0) (candidate_input_pieces children)) = length children"
    using total len by simp
  fix i assume "i < length (foldl (map2 (OR)) (replicate 4 0) (candidate_input_pieces children))"
  then have index: "i < 4" using total by simp
  have nth: "foldl (map2 (OR)) (replicate 4 0) (candidate_input_pieces children) ! i =
      foldl (OR) 0 (map (\<lambda>piece. piece ! i) (candidate_input_pieces children))"
    using candidate_nth_fold_union[of "replicate 4 0" "candidate_input_pieces children" i] pieces index by simp
  have four: "[0..<4] = [0,1,2,3]" by eval
  have icases: "i = 0 \<or> i = 1 \<or> i = 2 \<or> i = 3" using index by arith
  have folded: "foldl (OR) 0 (map (\<lambda>piece. piece ! i) (candidate_input_pieces children)) = children ! i"
    using icases
    by (elim disjE; hypsubst; simp add: candidate_input_pieces_def candidate_onehot_def four
       comp_def candidate_piece_nth foldl_append candidate_fold_zero_words candidate_word_as_onehot_union[symmetric])
  show "foldl (map2 (OR)) (replicate 4 0) (candidate_input_pieces children) ! i = children ! i"
    using nth folded by simp
qed

definition candidate_moves :: "nat \<Rightarrow> 64 word list \<Rightarrow> 64 word list" where
  "candidate_moves receiver children = (let wire = rust_candidate_wiring children ! receiver
    in rust_candidate_neighbors (wire ! 1) (wire ! 2) (wire ! 3))"

lemma candidate_wiring_lengths:
  "length (rust_candidate_wiring children) = 4"
  "receiver < 4 \<Longrightarrow> length (rust_candidate_wiring children ! receiver) = 4"
proof -
  show "length (rust_candidate_wiring children) = 4" by (simp add: rust_candidate_wiring_def)
  assume "receiver < 4"
  then have cases: "receiver = 0 \<or> receiver = 1 \<or> receiver = 2 \<or> receiver = 3" by arith
  show "length (rust_candidate_wiring children ! receiver) = 4"
    using cases by (elim disjE; hypsubst; simp add: rust_candidate_wiring_def)
qed

lemma candidate_moves_length:
  "length (candidate_moves receiver children) = 7"
  by (simp add: candidate_moves_def rust_candidate_neighbors_def Let_def)

lemma candidate_moves_union:
  assumes q: "receiver < 4" and xs: "length xs = 4" and ys: "length ys = 4"
  shows "candidate_moves receiver (map2 (OR) xs ys) =
    map2 (OR) (candidate_moves receiver xs) (candidate_moves receiver ys)"
proof -
  have row: "rust_candidate_wiring (map2 (OR) xs ys) ! receiver =
      map2 (OR) (rust_candidate_wiring xs ! receiver) (rust_candidate_wiring ys ! receiver)"
    using rust_candidate_wiring_union[OF xs ys] q
    by (simp add: nth_map candidate_wiring_lengths)
  have l: "length (rust_candidate_wiring xs ! receiver) = 4"
    "length (rust_candidate_wiring ys ! receiver) = 4"
    using candidate_wiring_lengths(2)[OF q] by blast+
  show ?thesis
    unfolding candidate_moves_def Let_def row
    using l rust_candidate_neighbors_union[where h="rust_candidate_wiring xs ! receiver ! 1"
      and h'="rust_candidate_wiring ys ! receiver ! 1" and v="rust_candidate_wiring xs ! receiver ! 2"
      and v'="rust_candidate_wiring ys ! receiver ! 2" and d="rust_candidate_wiring xs ! receiver ! 3"
      and d'="rust_candidate_wiring ys ! receiver ! 3"]
    by (simp add: nth_map)
qed

lemma candidate_moves_fold_union:
  assumes q: "receiver < 4" and seed: "length seed = 4"
    and pieces: "\<And>piece. piece \<in> set pieces \<Longrightarrow> length piece = 4"
  shows "candidate_moves receiver (foldl (map2 (OR)) seed pieces) =
    foldl (map2 (OR)) (candidate_moves receiver seed) (map (candidate_moves receiver) pieces)"
  using seed pieces
proof (induction pieces arbitrary: seed)
  case Nil
  then show ?case by simp
next
  case (Cons piece rest)
  have plen: "length piece = 4" by (rule Cons.prems(2)) simp
  have rest: "\<And>p. p \<in> set rest \<Longrightarrow> length p = 4" by (rule Cons.prems(2)) simp
  have next_len: "length (map2 (OR) seed piece) = 4" using Cons.prems(1) plen by simp
  show ?case using Cons.IH[OF next_len rest] candidate_moves_union[OF q Cons.prems(1) plen] by simp
qed

lemma candidate_moves_zero:
  assumes "receiver < 4"
  shows "candidate_moves receiver (replicate 4 0) = replicate 7 0"
proof -
  have cases: "receiver = 0 \<or> receiver = 1 \<or> receiver = 2 \<or> receiver = 3"
    using assms by arith
  show ?thesis using cases
    by (elim disjE; hypsubst; simp add: candidate_moves_def rust_candidate_wiring_def rust_candidate_neighbors_def Let_def eval_nat_numeral)
qed

lemma candidate_moves_from_onehot:
  assumes q: "receiver < 4" and len: "length children = 4"
  shows "candidate_moves receiver children = foldl (map2 (OR)) (replicate 7 0)
    (map (candidate_moves receiver) (candidate_input_pieces children))"
proof -
  have pieces: "\<And>piece. piece \<in> set (candidate_input_pieces children) \<Longrightarrow> length piece = 4"
    by (auto simp: candidate_input_pieces_def candidate_onehot_def)
  have fold: "candidate_moves receiver (foldl (map2 (OR)) (replicate 4 0) (candidate_input_pieces children)) =
    foldl (map2 (OR)) (candidate_moves receiver (replicate 4 0))
      (map (candidate_moves receiver) (candidate_input_pieces children))"
    by (rule candidate_moves_fold_union[OF q]) (simp_all add: pieces)
  show ?thesis using fold candidate_input_pieces_reconstruct[OF len] candidate_moves_zero[OF q] by simp
qed

text \<open>Generic finite count exchange, independent of Rust wiring.\<close>

lemma candidate_distinct_map_filter:
  assumes "distinct (map f xs)"
  shows "distinct (map f (filter P xs))"
  using assms by (induction xs) auto

lemma candidate_distinct_subset_count:
  assumes unique: "distinct selected" and domain: "distinct all"
    and subset: "set selected \<subseteq> set all"
  shows "length (filter (\<lambda>x. x \<in> set selected) all) = length selected"
proof -
  have sets: "set (filter (\<lambda>x. x \<in> set selected) all) = set selected"
    using subset by auto
  have filtered_distinct: "distinct (filter (\<lambda>x. x \<in> set selected) all)"
    using domain by simp
  have "length (filter (\<lambda>x. x \<in> set selected) all) =
    card (set (filter (\<lambda>x. x \<in> set selected) all))"
    using distinct_card[OF filtered_distinct] by simp
  also have "... = card (set selected)" by (simp only: sets)
  also have "... = length selected" using unique by (simp add: distinct_card)
  finally show ?thesis .
qed

lemma candidate_filtered_incidence_count:
  assumes unique: "distinct (map snd incidence)"
    and bound: "\<And>source j. (source,j) \<in> set incidence \<Longrightarrow> j < 7"
  shows "length (filter (\<lambda>j. j \<in> set (map snd (filter P incidence))) [0..<7]) =
    length (filter P incidence)"
proof -
  have distinct: "distinct (map snd (filter P incidence))"
    by (rule candidate_distinct_map_filter[OF unique])
  have subset: "set (map snd (filter P incidence)) \<subseteq> set [0..<7]"
    using bound by auto
  have length: "length (map snd (filter P incidence)) = length (filter P incidence)" by simp
  show ?thesis using candidate_distinct_subset_count[OF distinct _ subset] length by simp
qed

definition candidate_incidence :: "nat \<Rightarrow> nat \<Rightarrow> ((nat \<times> nat) \<times> nat) list" where
  "candidate_incidence receiver lane = concat (map (\<lambda>source.
    concat (map (\<lambda>source_lane. map (\<lambda>j. ((source,source_lane),j))
      (candidate_onehot_contributions receiver lane source source_lane)) [0..<64])) [0..<4])"

lemma candidate_incidence_projection:
  "map snd (candidate_incidence receiver lane) = candidate_contribution_sources receiver lane"
  by (simp add: candidate_incidence_def candidate_contribution_sources_def map_concat comp_def)

lemma candidate_onehot_contributions_bound:
  assumes "j \<in> set (candidate_onehot_contributions receiver lane source source_lane)"
  shows "j < 7"
  using assms unfolding candidate_onehot_contributions_def Let_def
  by (auto dest: set_zip_leftD)

lemma candidate_incidence_bound:
  assumes "(source,j) \<in> set (candidate_incidence receiver lane)"
  shows "j < 7"
  using assms by (auto simp: candidate_incidence_def dest: candidate_onehot_contributions_bound)

lemma candidate_live_incidence_count:
  assumes "receiver < 4" "lane < 64"
  shows "length (filter (\<lambda>j. j \<in> set (map snd (filter P (candidate_incidence receiver lane)))) [0..<7]) =
    length (filter P (candidate_incidence receiver lane))"
proof (rule candidate_filtered_incidence_count)
  show "distinct (map snd (candidate_incidence receiver lane))"
    using rust_candidate_contributions_injective[OF assms] by (simp only: candidate_incidence_projection)
  fix source j
  assume "(source,j) \<in> set (candidate_incidence receiver lane)"
  then show "j < 7" by (rule candidate_incidence_bound)
qed

lemma candidate_nth_fold_union_general:
  fixes seed :: "64 word list"
  assumes seed: "length seed = width" and pieces: "\<And>piece. piece \<in> set pieces \<Longrightarrow> length piece = width"
    and index: "i < width"
  shows "foldl (map2 (OR)) seed pieces ! i = foldl (OR) (seed ! i) (map (\<lambda>piece. piece ! i) pieces)"
  using seed pieces
proof (induction pieces arbitrary: seed)
  case Nil
  then show ?case by simp
next
  case (Cons piece rest)
  have plen: "length piece = width" by (rule Cons.prems(2)) simp
  have rest: "\<And>p. p \<in> set rest \<Longrightarrow> length p = width" by (rule Cons.prems(2)) simp
  have next_len: "length (map2 (OR) seed piece) = width" using Cons.prems(1) plen by simp
  have nth_eq: "map2 (OR) seed piece ! i = (seed ! i) OR (piece ! i)"
    using Cons.prems(1) plen index by (simp add: nth_map)
  show ?case using Cons.IH[OF next_len rest] nth_eq by simp
qed

lemma candidate_moves_bit_from_onehot:
  assumes q: "receiver < 4" and len: "length children = 4" and j: "j < 7"
  shows "bit (candidate_moves receiver children ! j) lane \<longleftrightarrow>
    (\<exists>piece \<in> set (candidate_input_pieces children). bit (candidate_moves receiver piece ! j) lane)"
proof -
  have pieces: "\<And>piece. piece \<in> set (map (candidate_moves receiver) (candidate_input_pieces children)) \<Longrightarrow> length piece = 7"
    by (auto simp: candidate_moves_length)
  have folded: "foldl (map2 (OR)) (replicate 7 0)
      (map (candidate_moves receiver) (candidate_input_pieces children)) ! j =
    foldl (OR) 0 (map (\<lambda>piece. candidate_moves receiver piece ! j) (candidate_input_pieces children))"
    using candidate_nth_fold_union_general[of "replicate 7 0" 7 "map (candidate_moves receiver) (candidate_input_pieces children)" j] pieces j
    by (simp add: comp_def)
  show ?thesis using candidate_moves_from_onehot[OF q len] folded
    by (auto simp: candidate_bit_fold_union)
qed

lemma candidate_indexed_bit_member:
  fixes xs :: "64 word list"
  assumes len: "length xs = 7" and j: "j < 7"
  shows "j \<in> set (map fst (filter (\<lambda>(index,word). bit word lane) (zip [0..<7] xs))) \<longleftrightarrow> bit (xs ! j) lane"
proof
  assume "j \<in> set (map fst (filter (\<lambda>(index,word). bit word lane) (zip [0..<7] xs)))"
  then obtain word where entry: "(j,word) \<in> set (zip [0..<7] xs)" and bit: "bit word lane" by auto
  have "word = xs ! j" using entry j len by (auto simp: in_set_zip nth_upt)
  with bit show "bit (xs ! j) lane" by simp
next
  assume bit: "bit (xs ! j) lane"
  have entry: "(j,xs ! j) \<in> set (zip [0..<7] xs)"
    using j len by (auto simp: in_set_zip nth_upt intro!: exI[of _ j])
  have selected: "(j,xs ! j) \<in> set (filter (\<lambda>(index,word). bit word lane) (zip [0..<7] xs))"
    using entry bit by simp
  have "fst (j,xs ! j) \<in> fst ` set (filter (\<lambda>(index,word). bit word lane) (zip [0..<7] xs))"
    by (rule imageI[OF selected])
  then show "j \<in> set (map fst (filter (\<lambda>(index,word). bit word lane) (zip [0..<7] xs)))"
    by simp
qed

lemma candidate_onehot_contribution_member:
  assumes j: "j < 7"
  shows "j \<in> set (candidate_onehot_contributions receiver lane source source_lane) \<longleftrightarrow>
    bit (candidate_moves receiver (candidate_onehot source source_lane) ! j) lane"
  unfolding candidate_onehot_contributions_def candidate_moves_def Let_def
  by (rule candidate_indexed_bit_member) (simp_all add: rust_candidate_neighbors_def j)

lemma candidate_moves_live_source:
  assumes q: "receiver < 4" and len: "length children = 4" and j: "j < 7"
  shows "bit (candidate_moves receiver children ! j) lane \<longleftrightarrow>
    (\<exists>source<4. \<exists>source_lane<64. bit (children ! source) source_lane \<and>
      bit (candidate_moves receiver (candidate_onehot source source_lane) ! j) lane)"
proof -
  have zero: "\<not> bit (candidate_moves receiver (replicate 4 0) ! j) lane"
    using candidate_moves_zero[OF q] j by simp
  have basis: "bit (candidate_moves receiver children ! j) lane \<longleftrightarrow>
    (\<exists>piece \<in> set (candidate_input_pieces children). bit (candidate_moves receiver piece ! j) lane)"
    by (rule candidate_moves_bit_from_onehot[OF q len j])
  show ?thesis
  proof
    assume "bit (candidate_moves receiver children ! j) lane"
    then obtain piece where pin: "piece \<in> set (candidate_input_pieces children)"
      and pbit: "bit (candidate_moves receiver piece ! j) lane" using basis by blast
    from pin obtain source source_lane where source: "source < 4" and slane: "source_lane < 64"
      and piece: "piece = (if bit (children ! source) source_lane then candidate_onehot source source_lane else replicate 4 0)"
      by (auto simp: candidate_input_pieces_def)
    have live: "bit (children ! source) source_lane"
    proof (rule ccontr)
      assume dead: "\<not> bit (children ! source) source_lane"
      have "piece = replicate 4 0" using piece dead by simp
      with pbit zero show False by simp
    qed
    have bit: "bit (candidate_moves receiver (candidate_onehot source source_lane) ! j) lane"
      using pbit piece live by simp
    show "\<exists>source<4. \<exists>source_lane<64. bit (children ! source) source_lane \<and>
      bit (candidate_moves receiver (candidate_onehot source source_lane) ! j) lane"
      using source slane live bit by blast
  next
    assume "\<exists>source<4. \<exists>source_lane<64. bit (children ! source) source_lane \<and>
      bit (candidate_moves receiver (candidate_onehot source source_lane) ! j) lane"
    then obtain source source_lane where source: "source < 4" and slane: "source_lane < 64"
      and live: "bit (children ! source) source_lane"
      and bit: "bit (candidate_moves receiver (candidate_onehot source source_lane) ! j) lane" by blast
    let ?group = "map (\<lambda>k. if bit (children ! source) k then candidate_onehot source k else replicate 4 0) [0..<64]"
    have piece: "(if bit (children ! source) source_lane then candidate_onehot source source_lane else replicate 4 0) \<in> set ?group"
      by (simp only: set_map; rule imageI; use slane in simp)
    have group: "?group \<in> set (map (\<lambda>s. map (\<lambda>k. if bit (children ! s) k then candidate_onehot s k else replicate 4 0) [0..<64]) [0..<4])"
      by (simp only: set_map; rule imageI; use source in simp)
    have piece_live: "candidate_onehot source source_lane \<in> set ?group" using piece live by simp
    have "candidate_onehot source source_lane \<in> set (candidate_input_pieces children)"
      unfolding candidate_input_pieces_def using piece_live group by (simp only: set_concat; blast)
    with basis bit show "bit (candidate_moves receiver children ! j) lane" by blast
  qed
qed

lemma candidate_incidence_entry:
  "((source,source_lane),j) \<in> set (candidate_incidence receiver lane) \<longleftrightarrow>
    source < 4 \<and> source_lane < 64 \<and> j \<in> set (candidate_onehot_contributions receiver lane source source_lane)"
proof
  assume entry: "((source,source_lane),j) \<in> set (candidate_incidence receiver lane)"
  then show "source < 4 \<and> source_lane < 64 \<and> j \<in> set (candidate_onehot_contributions receiver lane source source_lane)"
    by (auto simp: candidate_incidence_def)
next
  assume all: "source < 4 \<and> source_lane < 64 \<and> j \<in> set (candidate_onehot_contributions receiver lane source source_lane)"
  let ?tagged = "map (\<lambda>j. ((source,source_lane),j)) (candidate_onehot_contributions receiver lane source source_lane)"
  let ?group = "concat (map (\<lambda>k. map (\<lambda>j. ((source,k),j)) (candidate_onehot_contributions receiver lane source k)) [0..<64])"
  let ?groups = "map (\<lambda>s. concat (map (\<lambda>k. map (\<lambda>j. ((s,k),j)) (candidate_onehot_contributions receiver lane s k)) [0..<64])) [0..<4]"
  have tagged: "((source,source_lane),j) \<in> set ?tagged"
    by (simp only: set_map; rule imageI; use all in simp)
  have taggroup: "?tagged \<in> set (map (\<lambda>k. map (\<lambda>j. ((source,k),j)) (candidate_onehot_contributions receiver lane source k)) [0..<64])"
    by (simp only: set_map; rule imageI; use all in simp)
  have inside: "((source,source_lane),j) \<in> set ?group"
    using tagged taggroup by (simp only: set_concat; blast)
  have group: "?group \<in> set ?groups"
    by (simp only: set_map; rule imageI; use all in simp)
  show "((source,source_lane),j) \<in> set (candidate_incidence receiver lane)"
    unfolding candidate_incidence_def
    using inside group by (simp only: set_concat; blast)
qed

lemma candidate_live_incidence_member:
  assumes q: "receiver < 4" and len: "length children = 4" and j: "j < 7"
  shows "bit (candidate_moves receiver children ! j) lane \<longleftrightarrow>
    j \<in> set (map snd (filter (\<lambda>(source,index). bit (children ! fst source) (snd source))
      (candidate_incidence receiver lane)))"
proof
  assume "bit (candidate_moves receiver children ! j) lane"
  then obtain source source_lane where source: "source < 4" and slane: "source_lane < 64"
    and live: "bit (children ! source) source_lane"
    and bit: "bit (candidate_moves receiver (candidate_onehot source source_lane) ! j) lane"
    using candidate_moves_live_source[OF q len j] by blast
  have membership: "j \<in> set (candidate_onehot_contributions receiver lane source source_lane)"
    using bit candidate_onehot_contribution_member[OF j] by simp
  have entry: "((source,source_lane),j) \<in> set (candidate_incidence receiver lane)"
    using source slane membership by (simp only: candidate_incidence_entry)
  have selected: "((source,source_lane),j) \<in> set (filter (\<lambda>(source,index). bit (children ! fst source) (snd source)) (candidate_incidence receiver lane))"
    using entry live by simp
  have "snd ((source,source_lane),j) \<in> snd ` set (filter (\<lambda>(source,index). bit (children ! fst source) (snd source)) (candidate_incidence receiver lane))"
    by (rule imageI[OF selected])
  then show "j \<in> set (map snd (filter (\<lambda>(source,index). bit (children ! fst source) (snd source)) (candidate_incidence receiver lane)))"
    by simp
next
  assume "j \<in> set (map snd (filter (\<lambda>(source,index). bit (children ! fst source) (snd source)) (candidate_incidence receiver lane)))"
  then obtain source where entry: "(source,j) \<in> set (candidate_incidence receiver lane)"
    and live: "bit (children ! fst source) (snd source)" by auto
  obtain s k where source: "source = (s,k)" by (cases source)
  from entry source have bounds: "s < 4" "k < 64"
    and membership: "j \<in> set (candidate_onehot_contributions receiver lane s k)"
    by (simp_all add: candidate_incidence_entry)
  have bit: "bit (candidate_moves receiver (candidate_onehot s k) ! j) lane"
    using membership candidate_onehot_contribution_member[OF j] by simp
  have "\<exists>source<4. \<exists>source_lane<64. bit (children ! source) source_lane \<and>
    bit (candidate_moves receiver (candidate_onehot source source_lane) ! j) lane"
    using bounds live source bit by auto
  then show "bit (candidate_moves receiver children ! j) lane"
    using candidate_moves_live_source[OF q len j] by simp
qed

lemma candidate_live_contribution_count:
  assumes q: "receiver < 4" and lane: "lane < 64" and len: "length children = 4"
  shows "length (filter (\<lambda>word. bit word lane) (candidate_moves receiver children)) =
    length (filter (\<lambda>(source,index). bit (children ! fst source) (snd source))
      (candidate_incidence receiver lane))"
proof -
  let ?moves = "candidate_moves receiver children"
  let ?incidence = "candidate_incidence receiver lane"
  let ?live = "\<lambda>(source,index). bit (children ! fst source) (snd source)"
  have listed: "?moves = map (nth ?moves) [0..<7]"
    using map_nth[of ?moves] candidate_moves_length[of receiver children] by simp
  have indexed: "length (filter (\<lambda>word. bit word lane) ?moves) =
    length (filter (\<lambda>j. bit (?moves ! j) lane) [0..<7])"
    by (subst listed) (simp add: filter_map comp_def)
  have selected: "filter (\<lambda>j. bit (?moves ! j) lane) [0..<7] =
    filter (\<lambda>j. j \<in> set (map snd (filter ?live ?incidence))) [0..<7]"
    by (rule filter_cong) (auto simp: candidate_live_incidence_member[OF q len])
  show ?thesis using indexed selected candidate_live_incidence_count[OF q lane, where P="?live"] by simp
qed

lemma candidate_contribution_length:
  assumes q: "receiver < 4" and lane: "lane < 64" and s: "source < 4" and k: "source_lane < 64"
  shows "length (candidate_onehot_contributions receiver lane source source_lane) =
    (if candidate_external_neighbour receiver lane source source_lane then 1 else 0)"
proof -
  let ?wire = "rust_candidate_wiring (candidate_onehot source source_lane) ! receiver"
  let ?neighbors = "rust_candidate_neighbors (?wire ! 1) (?wire ! 2) (?wire ! 3)"
  let ?pairs = "zip [0..<7] ?neighbors"
  have len: "length ?neighbors = 7" by (simp add: rust_candidate_neighbors_def)
  have snd: "map snd ?pairs = ?neighbors" using len by simp
  have filtered: "filter (\<lambda>word. bit word lane) (map snd ?pairs) =
    map snd (filter (\<lambda>(index,word). bit word lane) ?pairs)"
    by (simp add: filter_map comp_def case_prod_unfold)
  have "length (candidate_onehot_contributions receiver lane source source_lane) =
    candidate_onehot_count receiver lane source source_lane"
    using snd filtered by (simp add: candidate_onehot_contributions_def candidate_onehot_count_def Let_def)
  then show ?thesis using rust_candidate_onehot_external_count[OF q lane s k] by simp
qed

lemma candidate_length_filter_concat_map:
  "length (filter P (concat (map f xs))) = sum_list (map (\<lambda>x. length (filter P (f x))) xs)"
  by (induction xs) simp_all

lemma candidate_length_filter_as_sum:
  "length (filter P xs) = sum_list (map (\<lambda>x. if P x then 1 else 0) xs)"
  by (induction xs) simp_all

lemma candidate_filter_constant_length:
  "length (filter (\<lambda>_. b) xs) = (if b then length xs else 0)"
  by (cases b) simp_all

lemma candidate_sum_concat_map:
  "sum_list (map f (concat (map g xs))) = sum_list (map (\<lambda>x. sum_list (map f (g x))) xs)"
  for f :: "'a \<Rightarrow> nat"
  by (induction xs) simp_all

lemma candidate_tagged_filter_count:
  "length (filter (\<lambda>(s,j). P s) (map (Pair source) xs)) = (if P source then length xs else 0)"
  by (cases "P source") (simp_all add: filter_map)

lemma candidate_live_incidence_matches_external_labels:
  assumes q: "receiver < 4" and lane: "lane < 64"
  shows "length (filter (\<lambda>(source,index). bit (children ! fst source) (snd source))
      (candidate_incidence receiver lane)) =
    length (filter (\<lambda>(source,source_lane). bit (children ! source) source_lane \<and>
      candidate_external_neighbour receiver lane source source_lane)
      (concat (map (\<lambda>source. map (Pair source) [0..<64]) [0..<4])))"
proof -
  have contribution: "length (candidate_onehot_contributions receiver lane source source_lane) =
    (if candidate_external_neighbour receiver lane source source_lane then 1 else 0)"
    if "source < 4" "source_lane < 64" for source source_lane
    by (rule candidate_contribution_length[OF q lane that])
  have incidence: "length (filter (\<lambda>(source,index). bit (children ! fst source) (snd source))
      (candidate_incidence receiver lane)) =
    sum_list (map (\<lambda>source. sum_list (map (\<lambda>source_lane.
      if bit (children ! source) source_lane then length (candidate_onehot_contributions receiver lane source source_lane) else 0)
      [0..<64])) [0..<4])"
    unfolding candidate_incidence_def
    by (simp add: candidate_length_filter_concat_map candidate_tagged_filter_count
      candidate_filter_constant_length comp_def case_prod_unfold)
  have labels: "length (filter (\<lambda>(source,source_lane). bit (children ! source) source_lane \<and>
      candidate_external_neighbour receiver lane source source_lane)
      (concat (map (\<lambda>source. map (Pair source) [0..<64]) [0..<4]))) =
    sum_list (map (\<lambda>source. sum_list (map (\<lambda>source_lane.
      if bit (children ! source) source_lane \<and> candidate_external_neighbour receiver lane source source_lane then 1 else 0)
      [0..<64])) [0..<4])"
    by (simp add: candidate_length_filter_concat_map candidate_length_filter_as_sum candidate_sum_concat_map filter_map comp_def case_prod_unfold)
  have each: "(if bit (children ! source) source_lane then length (candidate_onehot_contributions receiver lane source source_lane) else 0) =
    (if bit (children ! source) source_lane \<and> candidate_external_neighbour receiver lane source source_lane then 1 else 0)"
    if "source < 4" "source_lane < 64" for source source_lane
    using contribution[OF that] by simp
  have inner: "sum_list (map (\<lambda>source_lane. if bit (children ! source) source_lane then
      length (candidate_onehot_contributions receiver lane source source_lane) else 0) [0..<64]) =
    sum_list (map (\<lambda>source_lane. if bit (children ! source) source_lane \<and>
      candidate_external_neighbour receiver lane source source_lane then 1 else 0) [0..<64])"
    if "source < 4" for source
    by (rule arg_cong[where f=sum_list]; rule map_cong[OF refl]; use that in \<open>simp add: each\<close>)
  have sums: "sum_list (map (\<lambda>source. sum_list (map (\<lambda>source_lane.
      if bit (children ! source) source_lane then length (candidate_onehot_contributions receiver lane source source_lane) else 0)
      [0..<64])) [0..<4]) =
    sum_list (map (\<lambda>source. sum_list (map (\<lambda>source_lane.
      if bit (children ! source) source_lane \<and> candidate_external_neighbour receiver lane source source_lane then 1 else 0)
      [0..<64])) [0..<4])"
    by (rule arg_cong[where f=sum_list]; rule map_cong[OF refl]; simp add: inner)
  show ?thesis using incidence labels sums by simp
qed

end
