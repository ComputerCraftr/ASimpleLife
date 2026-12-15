theory Rust_Disconnected_Atlas_Transport
  imports Rust_Disconnected_Atlas_Caller
begin

text \<open>The cyclic chart action is a permutation of abstract chart owners.
This is not a rotation of the planar Life grid or a new physical seam.\<close>

lemma rust_atlas_destination_injective_finite:
  "list_all (\<lambda>shift. list_all (\<lambda>a. list_all (\<lambda>b.
    (rust_atlas_destination a shift = rust_atlas_destination b shift) = (a = b))
    [0..<12]) [0..<12]) [0..<12]"
  by eval

lemma atlas_fold_update_preserves:
  assumes "k < length initial_list" "\<forall>j\<in>set xs. f j \<noteq> k"
  shows "(foldl (\<lambda>v j. v[f j := payload j]) initial_list xs) ! k = initial_list ! k"
  using assms by (induction xs arbitrary: initial_list) (auto simp: nth_list_update)

lemma atlas_fold_update_selects:
  assumes distinct: "distinct (map f xs)" and member: "i \<in> set xs"
    and bound: "f i < length initial_list"
  shows "(foldl (\<lambda>v j. v[f j := payload j]) initial_list xs) ! f i = payload i"
  using distinct member bound
proof (induction xs arbitrary: initial_list)
  case Nil then show ?case by simp
next
  case (Cons j js)
  show ?case
  proof (cases "i = j")
    case True
    have fresh: "\<forall>q\<in>set js. f q \<noteq> f i"
      using Cons.prems(1) True by (auto simp: image_iff)
    have keep: "(foldl (\<lambda>v q. v[f q := payload q])
        (initial_list[f j := payload j]) js) ! f i = (initial_list[f j := payload j]) ! f i"
      by (rule atlas_fold_update_preserves) (use Cons.prems(3) fresh in auto)
    show ?thesis using keep True Cons.prems(3) by (simp add: nth_list_update)
  next
    case False
    have tail_member: "i \<in> set js" using Cons.prems(2) False by simp
    have tail_distinct: "distinct (map f js)" using Cons.prems(1) by simp
    have tail_bound: "f i < length (initial_list[f j := payload j])" using Cons.prems(3) by simp
    show ?thesis using Cons.IH[OF tail_distinct tail_member tail_bound] by simp
  qed
qed

lemma atlas_move_fst_fold:
  "fst (foldl (\<lambda>(placed, carried) source.
     let dest = f source in (placed[dest := marks ! source], carried[dest := weights ! source]))
     (a,b) xs) = foldl (\<lambda>placed source. placed[f source := marks ! source]) a xs"
  by (induction xs arbitrary: a b) (simp_all add: Let_def)

lemma atlas_move_snd_fold:
  "snd (foldl (\<lambda>(placed, carried) source.
     let dest = f source in (placed[dest := marks ! source], carried[dest := weights ! source]))
     (a,b) xs) = foldl (\<lambda>carried source. carried[f source := weights ! source]) b xs"
  by (induction xs arbitrary: a b) (simp_all add: Let_def)

theorem rust_atlas_move_preserves_marked_chart:
  assumes "source < 12" "shift < 12"
  shows "fst (rust_atlas_move marks weights shift) ! rust_atlas_destination source shift = marks ! source"
    and "snd (rust_atlas_move marks weights shift) ! rust_atlas_destination source shift = weights ! source"
proof -
  have injective: "inj_on (\<lambda>i. rust_atlas_destination i shift) (set [0..<12])"
    using rust_atlas_destination_injective_finite assms(2)
    by (auto simp: list_all_iff inj_on_def)
  have distinct: "distinct (map (\<lambda>i. rust_atlas_destination i shift) [0..<12])"
    using injective by (simp add: distinct_map)
  have member: "source \<in> set [0..<12]" using assms(1) by simp
  have bound: "rust_atlas_destination source shift < length (replicate 12 x)" for x
    using rust_atlas_destination_bounded by simp
  show "fst (rust_atlas_move marks weights shift) ! rust_atlas_destination source shift = marks ! source"
    unfolding rust_atlas_move_def atlas_move_fst_fold
    by (rule atlas_fold_update_selects[OF distinct member bound])
  show "snd (rust_atlas_move marks weights shift) ! rust_atlas_destination source shift = weights ! source"
    unfolding rust_atlas_move_def atlas_move_snd_fold
    by (rule atlas_fold_update_selects[OF distinct member bound])
qed


theorem rust_atlas_golay_steps_transport_marks:
  assumes "source < 12"
  shows "projective_h (unat (rust_encoded_cycle ! source)) =
      unat (rust_encoded_cycle ! rust_atlas_destination source 1) \<and>
    fst (rust_atlas_move marks weights 1) ! rust_atlas_destination source 1 = marks ! source \<and>
    snd (rust_atlas_move marks weights 1) ! rust_atlas_destination source 1 = weights ! source \<and>
    projective_h (projective_h (unat (rust_encoded_cycle ! source))) =
      unat (rust_encoded_cycle ! rust_atlas_destination source 2) \<and>
    fst (rust_atlas_move marks weights 2) ! rust_atlas_destination source 2 = marks ! source \<and>
    snd (rust_atlas_move marks weights 2) ! rust_atlas_destination source 2 = weights ! source"
proof -
  have member: "source \<in> set [0..<12]" using assms by simp
  note cycle = bspec[OF rust_atlas_destination_h_and_square[unfolded list_all_iff] member]
  have one: "(1::nat) < 12" by simp
  have two: "(2::nat) < 12" by simp
  show ?thesis
    using cycle rust_atlas_move_preserves_marked_chart[OF assms one, where marks=marks and weights=weights]
      rust_atlas_move_preserves_marked_chart[OF assms two, where marks=marks and weights=weights]
    by blast
qed

text \<open>The label action extends to any number of steps. The order
  statement concerns the twelve distinct labels, even if a particular
  payload has a smaller period.\<close>

theorem rust_atlas_projective_power:
  assumes "i < 12"
  shows "(projective_h ^^ n) (unat (rust_encoded_cycle ! i)) =
      unat (rust_encoded_cycle ! rust_atlas_destination i n)"
proof (induction n)
  case 0
  then show ?case using assms by (simp add: rust_atlas_destination_def)
next
  case (Suc n)
  have member: "rust_atlas_destination i n \<in> set [0..<12]"
    by (simp add: rust_atlas_destination_bounded)
  have step: "rust_atlas_destination (rust_atlas_destination i n) 1 =
      rust_atlas_destination i (Suc n)"
    by (simp only: rust_atlas_destination_def mod_add_left_eq; simp)
  note one = bspec[OF rust_atlas_destination_h_and_square[unfolded list_all_iff] member]
  note advance = one[THEN conjunct1, unfolded step]
  show ?case by (simp add: Suc.IH advance)
qed

theorem rust_atlas_exact_periods:
  assumes "i < 12"
  shows "((projective_h ^^ n) (unat (rust_encoded_cycle ! i)) =
           unat (rust_encoded_cycle ! i)) \<longleftrightarrow> n mod 12 = 0"
    and "((projective_h ^^ (2*n)) (unat (rust_encoded_cycle ! i)) =
           unat (rust_encoded_cycle ! i)) \<longleftrightarrow> n mod 6 = 0"
proof -
  have inject: "list_all (\<lambda>j. list_all (\<lambda>k.
    (unat (rust_encoded_cycle ! j) = unat (rust_encoded_cycle ! k)) = (j = k))
    [0..<12]) [0..<12]" by eval
  have eq: "((projective_h ^^ k) (unat (rust_encoded_cycle ! i)) =
         unat (rust_encoded_cycle ! i)) = (rust_atlas_destination i k = i)" for k
    unfolding rust_atlas_projective_power[OF assms]
    using inject assms rust_atlas_destination_bounded[of i k]
    by (auto simp: list_all_iff)
  have shifts: "list_all (\<lambda>j. list_all (\<lambda>k.
    (rust_atlas_destination j k = j) = (k = 0)) [0..<12]) [0..<12]" by eval
  have period: "(rust_atlas_destination i k = i) = (k mod 12 = 0)" for k
  proof -
    have m: "i \<in> set [0..<12]" and r: "k mod 12 \<in> set [0..<12]"
      using assms by simp_all
    note inner = bspec[OF shifts[unfolded list_all_iff] m]
    show ?thesis using bspec[OF inner r] by (simp only: rust_atlas_destination_def mod_add_right_eq)
  qed
  have twice: "(2*n) mod 12 = 2*(n mod 6)"
    using mult_mod_right[where c="2::nat" and a=n and b=6] by simp
  show "((projective_h ^^ n) (unat (rust_encoded_cycle ! i)) =
         unat (rust_encoded_cycle ! i)) \<longleftrightarrow> n mod 12 = 0"
    by (simp only: eq period)
  show "((projective_h ^^ (2*n)) (unat (rust_encoded_cycle ! i)) =
         unat (rust_encoded_cycle ! i)) \<longleftrightarrow> n mod 6 = 0"
    by (simp only: eq period twice; simp)
qed

lemma atlas_move_lengths:
  "length (fst (rust_atlas_move marks weights shift)) = 12"
  "length (snd (rust_atlas_move marks weights shift)) = 12"
proof -
  have keep: "length (foldl (\<lambda>v i. v[f i := payload ! i]) a xs) = length a"
    for f :: "nat \<Rightarrow> nat" and payload a :: "'a list" and xs
    by (induction xs arbitrary: a) simp_all
  show "length (fst (rust_atlas_move marks weights shift)) = 12"
    unfolding rust_atlas_move_def atlas_move_fst_fold by (simp add: keep)
  show "length (snd (rust_atlas_move marks weights shift)) = 12"
    unfolding rust_atlas_move_def atlas_move_snd_fold by (simp add: keep)
qed

theorem rust_atlas_composed_placement:
  fixes marks :: "bool list" and weights :: "nat list"
  assumes a: "a < 12" and b: "b < 12"
  defines "p \<equiv> rust_atlas_move marks weights a"
  shows "rust_atlas_move (fst p) (snd p) b = rust_atlas_move marks weights ((a+b) mod 12)"
proof -
  let ?k = "(a+b) mod 12"
  let ?two = "rust_atlas_move (fst p) (snd p) b"
  let ?one = "rust_atlas_move marks weights ?k"
  have same: "fst ?two ! j = fst ?one ! j \<and> snd ?two ! j = snd ?one ! j"
    if j: "j < 12" for j
  proof -
    let ?i = "rust_atlas_destination j (12 - ?k)"
    let ?m = "rust_atlas_destination ?i a"
    have i: "?i < 12" and m: "?m < 12" and k: "?k < 12"
      by (simp_all add: rust_atlas_destination_bounded)
    have inverse: "list_all (\<lambda>shift. list_all (\<lambda>dest.
      rust_atlas_destination (rust_atlas_destination dest (12 - shift)) shift = dest)
      [0..<12]) [0..<12]" by eval
    have km: "?k \<in> set [0..<12]" and jm: "j \<in> set [0..<12]"
      using j k by simp_all
    note inv = bspec[OF inverse[unfolded list_all_iff] km]
    have first: "rust_atlas_destination ?i ?k = j" by (rule bspec[OF inv jm])
    have second: "rust_atlas_destination ?m b = j"
      using first by (simp only: rust_atlas_destination_def mod_add_left_eq mod_add_right_eq add.assoc)
    note x = rust_atlas_move_preserves_marked_chart[OF i a, where marks=marks and weights=weights]
    note y = rust_atlas_move_preserves_marked_chart[OF m b, where marks="fst p" and weights="snd p"]
    note z = rust_atlas_move_preserves_marked_chart[OF i k, where marks=marks and weights=weights]
    show ?thesis using x y[unfolded second p_def] z[unfolded first] unfolding p_def by metis
  qed
  have "fst ?two = fst ?one" "snd ?two = snd ?one"
    by (rule nth_equalityI; simp only: atlas_move_lengths; use same in blast)+
  then show ?thesis by (rule prod_eqI)
qed

theorem rust_atlas_composed_readout:
  fixes marks :: "bool list" and weights :: "nat list"
  assumes a: "a < 12" and b: "b < 12" and prior: "prior < 8"
    and weights: "\<forall>w\<in>set weights. w < 8"
  defines "q \<equiv> rust_atlas_move (fst (rust_atlas_move marks weights a))
                     (snd (rust_atlas_move marks weights a)) b"
  shows "rust_atlas_readout marks weights ((a+b) mod 12) prior True False False reads =
    Some (q, (disconnected_trace_spec (fst q) (snd q) False [0..<12] prior,
              disconnected_trace_spec (fst q) (snd q) True [0..<12] prior), reads, 0)"
proof -
  have k: "(a+b) mod 12 < 12" by simp
  have q: "q = rust_atlas_move marks weights ((a+b) mod 12)"
    unfolding q_def by (rule rust_atlas_composed_placement[OF a b])
  show ?thesis using rust_atlas_readout_publishes_ordered_marks[OF k prior weights, where marks=marks and reads=reads]
    by (simp add: q)
qed

end
