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
  have cycle = bspec[OF rust_atlas_destination_h_and_square[unfolded list_all_iff] member]
  have one: "(1::nat) < 12" by simp
  have two: "(2::nat) < 12" by simp
  show ?thesis
    using cycle rust_atlas_move_preserves_marked_chart[OF assms one, where marks=marks and weights=weights]
      rust_atlas_move_preserves_marked_chart[OF assms two, where marks=marks and weights=weights]
    by blast
qed

end
