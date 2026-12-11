theory Rust_Candidate_Fold
  imports Rust_Candidate_Geometry Rust_Separator_Center
begin

text \<open>The body below is imported from the candidate's mutable Rust loop.
This result covers its individual word update, not its joined step or crop.\<close>

lemma rust_candidate_add_refines_circuit:
  "rust_candidate_add planes contribution = add_word planes contribution"
proof -
  obtain a b c where "planes = (a,b,c)" by (cases planes) auto
  then show ?thesis by (simp add: rust_candidate_add_def add_word_def Let_def)
qed

lemma rust_candidate_tile_saturated_fold:
  "rust_candidate_tile tile horizontal vertical diagonal =
    (let h1 = rust_scalar_h1 tile;
         counts = foldl add_word (fst (snd h1))
           (rust_candidate_neighbors horizontal vertical diagonal)
     in rust_candidate_tile_result (snd (snd h1)) (fst h1) counts)"
proof -
  have adds: "rust_candidate_add = add_word"
    by (rule ext)+ (rule rust_candidate_add_refines_circuit)
  show ?thesis by (simp only: rust_candidate_tile_def adds)
qed

lemma rust_candidate_joined_step_length:
  "length (rust_candidate_joined_step children) = 4"
  by (simp add: rust_candidate_joined_step_def rust_candidate_wiring_def)

lemma rust_candidate_crop_matches_ordered:
  "rust_candidate_crop a b c d = rust_separator_crop a b c d"
  by (simp only: rust_candidate_crop_def rust_separator_crop_def)

lemma rust_candidate_center_rejects_unsupported:
  assumes "ticks \<noteq> 1" "ticks \<noteq> 2"
  shows "rust_candidate_center children ticks = None"
  using assms by (simp add: rust_candidate_center_def)

text \<open>The following composition is conditional on the remaining
arbitrary-word joined-step refinement. It is not a proof of that refinement.\<close>

lemma rust_candidate_ticks_agree_if_join_refines:
  assumes join: "\<And>xs. length xs = 4 \<Longrightarrow>
      rust_joined_step xs = Some (rust_candidate_joined_step xs)"
    and len: "length children = 4"
  shows "rust_separator_ticks n children = Some (rust_candidate_ticks n children)"
  using len
proof (induction n arbitrary: children)
  case 0
  then show ?case by simp
next
  case (Suc n)
  have step: "rust_joined_step children = Some (rust_candidate_joined_step children)"
    by (rule join[OF Suc.prems])
  have length_next: "length (rust_candidate_joined_step children) = 4"
    by (rule rust_candidate_joined_step_length)
  show ?case using Suc.IH[OF length_next] by (simp only: rust_separator_ticks.simps rust_candidate_ticks.simps step option.case)
qed

lemma rust_candidate_center_agrees_if_join_refines:
  assumes join: "\<And>xs. length xs = 4 \<Longrightarrow>
      rust_joined_step xs = Some (rust_candidate_joined_step xs)"
    and len: "length children = 4"
  shows "rust_candidate_center children ticks = rust_separator_center children ticks"
  using rust_candidate_ticks_agree_if_join_refines[OF join len, of "unat ticks"] len
  by (simp add: rust_candidate_center_def rust_separator_center_def
      rust_candidate_crop_matches_ordered Let_def)

end
