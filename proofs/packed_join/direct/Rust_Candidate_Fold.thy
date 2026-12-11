theory Rust_Candidate_Fold
  imports Rust_Candidate_Geometry "Packed_Join.Separator_Circuit"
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

end
