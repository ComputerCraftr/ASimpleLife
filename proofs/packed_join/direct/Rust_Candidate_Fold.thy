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

end
