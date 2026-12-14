theory Rust_Encoded_Seam
  imports Rust_Encoded_Continuation
begin

text \<open>The source guard admits the identity physical seam only. Chart
composition below records the indexing used by the caller; it does not assert
that nonidentity physical seams are Life symmetries.\<close>

lemma rust_encoded_admitted_physical_seam:
  assumes "\<not> rust_encoded_seam_refuses seam"
  shows "seam = [0, 1, 2, 3]"
  using assms by (simp add: rust_encoded_seam_refuses_def)

lemma rust_encoded_relative_chart_at:
  fixes left_frame right_frame :: "8 word list"
  assumes "i < length right_frame"
  shows "(map (\<lambda>j. left_frame ! unat j) right_frame) ! i = left_frame ! unat (right_frame ! i)"
  using assms by simp

lemma rust_encoded_guarded_composition:
  fixes seam left_frame right_frame :: "8 word list"
  assumes accepted: "\<not> rust_encoded_seam_refuses seam"
    and index: "i < length right_frame"
  shows "seam = [0, 1, 2, 3] \<and>
    (map (\<lambda>j. left_frame ! unat j) right_frame) ! i = left_frame ! unat (right_frame ! i)"
  using rust_encoded_admitted_physical_seam[OF accepted]
    rust_encoded_relative_chart_at[OF index] by blast

end
