theory Rust_Through_Session
  imports Rust_Encoded_Source
begin

unbundle bit_operations_syntax

text \<open>The source-linked reader projection checks the helper's row-major
packing, checked work and publication guards. The cell reader and physical
solver remain abstract in these facts.\<close>

lemma rust_through_sample_step_no_partial:
  "rust_through_sample_step reader None yx = None"
  by (simp add: rust_through_sample_step_def)

lemma rust_through_sample_step_read_refusal:
  assumes "reader x y = None"
  shows "rust_through_sample_step reader (Some words) (y,x) = None"
  using assms by (simp add: rust_through_sample_step_def Let_def)

lemma rust_through_sample_step_live:
  assumes "reader x y = Some True"
  shows "rust_through_sample_step reader (Some words) (y,x) =
    Some (words[(y div 8) * 4 + x div 8 :=
      words ! ((y div 8) * 4 + x div 8) OR push_bit ((y mod 8) * 8 + x mod 8) 1])"
  using assms by (simp add: rust_through_sample_step_def Let_def)

lemma rust_through_sample_step_dead:
  assumes "reader x y = Some False"
  shows "rust_through_sample_step reader (Some words) (y,x) = Some words"
  using assms by (simp add: rust_through_sample_step_def Let_def)

lemma rust_through_work_budget_refusal:
  assumes "budget < 1024 * (depth + 1) + 4096"
  shows "rust_through_checked_work ox oy depth budget = None"
  using assms by (auto simp: rust_through_checked_work_def Let_def)

lemma rust_through_work_coordinate_refusal:
  assumes "ox + 31 \<ge> 9223372036854775808 \<or> oy + 31 \<ge> 9223372036854775808"
  shows "rust_through_checked_work ox oy depth budget = None"
  using assms by (auto simp: rust_through_checked_work_def Let_def)

lemma rust_through_session_refuses_failed_guard:
  assumes "\<not> root_ok \<or> \<not> pre_ok \<or> \<not> seam_ok \<or> \<not> work_ok \<or> \<not> sample_ok \<or> \<not> hit_ok \<or> \<not> crop_ok \<or> \<not> mask_ok \<or> \<not> stable_ok \<or> \<not> post_ok"
  shows "rust_through_session_publish root_ok pre_ok seam_ok work_ok sample_ok hit_ok crop_ok mask_ok stable_ok post_ok payload = None"
  using assms by (auto simp: rust_through_session_publish_def)

end
