theory Rust_Encoded_Chronology_Exact
  imports Rust_Encoded_Seam Rust_Encoded_Cycle
begin

text \<open>The following finite refinement concerns the fixed difference
covector and modulus-eight sector. Its chart frames are the eight legal
four-channel rotations and reflections. Swapping those charts gives a second
forward-time ordered request, not reverse-time Life. Physical seam admission
and source authentication remain separate premises.\<close>

definition encoded_legal_charts :: "8 word list list" where
  "encoded_legal_charts =
    [[0,1,2,3], [1,2,3,0], [2,3,0,1], [3,0,1,2],
     [0,3,2,1], [1,0,3,2], [2,1,0,3], [3,2,1,0]]"

definition rust_sequential_interval_values ::
  "8 word \<Rightarrow> 16 word \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> (16 word \<times> 16 word) option" where
  "rust_sequential_interval_values inlet prior first_frame second_frame =
    (case rust_apply_interval inlet prior first_frame [1,-1,0,0] 8 of None \<Rightarrow> None
     | Some (channels, first_prior) \<Rightarrow>
       (case rust_apply_interval channels first_prior second_frame [1,-1,0,0] 8 of None \<Rightarrow> None
        | Some (last_channels, last_prior) \<Rightarrow> Some (first_prior,last_prior)))"

lemma rust_encoded_sequential_values_finite:
  "list_all (\<lambda>prior. list_all (\<lambda>inlet. list_all (\<lambda>f. list_all (\<lambda>g.
    rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) f g)
    encoded_legal_charts) encoded_legal_charts) [0..<16]) [1..<8]"
  by eval

lemma rust_encoded_selected_values_exact:
  assumes prior: "1 \<le> prior" "prior < 8" and inlet: "inlet < 16"
    and first: "f \<in> set encoded_legal_charts" and second: "g \<in> set encoded_legal_charts"
  shows "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) f g"
    and "rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) g f"
  using rust_encoded_sequential_values_finite assms
  by (auto simp: list_all_iff)

lemma rust_encoded_guarded_selected_chronology:
  fixes seam :: "8 word list"
  assumes seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8" and inlet: "inlet < 16"
    and first: "f \<in> set encoded_legal_charts" and second: "g \<in> set encoded_legal_charts"
  shows "seam = [0,1,2,3] \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) f g \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) g f"
  using rust_encoded_admitted_physical_seam[OF seam]
    rust_encoded_selected_values_exact[OF prior inlet first second] by blast

lemma rust_encoded_wrong_frame_order_witness:
  "rust_apply_interval (1::8 word) (1::16 word) [1,2,3,0] [1,-1,0,0] 8 = Some (8,1) \<and>
   rust_apply_interval (8::8 word) (1::16 word) [0,3,2,1] [1,-1,0,0] 8 = Some (2,0) \<and>
   rust_apply_interval (1::8 word) (1::16 word) [3,2,1,0] [1,-1,0,0] 8 = Some (8,1)"
  by eval

lemma rust_encoded_prior_reset_witness:
  "rust_apply_interval (0::8 word) (1::16 word) [0,1,2,3] [1,-1,0,0] 8 = Some (0,1) \<and>
   rust_apply_interval (0::8 word) (0::16 word) [0,1,2,3] [1,-1,0,0] 8 = Some (0,0)"
  by eval

end
