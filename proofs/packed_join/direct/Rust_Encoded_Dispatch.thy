theory Rust_Encoded_Dispatch
  imports Rust_Encoded_Readout
begin

text \<open>The imported caller reads sixteen physical tile words before the
selected observation. Its epoch and cancellation guards govern publication;
the selected implementation and the correctness of each individual 8 by 8
word remain separate obligations. The model does not claim that a reflected
physical seam is admitted or that an arbitrary encoded chart is a Life symmetry.\<close>

lemma rust_encoded_tile_layout:
  "concat (map (\<lambda>q. map (rust_encoded_tile_slot q) [0..<4]) [0..<4]) =
    [0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15]"
  by eval

lemma rust_encoded_tile_layout_bijective:
  "distinct (concat (map (\<lambda>q. map (rust_encoded_tile_slot q) [0..<4]) [0..<4])) \<and>
   set (concat (map (\<lambda>q. map (rust_encoded_tile_slot q) [0..<4]) [0..<4])) = {0..<16}"
  by eval

lemma rust_encoded_dispatch_success_guards:
  assumes "rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = Some result"
  shows "enabled \<and> sector \<and> 20000 \<le> limit \<and> level = 5 \<and> \<not> before \<and>
    epoch' = epoch \<and> \<not> after \<and> selected = Some result"
  using assms by (auto simp: rust_encoded_dispatch_def split: option.splits if_splits)

lemma rust_encoded_dispatch_refuses_stale_or_cancelled:
  "epoch' \<noteq> epoch \<or> after \<or> before \<Longrightarrow>
   rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = None"
  by (auto simp: rust_encoded_dispatch_def split: option.splits if_splits)

lemma rust_encoded_dispatch_refuses_unavailable_or_small_source:
  "\<not> enabled \<or> \<not> sector \<or> limit < 20000 \<or> level \<noteq> 5 \<Longrightarrow>
   rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = None"
  by (auto simp: rust_encoded_dispatch_def split: option.splits if_splits)

lemma rust_encoded_dispatch_preserves_selected:
  assumes "enabled" "sector" "20000 \<le> limit" "level = 5" "\<not> before" "epoch' = epoch" "\<not> after"
  shows "rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = selected"
  using assms by (cases selected) (simp_all add: rust_encoded_dispatch_def)

theorem rust_encoded_dispatch_physical_ordered_source:
  fixes words :: "64 word list" and seam :: "8 word list"
  assumes accepted: "rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = Some receipt"
    and source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8"
    and first: "f \<in> set encoded_legal_charts"
    and second: "g \<in> set encoded_legal_charts"
  shows "selected = Some receipt \<and> epoch' = epoch \<and> \<not> before \<and> \<not> after \<and>
    seam = [0,1,2,3] \<and>
    (synchronous_ticks 4 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) q \<longleftrightarrow>
      q \<in> set (encoded_shift_cells 1 (rust_source_cells (of_nat inlet)))) \<and>
    (synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) q \<longleftrightarrow>
      q \<in> set (encoded_shift_cells 2 (rust_source_cells (of_nat inlet)))) \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) f g \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) g f"
  using rust_encoded_dispatch_success_guards[OF accepted]
    rust_encoded_source_physical_endpoints[OF source inlet seam, where q=q]
    rust_encoded_selected_values_exact[OF prior inlet first second]
  by blast

end
