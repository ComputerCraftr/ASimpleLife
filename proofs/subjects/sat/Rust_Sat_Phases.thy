theory Rust_Sat_Phases
  imports Rust_Separator_Core
begin

text \<open>Source-derived phase pairs and scalar lookup are checked here against
independent Life on an isolated tile. This theorem does not establish four-tile
closure with an arbitrary parent exterior, the crop, or the SIMD dispatcher.\<close>

lemma rust_sat_isolated_phase_certificate:
  "list_all (\<lambda>(old_tile,new_tile).
    list_all (\<lambda>i. bit new_tile i = synchronous_step (finite_tile_grid old_tile)
      (int (i mod 8), int (i div 8))) [0..<64]) rust_sat_phases"
  by eval

lemma rust_sat_isolated_phase_step:
  assumes "(old_tile,new_tile) \<in> set rust_sat_phases" "i < 64"
  shows "bit new_tile i = synchronous_step (finite_tile_grid old_tile)
    (int (i mod 8), int (i div 8))"
  using rust_sat_isolated_phase_certificate assms
  by (auto simp: list_all_iff)

lemma rust_sat_scalar_phase_certificate:
  "list_all (\<lambda>(old_tile,new_tile).
    rust_sat_advance_tile old_tile True = Some new_tile \<and>
    rust_sat_advance_tile old_tile False = Some old_tile) rust_sat_phases"
  by eval

lemma rust_sat_scalar_phase_lookup:
  assumes "(old_tile,new_tile) \<in> set rust_sat_phases"
  shows "rust_sat_advance_tile old_tile True = Some new_tile"
    and "rust_sat_advance_tile old_tile False = Some old_tile"
  using rust_sat_scalar_phase_certificate assms by (auto simp: list_all_iff)


lemma rust_sat_scalar_center_rejects_unsupported:
  assumes "unat ticks < 1 \<or> unat ticks > 4"
  shows "rust_sat_scalar_center tiles ticks = None"
  using assms by (simp add: rust_sat_scalar_center_def)

end
