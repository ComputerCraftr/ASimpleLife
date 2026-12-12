theory Rust_Spatial_Overlap
  imports Rust_Spatial_Jump
begin

text \<open>The source importer checks the five overlap joins, their 3-by-3
ordering, the center selectors, and the phase-one join table. The following
coordinate certificates use an independent 4-by-4 grid of parent
grandchildren. They assume node quadrant reads and joins represent those
cells, and that cached overlap entries are exact and live.\<close>

lemma rust_spatial_overlap_grid_certificate:
  "list_all (\<lambda>k. list_all (\<lambda>j. rust_spatial_overlap_quads ! k ! j =
    (k div 3 + j div 2) * 4 + (k mod 3 + j mod 2)) [0..<4]) [0..<9]"
  by eval

lemma rust_spatial_overlap_grid:
  assumes "k < 9" "j < 4"
  shows "rust_spatial_overlap_quads ! k ! j =
    (k div 3 + j div 2) * 4 + (k mod 3 + j mod 2)"
  using rust_spatial_overlap_grid_certificate assms by (simp add: list_all_iff)

lemma rust_spatial_phase_grid_certificate:
  "list_all (\<lambda>q. list_all (\<lambda>j. rust_spatial_phase_quads ! q ! j =
    (q div 2 + j div 2) * 3 + (q mod 2 + j mod 2)) [0..<4]) [0..<4]"
  by eval

lemma rust_spatial_phase_grid:
  assumes "q < 4" "j < 4"
  shows "rust_spatial_phase_quads ! q ! j =
    (q div 2 + j div 2) * 3 + (q mod 2 + j mod 2)"
  using rust_spatial_phase_grid_certificate assms by (simp add: list_all_iff)

lemma rust_spatial_center_selectors:
  "rust_spatial_center_quads = [3,2,1,0]"
  by (simp add: rust_spatial_center_quads_def)

lemma rust_spatial_schedule_restores_order:
  "map ((!) rust_spatial_phase_schedule_order) rust_spatial_phase_schedule_order = [0,1,2,3]"
  by (simp add: rust_spatial_phase_schedule_order_def)

lemma rust_spatial_phase_window_origins:
  fixes halo :: int
  assumes "q < 4" "j < 4"
  shows "(2 * int ((rust_spatial_phase_quads ! q ! j) mod 3) + 1) * halo =
      (1 + 2 * int (q mod 2) + 2 * int (j mod 2)) * halo"
    "(2 * int ((rust_spatial_phase_quads ! q ! j) div 3) + 1) * halo =
      (1 + 2 * int (q div 2) + 2 * int (j div 2)) * halo"
proof -
  have qs: "q = 0 \<or> q = 1 \<or> q = 2 \<or> q = 3" using assms by arith
  have js: "j = 0 \<or> j = 1 \<or> j = 2 \<or> j = 3" using assms by arith
  show "(2 * int ((rust_spatial_phase_quads ! q ! j) mod 3) + 1) * halo =
      (1 + 2 * int (q mod 2) + 2 * int (j mod 2)) * halo"
    "(2 * int ((rust_spatial_phase_quads ! q ! j) div 3) + 1) * halo =
      (1 + 2 * int (q div 2) + 2 * int (j div 2)) * halo"
    using qs js by (auto simp: rust_spatial_phase_quads_def)
qed

text \<open>Consequently each of the four children starts at halo or three
halos on each axis, and consists of four adjacent centered overlap squares.
The logical equality of an actual NodeId's contents to those squares depends
on the arena, join and cache contracts and is not asserted here.\<close>

end
