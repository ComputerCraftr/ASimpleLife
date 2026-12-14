theory Rust_Encoded_Physical
  imports Rust_Encoded_Terminal "Packed_Join.Separator_Circuit"
begin

text \<open>The finite evolution below is a list representation of the same
synchronous B3/S23 rule, not an additional transition assumption. The only
admitted exterior is dead; the complete 32 by 32 source is authenticated by
the imported Rust admission. The checked endpoint concerns these four source
ports and does not establish a general seam or arbitrary exterior theorem.\<close>

definition encoded_near :: "(int \<times> int) \<Rightarrow> (int \<times> int) list" where
  "encoded_near p = (case p of (x,y) \<Rightarrow>
    [(x-1,y-1), (x,y-1), (x+1,y-1), (x-1,y), (x,y),
     (x+1,y), (x-1,y+1), (x,y+1), (x+1,y+1)])"

lemma encoded_near_symmetric:
  "p \<in> set (encoded_near q) \<longleftrightarrow> q \<in> set (encoded_near p)"
  by (cases p; cases q) (auto simp: encoded_near_def algebra_simps)

definition encoded_candidates :: "(int \<times> int) list \<Rightarrow> (int \<times> int) list" where
  "encoded_candidates cells = remdups (concat (map encoded_near cells))"

definition encoded_list_step :: "(int \<times> int) list \<Rightarrow> (int \<times> int) list" where
  "encoded_list_step cells = filter (synchronous_step (\<lambda>p. p \<in> set cells)) (encoded_candidates cells)"

lemma encoded_step_has_live_near:
  assumes "synchronous_step (\<lambda>q. q \<in> set cells) p"
  shows "\<exists>q \<in> set cells. p \<in> set (encoded_near q)"
proof (rule ccontr)
  assume absent: "\<not> (\<exists>q \<in> set cells. p \<in> set (encoded_near q))"
  then have none: "\<And>q. q \<in> set (encoded_near p) \<Longrightarrow> q \<notin> set cells"
    using encoded_near_symmetric by blast
  obtain x y where p: "p = (x,y)" by (cases p) auto
  have "\<not> synchronous_step (\<lambda>q. q \<in> set cells) p"
    using none unfolding p synchronous_step_def life_rule_def encoded_near_def by simp
  with assms show False by contradiction
qed

lemma encoded_list_step_exact:
  "(p \<in> set (encoded_list_step cells)) = synchronous_step (\<lambda>q. q \<in> set cells) p"
  using encoded_step_has_live_near[of cells p]
  by (auto simp: encoded_list_step_def encoded_candidates_def)

fun encoded_list_ticks :: "nat \<Rightarrow> (int \<times> int) list \<Rightarrow> (int \<times> int) list" where
  "encoded_list_ticks 0 cells = cells"
| "encoded_list_ticks (Suc n) cells = encoded_list_step (encoded_list_ticks n cells)"

lemma encoded_list_ticks_exact:
  "(p \<in> set (encoded_list_ticks n cells)) = synchronous_ticks n (\<lambda>q. q \<in> set cells) p"
proof (induction n arbitrary: p)
  case 0
  then show ?case by simp
next
  case (Suc n)
  have same: "(\<lambda>q. q \<in> set (encoded_list_ticks n cells)) =
      synchronous_ticks n (\<lambda>q. q \<in> set cells)"
    by (rule ext, rule Suc.IH)
  show ?case by (simp only: encoded_list_ticks.simps encoded_list_step_exact synchronous_ticks.simps same)
qed

definition encoded_shift_cells :: "int \<Rightarrow> (int \<times> int) list \<Rightarrow> (int \<times> int) list" where
  "encoded_shift_cells d cells = map (\<lambda>(x,y). (x+d,y+d)) cells"

definition encoded_same_cells :: "(int \<times> int) list \<Rightarrow> (int \<times> int) list \<Rightarrow> bool" where
  "encoded_same_cells xs ys \<longleftrightarrow> list_all (\<lambda>p. p \<in> set ys) xs \<and> list_all (\<lambda>p. p \<in> set xs) ys"

lemma encoded_same_cells_set:
  "encoded_same_cells xs ys \<longleftrightarrow> set xs = set ys"
  by (auto simp: encoded_same_cells_def list_all_iff)

lemma rust_encoded_physical_glider_endpoints_finite:
  "list_all (\<lambda>i. let cells = rust_source_cells (of_nat i) in
    encoded_same_cells (encoded_list_ticks 4 cells) (encoded_shift_cells 1 cells) \<and>
    encoded_same_cells (encoded_list_ticks 8 cells) (encoded_shift_cells 2 cells)) [0..<16]"
  by eval

lemma rust_encoded_physical_glider_endpoints:
  assumes "inlet < 16"
  defines "cells \<equiv> rust_source_cells (of_nat inlet)"
  shows "synchronous_ticks 4 (\<lambda>p. p \<in> set cells) q \<longleftrightarrow> q \<in> set (encoded_shift_cells 1 cells)"
    and "synchronous_ticks 8 (\<lambda>p. p \<in> set cells) q \<longleftrightarrow> q \<in> set (encoded_shift_cells 2 cells)"
proof -
  have picked: "encoded_same_cells (encoded_list_ticks 4 cells) (encoded_shift_cells 1 cells) \<and>
      encoded_same_cells (encoded_list_ticks 8 cells) (encoded_shift_cells 2 cells)"
    using rust_encoded_physical_glider_endpoints_finite assms
    by (auto simp: list_all_iff Let_def)
  have four: "set (encoded_list_ticks 4 cells) = set (encoded_shift_cells 1 cells)"
    and eight: "set (encoded_list_ticks 8 cells) = set (encoded_shift_cells 2 cells)"
    using picked by (simp_all only: encoded_same_cells_set)
  show "synchronous_ticks 4 (\<lambda>p. p \<in> set cells) q \<longleftrightarrow> q \<in> set (encoded_shift_cells 1 cells)"
    using encoded_list_ticks_exact[where n=4 and cells=cells and p=q] four by blast
  show "synchronous_ticks 8 (\<lambda>p. p \<in> set cells) q \<longleftrightarrow> q \<in> set (encoded_shift_cells 2 cells)"
    using encoded_list_ticks_exact[where n=8 and cells=cells and p=q] eight by blast
qed

theorem rust_encoded_source_physical_endpoints:
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
  shows "words = rust_source_pack (rust_source_cells (of_nat inlet)) \<and> seam = [0,1,2,3] \<and>
    (synchronous_ticks 4 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) q \<longleftrightarrow>
      q \<in> set (encoded_shift_cells 1 (rust_source_cells (of_nat inlet)))) \<and>
    (synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) q \<longleftrightarrow>
      q \<in> set (encoded_shift_cells 2 (rust_source_cells (of_nat inlet))))"
  using rust_source_admission_exact_patches[OF source]
    rust_encoded_admitted_physical_seam[OF seam]
    rust_encoded_physical_glider_endpoints[OF inlet] by blast


theorem rust_encoded_physical_ordered_chronology:
  fixes words :: "64 word list" and seam :: "8 word list"
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8"
    and first: "f \<in> set encoded_legal_charts"
    and second: "g \<in> set encoded_legal_charts"
  shows "words = rust_source_pack (rust_source_cells (of_nat inlet)) \<and> seam = [0,1,2,3] \<and>
    (synchronous_ticks 4 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) q \<longleftrightarrow>
      q \<in> set (encoded_shift_cells 1 (rust_source_cells (of_nat inlet)))) \<and>
    (synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) q \<longleftrightarrow>
      q \<in> set (encoded_shift_cells 2 (rust_source_cells (of_nat inlet)))) \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) f g \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) g f"
  using rust_encoded_source_physical_endpoints[OF source inlet seam, where q=q]
    rust_encoded_selected_values_exact[OF prior inlet first second] by blast


definition encoded_crop_bit :: "64 word list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "encoded_crop_bit crop x y = bit (crop ! (2*(y div 8) + x div 8)) (8*(y mod 8) + x mod 8)"

lemma encoded_crop_checked:
  "list_all (\<lambda>i. list_all (\<lambda>d.
    let cells = rust_source_cells (of_nat i); crop = rust_glider_crop (of_nat i) d in
      list_all (\<lambda>(x,y). 8 \<le> x+d \<and> x+d < 24 \<and> 8 \<le> y+d \<and> y+d < 24) cells \<and>
      length crop = 4 \<and>
      list_all (\<lambda>x. list_all (\<lambda>y. encoded_crop_bit crop x y =
        ((int x+8,int y+8) \<in> set (encoded_shift_cells d cells))) [0..<16]) [0..<16])
      [1,2]) [0..<16]"
  by eval

theorem rust_glider_packed_crop_exact:
  assumes auth: "rust_source_authenticate words = Some (of_nat i)"
    and bound: "i < 16" "x < 16" "y < 16" and horizon: "n = 4 \<or> n = 8"
  defines "crop \<equiv> rust_glider_crop (of_nat i) (if n = 4 then 1 else 2)"
  shows "rust_glider_solve words n = Some (crop,of_nat i)"
    "length crop = 4"
    "encoded_crop_bit crop x y =
      synchronous_ticks n (\<lambda>p. p \<in> set (rust_source_cells (of_nat i))) (int x+8,int y+8)"
proof -
  have all: "\<And>d. d = 1 \<or> d = 2 \<Longrightarrow>
        length (rust_glider_crop (of_nat i) d) = 4 \<and>
        encoded_crop_bit (rust_glider_crop (of_nat i) d) x y =
          ((int x+8,int y+8) \<in> set (encoded_shift_cells d (rust_source_cells (of_nat i))))"
    using encoded_crop_checked bound by (auto simp: list_all_iff Let_def)
  show "rust_glider_solve words n = Some (crop,of_nat i)"
    using auth horizon by (auto simp: rust_glider_solve_def crop_def)
  show "length crop = 4" using all horizon by (auto simp: crop_def)
  show "encoded_crop_bit crop x y =
      synchronous_ticks n (\<lambda>p. p \<in> set (rust_source_cells (of_nat i))) (int x+8,int y+8)"
    using horizon all[of 1] all[of 2] rust_encoded_physical_glider_endpoints[OF bound(1), of "(int x+8,int y+8)"]
    by (elim disjE; simp only: crop_def; auto)
qed

lemma rust_glider_crop_refusals:
  "n \<notin> {4,8} \<or> rust_source_authenticate words = None \<Longrightarrow> rust_glider_solve words n = None"
  by (auto simp: rust_glider_solve_def)

end
