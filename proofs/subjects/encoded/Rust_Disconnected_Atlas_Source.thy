theory Rust_Disconnected_Atlas_Source
  imports Rust_Disconnected_Atlas_Caller
begin

text \<open>The reader is an abstract view of node_cell_alive at coordinates
relative to the requested origin. The checked Rust caller supplies that
reader while holding the session borrow. This theory does not prove the
engine primitive, cancellation implementation, or Rust lifetime compiler.\<close>

lemma rust_atlas_source_coordinate_bounds:
  fixes chart x y :: nat
  assumes "chart < 12" "x < 7" "y < 7"
  shows "(chart mod 4) * 7 + x < 28" "(chart div 4) * 7 + y < 21"
proof -
  have col: "chart mod 4 < 4" by simp
  have row: "chart div 4 < 3" using assms(1) by (simp add: div_less_iff_less_mult)
  show "(chart mod 4) * 7 + x < 28" using col assms(2) by linarith
  show "(chart div 4) * 7 + y < 21" using row assms(3) by linarith
qed

lemma rust_atlas_mark_matches_life:
  "rust_atlas_mark reader chart = life_rule (rust_atlas_cell reader chart 3 3)
     (map (\<lambda>(x,y). rust_atlas_cell reader chart x y)
       [(2,2),(3,2),(4,2),(2,3),(4,3),(2,4),(3,4),(4,4)])"
  by (simp only: rust_atlas_mark_def rust_atlas_life_matches_rule)

lemma rust_atlas_bind_refuses_bad_guard:
  assumes "\<not> preflight_ok \<or> 588 * (level + 1) + 108 > budget \<or> cancel_during \<or>
    \<not> epoch_ok \<or> cancel_after \<or> (\<exists>chart<12. \<not> rust_atlas_clear reader chart)"
  shows "rust_atlas_bind reader level budget preflight_ok cancel_during epoch_ok cancel_after = None"
  using assms by (auto simp: rust_atlas_bind_def)

theorem rust_atlas_bind_success_has_clear_source_and_marks:
  assumes "rust_atlas_bind reader level budget preflight_ok cancel_during epoch_ok cancel_after = Some (marks, reads)"
  shows "preflight_ok \<and> 588 * (level + 1) + 108 \<le> budget \<and> \<not> cancel_during \<and>
    epoch_ok \<and> \<not> cancel_after \<and> (\<forall>chart<12. rust_atlas_clear reader chart) \<and>
    marks = map (rust_atlas_mark reader) [0..<12] \<and> length marks = 12 \<and> reads = 588"
  using assms by (auto simp: rust_atlas_bind_def split: if_splits)


theorem rust_atlas_admission_and_readout:
  assumes binding: "rust_atlas_bind reader level budget preflight_ok cancel_during epoch_ok cancel_after = Some (marks, reads)"
    and demand: "shift < 12" "prior < 8" "\<forall>w\<in>set weights. w < 8"
  defines "placed \<equiv> fst (rust_atlas_move marks weights shift)"
    and "carried \<equiv> snd (rust_atlas_move marks weights shift)"
  shows "reads = 588 \<and> length marks = 12 \<and> (\<forall>chart<12. rust_atlas_clear reader chart) \<and>
    rust_atlas_readout marks weights shift prior True False False reads =
      Some ((placed, carried),
        (disconnected_trace_spec placed carried False [0..<12] prior,
         disconnected_trace_spec placed carried True [0..<12] prior), reads, 0)"
  using rust_atlas_bind_success_has_clear_source_and_marks[OF binding]
    rust_atlas_readout_publishes_ordered_marks[OF demand, where marks=marks and reads=reads]
  by (auto simp: placed_def carried_def)

end
