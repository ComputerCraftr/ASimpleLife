theory Rust_Disconnected_Atlas_Source
  imports Rust_Disconnected_Atlas_Caller Rust_Faq_Reader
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

text \<open>The reader correspondence is an explicit assumption about the
engine's physical cell lookup. With that assumption, the admitted one-tick
center mark agrees with the independent synchronous Life specification for
any exterior, including live cells outside the sampled chart.\<close>

theorem rust_atlas_mark_is_physical_life:
  fixes x0 y0 :: int
  assumes reader: "\<And>x y. x < 7 \<Longrightarrow> y < 7 \<Longrightarrow>
    rust_atlas_cell reader chart x y = world (x0 + int x, y0 + int y)"
  shows "rust_atlas_mark reader chart = synchronous_step world (x0 + 3, y0 + 3)"
  using reader[of 2 2] reader[of 3 2] reader[of 4 2]
    reader[of 2 3] reader[of 3 3] reader[of 4 3]
    reader[of 2 4] reader[of 3 4] reader[of 4 4]
  by (simp add: rust_atlas_mark_matches_life synchronous_step_def algebra_simps)

text \<open>The admission preflight checks the maximum coordinate offsets.
The following bounds justify both the chart-origin and cell-coordinate
additions in signed 64-bit arithmetic. They do not establish the node reader.\<close>

theorem rust_atlas_checked_coordinate_additions:
  fixes ox oy :: int and chart x y :: nat
  assumes chart: "chart < 12" and xy: "x < 7" "y < 7"
    and lower: "-9223372036854775808 \<le> ox" "-9223372036854775808 \<le> oy"
    and upper: "ox + 27 \<le> 9223372036854775807" "oy + 20 \<le> 9223372036854775807"
  shows "-9223372036854775808 \<le> ox + int ((chart mod 4) * 7) \<and>
    ox + int ((chart mod 4) * 7) \<le> 9223372036854775807 \<and>
    -9223372036854775808 \<le> oy + int ((chart div 4) * 7) \<and>
    oy + int ((chart div 4) * 7) \<le> 9223372036854775807 \<and>
    -9223372036854775808 \<le> ox + int ((chart mod 4) * 7) + int x \<and>
    ox + int ((chart mod 4) * 7) + int x \<le> 9223372036854775807 \<and>
    -9223372036854775808 \<le> oy + int ((chart div 4) * 7) + int y \<and>
    oy + int ((chart div 4) * 7) + int y \<le> 9223372036854775807"
proof -
  have bx: "(chart mod 4) * 7 + x < 28"
    by (rule rust_atlas_source_coordinate_bounds(1)[OF chart xy])
  have by_bound: "(chart div 4) * 7 + y < 21"
    by (rule rust_atlas_source_coordinate_bounds(2)[OF chart xy])
  have ix: "int ((chart mod 4) * 7 + x) < 28" using bx by simp
  have iy: "int ((chart div 4) * 7 + y) < 21" using by_bound by simp
  have xn: "0 \<le> int x" and yn: "0 \<le> int y" by simp_all
  have cn: "0 \<le> int ((chart mod 4) * 7)" "0 \<le> int ((chart div 4) * 7)" by simp_all
  show ?thesis using lower upper ix iy xn yn cn by (simp only: of_nat_add; linarith)
qed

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


theorem rust_atlas_bound_marks_are_physical_life:
  fixes ox oy :: int
  assumes binding: "rust_atlas_bind reader level budget preflight_ok cancel_during epoch_ok cancel_after = Some (marks, reads)"
    and chart: "chart < 12"
    and reader: "\<And>x y. x < 7 \<Longrightarrow> y < 7 \<Longrightarrow>
      rust_atlas_cell reader chart x y =
        world (ox + int ((chart mod 4) * 7) + int x,
               oy + int ((chart div 4) * 7) + int y)"
  shows "marks ! chart = synchronous_step world
    (ox + int ((chart mod 4) * 7) + 3, oy + int ((chart div 4) * 7) + 3)"
proof -
  have marks: "marks = map (rust_atlas_mark reader) [0..<12]"
    using rust_atlas_bind_success_has_clear_source_and_marks[OF binding] by blast
  have mark: "marks ! chart = rust_atlas_mark reader chart"
    using chart by (simp add: marks)
  show ?thesis using mark rust_atlas_mark_is_physical_life[OF reader] by simp
qed


text \<open>The existing source-checked physical reader refines an independent
immutable tree world when zero population implies empty descendants. This
connects that reader to the admitted atlas marks. The arena child/population
invariant, Rust lifetime and the integer-width correspondence remain explicit
assumptions.\<close>

theorem rust_atlas_bound_reader_marks_are_tree_life:
  fixes root :: nat and root_x root_y atlas_x atlas_y :: int
  assumes level: "level < 127"
    and coordinates: "-9223372036854775808 \<le> root_x" "root_x \<le> 9223372036854775807"
      "-9223372036854775808 \<le> root_y" "root_y \<le> 9223372036854775807"
      "-9223372036854775808 \<le> atlas_x" "atlas_x + 27 \<le> 9223372036854775807"
      "-9223372036854775808 \<le> atlas_y" "atlas_y + 20 \<le> 9223372036854775807"
    and children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
    and binding: "rust_atlas_bind
      (\<lambda>x y. rust_faq_node_sample pop child level root root_x root_y
        (atlas_x + int x) (atlas_y + int y))
      level budget preflight_ok cancel_during epoch_ok cancel_after = Some (marks, reads)"
    and chart: "chart < 12"
  shows "marks ! chart = synchronous_step
    (\<lambda>p. faq_tree_world pop child level root root_x root_y (fst p) (snd p))
    (atlas_x + int ((chart mod 4) * 7) + 3, atlas_y + int ((chart div 4) * 7) + 3)"
proof -
  let ?reader = "\<lambda>x y. rust_faq_node_sample pop child level root root_x root_y
    (atlas_x + int x) (atlas_y + int y)"
  let ?world = "\<lambda>p. faq_tree_world pop child level root root_x root_y (fst p) (snd p)"
  have sample: "rust_faq_node_sample pop child level root root_x root_y x y =
      faq_tree_world pop child level root root_x root_y x y" for x y
  proof (rule rust_faq_physical_reader_local_population)
    show "level < 127" by (rule level)
  next
    fix node i :: nat
    assume "pop node = 0" "i < 4"
    then show "pop (child node i) = 0" by (rule children)
  qed
  have mapped: "rust_atlas_cell ?reader chart x y =
      ?world (atlas_x + int ((chart mod 4) * 7) + int x,
             atlas_y + int ((chart div 4) * 7) + int y)" for x y
    using sample[of "atlas_x + int ((chart mod 4) * 7 + x)"
      "atlas_y + int ((chart div 4) * 7 + y)"]
    by (simp add: rust_atlas_cell_def of_nat_add algebra_simps)
  show ?thesis
    by (rule rust_atlas_bound_marks_are_physical_life[OF binding chart])
      (use mapped in auto)
qed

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
