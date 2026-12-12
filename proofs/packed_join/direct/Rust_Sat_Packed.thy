theory Rust_Sat_Packed
  imports Rust_Sat_Closure
begin

unbundle bit_operations_syntax

text \<open>The packed donor is lowered to four independent 64-bit lanes. The
relationship to a native call assumes the external wide crate implements
lane-preserving new, splat, equality masks, bitwise operations, all and
array conversion with their modelled meanings. Those crate and target
intrinsics are not imported by this theory.\<close>

lemma sat_packed_phase_keys_distinct:
  "distinct (map fst rust_sat_phases)"
  by eval

lemma sat_packed_fold_without_key:
  assumes "\<And>p. p \<in> set phases \<Longrightarrow> fst p \<noteq> tile"
  shows "foldl (rust_sat_packed_lane_step tile is_odd) (a,b) phases = (a,b)"
  using assms
proof (induction phases arbitrary: a b)
  case Nil
  then show ?case by simp
next
  case (Cons p phases)
  obtain current next_tile where p: "p = (current,next_tile)" by (cases p) auto
  have different: "current \<noteq> tile" using Cons.prems[of p] by (simp add: p)
  have rest: "\<And>r. r \<in> set phases \<Longrightarrow> fst r \<noteq> tile"
    using Cons.prems by simp
  have step: "rust_sat_packed_lane_step tile is_odd (a,b) p = (a,b)"
    using different by (cases is_odd; simp add: p rust_sat_packed_lane_step_def Let_def)
  show ?case by (simp only: foldl_Cons step Cons.IH[OF rest])
qed

lemma sat_packed_fold_lookup:
  assumes "distinct (map fst phases)"
  shows "foldl (rust_sat_packed_lane_step tile is_odd) (0,0) phases =
    (case List.find (\<lambda>p. fst p = tile) phases of
      None \<Rightarrow> (0,0)
    | Some p \<Rightarrow> (NOT 0, if is_odd then snd p else 0))"
  using assms
proof (induction phases)
  case Nil
  then show ?case by simp
next
  case (Cons p phases)
  obtain current next_tile where p: "p = (current,next_tile)" by (cases p) auto
  have distinct: "distinct (map fst phases)" using Cons.prems by simp
  show ?case
  proof (cases "tile = current")
    case True
    have absent: "\<And>r. r \<in> set phases \<Longrightarrow> fst r \<noteq> tile"
      using Cons.prems True by (auto simp: p)
    have tail: "foldl (rust_sat_packed_lane_step tile is_odd)
        (NOT 0, if is_odd then next_tile else 0) phases =
        (NOT 0, if is_odd then next_tile else 0)"
      by (rule sat_packed_fold_without_key[OF absent])
    have step: "rust_sat_packed_lane_step tile is_odd (0,0) p =
          (NOT 0, if is_odd then next_tile else 0)"
      using True by (cases is_odd; simp add: p rust_sat_packed_lane_step_def Let_def)
    show ?thesis
      apply (simp only: foldl_Cons step tail)
      using True by (simp add: p)
  next
    case False
    have step: "rust_sat_packed_lane_step tile is_odd (0,0) p = (0,0)"
      using False by (cases is_odd; simp add: p rust_sat_packed_lane_step_def Let_def)
    show ?thesis
      apply (simp only: foldl_Cons step Cons.IH[OF distinct])
      using False by (simp add: p)
  qed
qed

lemma rust_sat_packed_lane_matches_scalar:
  "rust_sat_packed_lane tile is_odd = rust_sat_advance_tile tile is_odd"
  using sat_packed_fold_lookup[OF sat_packed_phase_keys_distinct, of tile is_odd]
  by (simp add: rust_sat_packed_lane_def rust_sat_advance_tile_def Let_def split: option.splits prod.splits)

theorem rust_sat_packed_model_matches_scalar:
  assumes "length tiles = 4"
  shows "rust_sat_advance_packed_model tiles is_odd = rust_sat_advance_scalar tiles is_odd"
  using assms by (simp add: rust_sat_advance_packed_model_def rust_sat_advance_scalar_def
      rust_sat_packed_lane_matches_scalar)


lemma rust_sat_dispatch_agrees:
  "rust_sat_dispatch_center tiles ticks scalar = rust_sat_scalar_center tiles ticks"
  by (cases "length tiles = 4"; cases scalar;
      simp add: rust_sat_dispatch_center_def rust_sat_scalar_center_def rust_sat_packed_model_matches_scalar)

theorem rust_sat_dispatch_center_refines:
  assumes admitted: "children \<in> set sat_parent_cases"
    and supported: "1 \<le> unat ticks" "unat ticks \<le> 4"
    and exterior: "\<And>p. parent_box p \<Longrightarrow> world p = packed_parent_grid children p"
  shows "\<exists>bits_out. rust_sat_dispatch_center children ticks scalar = Some bits_out \<and>
    (\<forall>x<8. \<forall>y<8. bit bits_out (y*8+x) =
      synchronous_ticks (unat ticks) world (int (x+4), int (y+4)))"
  unfolding rust_sat_dispatch_agrees
  by (rule rust_sat_scalar_center_refines[OF admitted supported exterior])

end
