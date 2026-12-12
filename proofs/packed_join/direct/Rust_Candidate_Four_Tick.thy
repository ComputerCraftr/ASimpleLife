theory Rust_Candidate_Four_Tick
  imports Rust_Candidate_Join H2_Halo
begin

text \<open>The wrapper invokes two complete joined steps followed by the
already-proved two-step centered crop. Its result is independent of an
arbitrary common exterior; no scheduler dispatch or SIMD claim is made.\<close>

lemma candidate_join_one_grid:
  assumes len: "length children = 4"
  shows "length (rust_candidate_joined_step children) = 4"
    "\<And>p. parent_box p \<Longrightarrow> packed_parent_grid (rust_candidate_joined_step children) p =
      synchronous_step (packed_parent_grid children) p"
proof -
  obtain after_join where after_join: "rust_joined_step children = Some after_join" "length after_join = 4"
    "\<forall>p. parent_box p \<longrightarrow> packed_parent_grid after_join p = synchronous_step (packed_parent_grid children) p"
    using rust_joined_step_refines[OF len] by blast
  have "after_join = rust_candidate_joined_step children"
    using after_join(1) rust_candidate_joined_step_matches_ordered[OF len] by simp
  then show "length (rust_candidate_joined_step children) = 4"
    using after_join(2) by simp
  fix p assume "parent_box p"
  then show "packed_parent_grid (rust_candidate_joined_step children) p = synchronous_step (packed_parent_grid children) p"
    using after_join(3) \<open>after_join = rust_candidate_joined_step children\<close> by blast
qed

lemma candidate_two_grid_inside:
  assumes len: "length children = 4"
    and safe: "1 \<le> fst p" "fst p \<le> 14" "1 \<le> snd p" "snd p \<le> 14"
  shows "packed_parent_grid (rust_candidate_joined_step (rust_candidate_joined_step children)) p =
    synchronous_ticks 2 (packed_parent_grid children) p"
proof -
  let ?first = "rust_candidate_joined_step children"
  have first_len: "length ?first = 4" by (rule candidate_join_one_grid(1)[OF len])
  have pin: "parent_box p" using safe by (auto simp: parent_box_def)
  have equal_step: "synchronous_step (packed_parent_grid ?first) p =
      synchronous_step (synchronous_step (packed_parent_grid children)) p"
  proof (rule synchronous_locality)
    fix q assume neighbour: "q \<in> neighbourhood p"
    have tie: "chebyshev_tie p q" by (rule neighbourhood_ties[OF neighbour])
    have inside: "parent_box q" using safe tie
      by (cases p; cases q; auto simp: chebyshev_tie_def parent_box_def abs_le_iff; arith)
    show "packed_parent_grid ?first q = synchronous_step (packed_parent_grid children) q"
      by (rule candidate_join_one_grid(2)[OF len inside])
  qed
  show ?thesis using candidate_join_one_grid(2)[OF first_len pin] equal_step
    by (simp add: numeral_2_eq_2)
qed

theorem rust_candidate_four_tick_refines:
  assumes len: "length children = 4"
    and exterior: "\<And>p. parent_box p \<Longrightarrow> packed_parent_grid children p = world p"
  shows "\<exists>bits_out. rust_candidate_four_tick children = Some bits_out \<and>
    (\<forall>x<8. \<forall>y<8. bit bits_out (y * 8 + x) = synchronous_ticks 4 world (int (x + 4), int (y + 4)))"
proof -
  let ?twice = "rust_candidate_joined_step (rust_candidate_joined_step children)"
  have first_len: "length (rust_candidate_joined_step children) = 4"
    by (rule candidate_join_one_grid(1)[OF len])
  have twice_len: "length ?twice = 4" by (rule candidate_join_one_grid(1)[OF first_len])
  obtain bits_out where result:
    "rust_candidate_center ?twice (of_nat 2) = Some bits_out"
    "\<forall>x<8. \<forall>y<8. bit bits_out (y * 8 + x) =
      synchronous_ticks 2 (packed_parent_grid ?twice) (int (x + 4), int (y + 4))"
    using rust_candidate_center_refines[OF twice_len, where ticks=2 and world="packed_parent_grid ?twice"] by auto
  have agreement: "synchronous_ticks 2 (packed_parent_grid ?twice) (int (x + 4), int (y + 4)) =
      synchronous_ticks 4 world (int (x + 4), int (y + 4))" if xy: "x < 8" "y < 8" for x y
  proof -
    let ?p = "(int (x + 4), int (y + 4))"
    have inner: "synchronous_ticks 2 (packed_parent_grid ?twice) ?p = synchronous_ticks 2 (synchronous_ticks 2 world) ?p"
    proof (rule h2_ticks_locality)
      fix q assume span: "h2_span 2 ?p q"
      have bounds: "2 \<le> fst q" "fst q \<le> 13" "2 \<le> snd q" "snd q \<le> 13"
        using span xy by (auto simp: h2_span_def) (arith)+
      have after: "packed_parent_grid ?twice q = synchronous_ticks 2 (packed_parent_grid children) q"
        by (rule candidate_two_grid_inside[OF len]) (use bounds in arith+)
      have initial: "synchronous_ticks 2 (packed_parent_grid children) q = synchronous_ticks 2 world q"
      proof (rule h2_ticks_locality)
        fix r assume near: "h2_span 2 q r"
        have "parent_box r" using near bounds by (auto simp: h2_span_def parent_box_def; arith)
        then show "packed_parent_grid children r = world r" by (rule exterior)
      qed
      show "packed_parent_grid ?twice q = synchronous_ticks 2 world q" using after initial by simp
    qed
    show ?thesis using inner by (simp add: h2_ticks_add[symmetric])
  qed
  show ?thesis using result agreement by (auto simp: rust_candidate_four_tick_def)
qed

end
