theory Rust_Candidate_Join
  imports Rust_Candidate_Fold
begin

lemma candidate_row_tile_is_child:
  assumes "q < 4"
  shows "rust_candidate_wiring children ! q ! 0 = children ! q"
proof -
  have cases: "q = 0 \<or> q = 1 \<or> q = 2 \<or> q = 3" using assms by arith
  show ?thesis using cases by (elim disjE; hypsubst; simp add: rust_candidate_wiring_def)
qed

theorem rust_candidate_joined_step_matches_ordered:
  assumes len: "length children = 4"
  shows "rust_joined_step children = Some (rust_candidate_joined_step children)"
proof -
  let ?row = "\<lambda>q. rust_candidate_wiring children ! q"
  let ?ports = "\<lambda>q. map (rust_joined_port children q) [0..<36]"
  let ?next = "\<lambda>q. rust_candidate_tile (?row q ! 0) (?row q ! 1) (?row q ! 2) (?row q ! 3)"
  have binary: "unat p \<le> 1" if "p \<in> set (?ports q)" for p q
  proof -
    have member: "p \<in> rust_joined_port children q ` set [0..<36]"
      using that by (simp only: set_map)
    then obtain index where port: "p = rust_joined_port children q index" "index \<in> set [0..<36]"
      by (elim imageE) blast
    have bound: "index < 36" using port(2) by simp
    show ?thesis using rust_joined_port_binary[OF bound] port(1) by simp
  qed
  have each: "rust_separator_step_8 (children ! q) 1 (?ports q) = Some (?next q)" if q: "q < 4" for q
  proof -
    have child: "?row q ! 0 = children ! q" by (rule candidate_row_tile_is_child[OF q])
    have tile_step: "rust_separator_step_8 (?row q ! 0) 1 (?ports q) = Some (?next q)"
    proof (rule rust_candidate_tile_matches_separator_if_external_counts_match)
    show "length (?ports q) = 36" by simp
    show "unat p \<le> 1" if "p \<in> set (?ports q)" for p using binary[OF that] .
    fix x y assume x: "x < 8" and y: "y < 8" and "square_border 8 (x,y)"
    have lane: "y * 8 + x < 64" using x y by arith
    have coords: "(y * 8 + x) mod 8 = x" "(y * 8 + x) div 8 = y" using x by simp_all
    have ports: "unat (rust_separator_port_counts (?ports q) ! (y * 8 + x)) =
      external_ring_count (?ports q) x y"
    proof (rule rust_port_counts_match_exterior)
      show "length (?ports q) = 36" by simp
    next
      fix p assume "p \<in> set (?ports q)"
      then show "unat p \<le> 1" by (rule binary)
    next
      show "x < 8" by (rule x)
    next
      show "y < 8" by (rule y)
    qed
    have ring: "length (filter (\<lambda>(source, source_lane). bit (children ! source) source_lane)
      (candidate_external_labels q (y * 8 + x))) = external_ring_count (?ports q) x y"
      using candidate_external_labels_match_joined_ring[OF q lane, where children=children] coords by simp
    have labels: "length (filter (\<lambda>(source,index). bit (children ! fst source) (snd source))
      (candidate_incidence q (y * 8 + x))) =
      length (filter (\<lambda>(source,source_lane). bit (children ! source) source_lane)
        (candidate_external_labels q (y * 8 + x)))"
      using candidate_live_incidence_matches_external_labels[OF q lane, where children=children]
      by (simp add: candidate_external_labels_def filter_filter case_prod_unfold conj_commute)
    have count: "length (filter (\<lambda>w. bit w (y * 8 + x)) (candidate_moves q children)) =
      length (filter (\<lambda>(source,index). bit (children ! fst source) (snd source))
        (candidate_incidence q (y * 8 + x)))"
      by (rule candidate_live_contribution_count[OF q lane len])
    show "unat (rust_separator_port_counts (?ports q) ! (y * 8 + x)) =
      length (filter (\<lambda>w. bit w (y * 8 + x)) (rust_candidate_neighbors (?row q ! 1) (?row q ! 2) (?row q ! 3)))"
      using ports ring labels count by (simp add: candidate_moves_def Let_def)
    qed
    show ?thesis using tile_step child by simp
  qed
  have dispatch: "rust_joined_step children = Some (map ?next [0..<4])"
    by (rule rust_join_dispatches_all_original_children[OF len]) (rule each)
  have indexed: "map (nth (rust_candidate_wiring children)) [0..<4] = rust_candidate_wiring children"
    using map_nth[of "rust_candidate_wiring children"] by (simp add: candidate_wiring_lengths)
  have result: "rust_candidate_joined_step children = map ?next [0..<4]"
    using arg_cong[OF indexed, where f="\<lambda>rows. map (\<lambda>row. rust_candidate_tile (row ! 0) (row ! 1) (row ! 2) (row ! 3)) rows"]
    by (simp add: rust_candidate_joined_step_def map_map comp_def)
  show ?thesis using dispatch result by simp
qed

theorem rust_candidate_center_refines:
  assumes len: "length children = 4" and ticks: "ticks = 1 \<or> ticks = 2"
    and exterior: "\<And>p. parent_box p \<Longrightarrow> packed_parent_grid children p = world p"
  shows "\<exists>bits_out. rust_candidate_center children (of_nat ticks) = Some bits_out \<and>
    (\<forall>x<8. \<forall>y<8. bit bits_out (y * 8 + x) = synchronous_ticks ticks world (int (x + 4), int (y + 4)))"
proof -
  have equality: "rust_candidate_center children (of_nat ticks) = rust_separator_center children (of_nat ticks)"
    by (rule rust_candidate_center_agrees_if_join_refines[OF rust_candidate_joined_step_matches_ordered len])
  show ?thesis unfolding equality
    by (rule rust_separator_center_refines[OF len ticks exterior])
qed

lemma rust_candidate_crop_input_bounds:
  fixes y :: nat
  assumes "y < 8"
  shows "y + 4 < 12" "2 * (y div 4) + 1 < 4" "(y + 4) mod 8 < 8"
    "((y + 4) mod 8) * 8 + 4 < 64" "y * 8 + 7 < 64"
proof -
  have cases: "y = 0 \<or> y = 1 \<or> y = 2 \<or> y = 3 \<or> y = 4 \<or> y = 5 \<or> y = 6 \<or> y = 7"
    using assms by arith
  show "y + 4 < 12" "2 * (y div 4) + 1 < 4" "(y + 4) mod 8 < 8"
    "((y + 4) mod 8) * 8 + 4 < 64" "y * 8 + 7 < 64"
    using cases by (elim disjE; hypsubst; simp)+
qed

theorem rust_candidate_repeated_join_congruence:
  assumes frame: "rust_parent_frame s a b"
  shows "rust_parent_frame s (rust_candidate_ticks n a) (rust_candidate_ticks n b)"
proof -
  have len: "length a = 4" "length b = 4" using frame by (auto simp: rust_parent_frame_def)
  have a: "rust_separator_ticks n a = Some (rust_candidate_ticks n a)"
    by (rule rust_candidate_ticks_agree_if_join_refines[OF rust_candidate_joined_step_matches_ordered len(1)])
  have b: "rust_separator_ticks n b = Some (rust_candidate_ticks n b)"
    by (rule rust_candidate_ticks_agree_if_join_refines[OF rust_candidate_joined_step_matches_ordered len(2)])
  show ?thesis using rust_separator_repeated_join_congruence[OF frame, of n] a b by auto
qed

theorem rust_candidate_center_d4_transport:
  assumes frame: "rust_parent_frame s a b" and ticks: "ticks = 1 \<or> ticks = 2"
  shows "\<exists>bits_a bits_b. rust_candidate_center a (of_nat ticks) = Some bits_a \<and>
    rust_candidate_center b (of_nat ticks) = Some bits_b \<and>
    (\<forall>x<8. \<forall>y<8. bit bits_b (snd (square_map s 8 (x,y)) * 8 + fst (square_map s 8 (x,y))) = bit bits_a (y * 8 + x))"
proof -
  have len: "length a = 4" "length b = 4" using frame by (auto simp: rust_parent_frame_def)
  have a: "rust_candidate_center a (of_nat ticks) = rust_separator_center a (of_nat ticks)"
    by (rule rust_candidate_center_agrees_if_join_refines[OF rust_candidate_joined_step_matches_ordered len(1)])
  have b: "rust_candidate_center b (of_nat ticks) = rust_separator_center b (of_nat ticks)"
    by (rule rust_candidate_center_agrees_if_join_refines[OF rust_candidate_joined_step_matches_ordered len(2)])
  show ?thesis unfolding a b by (rule rust_separator_center_d4_transport[OF frame ticks])
qed

end
