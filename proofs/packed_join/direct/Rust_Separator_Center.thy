theory Rust_Separator_Center
  imports Rust_Separator_Join Rust_D4_Math
begin

lemma neighbourhood_ties:
  assumes "q \<in> neighbourhood p"
  shows "chebyshev_tie p q"
  using assms unfolding neighbourhood_def chebyshev_tie_def
  by (cases p; cases q; auto simp: abs_le_iff; arith)

lemma center_neighbour_inside_parent:
  assumes "donor_center p" "q \<in> neighbourhood p"
  shows "parent_box q"
  by (rule donor_center_two_tick_dependencies[OF assms(1)
      neighbourhood_ties[OF centre_in_neighbourhood] neighbourhood_ties[OF assms(2)]])

lemma center_depends_on_parent:
  assumes "ticks = 1 \<or> ticks = 2" "donor_center p"
    and agreement: "\<And>q. parent_box q \<Longrightarrow> g q = h q"
  shows "synchronous_ticks ticks g p = synchronous_ticks ticks h p"
proof (rule guarded_one_or_two_ticks[OF assms(1)])
  fix r assume "r \<in> two_step_neighbourhood p"
  then obtain q where pq: "q \<in> neighbourhood p" and qr: "r \<in> neighbourhood q"
    unfolding two_step_neighbourhood_def by blast
  show "g r = h r"
    by (rule agreement, rule donor_center_two_tick_dependencies[OF assms(2)
        neighbourhood_ties[OF pq] neighbourhood_ties[OF qr]])
qed

lemma rust_center_crop_reads_grid:
  assumes len: "length children = 4" and xy: "x < 8" "y < 8"
  shows "bit (rust_separator_crop (children ! 0) (children ! 1) (children ! 2) (children ! 3))
      (y * 8 + x) = packed_parent_grid children (int (x + 4), int (y + 4))"
proof -
  have "length children = Suc (Suc (Suc (Suc 0)))" using len by simp
  then obtain nw ne sw se where children: "children = [nw,ne,sw,se]"
    by (auto simp only: length_Suc_conv length_0_conv)
  have row: "(k + 4) div 8 = k div 4" if "k < 8" for k :: nat
  proof -
    have "k = 0 \<or> k = 1 \<or> k = 2 \<or> k = 3 \<or> k = 4 \<or> k = 5 \<or> k = 6 \<or> k = 7"
      using that by arith
    then show ?thesis by (elim disjE; hypsubst; simp)
  qed
  have inside: "parent_box (int (x + 4), int (y + 4))"
    using xy by (auto simp: parent_box_def)
  show ?thesis using rust_separator_crop_matches_layout[OF xy,
      where nw=nw and ne=ne and sw=sw and se=se] inside
    by (simp add: children packed_parent_grid_def Let_def nat_add_distrib row[OF xy(1)] row[OF xy(2)])
qed

lemma rust_supported_ticks_refine:
  assumes len: "length children = 4" and ticks: "ticks = 1 \<or> ticks = 2"
  obtains after where "rust_separator_ticks ticks children = Some after" "length after = 4"
    "\<And>p. donor_center p \<Longrightarrow>
      packed_parent_grid after p = synchronous_ticks ticks (packed_parent_grid children) p"
proof -
  obtain first where first:
    "rust_joined_step children = Some first"
    "length first = 4"
    "\<forall>p. parent_box p \<longrightarrow>
      packed_parent_grid first p = synchronous_step (packed_parent_grid children) p"
    using rust_joined_step_refines[OF len] by blast
  from ticks show thesis
  proof
    assume one: "ticks = 1"
    have computation: "rust_separator_ticks ticks children = Some first"
      using one first(1) by (simp add: One_nat_def)
    show thesis
    proof (rule that[OF computation first(2)])
      fix p assume center: "donor_center p"
      have within: "parent_box p"
        by (rule center_neighbour_inside_parent[OF center centre_in_neighbourhood])
      show "packed_parent_grid first p = synchronous_ticks ticks (packed_parent_grid children) p"
        using first(3)[rule_format, OF within] one by (simp add: One_nat_def)
    qed
  next
    assume two: "ticks = 2"
    obtain second where second:
      "rust_joined_step first = Some second"
      "length second = 4"
      "\<forall>p. parent_box p \<longrightarrow>
        packed_parent_grid second p = synchronous_step (packed_parent_grid first) p"
      using rust_joined_step_refines[OF first(2)] by blast
    have computation: "rust_separator_ticks ticks children = Some second"
      using two first(1) second(1) by (simp add: numeral_2_eq_2)
    show thesis
    proof (rule that[OF computation second(2)])
      fix p assume center: "donor_center p"
      have within: "parent_box p"
        by (rule center_neighbour_inside_parent[OF center centre_in_neighbourhood])
      have neighbour_step:
        "synchronous_step (packed_parent_grid first) p =
          synchronous_step (synchronous_step (packed_parent_grid children)) p"
      proof (rule synchronous_locality)
        fix q assume "q \<in> neighbourhood p"
        then have "parent_box q" by (rule center_neighbour_inside_parent[OF center])
        then show "packed_parent_grid first q = synchronous_step (packed_parent_grid children) q"
          using first(3) by blast
      qed
      show "packed_parent_grid second p = synchronous_ticks ticks (packed_parent_grid children) p"
        using second(3)[rule_format, OF within] neighbour_step two by (simp add: numeral_2_eq_2)
    qed
  qed
qed

theorem rust_separator_center_refines:
  assumes len: "length children = 4" and ticks: "ticks = 1 \<or> ticks = 2"
    and exterior: "\<And>p. parent_box p \<Longrightarrow> packed_parent_grid children p = world p"
  shows "\<exists>bits_out. rust_separator_center children (of_nat ticks) = Some bits_out \<and>
    (\<forall>x<8. \<forall>y<8.
      bit bits_out (y * 8 + x) = synchronous_ticks ticks world (int (x + 4), int (y + 4)))"
proof -
  obtain after where evaluation:
    "rust_separator_ticks ticks children = Some after" "length after = 4"
    "\<And>p. donor_center p \<Longrightarrow>
      packed_parent_grid after p = synchronous_ticks ticks (packed_parent_grid children) p"
    by (rule rust_supported_ticks_refine[OF len ticks]) blast
  let ?bits = "rust_separator_crop (after ! 0) (after ! 1) (after ! 2) (after ! 3)"
  have computation: "rust_separator_center children (of_nat ticks) = Some ?bits"
    using len ticks evaluation(1) by (elim disjE; simp add: rust_separator_center_def unat_of_nat)
  have agreement: "bit ?bits (y * 8 + x) =
      synchronous_ticks ticks world (int (x + 4), int (y + 4))" if xy: "x < 8" "y < 8" for x y
  proof -
    let ?p = "(int (x + 4), int (y + 4))"
    have center: "donor_center ?p" using xy by (auto simp: donor_center_def)
    have "bit ?bits (y * 8 + x) = packed_parent_grid after ?p"
      by (rule rust_center_crop_reads_grid[OF evaluation(2) xy])
    also have "\<dots> = synchronous_ticks ticks (packed_parent_grid children) ?p"
      by (rule evaluation(3)[OF center])
    also have "\<dots> = synchronous_ticks ticks world ?p"
      by (rule center_depends_on_parent[OF ticks center exterior])
    finally show ?thesis .
  qed
  show ?thesis using computation agreement by blast
qed

definition rust_parent_frame ::
  "symmetry \<Rightarrow> 64 word list \<Rightarrow> 64 word list \<Rightarrow> bool" where
  "rust_parent_frame s a b \<longleftrightarrow> length a = 4 \<and> length b = 4 \<and>
    (\<forall>p. packed_parent_grid b (integer_square_map s 15 p) = packed_parent_grid a p)"

lemma parent_box_frame:
  "parent_box (integer_square_map s 15 p) = parent_box p"
  by (cases s; cases p; simp add: parent_box_def integer_square_map_def Let_def; arith)

lemma rust_joined_step_d4_transport:
  assumes frame: "rust_parent_frame s a b"
  shows "\<exists>a' b'. rust_joined_step a = Some a' \<and> rust_joined_step b = Some b' \<and>
    rust_parent_frame s a' b'"
proof -
  have len: "length a = 4" "length b = 4" using frame by (auto simp: rust_parent_frame_def)
  obtain a' where a':
    "rust_joined_step a = Some a'" "length a' = 4"
    "\<forall>p. parent_box p \<longrightarrow> packed_parent_grid a' p = synchronous_step (packed_parent_grid a) p"
    using rust_joined_step_refines[OF len(1)] by blast
  obtain b' where b':
    "rust_joined_step b = Some b'" "length b' = 4"
    "\<forall>p. parent_box p \<longrightarrow> packed_parent_grid b' p = synchronous_step (packed_parent_grid b) p"
    using rust_joined_step_refines[OF len(2)] by blast
  have cells: "packed_parent_grid b' (integer_square_map s 15 p) = packed_parent_grid a' p" for p
  proof (cases "parent_box p")
    case True
    have moved: "parent_box (integer_square_map s 15 p)" using True parent_box_frame by simp
    have step: "synchronous_step (packed_parent_grid b) (integer_square_map s 15 p) =
        synchronous_step (packed_parent_grid a) p"
      by (rule separator_synchronous_step_d4) (use frame in \<open>auto simp: rust_parent_frame_def\<close>)
    show ?thesis using a'(3)[rule_format, OF True] b'(3)[rule_format, OF moved] step by simp
  next
    case False
    then show ?thesis by (simp add: packed_parent_grid_def parent_box_frame)
  qed
  show ?thesis using a'(1,2) b'(1,2) cells by (auto simp: rust_parent_frame_def)
qed

theorem rust_separator_repeated_join_congruence:
  assumes "rust_parent_frame s a b"
  shows "\<exists>a' b'. rust_separator_ticks n a = Some a' \<and> rust_separator_ticks n b = Some b' \<and>
    rust_parent_frame s a' b'"
  using assms
proof (induction n arbitrary: a b)
  case 0
  then show ?case by auto
next
  case (Suc n)
  obtain a1 b1 where first:
    "rust_joined_step a = Some a1" "rust_joined_step b = Some b1" "rust_parent_frame s a1 b1"
    using rust_joined_step_d4_transport[OF Suc.prems] by blast
  with Suc.IH[OF first(3)] show ?case by simp
qed

theorem rust_separator_center_d4_transport:
  assumes frame: "rust_parent_frame s a b" and ticks: "ticks = 1 \<or> ticks = 2"
  shows "\<exists>bits_a bits_b. rust_separator_center a (of_nat ticks) = Some bits_a \<and>
    rust_separator_center b (of_nat ticks) = Some bits_b \<and>
    (\<forall>x<8. \<forall>y<8.
      bit bits_b (snd (square_map s 8 (x,y)) * 8 + fst (square_map s 8 (x,y))) =
        bit bits_a (y * 8 + x))"
proof -
  have len: "length a = 4" "length b = 4" using frame by (auto simp: rust_parent_frame_def)
  obtain bits_a where a:
    "rust_separator_center a (of_nat ticks) = Some bits_a"
    "\<forall>x<8. \<forall>y<8. bit bits_a (y * 8 + x) =
      synchronous_ticks ticks (packed_parent_grid a) (int (x + 4), int (y + 4))"
    using rust_separator_center_refines[OF len(1) ticks, where world="packed_parent_grid a"] by blast
  obtain bits_b where b:
    "rust_separator_center b (of_nat ticks) = Some bits_b"
    "\<forall>x<8. \<forall>y<8. bit bits_b (y * 8 + x) =
      synchronous_ticks ticks (packed_parent_grid b) (int (x + 4), int (y + 4))"
    using rust_separator_center_refines[OF len(2) ticks, where world="packed_parent_grid b"] by blast
  have cells: "bit bits_b (snd (square_map s 8 (x,y)) * 8 + fst (square_map s 8 (x,y))) =
      bit bits_a (y * 8 + x)" if xy: "x < 8" "y < 8" for x y
  proof -
    have bounds: "fst (square_map s 8 (x,y)) < 8" "snd (square_map s 8 (x,y)) < 8"
      by (rule separator_square8_bounds[OF xy])+
    have step: "synchronous_ticks ticks (packed_parent_grid b)
        (integer_square_map s 15 (int (x + 4), int (y + 4))) =
        synchronous_ticks ticks (packed_parent_grid a) (int (x + 4), int (y + 4))"
      by (rule separator_synchronous_ticks_d4) (use frame in \<open>auto simp: rust_parent_frame_def\<close>)
    show ?thesis using step a(2) b(2) bounds xy separator_center_d4_alignment[OF xy, where s=s]
      by simp
  qed
  show ?thesis using a(1) b(1) cells by blast
qed

end
