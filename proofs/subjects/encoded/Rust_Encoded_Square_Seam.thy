theory Rust_Encoded_Square_Seam
  imports Rust_Encoded_Direct_Ambient
begin

text \<open>A physical seam is a map from each source port to a destination
port. These eight maps are induced by square rotations and reflections, not
by the twelve-fold label action. The seam_inv map is used to read a destination
port from the original source. This bounded geometry has its own statement;
it does not replace the identity-seam statements in the preceding theories.\<close>

definition encoded_square_rotate :: "(int \<times> int) \<Rightarrow> (int \<times> int)" where
  "encoded_square_rotate p = (31 - snd p, fst p)"

definition encoded_square_mirror :: "(int \<times> int) \<Rightarrow> (int \<times> int)" where
  "encoded_square_mirror p = (31 - fst p, snd p)"

definition encoded_square_action :: "nat \<Rightarrow> (int \<times> int) \<Rightarrow> (int \<times> int)" where
  "encoded_square_action a p =
    ((encoded_square_rotate ^^ (a mod 4)) (if a \<ge> 4 then encoded_square_mirror p else p))"

definition encoded_port_centres :: "(int \<times> int) list" where
  "encoded_port_centres = [(10,10),(21,10),(21,21),(10,21)]"

definition encoded_square_seams :: "nat list list" where
  "encoded_square_seams =
    [[0,1,2,3], [1,2,3,0], [2,3,0,1], [3,0,1,2],
     [1,0,3,2], [2,1,0,3], [3,2,1,0], [0,3,2,1]]"

definition encoded_inverse_seam :: "nat list \<Rightarrow> nat list" where
  "encoded_inverse_seam seam = map (\<lambda>j. case List.find (\<lambda>i. seam ! i = j) [0..<4] of Some i \<Rightarrow> i | None \<Rightarrow> 0) [0..<4]"

lemma encoded_square_seams_checked:
  "list_all (\<lambda>a. let seam = encoded_square_seams ! a;
       seam_inv = encoded_inverse_seam seam in
    rust_d4_all ! a = a \<and>
    map (\<lambda>p. (fst p + 2, snd p + 2)) rust_glider_ports = encoded_port_centres \<and>
    length seam = 4 \<and> length seam_inv = 4 \<and>
    list_all (\<lambda>i. seam ! i < 4 \<and> seam_inv ! i < 4 \<and>
       seam_inv ! (seam ! i) = i \<and> seam ! (seam_inv ! i) = i \<and>
       encoded_square_action a (encoded_port_centres ! i) =
         encoded_port_centres ! (seam ! i) \<and>
       rust_d4_coordinate a 31 (fst (encoded_port_centres ! i))
         (snd (encoded_port_centres ! i)) = encoded_square_action a (encoded_port_centres ! i)) [0..<4]) [0..<8]"
  by eval

lemma encoded_square_seam_inverse_and_placement:
  assumes action: "a < 8" and index: "i < 4"
  shows "encoded_inverse_seam (encoded_square_seams ! a) !
      (encoded_square_seams ! a ! i) = i"
    and "encoded_square_action a (encoded_port_centres ! i) =
      encoded_port_centres ! (encoded_square_seams ! a ! i)"
  using encoded_square_seams_checked action index
  by (auto simp: list_all_iff Let_def)


text \<open>This finite certificate evolves the transformed four-tick board
for four further ticks. It checks the complete set of live cells, including
outside the eventual crop, for each authenticated four-glider input.\<close>

lemma encoded_square_physical_continuation_finite:
  "list_all (\<lambda>a. list_all (\<lambda>i.
    let cells = rust_source_cells (of_nat i);
        after_four = map (encoded_square_action a) (encoded_shift_cells 1 cells);
        after_eight = map (encoded_square_action a) (encoded_shift_cells 2 cells)
    in encoded_same_cells (encoded_list_ticks 4 after_four) after_eight)
    [0..<16]) [0..<8]"
  by eval

theorem encoded_square_physical_continuation:
  assumes action: "a < 8" and inlet: "i < 16"
  defines "cells \<equiv> rust_source_cells (of_nat i)"
    and "after_four \<equiv> map (encoded_square_action a) (encoded_shift_cells 1 (rust_source_cells (of_nat i)))"
  shows "synchronous_ticks 4 (\<lambda>p. p \<in> set after_four) q \<longleftrightarrow>
    q \<in> set (map (encoded_square_action a) (encoded_shift_cells 2 cells))"
proof -
  have finite: "encoded_same_cells (encoded_list_ticks 4 after_four)
      (map (encoded_square_action a) (encoded_shift_cells 2 cells))"
    using encoded_square_physical_continuation_finite action inlet
    by (auto simp: list_all_iff Let_def cells_def after_four_def)
  show ?thesis
    using encoded_list_ticks_exact[where n=4 and cells=after_four and p=q] finite
    by (auto simp: encoded_same_cells_set)
qed


text \<open>The following checks bind the square geometry to the source-derived
D4 coordinates and the checked physical helper. The result is limited to the
four authenticated ports; a non-square relabelling is not admitted.\<close>

lemma rust_physical_seam_enumeration:
  "list_all (\<lambda>a. rust_physical_map a = Some (encoded_square_seams ! a) \<and>
    rust_physical_admit (encoded_square_seams ! a) =
      Some (a, encoded_inverse_seam (encoded_square_seams ! a))) [0..<8]"
  by eval

lemma rust_physical_seam_checked_action:
  assumes "a < 8"
  shows "rust_physical_admit (encoded_square_seams ! a) =
    Some (a, encoded_inverse_seam (encoded_square_seams ! a))"
  using rust_physical_seam_enumeration assms by (auto simp: list_all_iff)

lemma rust_physical_wrong_square_seam_rejected:
  "rust_physical_admit [1,0,2,3] = None"
  by eval

definition encoded_literal_residue :: "16 word \<Rightarrow> 8 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 16 word" where
  "encoded_literal_residue prior source positive negative =
    of_int ((int (unat prior) + (if bit source positive then 1 else 0) -
      (if bit source negative then 1 else 0)) mod 8)"

definition encoded_literal_seam_values ::
  "8 word \<Rightarrow> 16 word \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> nat list \<Rightarrow> (16 word \<times> 16 word)" where
  "encoded_literal_seam_values source prior first second seam_inv =
    (let a = encoded_literal_residue prior source (unat (first ! 0)) (unat (first ! 1));
         positive = seam_inv ! unat (first ! unat (second ! 0));
         negative = seam_inv ! unat (first ! unat (second ! 1));
         b = encoded_literal_residue a source positive negative
     in (a,b))"

lemma rust_physical_selected_values_finite:
  "list_all (\<lambda>prior. list_all (\<lambda>inlet. list_all (\<lambda>a.
    list_all (\<lambda>f. list_all (\<lambda>g.
      rust_physical_values (of_nat inlet) (of_nat prior) f g
        (encoded_inverse_seam (encoded_square_seams ! a)) [1,-1,0,0] 8 =
      Some (encoded_literal_seam_values (of_nat inlet) (of_nat prior) f g
        (encoded_inverse_seam (encoded_square_seams ! a))))
      encoded_legal_charts) encoded_legal_charts) [0..<8]) [0..<16]) [1..<8]"
  by eval

theorem rust_physical_both_ordered_values:
  assumes "1 \<le> prior" "prior < 8" "inlet < 16" "a < 8"
    "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
  shows "rust_physical_values (of_nat inlet) (of_nat prior) f g
      (encoded_inverse_seam (encoded_square_seams ! a)) [1,-1,0,0] 8 =
    Some (encoded_literal_seam_values (of_nat inlet) (of_nat prior) f g
      (encoded_inverse_seam (encoded_square_seams ! a)))"
    and "rust_physical_values (of_nat inlet) (of_nat prior) g f
      (encoded_inverse_seam (encoded_square_seams ! a)) [1,-1,0,0] 8 =
    Some (encoded_literal_seam_values (of_nat inlet) (of_nat prior) g f
      (encoded_inverse_seam (encoded_square_seams ! a)))"
  using rust_physical_selected_values_finite assms by (auto simp: list_all_iff)


definition encoded_crop_rotate :: "(int \<times> int) \<Rightarrow> (int \<times> int)" where
  "encoded_crop_rotate p = (15 - snd p, fst p)"

definition encoded_crop_mirror :: "(int \<times> int) \<Rightarrow> (int \<times> int)" where
  "encoded_crop_mirror p = (15 - fst p, snd p)"

definition encoded_crop_action :: "nat \<Rightarrow> (int \<times> int) \<Rightarrow> (int \<times> int)" where
  "encoded_crop_action a p =
    ((encoded_crop_rotate ^^ (a mod 4)) (if a \<ge> 4 then encoded_crop_mirror p else p))"

lemma encoded_square_crop_transport_finite:
  "list_all (\<lambda>a. list_all (\<lambda>i. list_all (\<lambda>x. list_all (\<lambda>y.
    let p = (int x + 8, int y + 8);
        crop = encoded_crop_action a (int x, int y);
        cells = encoded_shift_cells 2 (rust_source_cells (of_nat i))
    in rust_physical_crop_width = 16 \<and>
       rust_physical_crop_coord a (int x) (int y) = crop \<and>
       encoded_square_action a p = (fst crop + 8, snd crop + 8) \<and>
       (encoded_square_action a p \<in> set (map (encoded_square_action a) cells) \<longleftrightarrow>
         p \<in> set cells)) [0..<16]) [0..<16]) [0..<16]) [0..<8]"
  by eval

theorem rust_encoded_physical_crop_after_seam:
  assumes source: "rust_source_authenticate words = Some (of_nat i)"
    and bound: "a < 8" "i < 16" "x < 16" "y < 16"
  defines "cells \<equiv> rust_source_cells (of_nat i)"
    and "after_four \<equiv> map (encoded_square_action a) (encoded_shift_cells 1 (rust_source_cells (of_nat i)))"
    and "crop \<equiv> encoded_crop_action a (int x, int y)"
  shows "words = rust_source_pack cells"
    and "rust_physical_crop_coord a (int x) (int y) = crop"
    and "encoded_square_action a (int x + 8, int y + 8) = (fst crop + 8, snd crop + 8)"
    and "synchronous_ticks 4 (\<lambda>p. p \<in> set after_four) (fst crop + 8, snd crop + 8) \<longleftrightarrow>
      synchronous_ticks 8 (\<lambda>p. p \<in> set cells) (int x + 8, int y + 8)"
proof -
  have finite: "rust_physical_crop_coord a (int x) (int y) = crop \<and>
       encoded_square_action a (int x + 8, int y + 8) = (fst crop + 8, snd crop + 8) \<and>
       (encoded_square_action a (int x + 8, int y + 8) \<in>
         set (map (encoded_square_action a) (encoded_shift_cells 2 cells)) \<longleftrightarrow>
        (int x + 8, int y + 8) \<in> set (encoded_shift_cells 2 cells))"
  proof -
    have a_member: "a \<in> set [0..<8]" using bound(1) by simp
    have i_member: "i \<in> set [0..<16]" using bound(2) by simp
    have x_member: "x \<in> set [0..<16]" using bound(3) by simp
    have y_member: "y \<in> set [0..<16]" using bound(4) by simp
    note all = encoded_square_crop_transport_finite[unfolded list_all_iff]
    note at_a = bspec[OF all a_member]
    note at_i = bspec[OF at_a i_member]
    note at_x = bspec[OF at_i x_member]
    note selected = bspec[OF at_x y_member]
    show ?thesis unfolding cells_def crop_def
      by (rule selected[unfolded Let_def, THEN conjunct2])
  qed
  show "words = rust_source_pack cells"
    using rust_source_admission_exact_patches(3)[OF source] by (simp add: cells_def)
  show "rust_physical_crop_coord a (int x) (int y) = crop"
    using finite by blast
  show "encoded_square_action a (int x + 8, int y + 8) = (fst crop + 8, snd crop + 8)"
    using finite by blast
  have four: "synchronous_ticks 4 (\<lambda>p. p \<in> set after_four) (fst crop + 8, snd crop + 8) \<longleftrightarrow>
      (fst crop + 8, snd crop + 8) \<in> set (map (encoded_square_action a) (encoded_shift_cells 2 cells))"
    using encoded_square_physical_continuation[OF bound(1,2), where q="(fst crop + 8, snd crop + 8)"]
    by (simp only: cells_def after_four_def)
  have eight: "synchronous_ticks 8 (\<lambda>p. p \<in> set cells) (int x + 8, int y + 8) \<longleftrightarrow>
      (int x + 8, int y + 8) \<in> set (encoded_shift_cells 2 cells)"
    using rust_encoded_physical_glider_endpoints(2)[OF bound(2), where q="(int x + 8, int y + 8)"]
    by (simp only: cells_def)
  have placement: "encoded_square_action a (int x + 8, int y + 8) = (fst crop + 8, snd crop + 8)"
    using finite by blast
  have membership: "(encoded_square_action a (int x + 8, int y + 8) \<in>
      set (map (encoded_square_action a) (encoded_shift_cells 2 cells))) \<longleftrightarrow>
      (int x + 8, int y + 8) \<in> set (encoded_shift_cells 2 cells)"
    using finite by blast
  show "synchronous_ticks 4 (\<lambda>p. p \<in> set after_four) (fst crop + 8, snd crop + 8) \<longleftrightarrow>
      synchronous_ticks 8 (\<lambda>p. p \<in> set cells) (int x + 8, int y + 8)"
    by (simp only: four eight membership[unfolded placement])
qed


lemma rust_physical_dispatch_refuses_bad_seam:
  assumes "rust_physical_admit seam = None"
  shows "rust_physical_select seam prior modulus identity physical = None"
  using assms by (simp add: rust_physical_select_def rust_physical_preflight_refuses_def)

lemma rust_physical_dispatch_separates_identity:
  assumes "\<not> rust_physical_preflight_refuses seam prior modulus"
  shows "rust_physical_select seam prior modulus identity physical =
    (if seam = [0,1,2,3] then identity else physical)"
  using assms by (simp add: rust_physical_select_def)


theorem rust_physical_authenticated_both_order_first_hits:
  fixes words :: "64 word list"
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and bounds: "inlet < 16" "1 \<le> prior" "prior < 8" "a < 8"
    and charts: "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
  defines "seam_inv \<equiv> encoded_inverse_seam (encoded_square_seams ! a)"
  shows "words = rust_source_pack (rust_source_cells (of_nat inlet)) \<and>
    rust_physical_admit (encoded_square_seams ! a) = Some (a,seam_inv) \<and>
    rust_physical_values (of_nat inlet) (of_nat prior) f g seam_inv [1,-1,0,0] 8 =
      Some (encoded_literal_seam_values (of_nat inlet) (of_nat prior) f g seam_inv) \<and>
    rust_physical_values (of_nat inlet) (of_nat prior) g f seam_inv [1,-1,0,0] 8 =
      Some (encoded_literal_seam_values (of_nat inlet) (of_nat prior) g f seam_inv) \<and>
    (rust_physical_first_hit (encoded_literal_seam_values (of_nat inlet) (of_nat prior) f g seam_inv) = Some 0 \<longleftrightarrow>
      fst (encoded_literal_seam_values (of_nat inlet) (of_nat prior) f g seam_inv) \<noteq> 0) \<and>
    (rust_physical_first_hit (encoded_literal_seam_values (of_nat inlet) (of_nat prior) g f seam_inv) = Some 0 \<longleftrightarrow>
      fst (encoded_literal_seam_values (of_nat inlet) (of_nat prior) g f seam_inv) \<noteq> 0)"
  using rust_source_admission_exact_patches(3)[OF source]
    rust_physical_seam_checked_action[OF bounds(4)]
    rust_physical_both_ordered_values[OF bounds(2,3,1,4) charts]
  by (auto simp: seam_inv_def rust_physical_first_hit_def)


text \<open>The mask fold is independent of the numeric modulus. Its first bit
means the first observation is zero; its second bit additionally requires the
carried-prior second observation to be zero. The selected-inlet exception in
the Rust loop computes an extra second residue but never sets a mask bit.\<close>

lemma encoded_mask_fold_bits:
  fixes acc :: "16 word" and flag :: "nat \<Rightarrow> bool"
  assumes "position < 16" "\<forall>i \<in> set xs. i < 16"
  shows "bit (foldl (\<lambda>word i. if flag i then word OR push_bit i (1 :: 16 word) else word) acc xs) position
    \<longleftrightarrow> bit acc position \<or> (\<exists>i \<in> set xs. i = position \<and> flag i)"
  using assms
proof (induction xs arbitrary: acc)
  case Nil
  then show ?case by simp
next
  case (Cons i xs)
  have i: "i < 16" and rest: "\<forall>j \<in> set xs. j < 16" using Cons.prems by auto
  have one: "bit (push_bit i (1 :: 16 word)) position \<longleftrightarrow> position = i"
    using rust_mask_single_bit[where inlet="of_nat i :: 8 word" and position=position] i Cons.prems(1)
    by (simp add: unat_of_nat)
  show ?case using Cons.IH[OF Cons.prems(1) rest, of "if flag i then acc OR push_bit i (1 :: 16 word) else acc"] one
    by (cases "flag i"; auto simp: bit_or_iff)
qed

theorem rust_physical_nohit_mask_complete:
  assumes "position < 16"
  shows "bit (rust_physical_nohit_mask (\<lambda>i. rust_physical_first_nohit prior first covector modulus (of_nat i))) position \<longleftrightarrow>
    rust_physical_first_nohit prior first covector modulus (of_nat position)"
    and "bit (rust_physical_nohit_mask (\<lambda>i. rust_physical_second_nohit prior first second seam_inv covector modulus (of_nat i))) position \<longleftrightarrow>
    rust_physical_second_nohit prior first second seam_inv covector modulus (of_nat position)"
  using encoded_mask_fold_bits[where xs="[0..<16]" and acc=0 and position=position] assms
  by (auto simp: rust_physical_nohit_mask_def)

definition encoded_literal_residue4 :: "16 word \<Rightarrow> 8 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 16 word" where
  "encoded_literal_residue4 prior source positive negative =
    of_int ((int (unat prior) + (if bit source positive then 1 else 0) -
      (if bit source negative then 1 else 0)) mod 4)"

definition encoded_literal_seam_values4 ::
  "8 word \<Rightarrow> 16 word \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> nat list \<Rightarrow> (16 word \<times> 16 word)" where
  "encoded_literal_seam_values4 source prior first second seam_inv =
    (let a = encoded_literal_residue4 prior source (unat (first ! 0)) (unat (first ! 1));
         positive = seam_inv ! unat (first ! unat (second ! 0));
         negative = seam_inv ! unat (first ! unat (second ! 1));
         b = encoded_literal_residue4 a source positive negative
     in (a,b))"

definition encoded_rotation_charts :: "8 word list list" where
  "encoded_rotation_charts = take 4 encoded_legal_charts"

lemma rust_physical_mod4_values_finite:
  "list_all (\<lambda>prior. list_all (\<lambda>inlet. list_all (\<lambda>a.
    list_all (\<lambda>f. list_all (\<lambda>g.
      rust_physical_values (of_nat inlet) (of_nat prior) f g
        (encoded_inverse_seam (encoded_square_seams ! a)) [1,-1,0,0] 4 =
      Some (encoded_literal_seam_values4 (of_nat inlet) (of_nat prior) f g
        (encoded_inverse_seam (encoded_square_seams ! a))))
      encoded_rotation_charts) encoded_rotation_charts) [0..<8]) [0..<16]) [1..<4]"
  by eval

theorem rust_physical_mod4_both_ordered_values:
  assumes "1 \<le> prior" "prior < 4" "inlet < 16" "a < 8"
    "f \<in> set encoded_rotation_charts" "g \<in> set encoded_rotation_charts"
  shows "rust_physical_values (of_nat inlet) (of_nat prior) f g
      (encoded_inverse_seam (encoded_square_seams ! a)) [1,-1,0,0] 4 =
    Some (encoded_literal_seam_values4 (of_nat inlet) (of_nat prior) f g
      (encoded_inverse_seam (encoded_square_seams ! a)))"
    and "rust_physical_values (of_nat inlet) (of_nat prior) g f
      (encoded_inverse_seam (encoded_square_seams ! a)) [1,-1,0,0] 4 =
    Some (encoded_literal_seam_values4 (of_nat inlet) (of_nat prior) g f
      (encoded_inverse_seam (encoded_square_seams ! a)))"
  using rust_physical_mod4_values_finite assms by (auto simp: list_all_iff)


lemma rust_physical_first_hit_complete:
  "rust_physical_first_hit values = Some 1 \<longleftrightarrow> fst values = 0 \<and> snd values \<noteq> 0"
  "rust_physical_first_hit values = None \<longleftrightarrow> fst values = 0 \<and> snd values = 0"
  by (auto simp: rust_physical_first_hit_def)

text \<open>For a source accepted by the imported guard, the same checked square
seam supplies both ordered observations and the physical crop. The two
orders refer to observation order; neither asserts reverse Life evolution.
This statement retains the finite four-glider and fixed-covector bounds of
the preceding lemmas.\<close>

theorem rust_physical_source_crop_and_both_hits:
  fixes words :: "64 word list"
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and bounds: "inlet < 16" "1 \<le> prior" "prior < 8" "a < 8" "x < 16" "y < 16"
    and charts: "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
  defines "seam_inv \<equiv> encoded_inverse_seam (encoded_square_seams ! a)"
    and "forward \<equiv> encoded_literal_seam_values (of_nat inlet) (of_nat prior) f g (encoded_inverse_seam (encoded_square_seams ! a))"
    and "reverse \<equiv> encoded_literal_seam_values (of_nat inlet) (of_nat prior) g f (encoded_inverse_seam (encoded_square_seams ! a))"
    and "cells \<equiv> rust_source_cells (of_nat inlet)"
    and "after_four \<equiv> map (encoded_square_action a) (encoded_shift_cells 1 (rust_source_cells (of_nat inlet)))"
    and "crop \<equiv> encoded_crop_action a (int x, int y)"
  shows "words = rust_source_pack cells \<and>
    rust_physical_admit (encoded_square_seams ! a) = Some (a, seam_inv) \<and>
    rust_physical_values (of_nat inlet) (of_nat prior) f g seam_inv [1,-1,0,0] 8 = Some forward \<and>
    rust_physical_values (of_nat inlet) (of_nat prior) g f seam_inv [1,-1,0,0] 8 = Some reverse \<and>
    (rust_physical_first_hit forward = Some 0 \<longleftrightarrow> fst forward \<noteq> 0) \<and>
    (rust_physical_first_hit forward = Some 1 \<longleftrightarrow> fst forward = 0 \<and> snd forward \<noteq> 0) \<and>
    (rust_physical_first_hit forward = None \<longleftrightarrow> fst forward = 0 \<and> snd forward = 0) \<and>
    (rust_physical_first_hit reverse = Some 0 \<longleftrightarrow> fst reverse \<noteq> 0) \<and>
    (rust_physical_first_hit reverse = Some 1 \<longleftrightarrow> fst reverse = 0 \<and> snd reverse \<noteq> 0) \<and>
    (rust_physical_first_hit reverse = None \<longleftrightarrow> fst reverse = 0 \<and> snd reverse = 0) \<and>
    rust_physical_crop_coord a (int x) (int y) = crop \<and>
    (synchronous_ticks 4 (\<lambda>p. p \<in> set after_four) (fst crop + 8, snd crop + 8) \<longleftrightarrow>
      synchronous_ticks 8 (\<lambda>p. p \<in> set cells) (int x + 8, int y + 8))"
  using rust_source_admission_exact_patches(3)[OF source]
    rust_physical_seam_checked_action[OF bounds(4)]
    rust_physical_both_ordered_values[OF bounds(2,3,1,4) charts]
    rust_encoded_physical_crop_after_seam[OF source bounds(4,1,5,6)]
  by (auto simp: seam_inv_def forward_def reverse_def cells_def after_four_def crop_def
      rust_physical_first_hit_def)

theorem rust_physical_mod4_source_crop_and_both_hits:
  fixes words :: "64 word list"
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and bounds: "inlet < 16" "1 \<le> prior" "prior < 4" "a < 8" "x < 16" "y < 16"
    and charts: "f \<in> set encoded_rotation_charts" "g \<in> set encoded_rotation_charts"
  defines "seam_inv \<equiv> encoded_inverse_seam (encoded_square_seams ! a)"
    and "forward \<equiv> encoded_literal_seam_values4 (of_nat inlet) (of_nat prior) f g (encoded_inverse_seam (encoded_square_seams ! a))"
    and "reverse \<equiv> encoded_literal_seam_values4 (of_nat inlet) (of_nat prior) g f (encoded_inverse_seam (encoded_square_seams ! a))"
    and "cells \<equiv> rust_source_cells (of_nat inlet)"
    and "after_four \<equiv> map (encoded_square_action a) (encoded_shift_cells 1 (rust_source_cells (of_nat inlet)))"
    and "crop \<equiv> encoded_crop_action a (int x, int y)"
  shows "words = rust_source_pack cells \<and>
    rust_physical_admit (encoded_square_seams ! a) = Some (a, seam_inv) \<and>
    rust_physical_values (of_nat inlet) (of_nat prior) f g seam_inv [1,-1,0,0] 4 = Some forward \<and>
    rust_physical_values (of_nat inlet) (of_nat prior) g f seam_inv [1,-1,0,0] 4 = Some reverse \<and>
    (rust_physical_first_hit forward = Some 0 \<longleftrightarrow> fst forward \<noteq> 0) \<and>
    (rust_physical_first_hit forward = Some 1 \<longleftrightarrow> fst forward = 0 \<and> snd forward \<noteq> 0) \<and>
    (rust_physical_first_hit forward = None \<longleftrightarrow> fst forward = 0 \<and> snd forward = 0) \<and>
    (rust_physical_first_hit reverse = Some 0 \<longleftrightarrow> fst reverse \<noteq> 0) \<and>
    (rust_physical_first_hit reverse = Some 1 \<longleftrightarrow> fst reverse = 0 \<and> snd reverse \<noteq> 0) \<and>
    (rust_physical_first_hit reverse = None \<longleftrightarrow> fst reverse = 0 \<and> snd reverse = 0) \<and>
    rust_physical_crop_coord a (int x) (int y) = crop \<and>
    (synchronous_ticks 4 (\<lambda>p. p \<in> set after_four) (fst crop + 8, snd crop + 8) \<longleftrightarrow>
      synchronous_ticks 8 (\<lambda>p. p \<in> set cells) (int x + 8, int y + 8))"
  using rust_source_admission_exact_patches(3)[OF source]
    rust_physical_seam_checked_action[OF bounds(4)]
    rust_physical_mod4_both_ordered_values[OF bounds(2,3,1,4) charts]
    rust_encoded_physical_crop_after_seam[OF source bounds(4,1,5,6)]
  by (auto simp: seam_inv_def forward_def reverse_def cells_def after_four_def crop_def
      rust_physical_first_hit_def)


lemma rust_physical_mod4_quarter_turn_order_and_nohit_witness:
  "rust_physical_values 5 1 [1,2,3,0] [0,1,2,3] [3,0,1,2] [1,-1,0,0] 4 = Some (0,1) \<and>
   rust_physical_values 5 1 [0,1,2,3] [1,2,3,0] [3,0,1,2] [1,-1,0,0] 4 = Some (2,3) \<and>
   rust_physical_first_hit (0,1) = Some 1 \<and> rust_physical_first_hit (2,3) = Some 0 \<and>
   rust_physical_values 2 1 [0,1,2,3] [0,1,2,3] [3,0,1,2] [1,-1,0,0] 4 = Some (0,0) \<and>
   rust_physical_first_hit (0,0) = None"
  by eval

end
