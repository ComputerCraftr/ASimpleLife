theory Rust_Encoded_Leaf_Refinement
  imports Rust_Encoded_Dispatch Rust_Faq_Reader
begin

text \<open>The sixteen inputs are the complete, already bit-reversed physical
Morton prefixes in quadrant-major, then local-quadrant order. This theorem
checks the Rust shuffles and two-level assembly all the way to each admitted
source cell. It does not establish that arena lookup returned those prefixes,
or that an epoch remains live while they are read.\<close>

lemma encoded_source_read_bounds:
  "list_all (\<lambda>y. list_all (\<lambda>x.
    (y div 8) * 4 + x div 8 < 16 \<and>
    (y mod 8) * 8 + x mod 8 < 64) [0..<32]) [0..<32]"
  by eval

lemma rust_encoded_tile_slot_involution:
  "list_all (\<lambda>slot. let physical = rust_encoded_tile_slot (slot div 4) (slot mod 4)
    in physical < 16 \<and> rust_encoded_tile_slot (physical div 4) (physical mod 4) = slot) [0..<16]"
  by eval

lemma rust_encoded_assembled_tile_bit:
  assumes slot: "slot < 16" and i: "i < 64"
  shows "bit (rust_encoded_assembled_words prefixes ! slot) i =
    bit (prefixes ! rust_encoded_tile_slot (slot div 4) (slot mod 4))
      (encoded_morton (i mod 8) (i div 8))"
  using slot rust_encoded_unpack_physical[OF i]
  by (simp add: rust_encoded_assembled_words_def)

lemma rust_encoded_prefix_parent_read:
  assumes x: "x < 32" and y: "y < 32"
  defines "slot \<equiv> (y div 8) * 4 + x div 8"
    and "i \<equiv> (y mod 8) * 8 + x mod 8"
  shows "encoded_parent_read (rust_encoded_assembled_words prefixes) x y =
    bit (prefixes ! rust_encoded_tile_slot (slot div 4) (slot mod 4))
      (encoded_morton (i mod 8) (i div 8))"
proof -
  have bounds: "slot < 16" "i < 64"
    using encoded_source_read_bounds x y
    by (auto simp: list_all_iff slot_def i_def)
  show ?thesis
    using rust_encoded_assembled_tile_bit[OF bounds, where prefixes=prefixes]
    by (simp add: encoded_parent_read_def slot_def i_def)
qed

text \<open>Authentication now applies to the words actually assembled by the
source-checked nested reader, rather than an unrelated assumed word list. The
result is a cell-level statement for each of the 1,024 source coordinates.\<close>

theorem rust_encoded_authenticated_prefix_source_cell:
  fixes prefixes :: "64 word list"
  assumes source: "rust_source_authenticate (rust_encoded_assembled_words prefixes) = Some (of_nat inlet)"
    and inlet: "inlet < 16" and x: "x < 32" and y: "y < 32"
  defines "slot \<equiv> (y div 8) * 4 + x div 8"
    and "i \<equiv> (y mod 8) * 8 + x mod 8"
  shows "bit (prefixes ! rust_encoded_tile_slot (slot div 4) (slot mod 4))
      (encoded_morton (i mod 8) (i div 8)) \<longleftrightarrow>
    (int x,int y) \<in> set (rust_source_cells (of_nat inlet))"
  using rust_encoded_prefix_parent_read[OF x y, where prefixes=prefixes]
    rust_encoded_authenticated_parent_read[OF source inlet x y]
  by (simp add: slot_def i_def)

theorem rust_encoded_prefixes_to_literal_first_hits:
  fixes prefixes :: "64 word list" and seam :: "8 word list"
  assumes source: "rust_source_authenticate (rust_encoded_assembled_words prefixes) = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8"
    and first: "f \<in> set encoded_legal_charts" and second: "g \<in> set encoded_legal_charts"
    and index: "j < 4" and x: "x < 32" and y: "y < 32"
  defines "slot \<equiv> (y div 8) * 4 + x div 8"
    and "i \<equiv> (y mod 8) * 8 + x mod 8"
  shows "(bit (prefixes ! rust_encoded_tile_slot (slot div 4) (slot mod 4))
      (encoded_morton (i mod 8) (i div 8)) \<longleftrightarrow>
      (int x,int y) \<in> set (rust_source_cells (of_nat inlet))) \<and>
    (\<exists>mid first_residue final_channels final_value reverse_mid reverse_value reverse_last reverse_final
      mask4 mask8 reverse_mask4 reverse_mask8.
    rust_apply_interval (of_nat inlet) (of_nat prior) f [1,-1,0,0] 8 = Some (mid,first_residue) \<and>
    rust_apply_interval mid first_residue g [1,-1,0,0] 8 = Some (final_channels,final_value) \<and>
    rust_apply_interval (of_nat inlet) (of_nat prior) g [1,-1,0,0] 8 = Some (reverse_mid,reverse_value) \<and>
    rust_apply_interval reverse_mid reverse_value f [1,-1,0,0] 8 = Some (reverse_last,reverse_final) \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some (first_residue,final_value) \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 = Some (reverse_value,reverse_final) \<and>
    rust_mask_fold (of_nat prior) f g [1,-1,0,0] 8 = Some (mask4,mask8) \<and>
    rust_mask_fold (of_nat prior) g f [1,-1,0,0] 8 = Some (reverse_mask4,reverse_mask8) \<and>
    (bit mask4 inlet \<longleftrightarrow> first_residue = 0) \<and>
    (bit mask8 inlet \<longleftrightarrow> first_residue = 0 \<and> final_value = 0) \<and>
    (bit reverse_mask4 inlet \<longleftrightarrow> reverse_value = 0) \<and>
    (bit reverse_mask8 inlet \<longleftrightarrow> reverse_value = 0 \<and> reverse_final = 0) \<and>
    (bit mid j \<longleftrightarrow> synchronous_ticks 4
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker f j 1)) \<and>
    (bit final_channels j \<longleftrightarrow> synchronous_ticks 8
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker (encoded_frame_compose f g) j 2)) \<and>
    (bit reverse_mid j \<longleftrightarrow> synchronous_ticks 4
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker g j 1)) \<and>
    (bit reverse_last j \<longleftrightarrow> synchronous_ticks 8
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker (encoded_frame_compose g f) j 2)) \<and>
    (rust_two_value_first_hit first_residue final_value = Some 0 \<longleftrightarrow> first_residue \<noteq> 0) \<and>
    (rust_two_value_first_hit first_residue final_value = Some 1 \<longleftrightarrow> first_residue = 0 \<and> final_value \<noteq> 0) \<and>
    (rust_two_value_first_hit first_residue final_value = None \<longleftrightarrow> first_residue = 0 \<and> final_value = 0) \<and>
    (rust_two_value_first_hit reverse_value reverse_final = Some 0 \<longleftrightarrow> reverse_value \<noteq> 0) \<and>
    (rust_two_value_first_hit reverse_value reverse_final = Some 1 \<longleftrightarrow> reverse_value = 0 \<and> reverse_final \<noteq> 0) \<and>
    (rust_two_value_first_hit reverse_value reverse_final = None \<longleftrightarrow> reverse_value = 0 \<and> reverse_final = 0))"
  unfolding slot_def i_def
  apply (rule conjI)
   apply (rule rust_encoded_authenticated_prefix_source_cell[OF source inlet x y])
  by (rule rust_encoded_physical_both_order_first_hit[OF source inlet seam prior first second index])

text \<open>The physical prefix invariant is local to the sixteen grandchildren.
The two parent selections below are derived from the tree, with no assumption
that the assembled board already matches a particular glider pattern.\<close>

definition encoded_tree_prefixes where
  "encoded_tree_prefixes child root prefix =
    map (\<lambda>s::nat. prefix (child (child root (s div 4)) (s mod 4))) [0..<16]"

definition encoded_quadrant :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "encoded_quadrant h x y = (if x < h then 0 else 1) + (if y < h then 0 else 2)"

definition encoded_local :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "encoded_local h x = (if x < h then x else x-h)"

lemma encoded_tree_step:
  assumes h: "int h = (2::int)^l"
  shows "faq_tree_cell pop child (Suc l) r (int x) (int y) =
    faq_tree_cell pop child l (child r (encoded_quadrant h x y))
      (int (encoded_local h x)) (int (encoded_local h y))"
  unfolding faq_tree_cell.simps(2)[of pop child l r] encoded_quadrant_def encoded_local_def
  by (auto simp: Let_def h[symmetric] of_nat_diff split: if_splits)

lemma encoded_tree_coordinates:
  "list_all (\<lambda>x. list_all (\<lambda>y.
    let slot = y div 8 * 4 + x div 8; s = rust_encoded_tile_slot (slot div 4) (slot mod 4);
        u = encoded_local 16 x; v = encoded_local 16 y; i = y mod 8 * 8 + x mod 8 in
    s < 16 \<and> s div 4 < 4 \<and> s mod 4 < 4 \<and> i mod 8 < 8 \<and> s div 4 = encoded_quadrant 16 x y \<and> s mod 4 = encoded_quadrant 8 u v \<and>
    i mod 8 = encoded_local 8 u \<and> i div 8 = encoded_local 8 v \<and> i div 8 < 8)
    [0..<32]) [0..<32]"
  by eval

lemma rust_encoded_tree_read:
  fixes prefix :: "nat \<Rightarrow> 64 word"
  assumes local_prefix: "\<And>q k u v. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> u < 8 \<Longrightarrow> v < 8 \<Longrightarrow>
    bit (prefix (child (child root q) k)) (encoded_morton u v) =
    faq_tree_cell pop child 3 (child (child root q) k) (int u) (int v)"
    and x: "x < 32" and y: "y < 32"
  shows "encoded_parent_read (rust_encoded_assembled_words (encoded_tree_prefixes child root prefix)) x y =
    faq_tree_cell pop child 5 root (int x) (int y)"
proof -
  let ?slot = "y div 8 * 4 + x div 8"
  let ?s = "rust_encoded_tile_slot (?slot div 4) (?slot mod 4)"
  let ?i = "y mod 8 * 8 + x mod 8"
  have mx: "x \<in> set [0..<32]" and my: "y \<in> set [0..<32]" using x y by simp_all
  note at_x = bspec[OF encoded_tree_coordinates[unfolded list_all_iff] mx]
  note at_xy = bspec[OF at_x my]
  have bounds: "?s < 16" "?s div 4 < 4" "?s mod 4 < 4" "?i mod 8 < 8" "?i div 8 < 8"
    and routes: "?s div 4 = encoded_quadrant 16 x y"
      "?s mod 4 = encoded_quadrant 8 (encoded_local 16 x) (encoded_local 16 y)"
      "?i mod 8 = encoded_local 8 (encoded_local 16 x)"
      "?i div 8 = encoded_local 8 (encoded_local 16 y)"
    using at_xy[unfolded Let_def] by blast+
  have get: "encoded_tree_prefixes child root prefix ! ?s =
      prefix (child (child root (?s div 4)) (?s mod 4))"
    using bounds(1) by (simp add: encoded_tree_prefixes_def)
  have p: "bit (prefix (child (child root (?s div 4)) (?s mod 4))) (encoded_morton (?i mod 8) (?i div 8)) =
      faq_tree_cell pop child 3 (child (child root (?s div 4)) (?s mod 4)) (int (?i mod 8)) (int (?i div 8))"
    by (rule local_prefix[OF bounds(2-5)])
  have step16: "int 16 = (2::int)^4" and step8: "int 8 = (2::int)^3" by simp_all
  have five: "Suc 4 = 5" and four: "Suc 3 = 4" by simp_all
  show ?thesis
    apply (subst rust_encoded_prefix_parent_read[OF x y])
    apply (subst get)
    apply (subst p)
    by (simp only: routes encoded_tree_step[OF step16, unfolded five]
      encoded_tree_step[OF step8, unfolded four])
qed

lemma encoded_all_tile_bits:
  "list_all (\<lambda>s::nat. list_all (\<lambda>i::nat.
    let x = s mod 4 * 8 + i mod 8; y = s div 4 * 8 + i div 8 in
    x < 32 \<and> y < 32 \<and> y div 8 * 4 + x div 8 = s \<and> y mod 8 * 8 + x mod 8 = i)
    [0..<64]) [0..<16]"
  by eval

lemma encoded_parent_extensional:
  fixes a b :: "64 word list"
  assumes len: "length a = 16" "length b = 16"
    and same: "\<And>x y. x < 32 \<Longrightarrow> y < 32 \<Longrightarrow> encoded_parent_read a x y = encoded_parent_read b x y"
  shows "a = b"
proof (rule nth_equalityI)
  show "length a = length b" using len by simp
  fix s assume "s < length a"
  then have s: "s < 16" using len by simp
  show "a ! s = b ! s"
  proof (rule bit_word_eqI)
    fix i assume "i < LENGTH(64)"
    then have i: "i < 64" by simp
    let ?x = "s mod 4 * 8 + i mod 8"
    let ?y = "s div 4 * 8 + i div 8"
    have xy: "?x < 32" "?y < 32" and addr: "?y div 8 * 4 + ?x div 8 = s" "?y mod 8 * 8 + ?x mod 8 = i"
      using encoded_all_tile_bits s i by (auto simp: list_all_iff Let_def)
    show "bit (a ! s) i = bit (b ! s) i"
      using same[OF xy] by (simp only: encoded_parent_read_def addr)
  qed
qed

theorem rust_encoded_tree_authentication_iff:
  fixes prefix :: "nat \<Rightarrow> 64 word"
  assumes local_prefix: "\<And>q k u v. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> u < 8 \<Longrightarrow> v < 8 \<Longrightarrow>
    bit (prefix (child (child root q) k)) (encoded_morton u v) =
    faq_tree_cell pop child 3 (child (child root q) k) (int u) (int v)"
    and inlet: "inlet < 16"
  shows "rust_source_authenticate (rust_encoded_assembled_words (encoded_tree_prefixes child root prefix)) = Some (of_nat inlet)
    \<longleftrightarrow> (\<forall>x<32. \<forall>y<32. faq_tree_cell pop child 5 root (int x) (int y) =
      ((int x,int y) \<in> set (rust_source_cells (of_nat inlet))))"
proof -
  let ?a = "rust_encoded_assembled_words (encoded_tree_prefixes child root prefix)"
  let ?b = "rust_source_expected (of_nat inlet)"
  have admit: "rust_source_authenticate ?b = Some (of_nat inlet)"
    using rust_source_all_sixteen_patches_admitted inlet by (simp add: list_all_iff)
  have len: "length ?a = 16" "length ?b = 16"
    by (simp_all add: rust_encoded_assembled_words_def rust_source_expected_def rust_source_pack_def)
  show ?thesis
  proof (rule iffI)
    assume accepted: "rust_source_authenticate ?a = Some (of_nat inlet)"
    show "\<forall>x<32. \<forall>y<32. faq_tree_cell pop child 5 root (int x) (int y) =
      ((int x,int y) \<in> set (rust_source_cells (of_nat inlet)))"
    proof (intro allI impI)
      fix x y :: nat
      assume x: "x < 32" and y: "y < 32"
      show "faq_tree_cell pop child 5 root (int x) (int y) =
        ((int x,int y) \<in> set (rust_source_cells (of_nat inlet)))"
        by (rule trans[OF sym[OF rust_encoded_tree_read[OF local_prefix x y]]
          rust_encoded_authenticated_parent_read[OF accepted inlet x y]])
    qed
  next
    assume cells: "\<forall>x<32. \<forall>y<32. faq_tree_cell pop child 5 root (int x) (int y) =
      ((int x,int y) \<in> set (rust_source_cells (of_nat inlet)))"
    have eq: "?a = ?b"
    proof (rule encoded_parent_extensional[OF len])
      fix x y :: nat
      assume x: "x < 32" and y: "y < 32"
      show "encoded_parent_read ?a x y = encoded_parent_read ?b x y"
        by (rule trans[OF rust_encoded_tree_read[OF local_prefix x y]
          trans[OF cells[rule_format, OF x y]
            sym[OF rust_encoded_authenticated_parent_read[OF admit inlet x y]]]])
    qed
    show "rust_source_authenticate ?a = Some (of_nat inlet)" by (simp only: eq admit)
  qed
qed


text \<open>The returned optimized receipt identifies its own physical source.
The order of the two decoded charts is arbitrary. Exchanging them recomputes
both cumulative observations from the same incoming prior. The source tree
and its complete reversed leaf prefixes must stay valid throughout the read.\<close>

lemma encoded_selected_input:
  assumes "rust_shortcut_fallback
    (rust_shortcut_source_receipt True words prior first second) None =
    Some ((inlet,rest),True)"
  shows "rust_source_authenticate words = Some inlet"
  using assms by (cases "rust_source_authenticate words")
    (auto simp: rust_shortcut_fallback_def rust_shortcut_source_receipt_def Let_def)

theorem rust_encoded_tree_sector_receipt_iff:
  fixes prefix :: "nat \<Rightarrow> 64 word" and f g seam :: "8 word list" and prior :: nat
  assumes local_prefix: "\<And>q k u v. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> u < 8 \<Longrightarrow> v < 8 \<Longrightarrow>
    bit (prefix (child (child root q) k)) (encoded_morton u v) =
    faq_tree_cell pop child 3 (child (child root q) k) (int u) (int v)"
    and inlet: "inlet < 16" and ab: "a < 12" "b < 12"
  defines "words \<equiv> rust_encoded_assembled_words (encoded_tree_prefixes child root prefix)"
    and "f \<equiv> map (\<lambda>i. of_nat (encoded_channel a i)) [0..<4]"
    and "g \<equiv> map (\<lambda>i. of_nat (encoded_channel b i)) [0..<4]"
    and "values \<equiv> rust_shortcut_selected_frames prior inlet f g"
    and "masks \<equiv> rust_shortcut_masks_frames prior f g"
  defines "payload \<equiv> ((of_nat inlet :: 8 word), values, masks,
      rust_two_value_first_hit (fst values) (snd values),
      Some [of_nat a, of_nat b, of_nat ((a+b) mod 12)] :: 8 word list option)"
    and "selected \<equiv> (case rust_encoded_sector_admission words seam prior (encoded_frame_at a) (encoded_frame_at b) of
      None \<Rightarrow> None | Some _ \<Rightarrow> rust_shortcut_fallback
      (rust_shortcut_source_receipt True words prior (encoded_frame_at a) (encoded_frame_at b)) None)"
  shows "rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = Some (payload,True)
    \<longleftrightarrow> enabled \<and> sector \<and> 20000 \<le> limit \<and> level = 5 \<and> \<not> before \<and>
      epoch' = epoch \<and> \<not> after \<and> seam = [0,1,2,3] \<and> 1 \<le> prior \<and> prior < 8 \<and>
      (\<forall>x<32. \<forall>y<32. faq_tree_cell pop child 5 root (int x) (int y) =
        ((int x,int y) \<in> set (rust_source_cells (of_nat inlet))))"
proof -
  have auth: "rust_source_authenticate words = Some (of_nat inlet) \<longleftrightarrow>
    (\<forall>x<32. \<forall>y<32. faq_tree_cell pop child 5 root (int x) (int y) =
      ((int x,int y) \<in> set (rust_source_cells (of_nat inlet))))"
    unfolding words_def by (rule rust_encoded_tree_authentication_iff[OF local_prefix inlet])
  show ?thesis
  proof (rule iffI)
    assume ok: "rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = Some (payload,True)"
    note guards = rust_encoded_dispatch_success_guards[OF ok]
    have pick: "selected = Some (payload,True)" using guards by blast
    obtain mask where admit: "rust_encoded_sector_admission words seam prior
        (encoded_frame_at a) (encoded_frame_at b) = Some mask"
      using pick by (auto simp: selected_def split: option.splits)
    have legal: "seam = [0,1,2,3]" "1 \<le> prior" "prior < 8"
      using admit by (auto simp: rust_encoded_sector_admission_def split: if_splits)
    have source: "rust_source_authenticate words = Some (of_nat inlet)"
      by (rule encoded_selected_input[OF pick[unfolded selected_def payload_def admit option.simps]])
    show "enabled \<and> sector \<and> 20000 \<le> limit \<and> level = 5 \<and> \<not> before \<and>
      epoch' = epoch \<and> \<not> after \<and> seam = [0,1,2,3] \<and> 1 \<le> prior \<and> prior < 8 \<and>
      (\<forall>x<32. \<forall>y<32. faq_tree_cell pop child 5 root (int x) (int y) =
        ((int x,int y) \<in> set (rust_source_cells (of_nat inlet))))"
      using guards legal auth source by blast
  next
    assume valid: "enabled \<and> sector \<and> 20000 \<le> limit \<and> level = 5 \<and> \<not> before \<and>
      epoch' = epoch \<and> \<not> after \<and> seam = [0,1,2,3] \<and> 1 \<le> prior \<and> prior < 8 \<and>
      (\<forall>x<32. \<forall>y<32. faq_tree_cell pop child 5 root (int x) (int y) =
        ((int x,int y) \<in> set (rust_source_cells (of_nat inlet))))"
    have source: "rust_source_authenticate words = Some (of_nat inlet)" using valid auth by blast
    have seam: "\<not> rust_encoded_seam_refuses seam" using valid by (simp add: rust_encoded_seam_refuses_def)
    show "rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = Some (payload,True)"
      unfolding selected_def payload_def values_def masks_def f_def g_def
      by (rule rust_encoded_dispatch_sector_source_receipt(1)[OF _ _ _ _ _ _ _ source inlet seam _ _ ab])
         (use valid in blast)+
  qed
qed

end
