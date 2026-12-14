theory Rust_Encoded_Direct_Ambient
  imports Rust_Encoded_Ambient
begin

text \<open>The direct-chart branch includes all eight chart permutations,
including reflected labels. They reindex the admitted four separated glider
channels; they do not assert that Life physically reflects a seam. The actual
source guard rejects every nonidentity physical seam. Both chart orders below
are separate forward-time calls from the same prior.\<close>

lemma rust_direct_ambient_rejects_nonidentity_seam:
  assumes "seam \<noteq> [0,1,2,3]"
  shows "rust_encoded_bounded_admission words seam prior f g = None"
  using assms by (simp add: rust_encoded_bounded_admission_def)

lemma rust_direct_ambient_rejects_zero_or_out_of_range_prior:
  assumes "prior = 0 \<or> prior \<ge> 8"
  shows "rust_encoded_bounded_admission words seam prior f g = None"
  using assms by (elim disjE; simp add: rust_encoded_bounded_admission_def)

lemma rust_direct_reflected_chart_is_admitted:
  "([0,3,2,1] :: 8 word list) \<in> set encoded_legal_charts \<and>
    rust_encoded_direct_chart [0,3,2,1] \<and> rust_encoded_chart [0,3,2,1] = None"
  by eval

lemma rust_direct_reflected_physical_seam_is_rejected:
  "rust_encoded_bounded_admission words [0,3,2,1] prior f g = None"
  by (simp add: rust_encoded_bounded_admission_def)

theorem rust_encoded_direct_ambient_two_dispatches:
  fixes prefix :: "nat \<Rightarrow> 64 word" and seam :: "8 word list"
    and world :: "int \<times> int \<Rightarrow> bool" and prior :: nat
    and f g :: "8 word list"
  assumes local_prefix: "\<And>q k u v. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> u < 8 \<Longrightarrow> v < 8 \<Longrightarrow>
      bit (prefix (child (child root q) k)) (encoded_morton u v) =
      faq_tree_cell pop child 3 (child (child root q) k) (int u) (int v)"
    and tree: "\<And>x y. x < 32 \<Longrightarrow> y < 32 \<Longrightarrow>
      faq_tree_cell pop child 5 root (int x) (int y) =
        ((int x,int y) \<in> set (rust_source_cells (of_nat inlet)))"
    and ambient: "\<And>x y. x < 32 \<Longrightarrow> y < 32 \<Longrightarrow>
      world (int x,int y) = faq_tree_cell pop child 5 root (int x) (int y)"
    and inlet: "inlet < 16"
    and first: "f \<in> set encoded_legal_charts"
    and second: "g \<in> set encoded_legal_charts"
    and prior: "1 \<le> prior" "prior < 8" and seam: "seam = [0,1,2,3]"
    and enabled: "enabled" and sector: "sector" and limit: "20000 \<le> limit"
    and level: "level = 5" and before: "\<not> before" and epoch: "epoch' = epoch" and after: "\<not> after"
    and index: "i < 4"
  defines "words \<equiv> rust_encoded_assembled_words (encoded_tree_prefixes child root prefix)"
    and "forward_values \<equiv> rust_shortcut_selected_frames prior inlet f g"
    and "reverse_values \<equiv> rust_shortcut_selected_frames prior inlet g f"
    and "forward_masks \<equiv> rust_shortcut_masks_frames prior f g"
    and "reverse_masks \<equiv> rust_shortcut_masks_frames prior g f"
  shows
    "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_bounded_admission words seam prior f g of
        None \<Rightarrow> None | Some _ \<Rightarrow> rust_shortcut_fallback
          (rust_shortcut_source_receipt True words prior f g) None) =
      Some ((of_nat inlet, forward_values, forward_masks,
        rust_two_value_first_hit (fst forward_values) (snd forward_values),
        None), True)"
    and "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_bounded_admission words seam prior g f of
        None \<Rightarrow> None | Some _ \<Rightarrow> rust_shortcut_fallback
          (rust_shortcut_source_receipt True words prior g f) None) =
      Some ((of_nat inlet, reverse_values, reverse_masks,
        rust_two_value_first_hit (fst reverse_values) (snd reverse_values),
        None), True)"
    and "\<exists>mid last reverse_mid reverse_last.
      rust_apply_interval (of_nat inlet) (of_nat prior) f [1,-1,0,0] 8 = Some (mid, fst forward_values) \<and>
      rust_apply_interval mid (fst forward_values) g [1,-1,0,0] 8 = Some (last, snd forward_values) \<and>
      rust_apply_interval (of_nat inlet) (of_nat prior) g [1,-1,0,0] 8 = Some (reverse_mid, fst reverse_values) \<and>
      rust_apply_interval reverse_mid (fst reverse_values) f [1,-1,0,0] 8 = Some (reverse_last, snd reverse_values) \<and>
      (bit mid i \<longleftrightarrow> synchronous_ticks 4 world (encoded_marker f i 1)) \<and>
      (bit last i \<longleftrightarrow> synchronous_ticks 8 world (encoded_marker (encoded_frame_compose f g) i 2)) \<and>
      (bit reverse_mid i \<longleftrightarrow> synchronous_ticks 4 world (encoded_marker g i 1)) \<and>
      (bit reverse_last i \<longleftrightarrow> synchronous_ticks 8 world (encoded_marker (encoded_frame_compose g f) i 2)) \<and>
      (bit (fst forward_masks) inlet \<longleftrightarrow> fst forward_values = 0) \<and>
      (bit (snd forward_masks) inlet \<longleftrightarrow> fst forward_values = 0 \<and> snd forward_values = 0) \<and>
      (bit (fst reverse_masks) inlet \<longleftrightarrow> fst reverse_values = 0) \<and>
      (bit (snd reverse_masks) inlet \<longleftrightarrow> fst reverse_values = 0 \<and> snd reverse_values = 0)"
proof -
  have source: "rust_source_authenticate words = Some (of_nat inlet)"
    unfolding words_def
    using rust_encoded_tree_authentication_iff[OF local_prefix inlet] tree by blast
  have seam_ok: "\<not> rust_encoded_seam_refuses seam"
    using seam by (simp add: rust_encoded_seam_refuses_def)
  have charts: "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
    using first second by blast+
  have agree: "world q = (q \<in> set (rust_source_cells (of_nat inlet)))"
    if "0 \<le> fst q" "fst q < 32" "0 \<le> snd q" "snd q < 32" for q
  proof -
    obtain x y where q: "q = (x,y)" by (cases q) auto
    have bounds: "0 \<le> x" "x < 32" "0 \<le> y" "y < 32"
      using that by (simp_all add: q)
    have nx: "nat x < 32" and ny: "nat y < 32" using bounds by auto
    have actual: "world (int (nat x), int (nat y)) =
        faq_tree_cell pop child 5 root (int (nat x)) (int (nat y))"
      by (rule ambient[OF nx ny])
    have ideal: "faq_tree_cell pop child 5 root (int (nat x)) (int (nat y)) =
        ((int (nat x), int (nat y)) \<in> set (rust_source_cells (of_nat inlet)))"
      by (rule tree[OF nx ny])
    show ?thesis using actual ideal bounds by (simp add: q)
  qed
  show forward_dispatch: "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_bounded_admission words seam prior f g of
        None \<Rightarrow> None | Some _ \<Rightarrow> rust_shortcut_fallback
          (rust_shortcut_source_receipt True words prior f g) None) =
      Some ((of_nat inlet, forward_values, forward_masks,
        rust_two_value_first_hit (fst forward_values) (snd forward_values),
        None), True)"
    using rust_encoded_dispatch_direct_source_receipt(1)[OF enabled sector limit level before epoch after source inlet seam_ok prior first second]
    by (simp add: forward_values_def forward_masks_def)
  show reverse_dispatch: "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_bounded_admission words seam prior g f of
        None \<Rightarrow> None | Some _ \<Rightarrow> rust_shortcut_fallback
          (rust_shortcut_source_receipt True words prior g f) None) =
      Some ((of_nat inlet, reverse_values, reverse_masks,
        rust_two_value_first_hit (fst reverse_values) (snd reverse_values),
        None), True)"
    using rust_encoded_dispatch_direct_source_receipt(1)[OF enabled sector limit level before epoch after source inlet seam_ok prior second first]
    by (simp add: reverse_values_def reverse_masks_def)
  obtain mid first_residue last final_residue reverse_mid reverse_first reverse_last reverse_final where physical:
    "rust_apply_interval (of_nat inlet) (of_nat prior) f [1,-1,0,0] 8 = Some (mid, first_residue)"
    "rust_apply_interval mid first_residue g [1,-1,0,0] 8 = Some (last, final_residue)"
    "rust_apply_interval (of_nat inlet) (of_nat prior) g [1,-1,0,0] 8 = Some (reverse_mid, reverse_first)"
    "rust_apply_interval reverse_mid reverse_first f [1,-1,0,0] 8 = Some (reverse_last, reverse_final)"
    "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some (first_residue,final_residue)"
    "rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 = Some (reverse_first,reverse_final)"
    "bit mid i \<longleftrightarrow> synchronous_ticks 4 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker f i 1)"
    "bit last i \<longleftrightarrow> synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker (encoded_frame_compose f g) i 2)"
    "bit reverse_mid i \<longleftrightarrow> synchronous_ticks 4 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker g i 1)"
    "bit reverse_last i \<longleftrightarrow> synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker (encoded_frame_compose g f) i 2)"
    using rust_encoded_physical_both_order_first_hit[OF source inlet seam_ok prior charts index] by blast
  have residues: "forward_values = (first_residue,final_residue)" "reverse_values = (reverse_first,reverse_final)"
    using rust_shortcut_selected_matches_ordered_caller[OF prior inlet charts] physical(5,6)
    by (auto simp: forward_values_def reverse_values_def)
  have local_f4: "synchronous_ticks 4 world (encoded_marker f i 1) = synchronous_ticks 4 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker f i 1)"
    by (rule encoded_ambient_center_locality(1)[OF encoded_ambient_marker_bounds(1-4)[OF charts index] agree])
  have local_f8: "synchronous_ticks 8 world (encoded_marker (encoded_frame_compose f g) i 2) = synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker (encoded_frame_compose f g) i 2)"
    by (rule encoded_ambient_center_locality(2)[OF encoded_ambient_marker_bounds(5-8)[OF charts index] agree])
  have local_r4: "synchronous_ticks 4 world (encoded_marker g i 1) = synchronous_ticks 4 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker g i 1)"
    by (rule encoded_ambient_center_locality(1)[OF encoded_ambient_marker_bounds(1-4)[OF charts(2,1) index] agree])
  have local_r8: "synchronous_ticks 8 world (encoded_marker (encoded_frame_compose g f) i 2) = synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker (encoded_frame_compose g f) i 2)"
    by (rule encoded_ambient_center_locality(2)[OF encoded_ambient_marker_bounds(5-8)[OF charts(2,1) index] agree])
  show "\<exists>mid last reverse_mid reverse_last.
      rust_apply_interval (of_nat inlet) (of_nat prior) f [1,-1,0,0] 8 = Some (mid, fst forward_values) \<and>
      rust_apply_interval mid (fst forward_values) g [1,-1,0,0] 8 = Some (last, snd forward_values) \<and>
      rust_apply_interval (of_nat inlet) (of_nat prior) g [1,-1,0,0] 8 = Some (reverse_mid, fst reverse_values) \<and>
      rust_apply_interval reverse_mid (fst reverse_values) f [1,-1,0,0] 8 = Some (reverse_last, snd reverse_values) \<and>
      (bit mid i \<longleftrightarrow> synchronous_ticks 4 world (encoded_marker f i 1)) \<and>
      (bit last i \<longleftrightarrow> synchronous_ticks 8 world (encoded_marker (encoded_frame_compose f g) i 2)) \<and>
      (bit reverse_mid i \<longleftrightarrow> synchronous_ticks 4 world (encoded_marker g i 1)) \<and>
      (bit reverse_last i \<longleftrightarrow> synchronous_ticks 8 world (encoded_marker (encoded_frame_compose g f) i 2)) \<and>
      (bit (fst forward_masks) inlet \<longleftrightarrow> fst forward_values = 0) \<and>
      (bit (snd forward_masks) inlet \<longleftrightarrow> fst forward_values = 0 \<and> snd forward_values = 0) \<and>
      (bit (fst reverse_masks) inlet \<longleftrightarrow> fst reverse_values = 0) \<and>
      (bit (snd reverse_masks) inlet \<longleftrightarrow> fst reverse_values = 0 \<and> snd reverse_values = 0)"
    using physical residues local_f4 local_f8 local_r4 local_r8
      rust_shortcut_selected_mask_bits[OF prior inlet charts]
      rust_shortcut_selected_mask_bits[OF prior inlet charts(2,1)]
    by (auto simp: forward_masks_def reverse_masks_def forward_values_def reverse_values_def)
qed


end
