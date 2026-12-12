theory Rust_Encoded_Dispatch
  imports Rust_Encoded_Shortcut_Receipt
begin

text \<open>The imported caller reads sixteen physical tile words before the
selected observation. Its epoch and cancellation guards govern publication;
the packed reader starts from the reversed complete physical Morton prefix.
Correct prefix retrieval and the selected implementation remain separate obligations. The model does not claim that a reflected
physical seam is admitted or that an arbitrary encoded chart is a Life symmetry.\<close>

definition swap_source :: "nat \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> nat" where
  "swap_source n m i = (if bit m i then n+i else if n \<le> i \<and> bit m (i-n) then i-n else i)"

definition valid_swap :: "nat \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> bool" where
  "valid_swap n m i = (i < 64 \<and> (bit m i \<longrightarrow> n+i < 64 \<and> (i < n \<or> \<not> bit m (i-n))))"

lemma encoded_swap_at:
  assumes "valid_swap n m i"
  shows "bit (rust_encoded_swap w n m) i = bit w (swap_source n m i)"
  using assms by (auto simp: valid_swap_def rust_encoded_swap_def swap_source_def Let_def
    bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff possible_bit_word split: if_splits)

definition encoded_morton :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "encoded_morton x y = x mod 2 + 2*(y mod 2) + 4*(x div 2 mod 2) + 8*(y div 2 mod 2)
    + 16*(x div 4) + 32*(y div 4)"

lemma encoded_routes:
  "list_all (\<lambda>i. let j = swap_source 4 0x00f000f000f000f0 i;
                      k = swap_source 8 0x0000ff000000ff00 j
    in valid_swap 4 0x00f000f000f000f0 i \<and> valid_swap 8 0x0000ff000000ff00 j \<and>
       valid_swap 2 0x0c0c0c0c0c0c0c0c k \<and>
       swap_source 2 0x0c0c0c0c0c0c0c0c k = encoded_morton (i mod 8) (i div 8)) [0..<64]"
  by eval

theorem rust_encoded_unpack_physical:
  assumes "i < 64"
  shows "bit (rust_encoded_unpack reversed_prefix) i =
    bit reversed_prefix (encoded_morton (i mod 8) (i div 8))"
proof -
  note route = encoded_routes[unfolded list_all_iff Let_def, THEN bspec, of i]
  have index: "i \<in> set [0..<64]" using assms by simp
  from route[OF index] show ?thesis
    by (elim conjE; simp only: rust_encoded_unpack_def encoded_swap_at)
qed

lemma rust_encoded_tile_layout:
  "concat (map (\<lambda>q. map (rust_encoded_tile_slot q) [0..<4]) [0..<4]) =
    [0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15]"
  by eval

lemma rust_encoded_tile_layout_bijective:
  "distinct (concat (map (\<lambda>q. map (rust_encoded_tile_slot q) [0..<4]) [0..<4])) \<and>
   set (concat (map (\<lambda>q. map (rust_encoded_tile_slot q) [0..<4]) [0..<4])) = {0..<16}"
  by eval

lemma rust_encoded_dispatch_success_guards:
  assumes "rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = Some result"
  shows "enabled \<and> sector \<and> 20000 \<le> limit \<and> level = 5 \<and> \<not> before \<and>
    epoch' = epoch \<and> \<not> after \<and> selected = Some result"
  using assms by (auto simp: rust_encoded_dispatch_def split: option.splits if_splits)

lemma rust_encoded_dispatch_refuses_stale_or_cancelled:
  "epoch' \<noteq> epoch \<or> after \<or> before \<Longrightarrow>
   rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = None"
  by (auto simp: rust_encoded_dispatch_def split: option.splits if_splits)

lemma rust_encoded_dispatch_refuses_unavailable_or_small_source:
  "\<not> enabled \<or> \<not> sector \<or> limit < 20000 \<or> level \<noteq> 5 \<Longrightarrow>
   rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = None"
  by (auto simp: rust_encoded_dispatch_def split: option.splits if_splits)

lemma rust_encoded_dispatch_preserves_selected:
  assumes "enabled" "sector" "20000 \<le> limit" "level = 5" "\<not> before" "epoch' = epoch" "\<not> after"
  shows "rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = selected"
  using assms by (cases selected) (simp_all add: rust_encoded_dispatch_def)

theorem rust_encoded_dispatch_physical_ordered_source:
  fixes words :: "64 word list" and seam :: "8 word list"
  assumes accepted: "rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected = Some receipt"
    and source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8"
    and first: "f \<in> set encoded_legal_charts"
    and second: "g \<in> set encoded_legal_charts"
  shows "selected = Some receipt \<and> epoch' = epoch \<and> \<not> before \<and> \<not> after \<and>
    seam = [0,1,2,3] \<and>
    (synchronous_ticks 4 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) q \<longleftrightarrow>
      q \<in> set (encoded_shift_cells 1 (rust_source_cells (of_nat inlet)))) \<and>
    (synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) q \<longleftrightarrow>
      q \<in> set (encoded_shift_cells 2 (rust_source_cells (of_nat inlet)))) \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) f g \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) g f"
  using rust_encoded_dispatch_success_guards[OF accepted]
    rust_encoded_source_physical_endpoints[OF source inlet seam, where q=q]
    rust_encoded_selected_values_exact[OF prior inlet first second]
  by blast

lemma rust_encoded_direct_charts_are_admitted:
  "list_all (\<lambda>f. rust_encoded_direct_chart f \<and> rust_encoded_chart f = None)
    encoded_legal_charts"
  by eval

text \<open>This bounded composition covers the optimized feature on direct
dihedral charts. The source gate checks the shortcut and fallback bodies,
the complete demand guard and the two chart callees. The physical parent
words remain an input to this theorem; the packed-prefix extraction has its
own separate obligation. Encoded twelve-sector frames and the scalar
fallback are not covered by this direct-chart result.\<close>

theorem rust_encoded_dispatch_direct_source_receipt:
  fixes words :: "64 word list" and seam :: "8 word list"
  assumes enabled: "enabled" and sector: "sector" and limit: "20000 \<le> limit"
    and level: "level = 5" and before: "\<not> before" and epoch: "epoch' = epoch" and after: "\<not> after"
    and source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8"
    and first: "f \<in> set encoded_legal_charts" and second: "g \<in> set encoded_legal_charts"
  defines "values \<equiv> rust_shortcut_selected_frames prior inlet f g"
    and "masks \<equiv> rust_shortcut_masks_frames prior f g"
  shows "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_bounded_admission words seam prior f g of None \<Rightarrow> None
       | Some _ \<Rightarrow> rust_shortcut_fallback (rust_shortcut_source_receipt True words prior f g) None) =
    Some ((of_nat inlet, values, masks, rust_two_value_first_hit (fst values) (snd values), None), True)"
    and "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some values"
    and "bit (fst masks) inlet \<longleftrightarrow> fst values = 0"
    and "bit (snd masks) inlet \<longleftrightarrow> fst values = 0 \<and> snd values = 0"
proof -
  have charts: "rust_encoded_direct_chart f" "rust_encoded_direct_chart g"
    "rust_encoded_chart f = None" "rust_encoded_chart g = None"
    using rust_encoded_direct_charts_are_admitted first second by (auto simp: list_all_iff)
  have seam_eq: "seam = [0,1,2,3]" using seam by (simp add: rust_encoded_seam_refuses_def)
  have byte_bound: "inlet < 256" using inlet by arith
  have bound: "unat (of_nat inlet :: 8 word) = inlet" using byte_bound by (simp add: unat_of_nat)
  show "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_bounded_admission words seam prior f g of None \<Rightarrow> None
       | Some _ \<Rightarrow> rust_shortcut_fallback (rust_shortcut_source_receipt True words prior f g) None) =
    Some ((of_nat inlet, values, masks, rust_two_value_first_hit (fst values) (snd values), None), True)"
    using enabled sector limit level before epoch after source prior charts seam_eq bound
    by (simp add: rust_encoded_dispatch_def rust_encoded_bounded_admission_def
        rust_shortcut_fallback_def rust_shortcut_source_receipt_def rust_shortcut_powers_def
        rust_two_value_first_hit_def values_def masks_def Let_def)
  show "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some values"
    using rust_shortcut_selected_matches_ordered_caller(1)[OF prior inlet first second]
    by (simp add: values_def)
  show "bit (fst masks) inlet \<longleftrightarrow> fst values = 0"
    using rust_shortcut_selected_mask_bits(1)[OF prior inlet first second] by (simp add: values_def masks_def)
  show "bit (snd masks) inlet \<longleftrightarrow> fst values = 0 \<and> snd values = 0"
    using rust_shortcut_selected_mask_bits(2)[OF prior inlet first second] by (simp add: values_def masks_def)
qed

end
