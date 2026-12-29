theory Rust_Encoded_Dispatch
  imports Rust_Encoded_Shortcut_Receipt Coordinate_Layout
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
  "encoded_morton x y = layout_morton_extended x y"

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

text \<open>The following sector result uses the exact twelve-frame decoder and
keeps the physical seam identity. The two orders are separate forward-time
queries. The scalar statement covers the same fixed modulus-eight difference
covector; it does not claim unrestricted scalar demands or physical symmetry.\<close>

lemma encoded_sector_decoded_charts_legal:
  "list_all (\<lambda>p. map (\<lambda>i. of_nat (encoded_channel p i)) [0..<4]
    \<in> set encoded_legal_charts) [0..<12]"
  by eval

theorem rust_encoded_dispatch_sector_source_receipt:
  fixes words :: "64 word list" and seam :: "8 word list"
    and f g :: "8 word list"
  assumes enabled: "enabled" and sector: "sector" and limit: "20000 \<le> limit"
    and level: "level = 5" and before: "\<not> before" and epoch: "epoch' = epoch" and after: "\<not> after"
    and source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8" and ab: "a < 12" "b < 12"
  defines "f \<equiv> map (\<lambda>i. of_nat (encoded_channel a i)) [0..<4]"
    and "g \<equiv> map (\<lambda>i. of_nat (encoded_channel b i)) [0..<4]"
    and "values \<equiv> rust_shortcut_selected_frames prior inlet f g"
    and "masks \<equiv> rust_shortcut_masks_frames prior f g"
  shows "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_sector_admission words seam prior (encoded_frame_at a) (encoded_frame_at b) of None \<Rightarrow> None
       | Some _ \<Rightarrow> rust_shortcut_fallback (rust_shortcut_source_receipt True words prior (encoded_frame_at a) (encoded_frame_at b)) None) =
    Some ((of_nat inlet, values, masks, rust_two_value_first_hit (fst values) (snd values),
       Some [of_nat a, of_nat b, of_nat ((a+b) mod 12)]), True)"
    and "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some values"
    and "rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) g f"
    and "bit (fst masks) inlet \<longleftrightarrow> fst values = 0"
    and "bit (snd masks) inlet \<longleftrightarrow> fst values = 0 \<and> snd values = 0"
proof -
  have charts: "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
    using encoded_sector_decoded_charts_legal ab by (auto simp: f_def g_def list_all_iff)
  have decode: "rust_encoded_chart (encoded_frame_at a) = Some (of_nat a,f)"
    "rust_encoded_chart (encoded_frame_at b) = Some (of_nat b,g)"
    using rust_shortcut_decoded_power_transport[OF ab] by (simp_all add: f_def g_def)
  have seam_eq: "seam = [0,1,2,3]" using seam by (simp add: rust_encoded_seam_refuses_def)
  have byte_bound: "inlet < 256" using inlet by arith
  have bound: "unat (of_nat inlet :: 8 word) = inlet" using byte_bound by (simp add: unat_of_nat)
  show "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_sector_admission words seam prior (encoded_frame_at a) (encoded_frame_at b) of None \<Rightarrow> None
       | Some _ \<Rightarrow> rust_shortcut_fallback (rust_shortcut_source_receipt True words prior (encoded_frame_at a) (encoded_frame_at b)) None) =
    Some ((of_nat inlet, values, masks, rust_two_value_first_hit (fst values) (snd values),
       Some [of_nat a, of_nat b, of_nat ((a+b) mod 12)]), True)"
    using enabled sector limit level before epoch after source prior decode seam_eq bound
      rust_shortcut_encoded_powers_exact[OF ab]
    by (simp add: rust_encoded_dispatch_def rust_encoded_sector_admission_def
        rust_shortcut_fallback_def rust_shortcut_source_receipt_def rust_two_value_first_hit_def values_def masks_def Let_def)
  show "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some values"
    using rust_shortcut_selected_matches_ordered_caller(1)[OF prior inlet charts] by (simp add: values_def)
  show "rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 =
      rust_sequential_interval_values (of_nat inlet) (of_nat prior) g f"
    using rust_encoded_selected_values_exact(2)[OF prior inlet charts] .
  show "bit (fst masks) inlet \<longleftrightarrow> fst values = 0"
    using rust_shortcut_selected_mask_bits(1)[OF prior inlet charts] by (simp add: values_def masks_def)
  show "bit (snd masks) inlet \<longleftrightarrow> fst values = 0 \<and> snd values = 0"
    using rust_shortcut_selected_mask_bits(2)[OF prior inlet charts] by (simp add: values_def masks_def)
qed


text \<open>For actual successful decoder results, the caller need not assume
that the supplied frames were constructed from cycle powers. The source
admission, physical seam identity, cancellation and epoch guards remain
premises; this statement does not establish the lifetime of the source words.\<close>

theorem rust_encoded_decoded_sector_two_order_dispatch:
  fixes words :: "64 word list" and seam first second :: "8 word list"
    and first_chart second_chart :: "8 word list"
  assumes enabled: "enabled" and sector: "sector" and limit: "20000 \<le> limit"
    and level: "level = 5" and before: "\<not> before" and epoch: "epoch' = epoch" and after: "\<not> after"
    and source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8"
    and first: "rust_encoded_chart first = Some (first_power,first_chart)"
    and second: "rust_encoded_chart second = Some (second_power,second_chart)"
  obtains a b where
    "a < 12" "b < 12" "first = encoded_frame_at a" "second = encoded_frame_at b"
    "first_power = of_nat a" "second_power = of_nat b"
    "first_chart = map (\<lambda>i. of_nat (encoded_channel a i)) [0..<4]"
    "second_chart = map (\<lambda>i. of_nat (encoded_channel b i)) [0..<4]"
    "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_sector_admission words seam prior first second of None \<Rightarrow> None
       | Some _ \<Rightarrow> rust_shortcut_fallback (rust_shortcut_source_receipt True words prior first second) None) =
      Some ((of_nat inlet, rust_shortcut_selected_frames prior inlet first_chart second_chart,
        rust_shortcut_masks_frames prior first_chart second_chart,
        rust_two_value_first_hit (fst (rust_shortcut_selected_frames prior inlet first_chart second_chart))
          (snd (rust_shortcut_selected_frames prior inlet first_chart second_chart)),
        Some [first_power,second_power,of_nat ((a+b) mod 12)]), True)"
    "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_sector_admission words seam prior second first of None \<Rightarrow> None
       | Some _ \<Rightarrow> rust_shortcut_fallback (rust_shortcut_source_receipt True words prior second first) None) =
      Some ((of_nat inlet, rust_shortcut_selected_frames prior inlet second_chart first_chart,
        rust_shortcut_masks_frames prior second_chart first_chart,
        rust_two_value_first_hit (fst (rust_shortcut_selected_frames prior inlet second_chart first_chart))
          (snd (rust_shortcut_selected_frames prior inlet second_chart first_chart)),
        Some [second_power,first_power,of_nat ((b+a) mod 12)]), True)"
    "rust_caller_values (of_nat inlet) (of_nat prior) first_chart second_chart [1,-1,0,0] 8 =
       rust_sequential_interval_values (of_nat inlet) (of_nat prior) first_chart second_chart"
    "rust_caller_values (of_nat inlet) (of_nat prior) second_chart first_chart [1,-1,0,0] 8 =
       rust_sequential_interval_values (of_nat inlet) (of_nat prior) second_chart first_chart"
proof -
  obtain a where a: "a < 12" "first = encoded_frame_at a" "first_power = of_nat a"
    "first_chart = map (\<lambda>i. of_nat (encoded_channel a i)) [0..<4]"
    by (rule rust_encoded_decode_exact_cycle[OF first])
  obtain b where b: "b < 12" "second = encoded_frame_at b" "second_power = of_nat b"
    "second_chart = map (\<lambda>i. of_nat (encoded_channel b i)) [0..<4]"
    by (rule rust_encoded_decode_exact_cycle[OF second])
  have forward: "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_sector_admission words seam prior first second of None \<Rightarrow> None
       | Some _ \<Rightarrow> rust_shortcut_fallback (rust_shortcut_source_receipt True words prior first second) None) =
      Some ((of_nat inlet, rust_shortcut_selected_frames prior inlet first_chart second_chart,
        rust_shortcut_masks_frames prior first_chart second_chart,
        rust_two_value_first_hit (fst (rust_shortcut_selected_frames prior inlet first_chart second_chart))
          (snd (rust_shortcut_selected_frames prior inlet first_chart second_chart)),
        Some [first_power,second_power,of_nat ((a+b) mod 12)]), True)"
    using rust_encoded_dispatch_sector_source_receipt(1)[OF enabled sector limit level before epoch after source inlet seam prior a(1) b(1)] a b by (simp cong: option.case_cong)
  have backward: "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_sector_admission words seam prior second first of None \<Rightarrow> None
       | Some _ \<Rightarrow> rust_shortcut_fallback (rust_shortcut_source_receipt True words prior second first) None) =
      Some ((of_nat inlet, rust_shortcut_selected_frames prior inlet second_chart first_chart,
        rust_shortcut_masks_frames prior second_chart first_chart,
        rust_two_value_first_hit (fst (rust_shortcut_selected_frames prior inlet second_chart first_chart))
          (snd (rust_shortcut_selected_frames prior inlet second_chart first_chart)),
        Some [second_power,first_power,of_nat ((b+a) mod 12)]), True)"
    using rust_encoded_dispatch_sector_source_receipt(1)[OF enabled sector limit level before epoch after source inlet seam prior b(1) a(1)] a b by (simp cong: option.case_cong)
  have legal: "first_chart \<in> set encoded_legal_charts" "second_chart \<in> set encoded_legal_charts"
    using encoded_sector_decoded_charts_legal a b by (auto simp: list_all_iff)
  have ordered: "rust_caller_values (of_nat inlet) (of_nat prior) first_chart second_chart [1,-1,0,0] 8 =
       rust_sequential_interval_values (of_nat inlet) (of_nat prior) first_chart second_chart"
    "rust_caller_values (of_nat inlet) (of_nat prior) second_chart first_chart [1,-1,0,0] 8 =
       rust_sequential_interval_values (of_nat inlet) (of_nat prior) second_chart first_chart"
    by (rule rust_encoded_selected_values_exact[OF prior inlet legal])+
  show thesis by (rule that[OF a(1) b(1) a(2) b(2) a(3) b(3) a(4) b(4) forward backward ordered])
qed

lemma rust_encoded_sector_refuses_mixed:
  assumes "rust_encoded_chart f = Some decoded" "rust_encoded_chart g = None"
  shows "rust_encoded_sector_admission words seam prior f g = None"
  using assms by (simp add: rust_encoded_sector_admission_def)

text \<open>This projection composes the separately source-checked scalar caller, mask fold, first-hit and power fields.\<close>

definition rust_scalar_source_receipt :: "64 word list \<Rightarrow> nat \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> (8 word \<times> (16 word \<times> 16 word) \<times> (16 word \<times> 16 word) \<times> 8 word option \<times> 8 word list option) option" where
  "rust_scalar_source_receipt words prior first second =
    (case rust_source_authenticate words of None \<Rightarrow> None | Some inlet \<Rightarrow>
      (let f = (case rust_encoded_chart first of None \<Rightarrow> first | Some (_,chart) \<Rightarrow> chart);
           g = (case rust_encoded_chart second of None \<Rightarrow> second | Some (_,chart) \<Rightarrow> chart)
       in case (rust_caller_values inlet (of_nat prior) f g [1,-1,0,0] 8,
                rust_mask_fold (of_nat prior) f g [1,-1,0,0] 8) of
          (Some values, Some masks) \<Rightarrow>
            Some (inlet,values,masks,rust_two_value_first_hit (fst values) (snd values),
              rust_shortcut_powers (map_option fst (rust_encoded_chart first)) (map_option fst (rust_encoded_chart second)))
        | _ \<Rightarrow> None))"

lemma rust_encoded_scalar_selected_chronology:
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and prior: "1 \<le> prior" "prior < 8"
    and first: "f \<in> set encoded_legal_charts" and second: "g \<in> set encoded_legal_charts"
    and decode: "rust_encoded_chart first_frame = Some (a,f)" "rust_encoded_chart second_frame = Some (b,g)"
  defines "values \<equiv> rust_shortcut_selected_frames prior inlet f g"
  shows "\<exists>masks. rust_scalar_source_receipt words prior first_frame second_frame =
     Some (of_nat inlet, values, masks, rust_two_value_first_hit (fst values) (snd values), rust_shortcut_powers (Some a) (Some b)) \<and>
     (bit (fst masks) inlet \<longleftrightarrow> fst values = 0) \<and>
     (bit (snd masks) inlet \<longleftrightarrow> fst values = 0 \<and> snd values = 0)"
proof -
  have caller: "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some values"
    using rust_shortcut_selected_matches_ordered_caller(1)[OF prior inlet first second] by (simp add: values_def)
  obtain a' b' where folded: "rust_mask_fold (of_nat prior) f g [1,-1,0,0] 8 = Some (a',b')"
    "bit a' inlet \<longleftrightarrow> fst values = 0"
    "bit b' inlet \<longleftrightarrow> fst values = 0 \<and> snd values = 0"
    using rust_encoded_selected_mask_bits[OF inlet first second, of "of_nat prior"] caller
    by (cases "values") auto
  show ?thesis using source decode caller folded
    by (intro exI[where x="(a',b')"]) (simp add: rust_scalar_source_receipt_def Let_def)
qed

lemma rust_encoded_dispatch_scalar_fallback_selected:
  assumes guards: "enabled" "sector" "20000 \<le> limit" "level = 5" "\<not> before" "epoch' = epoch" "\<not> after"
    and admission: "rust_encoded_sector_admission words seam prior f g = Some inlet"
    and scalar: "rust_scalar_source_receipt words prior f g = Some receipt"
  shows "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
    (case rust_encoded_sector_admission words seam prior f g of None \<Rightarrow> None
     | Some _ \<Rightarrow> rust_shortcut_fallback None (rust_scalar_source_receipt words prior f g)) =
       Some (receipt,False)"
  using guards admission scalar by (simp add: rust_encoded_dispatch_def rust_shortcut_fallback_def)

text \<open>Each scalar mask fold depends on both frames and the incoming prior,
but not on the selected inlet. Thus all sixteen bits can be recovered from
the per-inlet observation laws for the very same fold.\<close>

theorem rust_encoded_complete_masks:
  assumes prior: "1 \<le> prior" "prior < 8"
    and charts: "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
  shows "rust_mask_fold (of_nat prior) f g [1,-1,0,0] 8 =
    Some (rust_shortcut_masks_frames prior f g)"
proof -
  let ?fold = "rust_mask_fold (of_nat prior) f g [1,-1,0,0] 8"
  let ?m = "rust_shortcut_masks_frames prior f g"
  have bits: "\<exists>x y. ?fold = Some (x,y) \<and>
    (bit x i \<longleftrightarrow> bit (fst ?m) i) \<and> (bit y i \<longleftrightarrow> bit (snd ?m) i)" if i: "i < 16" for i
  proof -
    let ?v = "rust_shortcut_selected_frames prior i f g"
    have c: "rust_caller_values (of_nat i) (of_nat prior) f g [1,-1,0,0] 8 =
      Some (fst ?v,snd ?v)"
      using rust_shortcut_selected_matches_ordered_caller(1)[OF prior i charts] by simp
    show ?thesis using rust_encoded_selected_mask_bits[OF i charts c]
      by (simp only: rust_shortcut_selected_mask_bits[OF prior i charts])
  qed
  obtain x y where fold: "?fold = Some (x,y)" using bits[of 0] by auto
  have both: "(bit x i \<longleftrightarrow> bit (fst ?m) i) \<and> (bit y i \<longleftrightarrow> bit (snd ?m) i)"
    if "i < 16" for i using bits[OF that] by (simp add: fold)
  have "x = fst ?m" "y = snd ?m"
    by (rule bit_word_eqI; simp; metis both)+
  then show ?thesis using fold by simp
qed

text \<open>For either frame order, derive the successful scalar receipt from
the admitted source. The Boolean paired with a receipt distinguishes the
two implementations and is deliberately excluded from payload equality.\<close>

theorem rust_encoded_scalar_fallback_complete:
  assumes guards: "enabled" "sector" "20000 \<le> limit" "level = 5" "\<not> before" "epoch' = epoch" "\<not> after"
    and admission: "rust_encoded_sector_admission words seam prior first second = Some (of_nat inlet)"
    and inlet: "inlet < 16"
  defines "f \<equiv> (case rust_encoded_chart first of None \<Rightarrow> first | Some (_,chart) \<Rightarrow> chart)"
    and "g \<equiv> (case rust_encoded_chart second of None \<Rightarrow> second | Some (_,chart) \<Rightarrow> chart)"
  assumes charts: "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
  defines "values \<equiv> rust_shortcut_selected_frames prior inlet f g"
    and "masks \<equiv> rust_shortcut_masks_frames prior f g"
    and "powers \<equiv> rust_shortcut_powers (map_option fst (rust_encoded_chart first)) (map_option fst (rust_encoded_chart second))"
  defines "receipt \<equiv> ((of_nat inlet :: 8 word), values, masks, rust_two_value_first_hit (fst values) (snd values), powers)"
  shows "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_sector_admission words seam prior first second of None \<Rightarrow> None
       | Some _ \<Rightarrow> rust_shortcut_fallback None (rust_scalar_source_receipt words prior first second)) =
      Some (receipt,False)"
    and "rust_shortcut_source_receipt True words prior first second = Some receipt"
    and "rust_sequential_interval_values (of_nat inlet) (of_nat prior) f g = Some values"
proof -
  have source: "rust_source_authenticate words = Some (of_nat inlet)"
    and prior: "1 \<le> prior" "prior < 8"
    using admission by (auto simp: rust_encoded_sector_admission_def split: if_splits)
  have bound: "unat (of_nat inlet :: 8 word) = inlet"
    using inlet by (simp add: unat_of_nat; arith)
  have caller: "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some values"
    using rust_shortcut_selected_matches_ordered_caller(1)[OF prior inlet charts] by (simp add: values_def)
  have scalar: "rust_scalar_source_receipt words prior first second = Some receipt"
    unfolding rust_scalar_source_receipt_def
    by (simp only: source option.simps Let_def f_def[symmetric] g_def[symmetric]
        caller rust_encoded_complete_masks[OF prior charts] prod.case option.case receipt_def masks_def powers_def)
  show "rust_encoded_dispatch enabled sector limit level before epoch epoch' after
      (case rust_encoded_sector_admission words seam prior first second of None \<Rightarrow> None
       | Some _ \<Rightarrow> rust_shortcut_fallback None (rust_scalar_source_receipt words prior first second)) =
      Some (receipt,False)"
    by (rule rust_encoded_dispatch_scalar_fallback_selected[OF guards admission scalar])
  show "rust_shortcut_source_receipt True words prior first second = Some receipt"
    by (simp add: rust_shortcut_source_receipt_def source bound Let_def receipt_def
        values_def masks_def powers_def f_def g_def rust_two_value_first_hit_def)
  show "rust_sequential_interval_values (of_nat inlet) (of_nat prior) f g = Some values"
    using caller rust_encoded_selected_values_exact(1)[OF prior inlet charts] by simp
qed

end
