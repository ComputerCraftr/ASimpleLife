theory Rust_D4_Normalization
  imports Rust_D4_Composition
begin

unbundle bit_operations_syntax

text \<open>The source-interpreted table is compared with a finite subgroup and
least-representative specification. This does not yet import the occurrence
methods or establish epoch, scheduler, or Life action properties.\<close>

definition d4_mask_members :: "nat \<Rightarrow> nat list" where
  "d4_mask_members m = filter (\<lambda>i. (m div (2^i)) mod 2 = 1) [0,1,2,3,4,5,6,7]"

definition d4_mask_is_subgroup :: "nat \<Rightarrow> bool" where
  "d4_mask_is_subgroup m \<longleftrightarrow>
     0 \<in> set (d4_mask_members m) \<and>
     list_all (\<lambda>a. list_all (\<lambda>b.
       (rust_d4_composition_table ! a ! b) \<in> set (d4_mask_members m))
       (d4_mask_members m)) (d4_mask_members m)"

definition d4_mask_has_inverses :: "nat \<Rightarrow> bool" where
  "d4_mask_has_inverses m \<longleftrightarrow>
    list_all (\<lambda>a. list_ex (\<lambda>b.
      rust_d4_composition_table ! a ! b = 0 \<and>
      rust_d4_composition_table ! b ! a = 0)
      (d4_mask_members m)) (d4_mask_members m)"

lemma d4_finite_subgroup_inverses:
  "list_all (\<lambda>m. d4_mask_is_subgroup m \<longrightarrow> d4_mask_has_inverses m) [0..<256]"
  by eval

theorem d4_valid_masks_have_inverses:
  assumes "m < 256" "d4_mask_is_subgroup m"
  shows "d4_mask_has_inverses m"
  using d4_finite_subgroup_inverses assms by (auto simp: list_all_iff)

definition d4_expected_row :: "nat \<Rightarrow> nat list" where
  "d4_expected_row m = (if d4_mask_is_subgroup m then
    map (\<lambda>f. fold min (map (\<lambda>h. rust_d4_composition_table ! f ! h)
      (d4_mask_members m)) 255) [0,1,2,3,4,5,6,7]
    else [255,255,255,255,255,255,255,255])"

lemma rust_d4_all_normalized_rows:
  "list_all (\<lambda>m. rust_d4_normalized_table ! m = d4_expected_row m) [0..<256]"
  by eval

theorem rust_d4_normalized_row_refines:
  assumes "m < 256"
  shows "rust_d4_normalized_table ! m = d4_expected_row m"
  using rust_d4_all_normalized_rows assms by (auto simp: list_all_iff)


lemma d4_fold_min_initial:
  fixes xs :: "nat list" and z :: nat
  shows "fold min xs z \<le> z"
proof (induction xs arbitrary: z)
  case Nil
  then show ?case by simp
next
  case (Cons a xs)
  have "fold min xs (min a z) \<le> min a z" by (rule Cons.IH)
  also have "min a z \<le> z" by simp
  finally show ?case by simp
qed

lemma d4_fold_min_bounded:
  fixes xs :: "nat list" and z x :: nat
  assumes "x \<in> set xs"
  shows "fold min xs z \<le> x"
  using assms
proof (induction xs arbitrary: z)
  case Nil
  then show ?case by simp
next
  case (Cons a xs)
  show ?case
  proof (cases "x = a")
    case True
    have "fold min xs (min a z) \<le> min a z"
      by (rule d4_fold_min_initial)
    then show ?thesis using True by simp
  next
    case False
    then have "x \<in> set xs" using Cons.prems by simp
    then show ?thesis using Cons.IH[of "min a z"] by simp
  qed
qed

lemma d4_fold_min_member_or_initial:
  fixes xs :: "nat list" and z :: nat
  shows "fold min xs z \<in> insert z (set xs)"
  by (induction xs arbitrary: z) (auto simp: min_def)

lemma d4_composition_identity_right:
  assumes "f < 8"
  shows "rust_d4_composition_table ! f ! 0 = f"
proof -
  have "f=0 \<or> f=1 \<or> f=2 \<or> f=3 \<or> f=4 \<or> f=5 \<or> f=6 \<or> f=7"
    using assms by arith
  then show ?thesis by (auto simp: rust_d4_composition_table_def)
qed

theorem rust_d4_malformed_mask_rejected:
  assumes "m < 256" "f < 8" "\<not> d4_mask_is_subgroup m"
  shows "rust_d4_normalized_table ! m ! f = 255"
proof -
  have cases: "f=0 \<or> f=1 \<or> f=2 \<or> f=3 \<or> f=4 \<or> f=5 \<or> f=6 \<or> f=7"
    using assms(2) by arith
  show ?thesis using rust_d4_normalized_row_refines[OF assms(1)] assms(3) cases
    by (auto simp: d4_expected_row_def)
qed

theorem rust_d4_valid_mask_least_representative:
  assumes "m < 256" "f < 8" "d4_mask_is_subgroup m"
  defines "r \<equiv> rust_d4_normalized_table ! m ! f"
  shows "\<exists>h \<in> set (d4_mask_members m). r = rust_d4_composition_table ! f ! h"
    and "\<And>h. h \<in> set (d4_mask_members m) \<Longrightarrow> r \<le> rust_d4_composition_table ! f ! h"
proof -
  let ?members = "d4_mask_members m"
  let ?products = "map (\<lambda>h. rust_d4_composition_table ! f ! h) ?members"
  have frame_cases: "f=0 \<or> f=1 \<or> f=2 \<or> f=3 \<or> f=4 \<or> f=5 \<or> f=6 \<or> f=7"
    using assms(2) by arith
  have repr: "r = fold min ?products 255"
    using rust_d4_normalized_row_refines[OF assms(1)] assms(3) frame_cases
    by (auto simp: d4_expected_row_def r_def)
  have identity: "0 \<in> set ?members"
    using assms(3) by (simp add: d4_mask_is_subgroup_def)
  have product_member: "rust_d4_composition_table ! f ! 0 \<in> set ?products"
    by (simp only: set_map; rule imageI[OF identity])
  have member: "f \<in> set ?products"
    using product_member d4_composition_identity_right[OF assms(2)] by simp
  have bound: "r \<le> f" using d4_fold_min_bounded[OF member, of 255] repr by simp
  have "r \<in> insert 255 (set ?products)"
    using d4_fold_min_member_or_initial[of ?products 255] repr by simp
  then have "r \<in> set ?products" using bound assms(2) by auto
  then show "\<exists>h \<in> set ?members. r = rust_d4_composition_table ! f ! h" by auto
  fix h assume "h \<in> set ?members"
  then have "rust_d4_composition_table ! f ! h \<in> set ?products" by auto
  then show "r \<le> rust_d4_composition_table ! f ! h"
    using d4_fold_min_bounded[of "rust_d4_composition_table ! f ! h" ?products 255] repr by simp
qed


theorem rust_occurrence_new_refines:
  fixes orbit :: "32 word" and frame :: nat
  assumes "frame < 8"
  shows "rust_occurrence_new orbit frame =
    (if orbit = 4294967295 then None
     else Some ((push_bit 3 (ucast orbit)) OR (of_nat frame :: 64 word)))"
  using rust_d4_source_codes_agree(2)[OF assms]
  by (simp add: rust_occurrence_new_def)


theorem rust_occurrence_orbit_accessor:
  fixes raw :: "64 word"
  assumes "unat (drop_bit 3 raw) < 2^32"
  shows "rust_occurrence_orbit raw = Some (ucast (drop_bit 3 raw))"
  using assms by (simp add: rust_occurrence_orbit_def)

theorem rust_occurrence_frame_accessor:
  fixes raw :: "64 word"
  shows "rust_occurrence_frame raw = Some (unat (raw AND 7))"
proof -
  have mask3: "(mask 3 :: 64 word) = 7" by eval
  have word_bound: "raw AND mask 3 < (2^3 :: 64 word)"
    by (rule and_mask_less_size) (simp add: word_size)
  have small: "unat (raw AND 7) < 8"
    using word_bound mask3 by (simp add: word_less_nat_alt)
  show ?thesis
    using rust_d4_source_codes_agree(1)[OF small] small
    by (simp add: rust_occurrence_frame_def)
qed


theorem rust_occurrence_constructor_accessor_roundtrip:
  fixes orbit :: "32 word" and frame :: nat
  assumes orbit: "orbit \<noteq> 4294967295" and frame: "frame < 8"
  obtains raw where
    "rust_occurrence_new orbit frame = Some raw"
    "rust_occurrence_orbit raw = Some orbit"
    "rust_occurrence_frame raw = Some frame"
proof -
  let ?raw = "(push_bit 3 (ucast orbit) OR (of_nat frame :: 64 word))"
  have cases: "frame=0 \<or> frame=1 \<or> frame=2 \<or> frame=3 \<or>
    frame=4 \<or> frame=5 \<or> frame=6 \<or> frame=7" using frame by arith
  have mask3: "(mask 3 :: 64 word) = 7" by eval
  have low: "?raw AND 7 = (of_nat frame :: 64 word)"
  proof -
    have small: "take_bit 3 (of_nat frame :: 64 word) = of_nat frame"
      using cases by auto
    have "?raw AND 7 = take_bit 3 ?raw"
      by (simp add: take_bit_eq_mask mask3)
    also have "... = take_bit 3 (of_nat frame :: 64 word)"
      by (simp add: take_bit_or take_bit_push_bit)
    also have "... = of_nat frame" by (rule small)
    finally show ?thesis .
  qed
  have shift_roundtrip: "drop_bit 3 (push_bit 3 (ucast orbit) :: 64 word) = ucast orbit"
    by (rule bit_eqI) (auto simp: bit_drop_bit_eq bit_push_bit_iff bit_ucast_iff dest: bit_imp_le_length; arith)
  have high: "drop_bit 3 ?raw = (ucast orbit :: 64 word)"
    using cases shift_roundtrip by (auto simp: drop_bit_or)
  have orbit_bound: "unat orbit < 2^32"
  proof -
    have "unat orbit < 2 ^ LENGTH(32)" by (rule unsigned_less)
    then show ?thesis by simp
  qed
  have cast_unat: "unat (ucast orbit :: 64 word) = unat orbit"
    using orbit_bound by (simp add: unsigned_ucast_eq take_bit_eq_mod)
  have cast_back: "(ucast (ucast orbit :: 64 word) :: 32 word) = orbit"
    by (rule bit_eqI) (simp add: bit_ucast_iff)
  have new_fact: "rust_occurrence_new orbit frame = Some ?raw"
    using rust_occurrence_new_refines[OF frame] orbit by simp
  have orb: "rust_occurrence_orbit ?raw = Some orbit"
    using rust_occurrence_orbit_accessor[of ?raw] high cast_unat orbit_bound cast_back by simp
  have frm: "rust_occurrence_frame ?raw = Some frame"
    using rust_occurrence_frame_accessor[of ?raw] low frame by (simp add: unat_of_nat)
  show thesis using that[OF new_fact orb frm] .
qed


lemma d4_identity_and_full_masks:
  "d4_mask_is_subgroup 1" "d4_mask_is_subgroup 255"
  by eval+

lemma d4_identity_and_full_rows:
  "rust_d4_normalized_table ! 1 = [0,1,2,3,4,5,6,7]"
  "rust_d4_normalized_table ! 255 = [0,0,0,0,0,0,0,0]"
  by eval+

lemma rust_d4_valid_rep_bounded:
  assumes "m < 256" "f < 8" "d4_mask_is_subgroup m"
  shows "rust_d4_normalized_table ! m ! f < 8"
proof -
  have identity: "0 \<in> set (d4_mask_members m)"
    using assms(3) by (simp add: d4_mask_is_subgroup_def)
  have "rust_d4_normalized_table ! m ! f \<le> rust_d4_composition_table ! f ! 0"
    using rust_d4_valid_mask_least_representative(2)[OF assms, of 0] identity by simp
  also have "... = f" using d4_composition_identity_right[OF assms(2)] .
  finally show ?thesis using assms(2) by simp
qed

theorem rust_occurrence_normalized_malformed:
  fixes orbit :: "32 word" and frame mask :: nat
  assumes orbit: "orbit \<noteq> 4294967295" and frame: "frame < 8"
    and mask: "mask < 256" and invalid: "\<not> d4_mask_is_subgroup mask"
  obtains raw where "rust_occurrence_new orbit frame = Some raw"
    "rust_occurrence_normalized raw mask = None"
proof -
  obtain raw where new_fact: "rust_occurrence_new orbit frame = Some raw"
    and orb: "rust_occurrence_orbit raw = Some orbit"
    and frm: "rust_occurrence_frame raw = Some frame"
    using rust_occurrence_constructor_accessor_roundtrip[OF orbit frame] by blast
  have neq: "mask \<noteq> 1" "mask \<noteq> 255"
    using invalid d4_identity_and_full_masks by auto
  have code: "rust_d4_normalized_table ! mask ! frame = 255"
    by (rule rust_d4_malformed_mask_rejected[OF mask frame invalid])
  have "rust_occurrence_normalized raw mask = None"
    using orb frm neq code by (simp add: rust_occurrence_normalized_def Let_def)
  then show thesis using that[OF new_fact] by blast
qed

theorem rust_occurrence_normalized_valid:
  fixes orbit :: "32 word" and frame mask :: nat
  assumes orbit: "orbit \<noteq> 4294967295" and frame: "frame < 8"
    and mask: "mask < 256" and valid: "d4_mask_is_subgroup mask"
  obtains raw where "rust_occurrence_new orbit frame = Some raw"
    "rust_occurrence_normalized raw mask =
      rust_occurrence_new orbit (rust_d4_normalized_table ! mask ! frame)"
proof -
  obtain raw where new_fact: "rust_occurrence_new orbit frame = Some raw"
    and orb: "rust_occurrence_orbit raw = Some orbit"
    and frm: "rust_occurrence_frame raw = Some frame"
    using rust_occurrence_constructor_accessor_roundtrip[OF orbit frame] by blast
  have fcases: "frame=0 \<or> frame=1 \<or> frame=2 \<or> frame=3 \<or>
    frame=4 \<or> frame=5 \<or> frame=6 \<or> frame=7" using frame by arith
  have row1: "rust_d4_normalized_table ! 1 ! frame = frame"
    using d4_identity_and_full_rows(1) fcases by auto
  have row255: "rust_d4_normalized_table ! 255 ! frame = 0"
    using d4_identity_and_full_rows(2) fcases by auto
  have small: "rust_d4_normalized_table ! mask ! frame < 8"
    by (rule rust_d4_valid_rep_bounded[OF mask frame valid])
  have all: "rust_d4_all ! (rust_d4_normalized_table ! mask ! frame) =
      rust_d4_normalized_table ! mask ! frame"
    using rust_d4_source_codes_agree(1)[OF small] .
  have result: "rust_occurrence_normalized raw mask =
      rust_occurrence_new orbit (rust_d4_normalized_table ! mask ! frame)"
    using orb frm new_fact row1 row255 small all
    by (auto simp: rust_occurrence_normalized_def Let_def)
  show thesis by (rule that[OF new_fact result])
qed

lemma d4_composition_entries_bounded:
  "list_all (\<lambda>a. list_all (\<lambda>b. rust_d4_composition_table ! a ! b < 8)
      [0..<8]) [0..<8]"
  by eval

lemma d4_composition_entry_bounded:
  assumes "a < 8" "b < 8"
  shows "rust_d4_composition_table ! a ! b < 8"
  using d4_composition_entries_bounded assms by (auto simp: list_all_iff)

theorem rust_occurrence_transform_refines:
  fixes orbit :: "32 word" and frame action mask :: nat
  assumes orbit: "orbit \<noteq> 4294967295" and frame: "frame < 8"
    and action: "action < 8" and mask: "mask < 256"
  obtains raw next_raw where "rust_occurrence_new orbit frame = Some raw"
    "rust_occurrence_new orbit (rust_d4_composition_table ! action ! frame) = Some next_raw"
    "rust_occurrence_transform raw action mask = rust_occurrence_normalized next_raw mask"
proof -
  obtain raw where new_fact: "rust_occurrence_new orbit frame = Some raw"
    and orb: "rust_occurrence_orbit raw = Some orbit"
    and frm: "rust_occurrence_frame raw = Some frame"
    using rust_occurrence_constructor_accessor_roundtrip[OF orbit frame] by blast
  have bound: "rust_d4_composition_table ! action ! frame < 8"
    by (rule d4_composition_entry_bounded[OF action frame])
  let ?next = "push_bit 3 (ucast orbit) OR
      (of_nat (rust_d4_composition_table ! action ! frame) :: 64 word)"
  have next_fact: "rust_occurrence_new orbit (rust_d4_composition_table ! action ! frame) = Some ?next"
    using rust_occurrence_new_refines[OF bound] orbit by simp
  have "rust_occurrence_transform raw action mask = rust_occurrence_normalized ?next mask"
    using orb frm next_fact by (simp add: rust_occurrence_transform_def)
  then show thesis using that[OF new_fact next_fact] by blast
qed


theorem rust_occurrence_transform_valid:
  fixes orbit :: "32 word" and frame action mask :: nat
  assumes orbit: "orbit \<noteq> 4294967295" and frame: "frame < 8"
    and action: "action < 8" and mask: "mask < 256"
    and valid: "d4_mask_is_subgroup mask"
  obtains raw where "rust_occurrence_new orbit frame = Some raw"
    "rust_occurrence_transform raw action mask =
      rust_occurrence_new orbit (rust_d4_normalized_table ! mask !
        (rust_d4_composition_table ! action ! frame))"
proof -
  let ?composed = "rust_d4_composition_table ! action ! frame"
  have bound: "?composed < 8" by (rule d4_composition_entry_bounded[OF action frame])
  obtain raw next_raw where new_fact: "rust_occurrence_new orbit frame = Some raw"
    and next_fact: "rust_occurrence_new orbit ?composed = Some next_raw"
    and transformed: "rust_occurrence_transform raw action mask = rust_occurrence_normalized next_raw mask"
    using rust_occurrence_transform_refines[OF orbit frame action mask] by blast
  obtain normalized_raw where new_composed: "rust_occurrence_new orbit ?composed = Some normalized_raw"
    and normalized: "rust_occurrence_normalized normalized_raw mask =
      rust_occurrence_new orbit (rust_d4_normalized_table ! mask ! ?composed)"
    using rust_occurrence_normalized_valid[OF orbit bound mask valid] by blast
  have "next_raw = normalized_raw" using next_fact new_composed by simp
  then have result: "rust_occurrence_transform raw action mask =
      rust_occurrence_new orbit (rust_d4_normalized_table ! mask ! ?composed)"
    using transformed normalized by simp
  show thesis by (rule that[OF new_fact result])
qed

theorem rust_occurrence_transform_malformed:
  fixes orbit :: "32 word" and frame action mask :: nat
  assumes orbit: "orbit \<noteq> 4294967295" and frame: "frame < 8"
    and action: "action < 8" and mask: "mask < 256"
    and invalid: "\<not> d4_mask_is_subgroup mask"
  obtains raw where "rust_occurrence_new orbit frame = Some raw"
    "rust_occurrence_transform raw action mask = None"
proof -
  let ?composed = "rust_d4_composition_table ! action ! frame"
  have bound: "?composed < 8" by (rule d4_composition_entry_bounded[OF action frame])
  obtain raw next_raw where new_fact: "rust_occurrence_new orbit frame = Some raw"
    and next_fact: "rust_occurrence_new orbit ?composed = Some next_raw"
    and transformed: "rust_occurrence_transform raw action mask = rust_occurrence_normalized next_raw mask"
    using rust_occurrence_transform_refines[OF orbit frame action mask] by blast
  obtain normalized_raw where new_composed: "rust_occurrence_new orbit ?composed = Some normalized_raw"
    and normalized: "rust_occurrence_normalized normalized_raw mask = None"
    using rust_occurrence_normalized_malformed[OF orbit bound mask invalid] by blast
  have "next_raw = normalized_raw" using next_fact new_composed by simp
  then have result: "rust_occurrence_transform raw action mask = None"
    using transformed normalized by simp
  show thesis by (rule that[OF new_fact result])
qed

end
