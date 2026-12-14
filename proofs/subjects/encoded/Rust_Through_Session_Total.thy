theory Rust_Through_Session_Total
  imports Rust_Through_Session Rust_Encoded_Square_Seam
begin

unbundle bit_operations_syntax

text \<open>The successful reader is total on the finite 32 by 32 chart.
Cancellation or a failed read remains represented by the option-valued source
sampler and is not assumed to produce any partial chart.\<close>

definition through_sample_points :: "(nat \<times> nat) list" where
  "through_sample_points = concat (map (\<lambda>y. map (\<lambda>x. (y,x)) [0..<32]) [0..<32])"

definition through_sample_slot :: "nat \<times> nat \<Rightarrow> nat" where
  "through_sample_slot p = (fst p div 8) * 4 + snd p div 8"

definition through_sample_bit :: "nat \<times> nat \<Rightarrow> nat" where
  "through_sample_bit p = (fst p mod 8) * 8 + snd p mod 8"

definition through_sample_decode :: "nat \<Rightarrow> nat \<Rightarrow> nat \<times> nat" where
  "through_sample_decode slot bit_index =
    ((slot div 4) * 8 + bit_index div 8, (slot mod 4) * 8 + bit_index mod 8)"

definition through_sample_write :: "(nat \<Rightarrow> nat \<Rightarrow> bool) \<Rightarrow> 64 word list \<Rightarrow> nat \<times> nat \<Rightarrow> 64 word list" where
  "through_sample_write reader words p =
    (if reader (snd p) (fst p) then
      words[through_sample_slot p := words ! through_sample_slot p OR push_bit (through_sample_bit p) 1]
     else words)"

lemma through_sample_addresses:
  "list_all (\<lambda>p. through_sample_slot p < 16 \<and> through_sample_bit p < 64 \<and>
     through_sample_decode (through_sample_slot p) (through_sample_bit p) = p)
    through_sample_points"
  by eval

lemma through_sample_slot_bound:
  assumes "p \<in> set through_sample_points"
  shows "through_sample_slot p < 16 \<and> through_sample_bit p < 64"
  using through_sample_addresses[unfolded list_all_iff, THEN bspec, OF assms] by blast

lemma through_sample_address_injective:
  assumes "p \<in> set through_sample_points" "q \<in> set through_sample_points"
    "through_sample_slot p = through_sample_slot q" "through_sample_bit p = through_sample_bit q"
  shows "p = q"
  using through_sample_addresses[unfolded list_all_iff, THEN bspec, OF assms(1)]
    through_sample_addresses[unfolded list_all_iff, THEN bspec, OF assms(2)] assms(3,4)
  by metis

lemma through_sample_fold_none:
  "foldl (rust_through_sample_step reader) None points = None"
  by (induction points) (simp_all add: rust_through_sample_step_def)

lemma through_sample_fold_read_failure:
  assumes "p \<in> set points" "reader (snd p) (fst p) = None"
  shows "foldl (rust_through_sample_step reader) state points = None"
  using assms
proof (induction points arbitrary: state)
  case Nil then show ?case by simp
next
  case (Cons q qs)
  show ?case
  proof (cases "p = q")
    case True
    then have "rust_through_sample_step reader state q = None"
      using Cons.prems(2) by (cases state; cases q) (simp_all add: rust_through_sample_step_def Let_def)
    then show ?thesis by (simp add: through_sample_fold_none)
  next
    case False
    have member: "p \<in> set qs" using Cons.prems(1) False by simp
    have tail: "foldl (rust_through_sample_step reader) (rust_through_sample_step reader state q) qs = None"
      by (rule Cons.IH[OF member Cons.prems(2)])
    then show ?thesis by simp
  qed
qed

theorem rust_through_sample_read_failure:
  assumes "x < 32" "y < 32" "reader x y = None"
  shows "rust_through_sample_words reader = None"
proof -
  have member: "(y,x) \<in> set through_sample_points"
    using assms by (auto simp: through_sample_points_def image_iff)
  show ?thesis unfolding rust_through_sample_words_def
    using through_sample_fold_read_failure[OF member, where reader=reader and state="Some (replicate 16 0)"] assms(3)
    by (simp add: through_sample_points_def)
qed

lemma through_sample_fold_option:
  "foldl (rust_through_sample_step (\<lambda>x y. Some (reader x y))) (Some words) points =
    Some (foldl (through_sample_write reader) words points)"
  by (induction points arbitrary: words) (auto simp: rust_through_sample_step_def through_sample_write_def through_sample_slot_def through_sample_bit_def Let_def split: prod.splits if_splits)

lemma through_sample_fold_length:
  "length (foldl (through_sample_write reader) words points) = length words"
  by (induction points arbitrary: words) (auto simp: through_sample_write_def)

lemma through_sample_fold_bit:
  fixes words :: "64 word list"
  assumes length: "length words = 16" and slot: "slot < 16" and bit: "b < 64"
    and inside: "set points \<subseteq> set through_sample_points"
  shows "bit ((foldl (through_sample_write reader) words points) ! slot) b =
    (bit (words ! slot) b \<or> (\<exists>p \<in> set points. reader (snd p) (fst p) \<and>
      through_sample_slot p = slot \<and> through_sample_bit p = b))"
  using length inside
proof (induction points arbitrary: words)
  case Nil
  then show ?case by simp
next
  case (Cons p ps)
  have member: "p \<in> set through_sample_points" and subset: "set ps \<subseteq> set through_sample_points"
    using Cons.prems by auto
  have len: "length (through_sample_write reader words p) = 16"
    using Cons.prems by (simp add: through_sample_write_def)
  have tail_result: "bit ((foldl (through_sample_write reader)
      (through_sample_write reader words p) ps) ! slot) b =
    (bit ((through_sample_write reader words p) ! slot) b \<or>
      (\<exists>q \<in> set ps. reader (snd q) (fst q) \<and>
        through_sample_slot q = slot \<and> through_sample_bit q = b))"
    by (rule Cons.IH[OF len subset])
  have one: "bit (push_bit k (1::64 word)) b = (k=b)" for k
    using bit by (simp add: bit_exp_iff eq_commute)
  have head: "bit ((through_sample_write reader words p) ! slot) b =
      (bit (words ! slot) b \<or> (reader (snd p) (fst p) \<and>
        through_sample_slot p = slot \<and> through_sample_bit p = b))"
    using slot bit Cons.prems(1) through_sample_slot_bound[OF member]
    by (auto simp: through_sample_write_def nth_list_update bit_or_iff one bit_exp_iff bit split: if_splits)
  show ?case by (simp only: foldl_Cons tail_result head; auto)
qed

theorem rust_through_sample_words_total:
  "rust_through_sample_words (\<lambda>x y. Some (reader x y)) =
    Some (foldl (through_sample_write reader) (replicate 16 0) through_sample_points)"
  by (simp add: rust_through_sample_words_def through_sample_points_def through_sample_fold_option)

theorem rust_through_sample_words_exact:
  fixes reader :: "nat \<Rightarrow> nat \<Rightarrow> bool"
  assumes "x < 32" "y < 32"
  defines "words \<equiv> foldl (through_sample_write reader) (replicate 16 0) through_sample_points"
  shows "rust_through_sample_words (\<lambda>x y. Some (reader x y)) = Some words \<and>
    length words = 16 \<and>
    bit (words ! ((y div 8) * 4 + x div 8)) ((y mod 8) * 8 + x mod 8) = reader x y"
proof -
  let ?p = "(y,x)"
  have member: "?p \<in> set through_sample_points"
    using assms by (auto simp: through_sample_points_def image_iff)
  have bounds: "through_sample_slot ?p < 16" "through_sample_bit ?p < 64"
    using through_sample_slot_bound[OF member] by auto
  note folded = through_sample_fold_bit[where words="replicate 16 0" and slot="through_sample_slot ?p"
    and b="through_sample_bit ?p" and points=through_sample_points and reader=reader]
  have unique: "(\<exists>q \<in> set through_sample_points. reader (snd q) (fst q) \<and>
      through_sample_slot q = through_sample_slot ?p \<and>
      through_sample_bit q = through_sample_bit ?p) = reader x y"
  proof
    assume "\<exists>q \<in> set through_sample_points. reader (snd q) (fst q) \<and>
      through_sample_slot q = through_sample_slot ?p \<and>
      through_sample_bit q = through_sample_bit ?p"
    then obtain q where q: "q \<in> set through_sample_points" "reader (snd q) (fst q)"
      "through_sample_slot q = through_sample_slot ?p" "through_sample_bit q = through_sample_bit ?p"
      by blast
    have "q = ?p" by (rule through_sample_address_injective[OF q(1) member q(3,4)])
    then show "reader x y" using q(2) by simp
  next
    assume "reader x y"
    then show "\<exists>q \<in> set through_sample_points. reader (snd q) (fst q) \<and>
      through_sample_slot q = through_sample_slot ?p \<and>
      through_sample_bit q = through_sample_bit ?p"
      using member by (intro bexI[of _ ?p]) simp_all
  qed
  have recovered: "bit (words ! through_sample_slot ?p) (through_sample_bit ?p) = reader x y"
    using folded bounds unique by (simp add: words_def)
  show ?thesis using recovered
    by (simp add: words_def rust_through_sample_words_total through_sample_fold_length
      through_sample_slot_def through_sample_bit_def)
qed

text \<open>Composition below retains the source and physical-seam guards. It
states the existing finite glider sector result and does not extend that
sector to arbitrary evolving exteriors or to the encoded label permutation.\<close>

theorem rust_through_sample_guarded_physical_crop:
  assumes sampled: "rust_through_sample_words (\<lambda>x y. Some (reader x y)) = Some words"
    and auth: "rust_source_authenticate words = Some (of_nat i)"
    and bounds: "a < 8" "i < 16" "x < 16" "y < 16"
  defines "crop \<equiv> rust_glider_crop (of_nat i) 2"
    and "placed \<equiv> encoded_crop_action a (int x, int y)"
    and "after_four \<equiv> map (encoded_square_action a) (encoded_shift_cells 1 (rust_source_cells (of_nat i)))"
  shows "rust_glider_solve words 8 = Some (crop, of_nat i)"
    and "length crop = 4"
    and "encoded_crop_bit crop x y =
      synchronous_ticks 4 (\<lambda>p. p \<in> set after_four) (fst placed + 8, snd placed + 8)"
proof -
  have exact: "rust_glider_solve words 8 = Some (crop, of_nat i)"
    "length crop = 4"
    "encoded_crop_bit crop x y = synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat i))) (int x + 8, int y + 8)"
    using rust_glider_packed_crop_exact[OF auth bounds(2,3,4), where n=8] by (simp_all add: crop_def)
  have transport: "synchronous_ticks 4 (\<lambda>p. p \<in> set after_four) (fst placed + 8, snd placed + 8) \<longleftrightarrow>
    synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat i))) (int x + 8, int y + 8)"
    using rust_encoded_physical_crop_after_seam(4)[OF auth bounds]
    by (simp add: placed_def after_four_def)
  show "rust_glider_solve words 8 = Some (crop, of_nat i)" using exact by blast
  show "length crop = 4" using exact by blast
  show "encoded_crop_bit crop x y = synchronous_ticks 4 (\<lambda>p. p \<in> set after_four) (fst placed + 8, snd placed + 8)"
    using exact transport by blast
qed

end
