theory Rust_Active_Answer
  imports Rust_D4_Shape_Bytes
begin

unbundle bit_operations_syntax

text \<open>The imported Rust checks the feature implications, both structured
and flat branches, compact-key construction, equality and probe fingerprint,
and dense lookup/replacement control flow. The word proofs assume legal D4
frame and result-symmetry codes in 0..7. Correct table indexing, allocation,
transaction failure handling and Rust library implementation are separate
contracts.\<close>

lemma rust_flat_flag_certificate:
  "list_all (\<lambda>frames. list_all (\<lambda>symmetry. list_all (\<lambda>admitted.
    let flags = rust_flat_flags (of_nat frames) admitted (of_nat symmetry) in
      flags AND 4095 = (of_nat frames :: 16 word) \<and>
      (flags AND 4096 \<noteq> 0) = admitted \<and>
      unat (drop_bit 13 flags) = symmetry) [False,True]) [0..<8]) [0..<4096]"
  by eval

lemma rust_flat_flags_decode:
  assumes "frames < 4096" "symmetry < 8"
  shows "rust_flat_flags (of_nat frames) admitted (of_nat symmetry) AND 4095 = (of_nat frames :: 16 word)"
    "(rust_flat_flags (of_nat frames) admitted (of_nat symmetry) AND 4096 \<noteq> 0) = admitted"
    "unat (drop_bit 13 (rust_flat_flags (of_nat frames) admitted (of_nat symmetry))) = symmetry"
proof -
  note cert = rust_flat_flag_certificate[unfolded list_all_iff]
  have mframes: "frames \<in> set [0..<4096]" using assms by simp
  have msymmetry: "symmetry \<in> set [0..<8]" using assms by simp
  have madmitted: "admitted \<in> set [False,True]" by (cases admitted) simp_all
  show "rust_flat_flags (of_nat frames) admitted (of_nat symmetry) AND 4095 = (of_nat frames :: 16 word)"
    "(rust_flat_flags (of_nat frames) admitted (of_nat symmetry) AND 4096 \<noteq> 0) = admitted"
    "unat (drop_bit 13 (rust_flat_flags (of_nat frames) admitted (of_nat symmetry))) = symmetry"
    using bspec[OF bspec[OF bspec[OF cert mframes] msymmetry] madmitted] by (simp_all add: Let_def)
qed

lemma rust_flat_new_roundtrip:
  fixes children result_children :: "32 word list" and level exponent result_level :: "32 word"
    and fingerprint :: "64 word" and admitted :: bool
  assumes "frames < 4096" "symmetry < 8"
  defines "row \<equiv> rust_flat_new children level exponent (of_nat frames) admitted fingerprint result_children result_level (of_nat symmetry)"
  shows "rust_flat_key row = (children,level,exponent,of_nat frames,admitted)"
    "rust_flat_value row = (result_children,result_level,symmetry)"
    "flat_fingerprint row = fingerprint"
  using rust_flat_flags_decode[OF assms(1,2), where admitted=admitted]
  by (simp_all add: row_def rust_flat_new_def rust_flat_key_def rust_flat_value_def)

lemma rust_flat_frame_certificate:
  "list_all (\<lambda>a. list_all (\<lambda>b. list_all (\<lambda>c. list_all (\<lambda>d.
    let frames = rust_flat_pack_frames (of_nat a) (of_nat b) (of_nat c) (of_nat d) in
      unat (frames AND 7) = a \<and> unat (drop_bit 3 frames AND 7) = b \<and>
      unat (drop_bit 6 frames AND 7) = c \<and> unat (drop_bit 9 frames AND 7) = d \<and>
      unat frames < 4096) [0..<8]) [0..<8]) [0..<8]) [0..<8]"
  by eval

lemma rust_flat_packed_frames_decode:
  assumes "a < 8" "b < 8" "c < 8" "d < 8"
  defines "frames \<equiv> rust_flat_pack_frames (of_nat a) (of_nat b) (of_nat c) (of_nat d)"
  shows "unat (frames AND 7) = a" "unat (drop_bit 3 frames AND 7) = b"
    "unat (drop_bit 6 frames AND 7) = c" "unat (drop_bit 9 frames AND 7) = d"
    "unat frames < 4096"
proof -
  note cert = rust_flat_frame_certificate[unfolded list_all_iff]
  have ma: "a \<in> set [0..<8]" using assms by simp
  have mb: "b \<in> set [0..<8]" using assms by simp
  have mc: "c \<in> set [0..<8]" using assms by simp
  have md: "d \<in> set [0..<8]" using assms by simp
  show "unat (frames AND 7) = a" "unat (drop_bit 3 frames AND 7) = b"
    "unat (drop_bit 6 frames AND 7) = c" "unat (drop_bit 9 frames AND 7) = d"
    "unat frames < 4096"
    using bspec[OF bspec[OF bspec[OF bspec[OF cert ma] mb] mc] md] by (simp_all add: Let_def frames_def)
qed

lemma rust_flat_replace_preserves_fingerprint:
  "flat_fingerprint (rust_flat_replace row children level symmetry) = flat_fingerprint row"
  by (simp add: rust_flat_replace_def)

lemma rust_flat_replace_preserves_key:
  "rust_flat_key (rust_flat_replace row children level symmetry) = rust_flat_key row"
proof -
  have positions: "\<And>i. possible_bit TYPE(16 word) i \<Longrightarrow> i \<in> set [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]"
  proof -
    fix i assume "possible_bit TYPE(16 word) i"
    then have "i \<in> set [0..<16]" by simp
    moreover have "[0..<16] = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]" by eval
    ultimately show "i \<in> set [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]" by simp
  qed
  have low: "((flat_flags row AND 8191) OR push_bit 13 symmetry) AND 4095 = flat_flags row AND 4095"
    by (rule bit_eqI; drule positions; auto simp: bit_and_iff bit_or_iff bit_push_bit_iff)
  have admission: "((flat_flags row AND 8191) OR push_bit 13 symmetry) AND 4096 = flat_flags row AND 4096"
    by (rule bit_eqI; drule positions; auto simp: bit_and_iff bit_or_iff bit_push_bit_iff)
  show ?thesis using low admission by (simp add: rust_flat_replace_def rust_flat_key_def)
qed

lemma rust_flat_replace_fields:
  "flat_result_children (rust_flat_replace row children level symmetry) = children"
  "flat_result_level (rust_flat_replace row children level symmetry) = level"
  by (simp_all add: rust_flat_replace_def)

lemma rust_flat_replace_value:
  assumes "symmetry < 8"
  shows "rust_flat_value (rust_flat_replace row children level (of_nat symmetry)) = (children,level,symmetry)"
proof -
  have cases: "symmetry = 0 \<or> symmetry = 1 \<or> symmetry = 2 \<or> symmetry = 3 \<or>
    symmetry = 4 \<or> symmetry = 5 \<or> symmetry = 6 \<or> symmetry = 7" using assms by arith
  have shifted: "drop_bit 13 ((flat_flags row AND 8191) OR push_bit 13 (of_nat symmetry)) = (of_nat symmetry :: 16 word)"
    using cases by (elim disjE; hypsubst; simp)
  show ?thesis using shifted assms
    by (simp add: rust_flat_value_def rust_flat_replace_def unat_of_nat)
qed

lemma rust_flat_fingerprint_roundtrip:
  "rust_flat_fingerprint_load (rust_flat_fingerprint_store fingerprint) = fingerprint"
proof (rule bit_eqI)
  fix i assume pos: "possible_bit TYPE(64 word) i"
  have range: "[0..<64] = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63]" by eval
  have member: "i \<in> set [0..<64]" using pos by simp
  from member[unfolded range set_simps insert_iff empty_iff]
  show "bit (rust_flat_fingerprint_load (rust_flat_fingerprint_store fingerprint)) i = bit fingerprint i"
    by (elim disjE; simp add: rust_flat_fingerprint_load_def rust_flat_fingerprint_store_def bit_or_iff bit_push_bit_iff bit_ucast_iff bit_drop_bit_eq)
qed

end
