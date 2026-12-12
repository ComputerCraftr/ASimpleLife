theory Rust_D4_Shape_Bytes
  imports Rust_D4_Composition
begin

unbundle bit_operations_syntax

text \<open>The byte layout is checked for the authoritative feature and the
u32 fallback separately. The exact Rust derived Hash implementation and the
mapping between byte-identical values and any particular hasher's output are
trusted library semantics; collision freedom is not asserted.\<close>

lemma rust_shape_raw_full_roundtrip:
  "rust_shape_raw_bytes (rust_shape_new_bytes orbit) = orbit"
proof (rule bit_eqI)
  fix n assume pos: "possible_bit TYPE(32 word) n"
  have range: "[0..<32] = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31]" by eval
  have member: "n \<in> set [0..<32]" using pos by simp
  have high: "\<And>i. 32 \<le> i \<Longrightarrow> \<not> bit (orbit :: 32 word) i"
    by (intro notI; drule bit_imp_le_length; simp_all; arith)
  from member[unfolded range set_simps insert_iff empty_iff]
  show "bit (rust_shape_raw_bytes (rust_shape_new_bytes orbit)) n = bit orbit n"
    by (elim disjE; simp add: rust_shape_raw_bytes_def rust_shape_widen_def
         rust_shape_replace_frame_def rust_shape_new_bytes_def bit_or_iff bit_push_bit_iff
         bit_ucast_iff bit_drop_bit_eq high)
qed

lemma rust_shape_frame_replacement_preserves_raw:
  "rust_shape_raw_bytes (rust_shape_replace_frame (rust_shape_new_bytes orbit) frame) = orbit"
  using rust_shape_raw_full_roundtrip[of orbit]
  by (simp add: rust_shape_raw_bytes_def rust_shape_replace_frame_def rust_shape_new_bytes_def)

lemma rust_shape_new_frame_zero:
  "rust_shape_frame_code (rust_shape_new_bytes orbit) = Some 0"
  by (simp add: rust_shape_frame_code_def rust_shape_new_bytes_def rust_d4_all_def)

lemma rust_shape_replaced_frame:
  assumes "frame < 8"
  shows "rust_shape_frame_code (rust_shape_replace_frame (rust_shape_new_bytes orbit) (of_nat frame)) = Some frame"
  using rust_d4_source_codes_agree(1)[OF assms] assms
  by (simp add: rust_shape_frame_code_def rust_shape_replace_frame_def rust_shape_new_bytes_def unat_of_nat)

lemma rust_shape_bad_frame_rejected:
  assumes "8 \<le> unat frame"
  shows "rust_shape_frame_code (rust_shape_replace_frame (rust_shape_new_bytes orbit) frame) = None"
  using assms by (simp add: rust_shape_frame_code_def rust_shape_replace_frame_def rust_shape_new_bytes_def)

lemma rust_shape_index_full_u32:
  assumes "32 \<le> usize_bits"
  shows "rust_shape_index usize_bits (rust_shape_replace_frame (rust_shape_new_bytes orbit) frame) = Some (unat orbit)"
proof -
  have bound: "unat orbit < 2^32"
    using unsigned_less[of orbit] by simp
  have width: "(2::nat)^32 \<le> 2^usize_bits"
    by (rule power_increasing[OF assms]) simp
  show ?thesis using bound width rust_shape_frame_replacement_preserves_raw[of orbit frame]
    by (simp add: rust_shape_index_def; arith)
qed

lemma rust_shape_widen_full_layout:
  "rust_shape_widen (rust_shape_replace_frame (rust_shape_new_bytes orbit) frame) =
    ((ucast orbit :: 64 word) OR push_bit 32 (ucast frame))"
proof (rule bit_eqI)
  fix n assume pos: "possible_bit TYPE(64 word) n"
  have range: "[0..<64] = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63]" by eval
  have member: "n \<in> set [0..<64]" using pos by simp
  have high: "\<And>i. 32 \<le> i \<Longrightarrow> \<not> bit (orbit :: 32 word) i"
    by (intro notI; drule bit_imp_le_length; simp_all; arith)
  from member[unfolded range set_simps insert_iff empty_iff]
  show "bit (rust_shape_widen (rust_shape_replace_frame (rust_shape_new_bytes orbit) frame)) n = bit ((ucast orbit :: 64 word) OR push_bit 32 (ucast frame)) n"
    by (elim disjE; simp add: rust_shape_raw_bytes_def rust_shape_widen_def
         rust_shape_replace_frame_def rust_shape_new_bytes_def bit_or_iff bit_push_bit_iff
         bit_ucast_iff bit_drop_bit_eq high)
qed

lemma rust_shape_bytes_injective:
  assumes "rust_shape_replace_frame (rust_shape_new_bytes a) fa = rust_shape_replace_frame (rust_shape_new_bytes b) fb"
  shows "a = b" "fa = fb"
proof -
  show "a = b" using arg_cong[OF assms, where f=rust_shape_raw_bytes] rust_shape_frame_replacement_preserves_raw by metis
  show "fa = fb" using arg_cong[OF assms, where f="\<lambda>xs. xs ! 4"]
    by (simp add: rust_shape_replace_frame_def rust_shape_new_bytes_def)
qed

lemma rust_shape_full_u32_max_admitted:
  "rust_shape_raw_bytes (rust_shape_new_bytes (4294967295 :: 32 word)) = 4294967295"
  by (rule rust_shape_raw_full_roundtrip)

lemma rust_shape_legacy_preserves_word:
  "rust_shape_legacy_raw orbit = orbit" "rust_shape_legacy_widen orbit = (ucast orbit :: 64 word)"
  by (simp_all add: rust_shape_legacy_raw_def rust_shape_legacy_widen_def)

end
