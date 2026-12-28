theory Rust_GC_Packed_Lane
  imports Rust_GC_Pool_Layout Rust_D4_Shape_Bytes
begin

text \<open>The source-linked extraction covers the pooled child branch and
NodeId conversions. These bit laws assume a zero-extended u32 input. They do
not establish the pool's initialized length, exclusive ownership, or a valid
segment handle.\<close>

lemma rust_gc_packed_shift_cases:
  "rust_gc_packed_shift row = 0 \<or> rust_gc_packed_shift row = 32"
  by (simp add: rust_gc_packed_shift_def; presburger)

lemma rust_gc_packed_read_after_write:
  assumes val: "child_val AND mask 32 = child_val"
  shows "rust_gc_packed_read (rust_gc_packed_write packed row child_val) row = child_val"
proof (rule bit_eqI)
  fix n
  have high: "n \<ge> 32 \<Longrightarrow> \<not> bit child_val n" for n
  proof -
    assume "n \<ge> 32"
    moreover have "bit (child_val AND mask 32) n = bit child_val n" using val by simp
    ultimately show ?thesis by (simp add: bit_and_iff Word.bit_mask_iff possible_bit_word)
  qed
  have parity: "row mod 2 = 0 \<or> row mod 2 = 1" by presburger
  show "bit (rust_gc_packed_read (rust_gc_packed_write packed row child_val) row) n = bit child_val n"
    using parity high
    apply (auto simp: rust_gc_packed_read_def rust_gc_packed_write_def rust_gc_packed_shift_def
      Let_def bit_and_iff bit_or_iff bit_not_iff bit_push_bit_iff bit_drop_bit_eq
      Word.bit_mask_iff possible_bit_word)
    by (metis leI)+
qed

lemma rust_gc_packed_write_other_lane:
  assumes other: "row mod 2 \<noteq> other mod 2" and val: "child_val AND mask 32 = child_val"
  shows "rust_gc_packed_read (rust_gc_packed_write packed row child_val) other =
    rust_gc_packed_read packed other"
proof (rule bit_eqI)
  fix n
  have high: "n \<ge> 32 \<Longrightarrow> \<not> bit child_val n" for n
  proof -
    assume "n \<ge> 32"
    moreover have "bit (child_val AND mask 32) n = bit child_val n" using val by simp
    ultimately show ?thesis by (simp add: bit_and_iff Word.bit_mask_iff possible_bit_word)
  qed
  have parity: "row mod 2 = 0 \<or> row mod 2 = 1" "other mod 2 = 0 \<or> other mod 2 = 1"
    by presburger+
  show "bit (rust_gc_packed_read (rust_gc_packed_write packed row child_val) other) n =
      bit (rust_gc_packed_read packed other) n"
    using parity other high
    apply (auto simp: rust_gc_packed_read_def rust_gc_packed_write_def rust_gc_packed_shift_def
      Let_def bit_and_iff bit_or_iff bit_not_iff bit_push_bit_iff bit_drop_bit_eq
      Word.bit_mask_iff possible_bit_word)
    done
qed

text \<open>Byte lanes share a word but preserve their neighbours. The stated
  mask premise is the zero-extension condition for a Rust u8.\<close>
lemma rust_gc_byte_read_after_write:
  assumes val: "child_val AND mask 8 = child_val"
  shows "rust_gc_byte_read (rust_gc_byte_write packed row child_val) row = child_val"
proof (rule bit_eqI)
  fix n
  have high: "n \<ge> 8 \<Longrightarrow> \<not> bit child_val n" for n
  proof -
    assume "n \<ge> 8"
    moreover have "bit (child_val AND mask 8) n = bit child_val n" using val by simp
    ultimately show ?thesis by (simp add: bit_and_iff Word.bit_mask_iff possible_bit_word)
  qed
  have residues: "row mod 8 = 0 \<or> row mod 8 = 1 \<or> row mod 8 = 2 \<or> row mod 8 = 3 \<or>
    row mod 8 = 4 \<or> row mod 8 = 5 \<or> row mod 8 = 6 \<or> row mod 8 = 7" by presburger
  show "bit (rust_gc_byte_read (rust_gc_byte_write packed row child_val) row) n = bit child_val n"
    using residues high
    apply (auto simp: rust_gc_byte_read_def rust_gc_byte_write_def rust_gc_byte_shift_def
      Let_def bit_and_iff bit_or_iff bit_not_iff bit_push_bit_iff bit_drop_bit_eq
      Word.bit_mask_iff possible_bit_word)
    by (metis leI)+
qed

lemma rust_gc_byte_write_other_lane:
  assumes other: "row mod 8 \<noteq> other mod 8" and val: "child_val AND mask 8 = child_val"
  shows "rust_gc_byte_read (rust_gc_byte_write packed row child_val) other = rust_gc_byte_read packed other"
proof (rule bit_eqI)
  fix n
  have high: "n \<ge> 8 \<Longrightarrow> \<not> bit child_val n" for n
  proof -
    assume "n \<ge> 8"
    moreover have "bit (child_val AND mask 8) n = bit child_val n" using val by simp
    ultimately show ?thesis by (simp add: bit_and_iff Word.bit_mask_iff possible_bit_word)
  qed
  have residues: "row mod 8 = 0 \<or> row mod 8 = 1 \<or> row mod 8 = 2 \<or> row mod 8 = 3 \<or>
    row mod 8 = 4 \<or> row mod 8 = 5 \<or> row mod 8 = 6 \<or> row mod 8 = 7"
    "other mod 8 = 0 \<or> other mod 8 = 1 \<or> other mod 8 = 2 \<or> other mod 8 = 3 \<or>
    other mod 8 = 4 \<or> other mod 8 = 5 \<or> other mod 8 = 6 \<or> other mod 8 = 7" by presburger+
  show "bit (rust_gc_byte_read (rust_gc_byte_write packed row child_val) other) n = bit (rust_gc_byte_read packed other) n"
    using residues other high
    apply (auto simp: rust_gc_byte_read_def rust_gc_byte_write_def rust_gc_byte_shift_def
      Let_def bit_and_iff bit_or_iff bit_not_iff bit_push_bit_iff bit_drop_bit_eq
      Word.bit_mask_iff possible_bit_word)
    done
qed

text \<open>The pooled identity is carried by a packed u32 orbit word and a
  packed byte containing the physical frame.  This component result assumes
  the exact byte assembled by the caller and independent initialized words;
  it does not establish the caller's frame encoding or pool ownership.\<close>
lemma rust_gc_identity_components_after_write:
  assumes orbit: "orbit AND mask 32 = orbit"
    and flags: "flags AND mask 8 = flags"
  shows "(rust_gc_packed_read (rust_gc_packed_write orbit_word row orbit) row,
          rust_gc_byte_read (rust_gc_byte_write flags_word row flags) row) = (orbit, flags)"
  by (simp add: rust_gc_packed_read_after_write[OF orbit]
      rust_gc_byte_read_after_write[OF flags])

lemma rust_gc_identity_frame_roundtrip:
  fixes old_flags frame_val :: "8 word"
  assumes frame: "frame_val AND mask 3 = frame_val"
  shows "rust_gc_identity_frame (rust_gc_identity_flags old_flags frame_val) = frame_val"
proof (rule bit_eqI)
  fix n
  have high: "n \<ge> 3 \<Longrightarrow> \<not> bit frame_val n" for n
  proof -
    assume "n \<ge> 3"
    moreover have "bit (frame_val AND mask 3) n = bit frame_val n" using frame by simp
    ultimately show ?thesis by (simp add: bit_and_iff Word.bit_mask_iff possible_bit_word)
  qed
  have doubled: "bit (frame_val * 2) (Suc n) \<longleftrightarrow> n < 7 \<and> bit frame_val n"
    using bit_double_Suc_iff[of frame_val n]
    by (simp only: mult.commute[of "2 :: 8 word" frame_val] possible_bit_word; simp)
  show "bit (rust_gc_identity_frame (rust_gc_identity_flags old_flags frame_val)) n = bit frame_val n"
    using high doubled
    by (auto simp: rust_gc_identity_frame_def rust_gc_identity_flags_def bit_and_iff
        bit_or_iff bit_push_bit_iff bit_drop_bit_eq possible_bit_word)
qed

text \<open>The handle bridge uses the existing source-linked D4 byte model.
  This establishes the frame encoding only, not ownership or a completed
  relocation of the corresponding orbit word.\<close>
lemma rust_gc_frame_mask_from_bound:
  assumes frame: "frame_code < 8"
  shows "(of_nat frame_code :: 8 word) AND mask 3 = of_nat frame_code"
proof -
  have range: "frame_code < 256" by (rule less_trans[OF frame]; simp)
  have unat_eq: "unat (of_nat frame_code :: 8 word) = frame_code"
    using range by (simp add: unat_of_nat)
  show ?thesis using frame unat_eq by (simp add: mask_eq_iff uint_nat)
qed

theorem rust_gc_identity_frame_handle_roundtrip:
  fixes old_flags :: "8 word" and orbit_id :: "32 word"
  assumes frame: "frame_code < 8"
  shows "rust_shape_frame_code
    (rust_shape_replace_frame (rust_shape_new_bytes orbit_id)
      (rust_gc_identity_frame (rust_gc_identity_flags old_flags (of_nat frame_code)))) = Some frame_code"
proof -
  have bounded: "(of_nat frame_code :: 8 word) AND mask 3 = of_nat frame_code"
    by (rule rust_gc_frame_mask_from_bound[OF frame])
  have decoded: "rust_gc_identity_frame (rust_gc_identity_flags old_flags (of_nat frame_code)) = of_nat frame_code"
    by (rule rust_gc_identity_frame_roundtrip[OF bounded])
  show ?thesis using rust_shape_replaced_frame[OF frame, of orbit_id] decoded by simp
qed

lemma rust_gc_identity_orbit_zero_extension:
  fixes orbit_id :: "32 word"
  shows "(ucast orbit_id :: 64 word) AND mask 32 = ucast orbit_id"
  by (rule bit_eqI) (auto simp: bit_and_iff bit_ucast_iff Word.bit_mask_iff possible_bit_word dest: bit_imp_possible_bit)

lemma rust_gc_identity_flag_zero_extension:
  fixes flags_val :: "8 word"
  shows "(ucast flags_val :: 64 word) AND mask 8 = ucast flags_val"
  by (rule bit_eqI) (auto simp: bit_and_iff bit_ucast_iff Word.bit_mask_iff possible_bit_word dest: bit_imp_possible_bit)

text \<open>For an in-place dense scan, a write to an earlier row sharing a
  physical word must not alter the later unread row. Distinct words require
  the separate pool-address and ownership premises.\<close>
lemma rust_gc_orbit_write_preserves_later_same_word:
  assumes earlier: "target < source" and same: "target div 2 = source div 2"
    and val: "orbit_val AND mask 32 = orbit_val"
  shows "rust_gc_packed_read (rust_gc_packed_write word_val target orbit_val) source =
    rust_gc_packed_read word_val source"
proof -
  have t: "target = (target div 2) * 2 + target mod 2" by (simp add: div_mult_mod_eq)
  have s: "source = (source div 2) * 2 + source mod 2" by (simp add: div_mult_mod_eq)
  have lanes: "target mod 2 \<noteq> source mod 2" using earlier same t s by linarith
  show ?thesis by (rule rust_gc_packed_write_other_lane[OF lanes val])
qed

lemma rust_gc_flags_write_preserves_later_same_word:
  assumes earlier: "target < source" and same: "target div 8 = source div 8"
    and val: "flags_val AND mask 8 = flags_val"
  shows "rust_gc_byte_read (rust_gc_byte_write word_val target flags_val) source =
    rust_gc_byte_read word_val source"
proof -
  have t: "target = (target div 8) * 8 + target mod 8" by (simp add: div_mult_mod_eq)
  have s: "source = (source div 8) * 8 + source mod 8" by (simp add: div_mult_mod_eq)
  have lanes: "target mod 8 \<noteq> source mod 8" using earlier same t s by linarith
  show ?thesis by (rule rust_gc_byte_write_other_lane[OF lanes val])
qed

text \<open>These are single initialized-word operations. The scan, pool
  ownership, address non-aliasing, and row lifetime are separate premises
  of a whole-arena relocation argument.\<close>
theorem rust_gc_identity_packed_components_roundtrip:
  fixes orbit_id :: "32 word" and old_flags :: "8 word"
  assumes frame: "frame_code < 8"
  shows "(ucast (rust_gc_packed_read
            (rust_gc_packed_write orbit_word row (ucast orbit_id)) row) :: 32 word) = orbit_id"
    and "rust_shape_frame_code
      (rust_shape_replace_frame (rust_shape_new_bytes orbit_id)
        (rust_gc_identity_frame (ucast (rust_gc_byte_read
          (rust_gc_byte_write flag_word row
            (ucast (rust_gc_identity_flags old_flags (of_nat frame_code)))) row)))) = Some frame_code"
proof -
  have orbit_cast: "(ucast (ucast orbit_id :: 64 word) :: 32 word) = orbit_id"
    by (rule bit_eqI) (auto simp: bit_ucast_iff possible_bit_word)
  have flag_cast: "(ucast (ucast f :: 64 word) :: 8 word) = f" for f :: "8 word"
    by (rule bit_eqI) (auto simp: bit_ucast_iff possible_bit_word)
  show "(ucast (rust_gc_packed_read
      (rust_gc_packed_write orbit_word row (ucast orbit_id)) row) :: 32 word) = orbit_id"
    using rust_gc_packed_read_after_write[OF rust_gc_identity_orbit_zero_extension, of orbit_word row]
    by (simp add: orbit_cast)
  have read_flags: "rust_gc_byte_read
      (rust_gc_byte_write flag_word row
        (ucast (rust_gc_identity_flags old_flags (of_nat frame_code)))) row =
      ucast (rust_gc_identity_flags old_flags (of_nat frame_code))"
    by (rule rust_gc_byte_read_after_write[OF rust_gc_identity_flag_zero_extension])
  show "rust_shape_frame_code
      (rust_shape_replace_frame (rust_shape_new_bytes orbit_id)
        (rust_gc_identity_frame (ucast (rust_gc_byte_read
          (rust_gc_byte_write flag_word row
            (ucast (rust_gc_identity_flags old_flags (of_nat frame_code)))) row)))) = Some frame_code"
    using rust_gc_identity_frame_handle_roundtrip[OF frame, where old_flags=old_flags and orbit_id=orbit_id]
      read_flags flag_cast by simp
qed

text \<open>The four independent child columns and identity words are initialized
  and disjoint, and the row is exclusively owned. The source checks bind both
  successful append and reuse to the same write_node body. Slot liveness,
  capacity, and the physical meaning of the child IDs remain premises.\<close>
theorem rust_gc_published_row_components:
  fixes a b c d wa wb wc wd wi flag_word orbit flags :: "64 word"
  assumes av: "a AND mask 32 = a" and bv: "b AND mask 32 = b"
    and cv: "c AND mask 32 = c" and dv: "d AND mask 32 = d"
    and orbit: "orbit AND mask 32 = orbit" and flags: "flags AND mask 8 = flags"
  shows "(rust_gc_packed_read (rust_gc_packed_write wa row a) row,
          rust_gc_packed_read (rust_gc_packed_write wb row b) row,
          rust_gc_packed_read (rust_gc_packed_write wc row c) row,
          rust_gc_packed_read (rust_gc_packed_write wd row d) row,
          rust_gc_packed_read (rust_gc_packed_write wi row orbit) row,
          rust_gc_byte_read (rust_gc_byte_write flag_word row flags) row) = (a,b,c,d,orbit,flags)"
  using av bv cv dv orbit flags
  by (simp add: rust_gc_packed_read_after_write rust_gc_byte_read_after_write)

text \<open>The route is emitted only after checking the engine dispatch and
  append body; the existing source import checks the reused-slot commit and
  shared write_node body. Successful execution additionally requires checked
  revision arithmetic, valid allocation, initialized disjoint columns, and
  exclusive row ownership; those facts are not proved here.\<close>
theorem rust_gc_publication_returns_written_row:
  assumes "rust_gc_publication_admitted pooled gc len slot capacity free generation revision_ok initialized exclusive"
  shows "fst (rust_gc_publication_route gc len slot) =
         snd (rust_gc_publication_route gc len slot)"
  using assms by (cases slot) (auto simp: rust_gc_publication_route_def
      rust_gc_publication_admitted_def split: if_splits)

theorem rust_gc_publication_ordered_components:
  fixes a b c d wa wb wc wd wi flag_word orbit flags :: "64 word"
  assumes admission: "rust_gc_publication_admitted pooled gc len slot capacity free generation revision_ok initialized exclusive"
    and av: "a AND mask 32 = a" and bv: "b AND mask 32 = b"
    and cv: "c AND mask 32 = c" and dv: "d AND mask 32 = d"
    and orbit: "orbit AND mask 32 = orbit" and flags: "flags AND mask 8 = flags"
  defines "row \<equiv> fst (rust_gc_publication_route gc len slot)"
  shows "(rust_gc_packed_read (rust_gc_publication_child gc len slot wa a) row,
          rust_gc_packed_read (rust_gc_publication_child gc len slot wb b) row,
          rust_gc_packed_read (rust_gc_publication_child gc len slot wc c) row,
          rust_gc_packed_read (rust_gc_publication_child gc len slot wd d) row,
          rust_gc_packed_read (rust_gc_publication_child gc len slot wi orbit) row,
          rust_gc_byte_read (rust_gc_publication_flag gc len slot flag_word flags) row) = (a,b,c,d,orbit,flags)"
  using rust_gc_publication_returns_written_row[OF admission] av bv cv dv orbit flags
  by (simp add: row_def rust_gc_publication_child_def rust_gc_publication_flag_def
      rust_gc_packed_read_after_write rust_gc_byte_read_after_write)

end
