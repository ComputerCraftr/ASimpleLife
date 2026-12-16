theory Rust_GC_Packed_Lane
  imports Rust_GC_Pool_Layout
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

end
