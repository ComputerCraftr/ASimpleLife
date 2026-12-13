theory Rust_Encoded_Leaf_Refinement
  imports Rust_Encoded_Dispatch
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
    (\<exists>mid a last b reverse_mid c reverse_last d.
      rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some (a,b) \<and>
      rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 = Some (c,d) \<and>
      (bit mid j \<longleftrightarrow> synchronous_ticks 4
        (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker f j 1)) \<and>
      (bit last j \<longleftrightarrow> synchronous_ticks 8
        (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker (encoded_frame_compose f g) j 2)) \<and>
      (bit reverse_mid j \<longleftrightarrow> synchronous_ticks 4
        (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker g j 1)) \<and>
      (bit reverse_last j \<longleftrightarrow> synchronous_ticks 8
        (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker (encoded_frame_compose g f) j 2)) \<and>
      (rust_two_value_first_hit a b = Some 1 \<longleftrightarrow> a = 0 \<and> b \<noteq> 0) \<and>
      (rust_two_value_first_hit c d = Some 1 \<longleftrightarrow> c = 0 \<and> d \<noteq> 0))"
  using rust_encoded_authenticated_prefix_source_cell[OF source inlet x y]
    rust_encoded_physical_both_order_first_hit[OF source inlet seam prior first second index]
  by (simp only: slot_def i_def; blast)

end
