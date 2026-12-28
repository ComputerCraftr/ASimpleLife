theory Rust_Encoded_Readout
  imports Rust_Encoded_Physical
begin

text \<open>The translated marker positions read the actual B3/S23 endpoint
world. The first chart selects the physical ports at four ticks; the second
chart selects from that first frame at eight ticks. This theorem is restricted
to the source-linked glider placements and the identity physical seam.\<close>

definition encoded_parent_read :: "64 word list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "encoded_parent_read words x y =
    bit (words ! ((y div 8) * 4 + x div 8)) ((y mod 8) * 8 + x mod 8)"

lemma rust_encoded_packed_source_cells_finite:
  "list_all (\<lambda>inlet. let cells = rust_source_cells (of_nat inlet);
       words = rust_source_expected (of_nat inlet)
    in list_all (\<lambda>y. list_all (\<lambda>x.
       encoded_parent_read words x y \<longleftrightarrow> (int x, int y) \<in> set cells)
       [0..<32]) [0..<32]) [0..<16]"
  by eval

lemma rust_encoded_authenticated_parent_read:
  fixes words :: "64 word list"
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and x: "x < 32" and y: "y < 32"
  shows "encoded_parent_read words x y \<longleftrightarrow>
    (int x, int y) \<in> set (rust_source_cells (of_nat inlet))"
proof -
  have a: "inlet \<in> set [0..<16]" using inlet by simp
  have b: "y \<in> set [0..<32]" using y by simp
  have c: "x \<in> set [0..<32]" using x by simp
  note packed = rust_encoded_packed_source_cells_finite[unfolded list_all_iff Let_def]
  note row = bspec[OF packed a]
  note col = bspec[OF row b]
  show ?thesis using bspec[OF col c]
    by (simp only: rust_source_expected_def rust_source_admission_exact_patches(3)[OF source])
qed

definition encoded_marker :: "8 word list \<Rightarrow> nat \<Rightarrow> int \<Rightarrow> (int \<times> int)" where
  "encoded_marker frame i shift =
    (let port = rust_glider_ports ! unat (frame ! i)
     in (fst port + 1 + shift, snd port + shift))"

definition encoded_frame_compose :: "8 word list \<Rightarrow> 8 word list \<Rightarrow> 8 word list" where
  "encoded_frame_compose first second = map (\<lambda>i. first ! unat i) second"

lemma rust_encoded_physical_channel_bridge_finite:
  "list_all (\<lambda>prior. list_all (\<lambda>inlet. list_all (\<lambda>f. list_all (\<lambda>g.
    case rust_apply_interval (of_nat inlet) (of_nat prior) f [1,-1,0,0] 8 of
      None \<Rightarrow> False
    | Some (mid, value) \<Rightarrow>
        (case rust_apply_interval mid value g [1,-1,0,0] 8 of
          None \<Rightarrow> False
        | Some (end_channels, final_value) \<Rightarrow>
            list_all (\<lambda>i.
              (bit mid i \<longleftrightarrow> encoded_marker f i 1 \<in>
                set (encoded_shift_cells 1 (rust_source_cells (of_nat inlet)))) \<and>
              (bit end_channels i \<longleftrightarrow> encoded_marker (encoded_frame_compose f g) i 2 \<in>
                set (encoded_shift_cells 2 (rust_source_cells (of_nat inlet))))) [0..<4]))
    encoded_legal_charts) encoded_legal_charts) [0..<16]) [1..<8]"
  by eval

theorem rust_encoded_physical_channel_readouts:
  fixes words :: "64 word list" and seam :: "8 word list"
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8"
    and first: "f \<in> set encoded_legal_charts"
    and second: "g \<in> set encoded_legal_charts"
    and index: "i < 4"
    and step1: "rust_apply_interval (of_nat inlet) (of_nat prior) f [1,-1,0,0] 8 = Some (mid, value)"
    and step2: "rust_apply_interval mid value g [1,-1,0,0] 8 = Some (end_channels, final_value)"
  shows "words = rust_source_pack (rust_source_cells (of_nat inlet)) \<and> seam = [0,1,2,3] \<and>
    (bit mid i \<longleftrightarrow> synchronous_ticks 4
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker f i 1)) \<and>
    (bit end_channels i \<longleftrightarrow> synchronous_ticks 8
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet)))
      (encoded_marker (encoded_frame_compose f g) i 2))"
proof -
  have finite: "(bit mid i \<longleftrightarrow> encoded_marker f i 1 \<in>
      set (encoded_shift_cells 1 (rust_source_cells (of_nat inlet)))) \<and>
    (bit end_channels i \<longleftrightarrow> encoded_marker (encoded_frame_compose f g) i 2 \<in>
      set (encoded_shift_cells 2 (rust_source_cells (of_nat inlet))))"
  proof -
    have a: "prior \<in> set [1..<8]" using prior by simp
    have b: "inlet \<in> set [0..<16]" using inlet by simp
    note cert = rust_encoded_physical_channel_bridge_finite[unfolded list_all_iff]
    note by_prior = bspec[OF cert a]
    note by_input = bspec[OF by_prior b]
    note by_first = bspec[OF by_input first]
    note actual = bspec[OF by_first second]
    show ?thesis using actual step1 step2 index by auto
  qed
  show ?thesis
    using rust_encoded_source_physical_endpoints[OF source inlet seam, where q="encoded_marker f i 1"]
      rust_encoded_source_physical_endpoints[OF source inlet seam, where q="encoded_marker (encoded_frame_compose f g) i 2"]
      finite by blast
qed

theorem rust_encoded_physical_first_hit:
  fixes words :: "64 word list" and seam :: "8 word list"
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8"
    and first: "f \<in> set encoded_legal_charts"
    and second: "g \<in> set encoded_legal_charts"
    and index: "i < 4"
    and step1: "rust_apply_interval (of_nat inlet) (of_nat prior) f [1,-1,0,0] 8 = Some (mid, value)"
    and step2: "rust_apply_interval mid value g [1,-1,0,0] 8 = Some (end_channels, final_value)"
  shows "\<exists>mask4 mask8.
    rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some (value,final_value) \<and>
    rust_mask_fold (of_nat prior) f g [1,-1,0,0] 8 = Some (mask4,mask8) \<and>
    (bit mask4 inlet \<longleftrightarrow> value = 0) \<and>
    (bit mask8 inlet \<longleftrightarrow> value = 0 \<and> final_value = 0) \<and>
    (bit mid i \<longleftrightarrow> synchronous_ticks 4
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker f i 1)) \<and>
    (bit end_channels i \<longleftrightarrow> synchronous_ticks 8
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet)))
      (encoded_marker (encoded_frame_compose f g) i 2)) \<and>
    (rust_two_value_first_hit value final_value = Some 0 \<longleftrightarrow> value \<noteq> 0) \<and>
    (rust_two_value_first_hit value final_value = Some 1 \<longleftrightarrow> value = 0 \<and> final_value \<noteq> 0) \<and>
    (rust_two_value_first_hit value final_value = None \<longleftrightarrow> value = 0 \<and> final_value = 0)"
proof -
  have caller: "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some (value,final_value)"
    using rust_encoded_selected_values_exact[OF prior inlet first second] step1 step2
    by (simp add: rust_sequential_interval_values_def)
  obtain mask4 mask8 where masks:
    "rust_mask_fold (of_nat prior) f g [1,-1,0,0] 8 = Some (mask4,mask8)"
    "bit mask4 inlet \<longleftrightarrow> value = 0"
    "bit mask8 inlet \<longleftrightarrow> value = 0 \<and> final_value = 0"
    using rust_encoded_selected_mask_bits[OF inlet first second caller] by blast
  show ?thesis
    apply (rule exI[where x=mask4], rule exI[where x=mask8])
    using caller masks rust_encoded_physical_channel_readouts[OF source inlet seam prior first second index step1 step2]
    by (auto simp: rust_two_value_first_hit_def)
qed

text \<open>The admitted charts make both interval calls total. The second
request reverses the order of the charts with the same incoming prior; it is
not a reverse-time Life evolution. No successful-step premise is needed.\<close>
lemma rust_encoded_two_steps_total:
  assumes first: "f \<in> set encoded_legal_charts"
    and second: "g \<in> set encoded_legal_charts"
  shows "\<exists>mid first_residue final_channels final_value.
    rust_apply_interval inlet prior f [1,-1,0,0] 8 = Some (mid,first_residue) \<and>
    rust_apply_interval mid first_residue g [1,-1,0,0] 8 = Some (final_channels,final_value)"
proof -
  obtain mid first_residue where step1:
    "rust_apply_interval inlet prior f [1,-1,0,0] 8 = Some (mid,first_residue)"
    using rust_apply_interval_admitted[where input_channels=inlet and input_prior=prior
      and frame=f and covector="[1,-1,0,0]" and modulus=8]
      rust_encoded_legal_chart_bounds[OF first] by auto
  obtain final_channels final_value where step2:
    "rust_apply_interval mid first_residue g [1,-1,0,0] 8 = Some (final_channels,final_value)"
    using rust_apply_interval_admitted[where input_channels=mid and input_prior=first_residue
      and frame=g and covector="[1,-1,0,0]" and modulus=8]
      rust_encoded_legal_chart_bounds[OF second] by auto
  show ?thesis using step1 step2 by blast
qed

theorem rust_encoded_physical_both_order_first_hit:
  fixes words :: "64 word list" and seam :: "8 word list"
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8"
    and first: "f \<in> set encoded_legal_charts"
    and second: "g \<in> set encoded_legal_charts"
    and index: "i < 4"
  shows "\<exists>mid first_residue final_channels final_value reverse_mid reverse_value reverse_last reverse_final
      mask4 mask8 reverse_mask4 reverse_mask8.
    rust_apply_interval (of_nat inlet) (of_nat prior) f [1,-1,0,0] 8 = Some (mid,first_residue) \<and>
    rust_apply_interval mid first_residue g [1,-1,0,0] 8 = Some (final_channels,final_value) \<and>
    rust_apply_interval (of_nat inlet) (of_nat prior) g [1,-1,0,0] 8 = Some (reverse_mid,reverse_value) \<and>
    rust_apply_interval reverse_mid reverse_value f [1,-1,0,0] 8 = Some (reverse_last,reverse_final) \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some (first_residue,final_value) \<and>
    rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 = Some (reverse_value,reverse_final) \<and>
    rust_mask_fold (of_nat prior) f g [1,-1,0,0] 8 = Some (mask4,mask8) \<and>
    rust_mask_fold (of_nat prior) g f [1,-1,0,0] 8 = Some (reverse_mask4,reverse_mask8) \<and>
    (bit mask4 inlet \<longleftrightarrow> first_residue = 0) \<and>
    (bit mask8 inlet \<longleftrightarrow> first_residue = 0 \<and> final_value = 0) \<and>
    (bit reverse_mask4 inlet \<longleftrightarrow> reverse_value = 0) \<and>
    (bit reverse_mask8 inlet \<longleftrightarrow> reverse_value = 0 \<and> reverse_final = 0) \<and>
    (bit mid i \<longleftrightarrow> synchronous_ticks 4
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker f i 1)) \<and>
    (bit final_channels i \<longleftrightarrow> synchronous_ticks 8
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker (encoded_frame_compose f g) i 2)) \<and>
    (bit reverse_mid i \<longleftrightarrow> synchronous_ticks 4
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker g i 1)) \<and>
    (bit reverse_last i \<longleftrightarrow> synchronous_ticks 8
      (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (encoded_marker (encoded_frame_compose g f) i 2)) \<and>
    (rust_two_value_first_hit first_residue final_value = Some 0 \<longleftrightarrow> first_residue \<noteq> 0) \<and>
    (rust_two_value_first_hit first_residue final_value = Some 1 \<longleftrightarrow> first_residue = 0 \<and> final_value \<noteq> 0) \<and>
    (rust_two_value_first_hit first_residue final_value = None \<longleftrightarrow> first_residue = 0 \<and> final_value = 0) \<and>
    (rust_two_value_first_hit reverse_value reverse_final = Some 0 \<longleftrightarrow> reverse_value \<noteq> 0) \<and>
    (rust_two_value_first_hit reverse_value reverse_final = Some 1 \<longleftrightarrow> reverse_value = 0 \<and> reverse_final \<noteq> 0) \<and>
    (rust_two_value_first_hit reverse_value reverse_final = None \<longleftrightarrow> reverse_value = 0 \<and> reverse_final = 0)"
proof -
  obtain mid first_residue final_channels final_value where forward:
    "rust_apply_interval (of_nat inlet) (of_nat prior) f [1,-1,0,0] 8 = Some (mid,first_residue)"
    "rust_apply_interval mid first_residue g [1,-1,0,0] 8 = Some (final_channels,final_value)"
    using rust_encoded_two_steps_total[OF first second, where inlet="of_nat inlet" and prior="of_nat prior"] by blast
  obtain reverse_mid reverse_value reverse_last reverse_final where reverse:
    "rust_apply_interval (of_nat inlet) (of_nat prior) g [1,-1,0,0] 8 = Some (reverse_mid,reverse_value)"
    "rust_apply_interval reverse_mid reverse_value f [1,-1,0,0] 8 = Some (reverse_last,reverse_final)"
    using rust_encoded_two_steps_total[OF second first, where inlet="of_nat inlet" and prior="of_nat prior"] by blast
  have fc: "rust_caller_values (of_nat inlet) (of_nat prior) f g [1,-1,0,0] 8 = Some (first_residue,final_value)"
    using rust_encoded_selected_values_exact[OF prior inlet first second] forward
    by (simp add: rust_sequential_interval_values_def)
  have rc: "rust_caller_values (of_nat inlet) (of_nat prior) g f [1,-1,0,0] 8 = Some (reverse_value,reverse_final)"
    using rust_encoded_selected_values_exact[OF prior inlet second first] reverse
    by (simp add: rust_sequential_interval_values_def)
  obtain a b where fm:
    "rust_mask_fold (of_nat prior) f g [1,-1,0,0] 8 = Some (a,b)"
    "bit a inlet \<longleftrightarrow> first_residue = 0"
    "bit b inlet \<longleftrightarrow> first_residue = 0 \<and> final_value = 0"
    using rust_encoded_selected_mask_bits[OF inlet first second fc] by blast
  obtain c d where rm:
    "rust_mask_fold (of_nat prior) g f [1,-1,0,0] 8 = Some (c,d)"
    "bit c inlet \<longleftrightarrow> reverse_value = 0"
    "bit d inlet \<longleftrightarrow> reverse_value = 0 \<and> reverse_final = 0"
    using rust_encoded_selected_mask_bits[OF inlet second first rc] by blast
  show ?thesis
    apply (rule exI[where x=mid], rule exI[where x=first_residue],
           rule exI[where x=final_channels], rule exI[where x=final_value],
           rule exI[where x=reverse_mid], rule exI[where x=reverse_value],
           rule exI[where x=reverse_last], rule exI[where x=reverse_final])
    apply (rule exI[where x=a], rule exI[where x=b], rule exI[where x=c], rule exI[where x=d])
    using forward reverse fc rc fm rm
      rust_encoded_physical_channel_readouts[OF source inlet seam prior first second index forward]
      rust_encoded_physical_channel_readouts[OF source inlet seam prior second first index reverse]
    by (auto simp: rust_two_value_first_hit_def)
qed

lemma rust_encoded_physical_observations:
  fixes words :: "64 word list" and seam :: "8 word list"
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and inlet: "inlet < 16" and seam: "\<not> rust_encoded_seam_refuses seam"
    and prior: "1 \<le> prior" "prior < 8"
    and first: "f \<in> set encoded_legal_charts"
    and second: "g \<in> set encoded_legal_charts"
    and index: "i < 4"
  obtains mid first_residue last final_residue reverse_mid reverse_first reverse_last reverse_final where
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
  using rust_encoded_physical_both_order_first_hit[OF source inlet seam prior first second index]
  by blast

end
