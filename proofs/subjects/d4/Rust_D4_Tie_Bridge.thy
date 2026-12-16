theory Rust_D4_Tie_Bridge
  imports Rust_D4_Tile_Minimum Rust_D4_Morton Rust_D4_Packed_Physical
begin

text \<open>The scalar packed scan's actual tie bits imply equality of the
physical images on the complete 8 by 8 chart. This theorem does not yet
identify the packed source with a live physical arena node.\<close>

lemma tile_actual_candidates_length [simp]:
  "length (rust_tile_candidates w) = 8"
  by (simp add: rust_tile_candidates_def Let_def)

theorem tile_scan_ties_same_physical_cell:
  fixes w :: "64 word"
  assumes i: "i < 8" and s: "s < 8" and x: "x < 8" and y: "y < 8"
    and tied_i: "bit (snd (tile_scalar_scan (rust_tile_candidates w))) i"
    and tied_s: "bit (snd (tile_scalar_scan (rust_tile_candidates w))) s"
  shows "bit w (morton_address (integer_square_map (rust_d4_action i) 7 (int x,int y))) =
         bit w (morton_address (integer_square_map (rust_d4_action s) 7 (int x,int y)))"
proof -
  have ei: "rust_tile_candidates w ! i = fst (tile_scalar_scan (rust_tile_candidates w))"
    using tied_i tile_scalar_scan_complete_ties[of "rust_tile_candidates w" i] i by simp
  have es: "rust_tile_candidates w ! s = fst (tile_scalar_scan (rust_tile_candidates w))"
    using tied_s tile_scalar_scan_complete_ties[of "rust_tile_candidates w" s] s by simp
  have equal: "rust_morton_level_three i w = rust_morton_level_three s w"
    using ei es tile_candidate_actions[OF i, where w=w] tile_candidate_actions[OF s, where w=w] by simp
  note ci = rust_d4_morton_coordinate[OF i x y, where w=w]
  note cs = rust_d4_morton_coordinate[OF s x y, where w=w]
  show ?thesis using equal ci cs by simp
qed

definition packed_chart :: "(int \<times> int) \<Rightarrow> bool" where
  "packed_chart p \<longleftrightarrow> 0 \<le> fst p \<and> fst p < 8 \<and> 0 \<le> snd p \<and> snd p < 8"

definition packed_word_world :: "64 word \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "packed_word_world w p \<longleftrightarrow> packed_chart p \<and> bit w (morton_address p)"

lemma packed_chart_map:
  assumes "i < 8"
  shows "packed_chart (integer_square_map (rust_d4_action i) 7 p) = packed_chart p"
proof -
  have cases: "i=0 \<or> i=1 \<or> i=2 \<or> i=3 \<or> i=4 \<or> i=5 \<or> i=6 \<or> i=7" using assms by arith
  show ?thesis using cases by (cases p; auto simp: packed_chart_def rust_d4_action_def integer_square_map_def Let_def; linarith)
qed

lemma tile_scan_ties_same_world:
  fixes w :: "64 word"
  assumes i: "i < 8" and s: "s < 8"
    and ti: "bit (snd (tile_scalar_scan (rust_tile_candidates w))) i"
    and ts: "bit (snd (tile_scalar_scan (rust_tile_candidates w))) s"
  shows "packed_word_world w (integer_square_map (rust_d4_action i) 7 p) =
         packed_word_world w (integer_square_map (rust_d4_action s) 7 p)"
proof (cases "packed_chart p")
  case True
  let ?x = "nat (fst p)"
  let ?y = "nat (snd p)"
  have x: "?x < 8" and y: "?y < 8" using True by (auto simp: packed_chart_def)
  have p: "p = (int ?x, int ?y)" using True by (cases p; auto simp: packed_chart_def)
  have images: "packed_chart (integer_square_map (rust_d4_action i) 7 p)"
       "packed_chart (integer_square_map (rust_d4_action s) 7 p)"
    using True packed_chart_map[OF i, of p] packed_chart_map[OF s, of p] by simp_all
  note cells = tile_scan_ties_same_physical_cell[OF i s x y ti ts]
  show ?thesis using images cells p by (simp add: packed_word_world_def)
next
  case False
  then show ?thesis using packed_chart_map[OF i, of p] packed_chart_map[OF s, of p]
    by (simp add: packed_word_world_def)
qed

theorem tile_scan_normalized_owner_is_source:
  fixes w :: "64 word" and s m :: nat and p :: "int \<times> int"
  defines "ties \<equiv> snd (tile_scalar_scan (rust_tile_candidates w))"
  defines "owner \<equiv> \<lambda>p. packed_word_world w (integer_square_map (rust_d4_action s) 7 p)"
  assumes selected: "s < 8" "bit ties s" and mask: "m < 256" and group: "d4_mask_is_subgroup m"
    and generated: "(of_nat m :: 8 word) = rust_packed_stabilizer ties s"
  shows "owner (integer_square_map
      (rust_d4_action (rust_d4_inverse_code (rust_d4_normalized_table ! m ! s))) 7 p) = packed_word_world w p"
proof -
  have physical: "\<And>i p. i < 8 \<Longrightarrow> bit ties i \<Longrightarrow>
      packed_word_world w (integer_square_map (rust_d4_action i) 7 p) =
      packed_word_world w (integer_square_map (rust_d4_action s) 7 p)"
    using tile_scan_ties_same_world[OF _ selected(1), where w=w] selected(2) by (simp add: ties_def)
  have normalized: "packed_word_world w (integer_square_map (rust_d4_action s) 7
      (integer_square_map (rust_d4_action (rust_d4_inverse_code (rust_d4_normalized_table ! m ! s))) 7 p)) = packed_word_world w p"
  proof (rule packed_normalized_owner_is_source[where ties=ties and m=m and s=s])
    show "s < 8" by (rule selected(1))
    show "m < 256" by (rule mask)
    show "d4_mask_is_subgroup m" by (rule group)
    show "(of_nat m :: 8 word) = rust_packed_stabilizer ties s" by (rule generated)
    fix i p
    assume "i < 8" "bit ties i"
    then show "packed_word_world w (integer_square_map (rust_d4_action i) 7 p) =
      packed_word_world w (integer_square_map (rust_d4_action s) 7 p)" by (rule physical)
  qed
  show ?thesis using normalized by (simp add: owner_def)
qed

end
