theory Rust_Candidate_Fold
  imports Rust_Candidate_Geometry Rust_Separator_Center
begin

text \<open>The body below is imported from the candidate's mutable Rust loop.
This result covers its individual word update, not its joined step or crop.\<close>

lemma rust_candidate_add_refines_circuit:
  "rust_candidate_add planes contribution = add_word planes contribution"
proof -
  obtain a b c where "planes = (a,b,c)" by (cases planes) auto
  then show ?thesis by (simp add: rust_candidate_add_def add_word_def Let_def)
qed

lemma rust_candidate_tile_saturated_fold:
  "rust_candidate_tile tile horizontal vertical diagonal =
    (let h1 = rust_scalar_h1 tile;
         counts = foldl add_word (fst (snd h1))
           (rust_candidate_neighbors horizontal vertical diagonal)
     in rust_candidate_tile_result (snd (snd h1)) (fst h1) counts)"
proof -
  have adds: "rust_candidate_add = add_word"
    by (rule ext)+ (rule rust_candidate_add_refines_circuit)
  show ?thesis by (simp only: rust_candidate_tile_def adds)
qed

lemma candidate_result_is_boundary_result:
  "rust_candidate_tile_result inner outer (a,b,c) =
    rust_separator_boundary_result inner a b c outer"
  by (simp add: rust_candidate_tile_result_def rust_separator_boundary_result_def
      rust_separator_border_def)

lemma capped_border_life:
  fixes n k :: nat
  shows "(min 4 (min 4 n + k) = 3 \<or> (alive \<and> min 4 (min 4 n + k) = 2)) =
         (n + k = 3 \<or> (alive \<and> n + k = 2))"
  by (auto simp: min_def; arith)

lemma rust_candidate_tile_boundary_cell:
  fixes tile h v d :: "64 word" and x y :: nat
  assumes xy: "x < 8" "y < 8" and boundary: "square_border 8 (x,y)"
  shows "bit (rust_candidate_tile tile h v d) (y * 8 + x) =
    life_rule (finite_tile_grid tile (int x,int y))
      ([finite_tile_grid tile (int x - 1,int y), finite_tile_grid tile (int x + 1,int y),
        finite_tile_grid tile (int x,int y - 1), finite_tile_grid tile (int x,int y + 1),
        finite_tile_grid tile (int x - 1,int y - 1), finite_tile_grid tile (int x - 1,int y + 1),
        finite_tile_grid tile (int x + 1,int y - 1), finite_tile_grid tile (int x + 1,int y + 1)] @
       replicate (length (filter (\<lambda>w. bit w (y * 8 + x)) (rust_candidate_neighbors h v d))) True)"
proof -
  let ?i = "y * 8 + x"
  let ?inside = "[finite_tile_grid tile (int x - 1,int y), finite_tile_grid tile (int x + 1,int y),
    finite_tile_grid tile (int x,int y - 1), finite_tile_grid tile (int x,int y + 1),
    finite_tile_grid tile (int x - 1,int y - 1), finite_tile_grid tile (int x - 1,int y + 1),
    finite_tile_grid tile (int x + 1,int y - 1), finite_tile_grid tile (int x + 1,int y + 1)]"
  let ?ns = "rust_candidate_neighbors h v d"
  have range: "?i < 64" using xy by arith
  have border: "bit rust_separator_border ?i"
    using imported_border_mask_geometry[OF xy] boundary by simp
  obtain outer a b c inner where h1: "rust_scalar_h1 tile = (outer,(a,b,c),inner)"
    by (cases "rust_scalar_h1 tile") auto
  obtain p q r where folded: "foldl add_word (a,b,c) ?ns = (p,q,r)"
    by (cases "foldl add_word (a,b,c) ?ns") auto
  have count: "decode_planes (plane_at ?i (p,q,r)) =
      min 4 (decode_planes (plane_at ?i (a,b,c)) + length (filter (\<lambda>w. bit w ?i) ?ns))"
    using fold_word_bits[OF range, where s="(a,b,c)" and ns="?ns"]
    by (simp add: folded decode_fold_plane filter_map)
  have h1_count: "decode_planes (plane_at ?i (a,b,c)) = min 4 (length (filter id ?inside))"
    using imported_h1_border_count(2)[OF range border, where bits=tile]
    by (simp only: h1 fst_conv snd_conv tile_neighbour_wiring[OF xy, where tile=tile])
  have outer: "bit outer ?i = bit tile ?i"
    using imported_h1_border_count(1)[OF range border, where bits=tile] h1 by simp
  have interior: "\<not> bit inner ?i"
    using imported_h1_border_interior_zero[OF xy boundary, where tile=tile] h1 by simp
  have result: "rust_candidate_tile tile h v d = rust_separator_boundary_result inner p q r outer"
    by (simp add: rust_candidate_tile_saturated_fold h1 folded candidate_result_is_boundary_result Let_def)
  have bit_rule: "bit (rust_candidate_tile tile h v d) ?i =
      (decode_planes (plane_at ?i (p,q,r)) = 3 \<or>
       (bit outer ?i \<and> decode_planes (plane_at ?i (p,q,r)) = 2))"
    unfolding result by (rule imported_boundary_rule[OF range border interior])
  have center: "finite_tile_grid tile (int x,int y) = bit tile ?i"
    using xy by (simp add: finite_tile_grid_def)
  have extra: "length (filter id (replicate n True)) = n" for n by simp
  show ?thesis
    by (simp only: bit_rule count h1_count outer center life_rule_def filter_append
          length_append extra capped_border_life)
qed

lemma rust_candidate_tile_interior_cell:
  fixes tile h v d :: "64 word" and x y :: nat
  assumes xy: "x < 8" "y < 8" and interior: "\<not> square_border 8 (x,y)"
  shows "bit (rust_candidate_tile tile h v d) (y * 8 + x) =
    synchronous_step (finite_tile_grid tile) (int x,int y)"
proof -
  let ?i = "y * 8 + x"
  have bounds: "0 < x" "x < 7" "0 < y" "y < 7"
    using xy interior unfolding square_border_def by auto
  have not_border: "\<not> bit rust_separator_border ?i"
    using imported_border_mask_geometry[OF xy] interior by simp
  obtain outer a b c inner where h1: "rust_scalar_h1 tile = (outer,(a,b,c),inner)"
    by (cases "rust_scalar_h1 tile") auto
  obtain p q r where folded: "foldl add_word (a,b,c) (rust_candidate_neighbors h v d) = (p,q,r)"
    by (cases "foldl add_word (a,b,c) (rust_candidate_neighbors h v d)") auto
  have result: "rust_candidate_tile tile h v d = rust_separator_boundary_result inner p q r outer"
    by (simp add: rust_candidate_tile_saturated_fold h1 folded candidate_result_is_boundary_result Let_def)
  have "bit (rust_candidate_tile tile h v d) ?i = bit inner ?i"
    unfolding result using not_border
    by (simp add: rust_separator_boundary_result_def bit_or_iff bit_and_iff)
  also have "... = synchronous_step (finite_tile_grid tile) (int x,int y)"
    using imported_h1_interior_grid[OF bounds, where tile=tile] h1 by simp
  finally show ?thesis .
qed

lemma rust_candidate_tile_matches_separator_if_external_counts_match:
  fixes tile h v d :: "64 word" and ports :: "8 word list"
  assumes length: "length ports = 36"
    and binary: "\<And>p. p \<in> set ports \<Longrightarrow> unat p \<le> 1"
    and counts: "\<And>x y. x < 8 \<Longrightarrow> y < 8 \<Longrightarrow> square_border 8 (x,y) \<Longrightarrow>
      unat (rust_separator_port_counts ports ! (y * 8 + x)) =
        length (filter (\<lambda>w. bit w (y * 8 + x)) (rust_candidate_neighbors h v d))"
  shows "rust_separator_step_8 tile 1 ports = Some (rust_candidate_tile tile h v d)"
proof -
  let ?counts = "rust_separator_port_counts ports"
  have admissible: "admissible_external_counts ?counts"
    by (rule imported_port_counts_admissible[OF length binary])
  have origin: "square_border 8 (0,0)" by (simp add: square_border_def)
  obtain bits_out where stepped: "rust_separator_step_counts tile 1 ?counts = Some bits_out"
    using imported_count_step_boundary_cell[OF admissible, where x=0 and y=0 and tile=tile]
      origin by auto
  have no_large: "\<not> (\<exists>p\<in>set ports. unat p > 1)"
  proof
    assume "\<exists>p\<in>set ports. unat p > 1"
    then obtain p where member: "p \<in> set ports" and large: "unat p > 1" by blast
    have "unat p \<le> 1" by (rule binary[OF member])
    with large show False by arith
  qed
  have step: "rust_separator_step_8 tile 1 ports = Some bits_out"
    using stepped length no_large by (simp add: rust_separator_step_8_def)
  have point: "bit bits_out (y * 8 + x) = bit (rust_candidate_tile tile h v d) (y * 8 + x)"
    if xy: "x < 8" "y < 8" for x y
  proof (cases "square_border 8 (x,y)")
    case True
    obtain selected where selected: "rust_separator_step_counts tile 1 ?counts = Some selected"
      "bit selected (y * 8 + x) = life_rule (finite_tile_grid tile (int x,int y))
        ([finite_tile_grid tile (int x - 1,int y), finite_tile_grid tile (int x + 1,int y),
          finite_tile_grid tile (int x,int y - 1), finite_tile_grid tile (int x,int y + 1),
          finite_tile_grid tile (int x - 1,int y - 1), finite_tile_grid tile (int x - 1,int y + 1),
          finite_tile_grid tile (int x + 1,int y - 1), finite_tile_grid tile (int x + 1,int y + 1)] @
         replicate (unat (?counts ! (y * 8 + x))) True)"
      using imported_count_step_boundary_cell[OF admissible xy True, where tile=tile] by blast
    show ?thesis using selected stepped counts[OF xy True]
      rust_candidate_tile_boundary_cell[OF xy True, where tile=tile and h=h and v=v and d=d] by simp
  next
    case False
    obtain selected where selected: "rust_separator_step_counts tile 1 ?counts = Some selected"
      "bit selected (y * 8 + x) = synchronous_step (finite_tile_grid tile) (int x,int y)"
      using imported_count_step_interior_cell[OF admissible xy False, where tile=tile] by blast
    show ?thesis using selected stepped
      rust_candidate_tile_interior_cell[OF xy False, where tile=tile and h=h and v=v and d=d] by simp
  qed
  have equal: "bits_out = rust_candidate_tile tile h v d"
  proof (rule bit_eqI)
    fix i assume possible: "possible_bit TYPE(64 word) i"
    have range: "i < 64" using possible by simp
    have x: "i mod 8 < 8" by simp
    have y: "i div 8 < 8" using range by arith
    have i: "i div 8 * 8 + i mod 8 = i" by simp
    show "bit bits_out i = bit (rust_candidate_tile tile h v d) i"
      using point[OF x y] i by simp
  qed
  show ?thesis using step equal by simp
qed

lemma rust_candidate_joined_step_length:
  "length (rust_candidate_joined_step children) = 4"
  by (simp add: rust_candidate_joined_step_def rust_candidate_wiring_def)

lemma rust_candidate_crop_matches_ordered:
  "rust_candidate_crop a b c d = rust_separator_crop a b c d"
  by (simp only: rust_candidate_crop_def rust_separator_crop_def)

lemma rust_candidate_center_rejects_unsupported:
  assumes "ticks \<noteq> 1" "ticks \<noteq> 2"
  shows "rust_candidate_center children ticks = None"
  using assms by (simp add: rust_candidate_center_def)

text \<open>The following composition is conditional on the remaining
arbitrary-word joined-step refinement. It is not a proof of that refinement.\<close>

lemma rust_candidate_ticks_agree_if_join_refines:
  assumes join: "\<And>xs. length xs = 4 \<Longrightarrow>
      rust_joined_step xs = Some (rust_candidate_joined_step xs)"
    and len: "length children = 4"
  shows "rust_separator_ticks n children = Some (rust_candidate_ticks n children)"
  using len
proof (induction n arbitrary: children)
  case 0
  then show ?case by simp
next
  case (Suc n)
  have step: "rust_joined_step children = Some (rust_candidate_joined_step children)"
    by (rule join[OF Suc.prems])
  have length_next: "length (rust_candidate_joined_step children) = 4"
    by (rule rust_candidate_joined_step_length)
  show ?case using Suc.IH[OF length_next] by (simp only: rust_separator_ticks.simps rust_candidate_ticks.simps step option.case)
qed

lemma rust_candidate_center_agrees_if_join_refines:
  assumes join: "\<And>xs. length xs = 4 \<Longrightarrow>
      rust_joined_step xs = Some (rust_candidate_joined_step xs)"
    and len: "length children = 4"
  shows "rust_candidate_center children ticks = rust_separator_center children ticks"
  using rust_candidate_ticks_agree_if_join_refines[OF join len, of "unat ticks"] len
  by (simp add: rust_candidate_center_def rust_separator_center_def
      rust_candidate_crop_matches_ordered Let_def)

end
