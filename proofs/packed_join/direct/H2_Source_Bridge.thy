theory H2_Source_Bridge
  imports H2_Base_Certificate Rust_Import Rust_D4_Math
begin

text \<open>The generated Rust definitions come from a bounded AST importer. Its
validation and arithmetic lowering, plus Rust compilation and name resolution,
remain trusted; this theory checks the resulting finite masks against an
independently stated geometric construction.\<close>

definition h2_morton :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "h2_morton x y = ((y div 4 mod 2) * 2 + (x div 4 mod 2)) * 16 +
     ((y div 2 mod 2) * 2 + (x div 2 mod 2)) * 4 + (y mod 2) * 2 + x mod 2"

definition h2_holes_nat :: "(nat \<times> nat) list" where
  "h2_holes_nat = [(2,2), (3,3), (4,4), (5,2)]"

definition h2_actions :: "symmetry list" where
  "h2_actions = [Id, R90, R180, R270, Mirror, AntiDiag, OtherMirror, Diag]"

definition h2_geometric_mask :: "symmetry \<Rightarrow> 64 word" where
  "h2_geometric_mask action = foldl (\<lambda>mask p.
    let q = square_map action 8 p in
      mask OR push_bit (63 - h2_morton (fst q) (snd q)) 1) 0 h2_holes_nat"

lemma h2_imported_base_mask:
  "rust_h2_base_mask = (68856053760 :: 64 word)"
  by eval

lemma h2_imported_masks_match_geometry:
  "rust_h2_masks = map h2_geometric_mask h2_actions"
  by eval

lemma h2_geometric_mask_bits:
  "list_all (\<lambda>action. list_all (\<lambda>x. list_all (\<lambda>y.
      bit (h2_geometric_mask action) (63 - h2_morton x y) =
        ((x,y) \<in> square_map action 8 ` set h2_holes_nat)) [0..<8]) [0..<8]) h2_actions"
  by eval

lemma h2_word_subset_bit:
  fixes bits mask :: "64 word"
  assumes "bits AND NOT mask = 0" "i < 64" "bit bits i"
  shows "bit mask i"
  using arg_cong[OF assms(1), of "\<lambda>w. bit w i"] assms(2,3)
  by (simp add: bit_and_iff bit_not_iff)

lemma h2_imported_guard_has_geometric_action:
  assumes "rust_h2_leaf_empty bits"
  obtains action where "action \<in> set h2_actions"
    "\<And>x y. x < 8 \<Longrightarrow> y < 8 \<Longrightarrow>
       bit bits (63 - h2_morton x y) \<Longrightarrow>
       (x,y) \<in> square_map action 8 ` set h2_holes_nat"
proof -
  from assms obtain action where action: "action \<in> set h2_actions"
    "bits AND NOT (h2_geometric_mask action) = 0"
    unfolding rust_h2_leaf_empty_def h2_imported_masks_match_geometry by auto
  have table: "bit (h2_geometric_mask action) (63 - h2_morton x y) =
      ((x,y) \<in> square_map action 8 ` set h2_holes_nat)"
    if "x < 8" "y < 8" for x y
    using h2_geometric_mask_bits action(1) that by (auto simp: list_all_iff)
  have bound: "63 - h2_morton x y < 64" for x y by arith
  show thesis
  proof (rule that[OF action(1)])
    fix x y assume xy: "x < 8" "y < 8" and bit: "bit bits (63 - h2_morton x y)"
    have "bit (h2_geometric_mask action) (63 - h2_morton x y)"
      by (rule h2_word_subset_bit[OF action(2) bound bit])
    then show "(x,y) \<in> square_map action 8 ` set h2_holes_nat"
      using table[OF xy] by simp
  qed
qed


lemma h2_base_equivalence_is_d4_closed:
  assumes a: "\<And>q. moved_a (integer_square_map action 7 q) = h2_world exterior a q"
    and b: "\<And>q. moved_b (integer_square_map action 7 q) = h2_world exterior b q"
  shows "synchronous_ticks 2 moved_a p = synchronous_ticks 2 moved_b p"
proof -
  let ?q = "integer_square_map (separator_inverse_symmetry action) 7 p"
  have image: "integer_square_map action 7 ?q = p"
    by (rule separator_integer_action_inverse(2))
  have first: "synchronous_ticks 2 moved_a (integer_square_map action 7 ?q) =
      synchronous_ticks 2 (h2_world exterior a) ?q"
    by (rule separator_synchronous_ticks_d4[where s=action and l=7 and moved_world=moved_a and world="h2_world exterior a" and ticks=2, OF a])
  have second: "synchronous_ticks 2 moved_b (integer_square_map action 7 ?q) =
      synchronous_ticks 2 (h2_world exterior b) ?q"
    by (rule separator_synchronous_ticks_d4[where s=action and l=7 and moved_world=moved_b and world="h2_world exterior b" and ticks=2, OF b])
  show ?thesis using first second h2_base_global_two_step[where exterior=exterior and a=a and b=b and p="?q"] image by simp
qed


definition h2_decode_word :: "64 word \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "h2_decode_word bits p \<longleftrightarrow>
    h2_tile p \<and> bit bits (63 - h2_morton (nat (fst p)) (nat (snd p)))"

lemma h2_tile_action:
  "h2_tile (integer_square_map action 7 p) = h2_tile p"
  by (cases action; cases p; auto simp: h2_tile_def integer_square_map_def Let_def; arith)

lemma h2_hole_nat_correspondence:
  "(x,y) \<in> set h2_holes_nat \<longleftrightarrow> h2_hole (int x,int y)"
  by (simp add: h2_holes_nat_def h2_hole_def)

lemma h2_imported_pullback_support:
  assumes guard: "rust_h2_leaf_empty bits"
  obtains action where
    "\<And>p. h2_tile p \<Longrightarrow> h2_decode_word bits (integer_square_map action 7 p) \<Longrightarrow> h2_hole p"
proof -
  from h2_imported_guard_has_geometric_action[OF guard] obtain action where
    support: "\<And>x y. x < 8 \<Longrightarrow> y < 8 \<Longrightarrow>
      bit bits (63 - h2_morton x y) \<Longrightarrow>
      (x,y) \<in> square_map action 8 ` set h2_holes_nat" by blast
  show thesis
  proof (rule that[where action=action])
    fix p assume tile: "h2_tile p" and live: "h2_decode_word bits (integer_square_map action 7 p)"
    have coordinates: "0 \<le> fst p" "fst p < 8" "0 \<le> snd p" "snd p < 8"
      using tile by (auto simp: h2_tile_def)
    let ?x = "nat (fst p)"
    let ?y = "nat (snd p)"
    have p: "p = (int ?x,int ?y)" using coordinates by (cases p) simp
    have xy: "?x < 8" "?y < 8" using coordinates by (simp_all add: nat_less_iff)
    define x where "x = ?x"
    define y where "y = ?y"
    have p: "p = (int x,int y)" and xy: "x < 8" "y < 8"
      using p xy by (simp_all add: x_def y_def)
    let ?q = "square_map action 8 (x,y)"
    have bounds: "fst ?q < 8" "snd ?q < 8" using separator_square8_bounds[OF xy, of action] by auto
    have moved: "integer_square_map action 7 p = (int (fst ?q), int (snd ?q))"
      using separator_square8_coordinates[OF xy, of action] p by simp
    have bit: "bit bits (63 - h2_morton (fst ?q) (snd ?q))"
      using live moved by (simp add: h2_decode_word_def)
    have "?q \<in> square_map action 8 ` set h2_holes_nat"
      using support[OF bounds bit] by simp
    then obtain u v where uv: "(u,v) \<in> set h2_holes_nat" and eq: "?q = square_map action 8 (u,v)"
      by (auto simp: image_iff)
    have uvb: "u < 8" "v < 8" using uv by (auto simp: h2_holes_nat_def)
    have "integer_square_map action 7 p = integer_square_map action 7 (int u,int v)"
      using moved eq separator_square8_coordinates[OF uvb, of action] by simp
    then have "p = (int u,int v)" using separator_integer_action_injective[of action 7] by (meson injD)
    then show "h2_hole p" using uv h2_hole_nat_correspondence by simp
  qed
qed

lemma rust_h2_guard_certificate:
  assumes guard: "rust_h2_leaf_empty bits"
  shows "h2_certificate {p. h2_tile p} (h2_decode_word bits)"
proof -
  from h2_imported_pullback_support[OF guard] obtain action where support:
    "\<And>p. h2_tile p \<Longrightarrow> h2_decode_word bits (integer_square_map action 7 p) \<Longrightarrow> h2_hole p" by blast
  let ?f = "integer_square_map action 7"
  let ?g = "\<lambda>p. h2_decode_word bits (?f p)"
  have cert: "h2_certificate {p. h2_tile p} ?g"
    by (rule h2_base_tile_certificate[OF support])
  show ?thesis
    unfolding h2_certificate_def
  proof (intro allI ext)
    fix exterior :: "(int \<times> int) \<Rightarrow> bool" and p :: "int \<times> int"
    let ?e = "\<lambda>q. exterior (?f q)"
    let ?q = "integer_square_map (separator_inverse_symmetry action) 7 p"
    have image: "?f ?q = p" by (rule separator_integer_action_inverse(2))
    have replace: "h2_replace {p. h2_tile p} (h2_decode_word bits) exterior (?f q) =
        h2_replace {p. h2_tile p} ?g ?e q" for q
      by (simp add: h2_replace_def h2_tile_action)
    have clear: "h2_clear {p. h2_tile p} exterior (?f q) =
        h2_clear {p. h2_tile p} ?e q" for q
      by (simp add: h2_clear_def h2_tile_action)
    have left: "synchronous_ticks 2 (h2_replace {p. h2_tile p} (h2_decode_word bits) exterior) (?f ?q) =
        synchronous_ticks 2 (h2_replace {p. h2_tile p} ?g ?e) ?q"
      by (rule separator_synchronous_ticks_d4[where s=action and l=7 and ticks=2 and moved_world="h2_replace {p. h2_tile p} (h2_decode_word bits) exterior" and world="h2_replace {p. h2_tile p} ?g ?e", OF replace])
    have right: "synchronous_ticks 2 (h2_clear {p. h2_tile p} exterior) (?f ?q) =
        synchronous_ticks 2 (h2_clear {p. h2_tile p} ?e) ?q"
      by (rule separator_synchronous_ticks_d4[where s=action and l=7 and ticks=2 and moved_world="h2_clear {p. h2_tile p} exterior" and world="h2_clear {p. h2_tile p} ?e", OF clear])
    have base: "synchronous_ticks 2 (h2_replace {p. h2_tile p} ?g ?e) ?q =
        synchronous_ticks 2 (h2_clear {p. h2_tile p} ?e) ?q"
      using cert unfolding h2_certificate_def by (metis fun_cong)
    show "synchronous_ticks 2 (h2_replace {p. h2_tile p} (h2_decode_word bits) exterior) p =
        synchronous_ticks 2 (h2_clear {p. h2_tile p} exterior) p"
      using left right base image by simp
  qed
qed

definition dense_index :: "int \<Rightarrow> int \<Rightarrow> nat" where
  "dense_index x y = nat (x mod 8) + 8 * nat (y mod 8)"

definition dense_world :: "64 word \<Rightarrow> h2_cell \<Rightarrow> bool" where
  "dense_world w p = bit w (dense_index (fst p) (snd p))"

definition dense_route :: "nat \<Rightarrow> 64 word \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "dense_route d a b i j = (i < 64 \<and> j < 64 \<and>
    ((bit a i \<and> \<not> bit b i \<and> d \<le> i \<and> i-d=j) \<or>
     (\<not> bit a i \<and> bit b i \<and> i+(8-d)=j)))"

lemma dense_route_at:
  assumes "dense_route d a b i j"
  shows "bit ((push_bit d h AND a) OR (drop_bit (8-d) h AND b)) i = bit h j"
  using assms by (auto simp: dense_route_def bit_and_iff bit_or_iff
    bit_drop_bit_eq bit_push_bit_iff possible_bit_word add.commute)

lemma dense_routes:
  "list_all (\<lambda>x. list_all (\<lambda>y.
    dense_route 1 0xfefefefefefefefe 0x0101010101010101 (dense_index x y) (dense_index (x-1) y) \<and>
    dense_route 2 0xfcfcfcfcfcfcfcfc 0x0303030303030303 (dense_index x y) (dense_index (x-2) y))
    [0..7]) [0..7]"
  by eval

lemma dense_row:
  assumes guard: "rust_periodic_dense w"
  shows "dense_world w (x,y) \<or> (dense_world w (x-1,y) \<and> dense_world w (x-2,y))"
proof -
  have r: "dense_route 1 0xfefefefefefefefe 0x0101010101010101 (dense_index x y) (dense_index (x-1) y) \<and>
    dense_route 2 0xfcfcfcfcfcfcfcfc 0x0303030303030303 (dense_index x y) (dense_index (x-2) y)"
    using dense_routes[unfolded list_all_iff, THEN bspec, of "x mod 8", THEN bspec, of "y mod 8"]
    by (simp add: dense_index_def mod_diff_left_eq)
  have a: "dense_index x y < 64" and b: "dense_index (x-1) y < 64"
    and c: "dense_index (x-2) y < 64" using r unfolding dense_route_def by blast+
  have h: "\<not> bit ((NOT w) AND (rust_dense_one (NOT w) OR rust_dense_two (NOT w))) (dense_index x y)"
    using guard unfolding rust_periodic_dense_def by simp
  have one: "bit (rust_dense_one (NOT w)) (dense_index x y) = bit (NOT w) (dense_index (x-1) y)"
    unfolding rust_dense_one_def by (rule dense_route_at[OF r[THEN conjunct1]])
  have two: "bit (rust_dense_two (NOT w)) (dense_index x y) = bit (NOT w) (dense_index (x-2) y)"
    unfolding rust_dense_two_def by (rule dense_route_at[OF r[THEN conjunct2]])
  show ?thesis using h by (auto simp: bit_and_iff bit_or_iff one two
      dense_world_def bit_not_iff possible_bit_word a b c)
qed

lemma dense_extinct:
  assumes g: "rust_periodic_dense w"
  shows "synchronous_step (dense_world w) = (\<lambda>_. False)"
proof (rule ext)
  fix p :: h2_cell
  obtain x y where p: "p=(x,y)" by (cases p)
  let ?f = "dense_world w"
  let ?row = "\<lambda>z. [?f (x-1,z), ?f (x,z), ?f (x+1,z)]"
  have row: "\<And>z. 2 \<le> length (filter id (?row z))"
  proof -
    fix z
    have a: "?f (x+1,z) \<or> (?f (x,z) \<and> ?f (x-1,z))"
      using dense_row[OF g, of "x+1" z] by simp
    have b: "?f (x,z) \<or> ?f (x-1,z)" using dense_row[OF g, of x z] by blast
    show "2 \<le> length (filter id (?row z))"
      using a b by (cases "?f (x-1,z)"; cases "?f (x,z)"; cases "?f (x+1,z)"; simp_all)
  qed
  have count: "4 \<le> length (filter id (?row (y-1) @ [?f (x-1,y),?f (x+1,y)] @ ?row (y+1)))"
    using row[of "y-1"] row[of "y+1"] by (simp only: filter_append length_append; arith)
  have overcrowded: "\<And>alive ns. 4 \<le> length (filter id ns) \<Longrightarrow> life_rule alive ns = False"
    unfolding life_rule_def by (auto; arith)
  show "synchronous_step ?f p = False"
    using overcrowded[OF count, of "?f (x,y)"] by (simp only: p synchronous_step_def prod.case append.simps)
qed

theorem dense_centered_jump:
  assumes dense: "rust_periodic_dense w"
    and input: "\<And>q. h2_parent_box m q \<Longrightarrow> board q = dense_world w q"
    and crop: "h2_centered_crop m p" and time: "int n \<le> m" "0 < n"
  shows "\<not> synchronous_ticks n board p"
proof -
  have local_eq: "synchronous_ticks n board p = synchronous_ticks n (dense_world w) p"
    by (rule h2_ticks_locality) (use input h2_centered_halo[OF crop time(1)] in blast)
  have "synchronous_ticks n (dense_world w) = (\<lambda>_. False)"
    using h2_ticks_add[of "n-1" 1 "dense_world w"] time(2)
    by (simp add: dense_extinct[OF dense] h2_zero_world)
  with local_eq show ?thesis by simp
qed

text \<open>The child reader uses physical (framed) quadrants, not orbit IDs.
The cell accessor and packer must agree at the base of the recursion.\<close>
fun dense_read :: "(nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> 64 word) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> h2_cell \<Rightarrow> bool" where
  "dense_read child pack 0 node p = dense_world (pack node) p"
| "dense_read child pack (Suc d) node p = (let w = 8 * (2::int)^d;
    i = (if fst p < w then 0 else 1) + (if snd p < w then 0 else 2)
    in dense_read child pack d (child node i) (fst p mod w,snd p mod w))"

lemma dense_tile_repeat:
  assumes found: "rust_dense_descent child d node = Some leaf"
  shows "dense_read child pack d node p = dense_world (pack leaf) p"
  using found
proof (induction d arbitrary: node p)
  case 0 then show ?case by simp
next
  case (Suc d)
  have eq: "child node 1 = child node 0" "child node 2 = child node 0" "child node 3 = child node 0"
    and next_tile: "rust_dense_descent child d (child node 0) = Some leaf"
    using Suc.prems by (auto split: if_splits)
  have period: "\<And>x. (x mod (8 * (2::int)^d)) mod 8 = x mod 8"
    by (rule mod_mod_cancel) simp
  note same = eq[unfolded numeral_2_eq_2 numeral_3_eq_3 One_nat_def]
  show ?case
    by (simp add: Let_def same eq Suc.IH[OF next_tile] dense_world_def dense_index_def period split: if_splits)
qed

theorem rust_dense_result_crop:
  assumes hit: "rust_dense_result interface8 child pack root population level k = Some output"
    and arena: "\<And>q. h2_parent_box (int (2 ^ (level-2) :: nat)) q \<Longrightarrow>
        board q = dense_read child pack (level-3) root q"
    and center: "h2_centered_crop (int (2 ^ (level-2) :: nat)) p"
  shows "output = level - 1 \<and> \<not> synchronous_ticks (2 ^ k) board p"
proof -
  obtain leaf where found: "rust_dense_descent child (level-3) root = Some leaf"
    and dense: "rust_periodic_dense (pack leaf)" and result: "output = level-1"
    and bounds: "3 \<le> level" "1 \<le> k" "k \<le> level - 2"
    using hit unfolding rust_dense_result_def by (auto split: if_splits option.splits)
  have eq: "\<And>q. h2_parent_box (int (2 ^ (level-2) :: nat)) q \<Longrightarrow> board q = dense_world (pack leaf) q"
    by (simp only: arena dense_tile_repeat[OF found])
  show ?thesis using result dense_centered_jump[OF dense eq center h2_power_horizon(2)[OF bounds]] by simp
qed

theorem rust_dense_profile_fallback:
  "rust_dense_result False child pack root population level k = None"
  by (simp add: rust_dense_result_def)

theorem rust_dense_publication:
  assumes "rust_dense_result interface8 child pack root population level k = Some output"
  shows "rust_dense_publish cancelled_before cancelled_after empty_at dead output =
    (if cancelled_before \<or> cancelled_after then dead else empty_at (level-1))"
  using assms unfolding rust_dense_result_def rust_dense_publish_def
  by (auto simp: Let_def split: if_splits option.splits)

end
