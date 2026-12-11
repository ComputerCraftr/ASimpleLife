theory Rust_Separator_Core
  imports Rust_Import "Packed_Join.Separator_Circuit" "Packed_Join.Separator_Geometry"
begin

unbundle bit_operations_syntax

text \<open>These statements refer to terms emitted from the checked-out Rust
syntax and implementation-independent Life and square-geometry definitions.\<close>

definition imported_port_position :: "nat \<Rightarrow> nat \<times> nat" where
  "imported_port_position i = (case rust_port_position (of_nat i :: 64 word) of
    (x,y) \<Rightarrow> (unat x, unat y))"

definition packed_parent_grid :: "64 word list \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "packed_parent_grid children p \<longleftrightarrow>
    parent_box p \<and> (let x = nat (fst p); y = nat (snd p)
      in bit (children ! ((y div 8) * 2 + x div 8)) ((y mod 8) * 8 + x mod 8))"

definition imported_port_index :: "nat \<times> nat \<Rightarrow> nat" where
  "imported_port_index p = (case p of (x,y) \<Rightarrow>
    unat (rust_port_index (of_nat x) (of_nat y)))"

lemma imported_positions_table:
  "map imported_port_position [0..<36] = map (border_port 10) [0..<36]"
  by eval

lemma imported_indices_table:
  "map (imported_port_index \<circ> border_port 10) [0..<36] = [0..<36]"
  by eval

lemma imported_port_position_geometry:
  assumes "i < 36"
  shows "imported_port_position i = border_port 10 i"
  using arg_cong[OF imported_positions_table, of "\<lambda>xs. xs ! i"] assms by simp

lemma imported_port_index_geometry:
  assumes "square_border 10 (x,y)"
  shows "imported_port_index (x,y) = border_index 10 (x,y)"
proof -
  let ?i = "border_index 10 (x,y)"
  have range: "?i < 36" and inverse: "border_port 10 ?i = (x,y)"
    using border_index_bijection[of 10 x y] assms by auto
  have "imported_port_index (border_port 10 ?i) = ?i"
    using arg_cong[OF imported_indices_table, of "\<lambda>xs. xs ! ?i"] range by simp
  then show ?thesis using inverse by simp
qed

lemma imported_joined_port_index_bounds:
  fixes quadrant index :: nat
  assumes "quadrant < 4" "index < 36"
  defines "px \<equiv> fst (imported_port_position index)"
    and "py \<equiv> snd (imported_port_position index)"
    and "gx \<equiv> (quadrant mod 2) * 8 + fst (imported_port_position index)"
    and "gy \<equiv> (quadrant div 2) * 8 + snd (imported_port_position index)"
  shows "px < 10" "py < 10" "gx \<le> 17" "gy \<le> 17"
    and "1 \<le> gx \<and> gx \<le> 16 \<and> 1 \<le> gy \<and> gy \<le> 16 \<Longrightarrow>
      (((gy - 1) div 8) * 2 + (gx - 1) div 8 < 4 \<and>
       ((gy - 1) mod 8) * 8 + (gx - 1) mod 8 < 64)"
proof -
  have border: "square_border 10 (imported_port_position index)"
    using border_port_bijection(1)[of 10 index] imported_port_position_geometry[OF assms(2)]
      assms(2) by simp
  show "px < 10" "py < 10" using border unfolding px_def py_def square_border_def by auto
  then show "gx \<le> 17" "gy \<le> 17" using assms(1) unfolding gx_def gy_def px_def py_def by arith+
  assume inside: "1 \<le> gx \<and> gx \<le> 16 \<and> 1 \<le> gy \<and> gy \<le> 16"
  have xdiv: "(gx - 1) div 8 < 2" using inside
    by (simp add: div_less_iff_less_mult; arith)
  have ydiv: "(gy - 1) div 8 < 2" using inside
    by (simp add: div_less_iff_less_mult; arith)
  have xmod: "(gx - 1) mod 8 < 8" and ymod: "(gy - 1) mod 8 < 8" by simp_all
  show "((gy - 1) div 8) * 2 + (gx - 1) div 8 < 4 \<and>
      ((gy - 1) mod 8) * 8 + (gx - 1) mod 8 < 64"
    using xdiv ydiv xmod ymod by arith
qed

lemma imported_saturated_add:
  fixes a b c lane :: "64 word"
  shows "rust_separator_add_planes a b c lane = add_word (a,b,c) lane"
  by (simp add: rust_separator_add_planes_def add_word_def Let_def)

lemma imported_saturated_add_count:
  fixes a b c lane :: "64 word" and count :: "8 word"
  shows "rust_separator_add_count a b c lane count =
    foldl (\<lambda>planes n. if n < unat count then add_word planes lane else planes)
      (a,b,c) [0..<8]"
  unfolding rust_separator_add_count_def
proof (rule foldl_cong[OF refl refl])
  fix planes :: "64 word \<times> 64 word \<times> 64 word" and n :: nat
  assume "n \<in> set [0..<8]"
  obtain p q r where planes: "planes = (p,q,r)" by (cases planes) auto
  show "(if n < unat count then (case planes of (x,y,z) \<Rightarrow>
      rust_separator_add_planes x y z lane) else planes) =
    (if n < unat count then add_word planes lane else planes)"
    unfolding planes by (simp only: case_prod_conv imported_saturated_add)
qed

lemma imported_saturated_add_count_replicate:
  fixes a b c lane :: "64 word" and count :: "8 word"
  assumes "unat count \<le> 8"
  shows "rust_separator_add_count a b c lane count =
    foldl add_word (a,b,c) (replicate (unat count) lane)"
proof -
  have cases: "unat count = 0 \<or> unat count = 1 \<or> unat count = 2 \<or>
      unat count = 3 \<or> unat count = 4 \<or> unat count = 5 \<or>
      unat count = 6 \<or> unat count = 7 \<or> unat count = 8"
    using assms by arith
  show ?thesis using cases
    by (elim disjE; simp add: imported_saturated_add_count upt_rec eval_nat_numeral)
qed

lemma imported_saturated_count_bit:
  fixes a b c lane :: "64 word" and count :: "8 word"
  assumes "i < 64" "unat count \<le> 8"
  shows "plane_at i (rust_separator_add_count a b c lane count) =
    foldl add_plane (plane_at i (a,b,c)) (replicate (unat count) (bit lane i))"
  unfolding imported_saturated_add_count_replicate[OF assms(2)]
  by (simp only: fold_word_bits[OF assms(1)] map_replicate)

lemma imported_boundary_rule:
  fixes interior a b c outer :: "64 word"
  assumes range: "i < 64" and exterior: "bit rust_separator_border i"
    and interior: "\<not> bit interior i"
  shows "bit (rust_separator_boundary_result interior a b c outer) i =
    (decode_planes (plane_at i (a,b,c)) = 3 \<or>
      (bit outer i \<and> decode_planes (plane_at i (a,b,c)) = 2))"
proof -
  have circuit: "bit ((NOT c AND b) AND (a OR outer)) i =
    (decode_planes (plane_at i (a,b,c)) = 3 \<or>
      (bit outer i \<and> decode_planes (plane_at i (a,b,c)) = 2))"
    using word_result_bit[OF range, where alive=outer and s="(a,b,c)"]
      saturated_plane_rule[where s="plane_at i (a,b,c)" and alive="bit outer i"]
    by simp
  show ?thesis using circuit exterior interior
    by (simp add: rust_separator_boundary_result_def bit_and_iff bit_or_iff)
qed

lemma imported_h1_interior_neighbours:
  fixes bits :: "64 word"
  assumes "i < 64"
  defines "west \<equiv> push_bit 1 bits AND 18374403900871474942"
    and "east \<equiv> drop_bit 1 bits AND 9187201950435737471"
  shows "bit (snd (snd (rust_scalar_h1 bits))) i =
    (bit (35604928818740736 :: 64 word) i \<and>
      life_rule (bit bits i) (map (\<lambda>n. bit n i)
        [west,east,push_bit 8 bits,drop_bit 8 bits,push_bit 8 west,drop_bit 8 west,
         push_bit 8 east,drop_bit 8 east]))"
proof -
  have rule: "bit (case foldl add_word (0,0,0)
      [west,east,push_bit 8 bits,drop_bit 8 bits,push_bit 8 west,drop_bit 8 west,
       push_bit 8 east,drop_bit 8 east] of
        (a,b,c) \<Rightarrow> (NOT c AND b) AND (a OR bits)) i =
    life_rule (bit bits i) (map (\<lambda>n. bit n i)
      [west,east,push_bit 8 bits,drop_bit 8 bits,push_bit 8 west,drop_bit 8 west,
       push_bit 8 east,drop_bit 8 east])"
    by (rule word_eight_neighbours[OF assms(1)])
  have final_node: "rust_h1_node_98 bits = rust_h1_node_2 bits AND rust_h1_node_97 bits"
    by (rule rust_h1_node_98_def)
  show ?thesis using rule unfolding west_def east_def
    supply nodes = rust_h1_nodes[of bits, symmetric]
    by (simp only: rust_scalar_h1_def add_word_def Let_def foldl_Cons foldl_Nil
        case_prod_conv snd_conv bit_and_iff nodes;
        simp only: final_node bit_and_iff)
qed

lemma imported_h1_border_count:
  fixes bits :: "64 word"
  assumes "i < 64" "bit rust_separator_border i"
  defines "west \<equiv> push_bit 1 bits AND 18374403900871474942"
    and "east \<equiv> drop_bit 1 bits AND 9187201950435737471"
  shows "bit (fst (rust_scalar_h1 bits)) i = bit bits i"
    and "decode_planes (plane_at i (fst (snd (rust_scalar_h1 bits)))) =
      min 4 (length (filter id (map (\<lambda>n. bit n i)
        [west,east,push_bit 8 bits,drop_bit 8 bits,push_bit 8 west,drop_bit 8 west,
         push_bit 8 east,drop_bit 8 east])))"
proof -
  have count: "decode_planes (plane_at i (foldl add_word (0,0,0)
      [west,east,push_bit 8 bits,drop_bit 8 bits,push_bit 8 west,drop_bit 8 west,
       push_bit 8 east,drop_bit 8 east])) =
    min 4 (length (filter id (map (\<lambda>n. bit n i)
      [west,east,push_bit 8 bits,drop_bit 8 bits,push_bit 8 west,drop_bit 8 west,
       push_bit 8 east,drop_bit 8 east])))"
    by (rule saturated_word_neighbour_count[OF assms(1)])
  show "bit (fst (rust_scalar_h1 bits)) i = bit bits i"
    using assms(2) by (simp add: rust_scalar_h1_def rust_h1_node_90_def
        rust_h1_node_1_def rust_separator_border_def bit_and_iff)
  have border: "bit (18411139144890810879 :: 64 word) i"
    using assms(2) by (simp only: rust_separator_border_def)
  show "decode_planes (plane_at i (fst (snd (rust_scalar_h1 bits)))) =
      min 4 (length (filter id (map (\<lambda>n. bit n i)
        [west,east,push_bit 8 bits,drop_bit 8 bits,push_bit 8 west,drop_bit 8 west,
         push_bit 8 east,drop_bit 8 east])))"
    using count unfolding west_def east_def
    supply nodes = rust_h1_nodes[of bits, symmetric]
    by (simp only: rust_scalar_h1_def add_word_def
        Let_def foldl_Cons foldl_Nil case_prod_conv fst_conv snd_conv plane_at_def
        bit_and_iff border simp_thms nodes;
        simp only: rust_h1_node_91_def rust_h1_node_92_def rust_h1_node_93_def
          rust_h1_node_1_def bit_and_iff border simp_thms)
qed

lemma imported_h1_border_planes_valid:
  fixes bits :: "64 word"
  assumes "i < 64" "bit rust_separator_border i"
  shows "valid_saturated_planes (plane_at i (fst (snd (rust_scalar_h1 bits))))"
proof -
  let ?west = "push_bit 1 bits AND 18374403900871474942"
  let ?east = "drop_bit 1 bits AND 9187201950435737471"
  have valid: "valid_saturated_planes (plane_at i (foldl add_word (0,0,0)
      [?west,?east,push_bit 8 bits,drop_bit 8 bits,push_bit 8 ?west,drop_bit 8 ?west,
       push_bit 8 ?east,drop_bit 8 ?east]))"
    by (rule zero_word_fold_valid[OF assms(1)])
  have border: "bit (18411139144890810879 :: 64 word) i"
    using assms(2) by (simp only: rust_separator_border_def)
  show ?thesis using valid
    supply nodes = rust_h1_nodes[of bits, symmetric]
    by (simp only: rust_scalar_h1_def add_word_def Let_def foldl_Cons foldl_Nil
        case_prod_conv fst_conv snd_conv plane_at_def bit_and_iff border simp_thms nodes;
        simp only: rust_h1_node_91_def rust_h1_node_92_def rust_h1_node_93_def
          rust_h1_node_1_def bit_and_iff border simp_thms)
qed

lemma imported_h1_interior_planes_zero:
  fixes bits :: "64 word"
  assumes "\<not> bit rust_separator_border i"
  shows "plane_at i (fst (snd (rust_scalar_h1 bits))) = (False,False,False)"
  using assms
  by (simp only: rust_scalar_h1_def rust_h1_node_91_def rust_h1_node_92_def
      rust_h1_node_93_def rust_h1_node_1_def rust_separator_border_def
      fst_conv snd_conv plane_at_def case_prod_conv bit_and_iff; simp)

lemma life_rule_neighbour_order:
  "life_rule alive [w,e,n,s,nw,sw,ne,se] =
    life_rule alive [nw,n,ne,w,e,sw,s,se]"
  by (cases alive; cases w; cases e; cases n; cases s; cases nw; cases sw; cases ne; cases se;
      simp add: life_rule_def)

definition finite_tile_grid :: "64 word \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "finite_tile_grid tile p \<longleftrightarrow>
    0 \<le> fst p \<and> fst p < 8 \<and> 0 \<le> snd p \<and> snd p < 8 \<and>
      bit tile (nat (snd p) * 8 + nat (fst p))"

definition finite_halo_grid :: "64 word \<Rightarrow> 8 word list \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "finite_halo_grid tile ports p \<longleftrightarrow>
    finite_tile_grid tile p \<or>
    ((-1 \<le> fst p \<and> fst p \<le> 8 \<and> -1 \<le> snd p \<and> snd p \<le> 8) \<and>
      (fst p = -1 \<or> fst p = 8 \<or> snd p = -1 \<or> snd p = 8) \<and>
      bit (ports ! border_index 10 (nat (fst p + 1), nat (snd p + 1))) 0)"

lemma grid_west_mask_bit:
  assumes "i < 64"
  shows "bit (18374403900871474942 :: 64 word) i = (i mod 8 \<noteq> 0)"
proof -
  have table: "map (\<lambda>j. bit (18374403900871474942 :: 64 word) j) [0..<64] =
      map (\<lambda>j. j mod 8 \<noteq> 0) [0..<64]" by eval
  show ?thesis using arg_cong[OF table, of "\<lambda>xs. xs ! i"] assms by (simp only: nth_map length_upt diff_zero nth_upt add_0_left)
qed

lemma grid_east_mask_bit:
  assumes "i < 64"
  shows "bit (9187201950435737471 :: 64 word) i = (i mod 8 \<noteq> 7)"
proof -
  have table: "map (\<lambda>j. bit (9187201950435737471 :: 64 word) j) [0..<64] =
      map (\<lambda>j. j mod 8 \<noteq> 7) [0..<64]" by eval
  show ?thesis using arg_cong[OF table, of "\<lambda>xs. xs ! i"] assms by (simp only: nth_map length_upt diff_zero nth_upt add_0_left)
qed

lemma grid_west_mask_bit_all:
  "bit (18374403900871474942 :: 64 word) i = (i < 64 \<and> i mod 8 \<noteq> 0)"
proof (cases "i < 64")
  case True
  then show ?thesis by (simp only: grid_west_mask_bit simp_thms)
next
  case False
  have bound: "bit (18374403900871474942 :: 64 word) i \<Longrightarrow> i < 64"
  proof -
    assume bit: "bit (18374403900871474942 :: 64 word) i"
    show "i < 64" using bit_imp_le_length[OF bit] by simp
  qed
  show ?thesis using False bound by (simp only: simp_thms; blast)
qed

lemma grid_east_mask_bit_all:
  "bit (9187201950435737471 :: 64 word) i = (i < 64 \<and> i mod 8 \<noteq> 7)"
proof (cases "i < 64")
  case True
  then show ?thesis by (simp only: grid_east_mask_bit simp_thms)
next
  case False
  have bound: "bit (9187201950435737471 :: 64 word) i \<Longrightarrow> i < 64"
  proof -
    assume bit: "bit (9187201950435737471 :: 64 word) i"
    show "i < 64" using bit_imp_le_length[OF bit] by simp
  qed
  show ?thesis using False bound by (simp only: simp_thms; blast)
qed

lemma grid_interior_mask_bit:
  assumes "i < 64"
  shows "bit (35604928818740736 :: 64 word) i =
    (i mod 8 \<noteq> 0 \<and> i mod 8 \<noteq> 7 \<and> i div 8 \<noteq> 0 \<and> i div 8 \<noteq> 7)"
proof -
  have table: "map (\<lambda>j. bit (35604928818740736 :: 64 word) j) [0..<64] =
      map (\<lambda>j. j mod 8 \<noteq> 0 \<and> j mod 8 \<noteq> 7 \<and> j div 8 \<noteq> 0 \<and> j div 8 \<noteq> 7) [0..<64]" by eval
  show ?thesis using arg_cong[OF table, of "\<lambda>xs. xs ! i"] assms by simp
qed

lemma tile_neighbour_wiring:
  fixes tile :: "64 word" and x y :: nat
  assumes "x < 8" "y < 8"
  shows "map (\<lambda>n. bit n (y * 8 + x))
      [push_bit 1 tile AND 18374403900871474942,
       drop_bit 1 tile AND 9187201950435737471,
       push_bit 8 tile, drop_bit 8 tile,
       push_bit 8 (push_bit 1 tile AND 18374403900871474942),
       drop_bit 8 (push_bit 1 tile AND 18374403900871474942),
       push_bit 8 (drop_bit 1 tile AND 9187201950435737471),
       drop_bit 8 (drop_bit 1 tile AND 9187201950435737471)] =
    [finite_tile_grid tile (int x - 1,int y), finite_tile_grid tile (int x + 1,int y),
     finite_tile_grid tile (int x,int y - 1), finite_tile_grid tile (int x,int y + 1),
     finite_tile_grid tile (int x - 1,int y - 1), finite_tile_grid tile (int x - 1,int y + 1),
     finite_tile_grid tile (int x + 1,int y - 1), finite_tile_grid tile (int x + 1,int y + 1)]"
proof -
  let ?i = "y * 8 + x"
  let ?west = "push_bit 1 tile AND 18374403900871474942"
  let ?east = "drop_bit 1 tile AND 9187201950435737471"
  have shift_left: "bit (push_bit k word) j =
      (k \<le> j \<and> j < 64 \<and> bit word (j - k))" for k j and word :: "64 word"
    by (simp add: bit_push_bit_iff)
  have shift_right: "bit (drop_bit k word) j = bit word (k + j)" for k j and word :: "64 word"
    by (simp add: bit_drop_bit_eq)
  have row_range: "(r * 8 + x < 64) = (r < 8)" for r
    using assms(1) by arith
  have row_column: "(r * 8 + x) mod 8 = x" for r
    using assms(1) by simp
  have west: "bit ?west (r * 8 + x) =
      (r < 8 \<and> x \<noteq> 0 \<and> bit tile (r * 8 + (x - 1)))" for r
  proof -
    have lower: "1 \<le> r * 8 + x" if "x \<noteq> 0" using that by arith
    have index: "r * 8 + x - 1 = r * 8 + (x - 1)" if "x \<noteq> 0" using that by arith
    show ?thesis
      by (simp only: bit_and_iff shift_left grid_west_mask_bit_all row_range row_column;
          cases "x = 0"; simp add: lower index; blast)
  qed
  have east: "bit ?east (r * 8 + x) =
      (r < 8 \<and> x \<noteq> 7 \<and> bit tile (r * 8 + (x + 1)))" for r
  proof -
    have index: "1 + (r * 8 + x) = r * 8 + (x + 1)" by arith
    show ?thesis
      by (simp only: bit_and_iff shift_right grid_east_mask_bit_all row_range row_column index; blast)
  qed
  have north: "bit (push_bit 8 word) ?i =
      (y \<noteq> 0 \<and> bit word ((y - 1) * 8 + x))" for word :: "64 word"
  proof -
    have high: "?i < 64" using assms by arith
    have low: "(8 \<le> ?i) = (y \<noteq> 0)" using assms by arith
    have index: "?i - 8 = (y - 1) * 8 + x" if "y \<noteq> 0" using that by arith
    show ?thesis
    proof (cases "y = 0")
      case True
      have "\<not> 8 \<le> ?i" using True assms(1) by arith
      with True show ?thesis by (simp only: shift_left simp_thms)
    next
      case False
      have within: "8 \<le> ?i" using low False by blast
      show ?thesis by (simp only: shift_left within high index[OF False] False simp_thms)
    qed
  qed
  have south: "bit (drop_bit 8 word) ?i =
      (y \<noteq> 7 \<and> bit word ((y + 1) * 8 + x))" for word :: "64 word"
  proof (cases "y = 7")
    case True
    have outside: "\<not> bit word ((y + 1) * 8 + x)"
    proof
      assume b: "bit word ((y + 1) * 8 + x)"
      have "(y + 1) * 8 + x < 64" using bit_imp_le_length[OF b] by simp
      with True show False by arith
    qed
    have index: "8 + ?i = (y + 1) * 8 + x" by arith
    have clear: "\<not> bit (drop_bit 8 word) ?i"
      by (simp only: shift_right index outside simp_thms)
    show ?thesis using clear True by blast
  next
    case False
    have index: "8 + ?i = (y + 1) * 8 + x" by arith
    show ?thesis by (simp only: shift_right index False simp_thms)
  qed
  have bounds:
    "x < 8" "y < 8" "y - 1 < 8"
    "((y + 1) < 8) = (y \<noteq> 7)"
    "(0 \<le> int x - 1) = (x \<noteq> 0)" "int x - 1 < 8"
    "(int x + 1 < 8) = (x \<noteq> 7)" "0 \<le> int x + 1"
    "(0 \<le> int y - 1) = (y \<noteq> 0)" "int y - 1 < 8"
    "(int y + 1 < 8) = (y \<noteq> 7)" "0 \<le> int y + 1"
    "0 \<le> int x" "0 \<le> int y" "int x < 8" "int y < 8"
    using assms by arith+
  have casts:
    "nat (int x - 1) = x - 1" "nat (int y - 1) = y - 1"
    "nat (int x + 1) = x + 1" "nat (int y + 1) = y + 1"
    "nat (int x) = x" "nat (int y) = y"
    by (simp_all add: nat_diff_distrib' nat_add_distrib)
  show ?thesis
    by (simp only: list.map west east north south finite_tile_grid_def fst_conv snd_conv
        bounds casts simp_thms; blast)
qed

lemma imported_h1_border_interior_zero:
  fixes tile :: "64 word" and x y :: nat
  assumes "x < 8" "y < 8" "square_border 8 (x,y)"
  shows "\<not> bit (snd (snd (rust_scalar_h1 tile))) (y * 8 + x)"
proof -
  have range: "y * 8 + x < 64" using assms by arith
  have mask: "\<not> bit (35604928818740736 :: 64 word) (y * 8 + x)"
    using grid_interior_mask_bit[OF range] assms
    by (auto simp: square_border_def div_add1_eq)
  show ?thesis using imported_h1_interior_neighbours[OF range, where bits=tile] mask by (simp only: not_True_eq_False simp_thms)
qed

lemma imported_h1_interior_grid:
  fixes tile :: "64 word" and x y :: nat
  assumes "0 < x" "x < 7" "0 < y" "y < 7"
  shows "bit (snd (snd (rust_scalar_h1 tile))) (y * 8 + x) =
    synchronous_step (finite_tile_grid tile) (int x, int y)"
proof -
  have range: "y * 8 + x < 64" using assms by arith
  have xy: "x < 8" "y < 8" using assms by arith+
  let ?west = "push_bit 1 tile AND 18374403900871474942"
  let ?east = "drop_bit 1 tile AND 9187201950435737471"
  have wiring: "map (\<lambda>n. bit n (y * 8 + x))
      [?west,?east,push_bit 8 tile,drop_bit 8 tile,push_bit 8 ?west,drop_bit 8 ?west,
       push_bit 8 ?east,drop_bit 8 ?east] =
    [finite_tile_grid tile (int x - 1,int y), finite_tile_grid tile (int x + 1,int y),
     finite_tile_grid tile (int x,int y - 1), finite_tile_grid tile (int x,int y + 1),
     finite_tile_grid tile (int x - 1,int y - 1), finite_tile_grid tile (int x - 1,int y + 1),
     finite_tile_grid tile (int x + 1,int y - 1), finite_tile_grid tile (int x + 1,int y + 1)]"
    by (rule tile_neighbour_wiring[OF xy])
  have center: "finite_tile_grid tile (int x,int y) = bit tile (y * 8 + x)"
    using assms by (simp add: finite_tile_grid_def)
  have mask: "bit (35604928818740736 :: 64 word) (y * 8 + x)"
    using grid_interior_mask_bit[OF range] assms by (simp add: div_add1_eq; arith)
  show ?thesis using imported_h1_interior_neighbours[OF range, where bits=tile]
      wiring center mask
    by (simp only: synchronous_step_def case_prod_conv simp_thms; metis life_rule_neighbour_order)
qed

lemma imported_unsupported_horizon:
  assumes "ticks \<noteq> 1" "ticks \<noteq> 2"
  shows "rust_separator_center children ticks = None"
  using assms by (simp add: rust_separator_center_def)

lemma imported_wrong_parent_size:
  assumes "length children \<noteq> 4"
  shows "rust_separator_center children ticks = None"
    and "rust_joined_step children = None"
  using assms by (simp_all add: rust_separator_center_def rust_joined_step_def)

lemma imported_wrong_port_size:
  assumes "length ports \<noteq> 36"
  shows "rust_separator_step_8 tile width ports = None"
  using assms by (simp add: rust_separator_step_8_def)

lemma imported_nonbinary_port:
  assumes "p \<in> set ports" "unat p > 1"
  shows "rust_separator_step_8 tile width ports = None"
  using assms by (auto simp: rust_separator_step_8_def)

lemma imported_wrong_width:
  assumes "width \<noteq> 1"
  shows "rust_separator_step_8 tile width ports = None"
    and "rust_separator_step_counts tile width counts = None"
  using assms by (simp_all add: rust_separator_step_8_def rust_separator_step_counts_def)

lemma imported_word_drop_bit:
  fixes w :: "64 word"
  shows "bit (drop_bit n w) i = bit w (n + i)"
  using fun_cong[OF bit_drop_bit_eq[where n=n and a=w], of i] by simp

lemma rust_separator_crop_matches_layout:
  fixes nw ne sw se :: "64 word" and x y :: nat
  assumes "x < 8" "y < 8"
  defines "children \<equiv> [nw,ne,sw,se]"
  shows "bit (rust_separator_crop nw ne sw se) (y * 8 + x) =
    bit (children ! ((y div 4) * 2 + x div 4))
      (((y + 4) mod 8) * 8 + (x + 4) mod 8)"
proof -
  have X: "x = 0 \<or> x = 1 \<or> x = 2 \<or> x = 3 \<or>
      x = 4 \<or> x = 5 \<or> x = 6 \<or> x = 7" using assms by arith
  have Y: "y = 0 \<or> y = 1 \<or> y = 2 \<or> y = 3 \<or>
      y = 4 \<or> y = 5 \<or> y = 6 \<or> y = 7" using assms by arith
  show ?thesis using X Y unfolding children_def
    by (elim disjE; hypsubst;
      simp only: rust_separator_crop_def bit_or_iff bit_and_iff bit_push_bit_iff imported_word_drop_bit;
      simp add: bit_simps)
qed

end
