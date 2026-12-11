theory Rust_Separator_Join_Layout
  imports Rust_Separator_Core
begin

unbundle bit_operations_syntax

lemma rust_join_dispatches_all_original_children:
  assumes len: "length children = 4"
    and step: "\<And>q. q < 4 \<Longrightarrow>
      rust_separator_step_8 (children ! q) 1 (map (rust_joined_port children q) [0..<36]) =
        Some (next q)"
  shows "rust_joined_step children = Some (map next [0..<4])"
proof -
  have quadrants: "[0..<4] = [0,1,2,3]" by eval
  have cases:
    "rust_separator_step_8 (children ! 0) 1 (map (rust_joined_port children 0) [0..<36]) = Some (next 0)"
    "rust_separator_step_8 (children ! 1) 1 (map (rust_joined_port children 1) [0..<36]) = Some (next 1)"
    "rust_separator_step_8 (children ! 2) 1 (map (rust_joined_port children 2) [0..<36]) = Some (next 2)"
    "rust_separator_step_8 (children ! 3) 1 (map (rust_joined_port children 3) [0..<36]) = Some (next 3)"
    by (rule step; simp)+
  have slots: "(replicate 4 0)[0 := a, 1 := b, 2 := c, 3 := d] = [a,b,c,d]" for a b c d :: "64 word"
  proof (rule nth_equalityI)
    show "length ((replicate 4 0)[0 := a, 1 := b, 2 := c, 3 := d]) = length [a,b,c,d]" by simp
    fix i assume "i < length ((replicate 4 0)[0 := a, 1 := b, 2 := c, 3 := d])"
    then have "i = 0 \<or> i = 1 \<or> i = 2 \<or> i = 3" by (simp; arith)
    then show "((replicate 4 0)[0 := a, 1 := b, 2 := c, 3 := d]) ! i = [a,b,c,d] ! i"
      by (elim disjE; hypsubst; simp add: nth_list_update numeral_eq_Suc)
  qed
  show ?thesis
    by (simp add: rust_joined_step_def len quadrants cases[unfolded One_nat_def]
        slots[unfolded One_nat_def] Let_def)
qed

lemma joined_word_extracts_one_bit:
  fixes w :: "64 word"
  shows "(ucast (drop_bit j w AND 1) :: 8 word) = (if bit w j then 1 else 0)"
proof (rule bit_eqI)
  fix i assume "possible_bit TYPE(8 word) i"
  show "bit (ucast (drop_bit j w AND 1) :: 8 word) i =
        bit (if bit w j then 1 else 0 :: 8 word) i"
    by (cases i) (simp_all add: bit_ucast_iff bit_and_iff bit_drop_bit_eq bit_1_iff)
qed

lemma rust_joined_port_reads_parent:
  assumes index: "index < 36"
  shows "rust_joined_port children quadrant index =
    (let port = border_port 10 index;
         gx = (quadrant mod 2) * 8 + fst port;
         gy = (quadrant div 2) * 8 + snd port
     in if packed_parent_grid children (int gx - 1, int gy - 1) then 1 else 0)"
proof -
  let ?port = "border_port 10 index"
  let ?position = "rust_port_position (of_nat index)"
  have pair: "(unat (fst ?position), unat (snd ?position)) = ?port"
    using imported_port_position_geometry[OF index] unfolding imported_port_position_def
    by (simp only: case_prod_beta)
  have coords:
    "unat (fst ?position) = fst ?port"
    "unat (snd ?position) = snd ?port"
    using arg_cong[OF pair, where f=fst] arg_cong[OF pair, where f=snd]
    by simp_all
  have above: "(0 \<le> int g - 1) = (1 \<le> g)" for g :: nat by arith
  have below: "(int g - 1 < 16) = (g \<le> 16)" for g :: nat by arith
  have within: "parent_box (int gx - 1, int gy - 1) =
      (1 \<le> gx \<and> gx \<le> 16 \<and> 1 \<le> gy \<and> gy \<le> 16)" for gx gy
    by (simp only: parent_box_def fst_conv snd_conv above below)
  have coord_nat: "nat (int g - 1) = g - 1" for g
    by (simp add: nat_diff_distrib')
  show ?thesis
    by (simp add: rust_joined_port_def coords rust_separator_port_value_def
        joined_word_extracts_one_bit packed_parent_grid_def within coord_nat Let_def conj_assoc)
qed

lemma rust_joined_port_binary:
  assumes "index < 36"
  shows "unat (rust_joined_port children quadrant index) \<le> 1"
  using rust_joined_port_reads_parent[OF assms, where children=children and quadrant=quadrant]
  by (simp add: Let_def unat_of_nat split: if_splits)


lemma packed_parent_grid_at:
  assumes "x < 16" "y < 16"
  shows "packed_parent_grid children (int x,int y) =
    bit (children ! ((y div 8) * 2 + x div 8)) ((y mod 8) * 8 + x mod 8)"
  using assms by (simp add: packed_parent_grid_def parent_box_def Let_def)

lemma join_quadrant_interior_reads_parent:
  assumes quadrant: "quadrant < 4" and xy: "x < 8" "y < 8"
  shows "finite_tile_grid (children ! quadrant) (int x,int y) =
    packed_parent_grid children
      (int ((quadrant mod 2) * 8 + x), int ((quadrant div 2) * 8 + y))"
proof -
  let ?col = "quadrant mod 2"
  let ?row = "quadrant div 2"
  have col: "?col < 2" by simp
  have row: "?row < 2" using quadrant by arith
  have global: "?col * 8 + x < 16" "?row * 8 + y < 16"
    using col row xy by arith+
  have source: "((?row * 8 + y) div 8) * 2 + ((?col * 8 + x) div 8) = quadrant"
    using xy by (simp add: div_mult_mod_eq)
  have at: "(?col * 8 + x) mod 8 = x" "(?row * 8 + y) mod 8 = y"
    using xy by simp_all
  have tile: "finite_tile_grid (children ! quadrant) (int x,int y) =
      bit (children ! quadrant) (y * 8 + x)"
    using xy by (simp add: finite_tile_grid_def)
  show ?thesis by (simp only: packed_parent_grid_at[OF global] tile source at)
qed

lemma join_quadrant_halo_reads_parent:
  assumes quadrant: "quadrant < 4"
    and halo: "-1 \<le> fst p" "fst p \<le> 8" "-1 \<le> snd p" "snd p \<le> 8"
  shows "finite_halo_grid (children ! quadrant)
      (map (rust_joined_port children quadrant) [0..<36]) p =
    packed_parent_grid children
      (int ((quadrant mod 2) * 8) + fst p, int ((quadrant div 2) * 8) + snd p)"
proof (cases "0 \<le> fst p \<and> fst p < 8 \<and> 0 \<le> snd p \<and> snd p < 8")
  case True
  have xy: "nat (fst p) < 8" "nat (snd p) < 8" using True by arith+
  have coords: "int (nat (fst p)) = fst p" "int (nat (snd p)) = snd p" using True by simp_all
  have no_port: "finite_halo_grid (children ! quadrant)
      (map (rust_joined_port children quadrant) [0..<36]) p =
    finite_tile_grid (children ! quadrant) p"
    using True by (auto simp: finite_halo_grid_def)
  have core: "finite_tile_grid (children ! quadrant) p =
    packed_parent_grid children
      (int ((quadrant mod 2) * 8) + fst p, int ((quadrant div 2) * 8) + snd p)"
    using join_quadrant_interior_reads_parent[OF quadrant xy, where children=children]
    by (simp only: of_nat_add coords prod.collapse)
  show ?thesis by (simp only: no_port core)
next
  case False
  let ?px = "nat (fst p + 1)"
  let ?py = "nat (snd p + 1)"
  let ?index = "border_index 10 (?px,?py)"
  have sides: "fst p = -1 \<or> fst p = 8 \<or> snd p = -1 \<or> snd p = 8"
    using halo False by arith
  have sides_nat: "?px = 0 \<or> ?px = 9 \<or> ?py = 0 \<or> ?py = 9"
    using sides by auto
  have limits: "?px < 10" "?py < 10" using halo by arith+
  have border: "square_border 10 (?px,?py)"
    using limits sides_nat by (simp add: square_border_def; blast)
  have port_index: "?index < 36" "border_port 10 ?index = (?px,?py)"
    using border_index_bijection[of 10 ?px ?py] border by simp_all
  have coord: "int ?px = fst p + 1" "int ?py = snd p + 1"
    using halo by simp_all
  have offsets:
    "int ((quadrant mod 2) * 8 + ?px) - 1 = int ((quadrant mod 2) * 8) + fst p"
    "int ((quadrant div 2) * 8 + ?py) - 1 = int ((quadrant div 2) * 8) + snd p"
    by (simp_all only: of_nat_add coord add.assoc add_diff_cancel)
  have port_word: "rust_joined_port children quadrant ?index =
      (if packed_parent_grid children
        (int ((quadrant mod 2) * 8) + fst p, int ((quadrant div 2) * 8) + snd p) then 1 else 0)"
    using rust_joined_port_reads_parent[OF port_index(1), where children=children and quadrant=quadrant]
    by (simp only: port_index(2) Let_def fst_conv snd_conv offsets)
  have bit_of_choice: "bit (if live then 1 else 0 :: 8 word) 0 = live" for live
    by (cases live) simp_all
  have port_bit:
    "bit (rust_joined_port children quadrant ?index) 0 =
      packed_parent_grid children
        (int ((quadrant mod 2) * 8) + fst p, int ((quadrant div 2) * 8) + snd p)"
    by (simp only: port_word bit_of_choice)
  have selected: "map (rust_joined_port children quadrant) [0..<36] ! ?index =
      rust_joined_port children quadrant ?index"
    using port_index(1) by simp
  have outside_tile: "\<not> finite_tile_grid (children ! quadrant) p"
    using False unfolding finite_tile_grid_def by blast
  show ?thesis
    by (simp only: finite_halo_grid_def outside_tile halo sides selected port_bit simp_thms)
qed

lemma join_quadrant_tick_matches_parent:
  assumes quadrant: "quadrant < 4" and xy: "x < 8" "y < 8"
  shows "synchronous_step (finite_halo_grid (children ! quadrant)
      (map (rust_joined_port children quadrant) [0..<36])) (int x,int y) =
    synchronous_step (packed_parent_grid children)
      (int ((quadrant mod 2) * 8 + x), int ((quadrant div 2) * 8 + y))"
proof -
  let ?ox = "int ((quadrant mod 2) * 8)"
  let ?oy = "int ((quadrant div 2) * 8)"
  let ?grid = "(\<lambda>p. packed_parent_grid children (?ox + fst p, ?oy + snd p))"
  have "synchronous_step (finite_halo_grid (children ! quadrant)
      (map (rust_joined_port children quadrant) [0..<36])) (int x,int y) =
      synchronous_step ?grid (int x,int y)"
  proof (rule synchronous_locality)
    fix p assume neighbour: "p \<in> neighbourhood (int x,int y)"
    have halo: "-1 \<le> fst p" "fst p \<le> 8" "-1 \<le> snd p" "snd p \<le> 8"
      using xy neighbour by (auto simp: neighbourhood_def; arith)+
    show "finite_halo_grid (children ! quadrant) (map (rust_joined_port children quadrant) [0..<36]) p =
        ?grid p"
      by (rule join_quadrant_halo_reads_parent[OF quadrant halo])
  qed
  also have "\<dots> = synchronous_step (packed_parent_grid children)
    (int ((quadrant mod 2) * 8 + x), int ((quadrant div 2) * 8 + y))"
    by (simp add: synchronous_step_def algebra_simps)
  finally show ?thesis .
qed

end
