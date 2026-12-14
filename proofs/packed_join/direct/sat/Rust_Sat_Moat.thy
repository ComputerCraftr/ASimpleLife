theory Rust_Sat_Moat
  imports Rust_Sat_Phases Rust_Separator_Join_Layout
begin

text \<open>The uniform-word certificate enumerates only ten phase keys, four
quadrants and 36 ports. Every selected source address is on a dead moat.\<close>

lemma sat_uniform_ports_certificate:
  "list_all (\<lambda>w. list_all (\<lambda>q. list_all (\<lambda>i.
    rust_joined_port (replicate 4 w) q i = 0) [0..<36]) [0..<4]) (map fst rust_sat_phases)"
  by eval

lemma sat_uniform_ports_zero:
  assumes key: "w \<in> set (map fst rust_sat_phases)" and q: "q < 4" and i: "i < 36"
  shows "rust_joined_port (replicate 4 w) q i = 0"
proof -
  obtain phase where phase: "phase \<in> set rust_sat_phases" "fst phase = w"
    using key by auto
  show ?thesis using sat_uniform_ports_certificate phase q i
    by (auto simp: list_all_iff)
qed

lemma sat_parent_index_bound:
  assumes box: "parent_box p"
  shows "(nat (snd p) div 8) * 2 + nat (fst p) div 8 < 4"
proof -
  have x: "nat (fst p) < 16" and y: "nat (snd p) < 16"
    using box by (auto simp: parent_box_def)
  have xd: "nat (fst p) div 8 < 2" and yd: "nat (snd p) div 8 < 2"
    using x y by (simp_all add: div_less_iff_less_mult)
  show ?thesis using xd yd by arith
qed

lemma sat_joined_port_zero:
  assumes length: "length children = 4"
    and keys: "set children \<subseteq> set (map fst rust_sat_phases)"
    and q: "q < 4" and i: "i < 36"
  shows "rust_joined_port children q i = 0"
proof -
  let ?port = "border_port 10 i"
  let ?p = "(int ((q mod 2) * 8 + fst ?port) - 1, int ((q div 2) * 8 + snd ?port) - 1)"
  let ?idx = "(nat (snd ?p) div 8) * 2 + nat (fst ?p) div 8"
  show ?thesis
  proof (cases "parent_box ?p")
    case False
    then show ?thesis using rust_joined_port_reads_parent[OF i, where children=children and quadrant=q]
      by (simp add: packed_parent_grid_def Let_def)
  next
    case True
    have idx: "?idx < 4" by (rule sat_parent_index_bound[OF True])
    have idx_length: "?idx < length children" using idx length by simp
    have selected: "children ! ?idx \<in> set children" by (rule nth_mem[OF idx_length])
    have key: "children ! ?idx \<in> set (map fst rust_sat_phases)"
      by (rule subsetD[OF keys selected])
    have uniform: "rust_joined_port (replicate 4 (children ! ?idx)) q i = 0"
      by (rule sat_uniform_ports_zero[OF key q i])
    have equal: "packed_parent_grid children ?p = packed_parent_grid (replicate 4 (children ! ?idx)) ?p"
      using True idx by (simp add: packed_parent_grid_def Let_def)
    show ?thesis using rust_joined_port_reads_parent[OF i, where children=children and quadrant=q]
        rust_joined_port_reads_parent[OF i, where children="replicate 4 (children ! ?idx)" and quadrant=q]
        uniform equal by (simp add: Let_def)
  qed
qed

lemma sat_zero_halo_is_tile:
  "finite_halo_grid tile (replicate 36 0) p = finite_tile_grid tile p"
proof (cases p)
  case (Pair x y)
  have bound: "border_index 10 (nat (x+1),nat (y+1)) < 36"
    if "-1 \<le> x" "x \<le> 8" "-1 \<le> y" "y \<le> 8" "x = -1 \<or> x = 8 \<or> y = -1 \<or> y = 8"
  proof -
    have "square_border 10 (nat (x+1),nat (y+1))"
      using that by (auto simp: square_border_def; arith)
    then show ?thesis using border_index_bijection[of 10 "nat (x+1)" "nat (y+1)"] by simp
  qed
  show ?thesis using bound by (auto simp: Pair finite_halo_grid_def nth_replicate bit_0_eq)
qed


lemma sat_phase_swap_certificate:
  "list_all (\<lambda>(old_tile,next_tiles). List.member rust_sat_phases (next_tiles,old_tile)) rust_sat_phases"
  by eval

lemma sat_phase_key_success:
  assumes key: "word \<in> set (map fst rust_sat_phases)"
  obtains alternate where "(word,alternate) \<in> set rust_sat_phases"
    "(alternate,word) \<in> set rust_sat_phases"
    "rust_sat_advance_tile word True = Some alternate"
    "rust_sat_advance_tile alternate True = Some word"
    "rust_sat_advance_tile word False = Some word"
proof -
  obtain pair where member: "pair \<in> set rust_sat_phases" and first: "fst pair = word"
    using key by auto
  obtain a b where pair: "pair = (a,b)" by (cases pair) auto
  have ab: "(word,b) \<in> set rust_sat_phases" using member first pair by simp
  have all_swaps: "\<forall>x\<in>set rust_sat_phases. case x of (a,b) \<Rightarrow> List.member rust_sat_phases (b,a)"
    using sat_phase_swap_certificate by (simp only: list_all_iff)
  have selected: "case (word,b) of (a,b) \<Rightarrow> List.member rust_sat_phases (b,a)"
    by (rule bspec[OF all_swaps ab])
  have ba: "(b,word) \<in> set rust_sat_phases"
    using selected by simp
  show thesis using that[OF ab ba rust_sat_scalar_phase_lookup(1)[OF ab]
      rust_sat_scalar_phase_lookup(1)[OF ba] rust_sat_scalar_phase_lookup(2)[OF ab]] .
qed

lemma sat_scalar_four_children:
  assumes length: "length children = 4"
    and keys: "set children \<subseteq> set (map fst rust_sat_phases)"
  obtains next_tiles where "length next_tiles = 4"
    "set next_tiles \<subseteq> set (map fst rust_sat_phases)"
    "rust_sat_advance_scalar children True = Some next_tiles"
    "rust_sat_advance_scalar next_tiles True = Some children"
    "rust_sat_advance_scalar children False = Some children"
    "\<And>q. q < 4 \<Longrightarrow> (children ! q, next_tiles ! q) \<in> set rust_sat_phases"
proof -
  have "length children = Suc (Suc (Suc (Suc 0)))" using length by simp
  then obtain a b c d where children: "children = [a,b,c,d]"
    by (auto simp only: length_Suc_conv length_0_conv)
  have ak: "a \<in> set (map fst rust_sat_phases)" and bk: "b \<in> set (map fst rust_sat_phases)"
    and ck: "c \<in> set (map fst rust_sat_phases)" and dk: "d \<in> set (map fst rust_sat_phases)"
    using keys children by auto
  obtain a' where aa: "(a,a') \<in> set rust_sat_phases" "(a',a) \<in> set rust_sat_phases"
    "rust_sat_advance_tile a True = Some a'" "rust_sat_advance_tile a' True = Some a"
    "rust_sat_advance_tile a False = Some a" using sat_phase_key_success[OF ak] by blast
  obtain b' where bb: "(b,b') \<in> set rust_sat_phases" "(b',b) \<in> set rust_sat_phases"
    "rust_sat_advance_tile b True = Some b'" "rust_sat_advance_tile b' True = Some b"
    "rust_sat_advance_tile b False = Some b" using sat_phase_key_success[OF bk] by blast
  obtain c' where cc: "(c,c') \<in> set rust_sat_phases" "(c',c) \<in> set rust_sat_phases"
    "rust_sat_advance_tile c True = Some c'" "rust_sat_advance_tile c' True = Some c"
    "rust_sat_advance_tile c False = Some c" using sat_phase_key_success[OF ck] by blast
  obtain d' where dd: "(d,d') \<in> set rust_sat_phases" "(d',d) \<in> set rust_sat_phases"
    "rust_sat_advance_tile d True = Some d'" "rust_sat_advance_tile d' True = Some d"
    "rust_sat_advance_tile d False = Some d" using sat_phase_key_success[OF dk] by blast
  have pair: "(children ! q, [a',b',c',d'] ! q) \<in> set rust_sat_phases" if "q < 4" for q
  proof -
    have "q = 0 \<or> q = 1 \<or> q = 2 \<or> q = 3" using that by arith
    then show ?thesis using aa bb cc dd by (auto simp: children)
  qed
  have first_in_keys: "a \<in> set (map fst rust_sat_phases)" if "(a,b) \<in> set rust_sat_phases" for a b
  proof -
    have "fst (a,b) \<in> fst ` set rust_sat_phases" by (rule imageI[OF that])
    then show ?thesis by simp
  qed
  have after_keys: "set [a',b',c',d'] \<subseteq> set (map fst rust_sat_phases)"
    using first_in_keys[OF aa(2)] first_in_keys[OF bb(2)]
      first_in_keys[OF cc(2)] first_in_keys[OF dd(2)] by simp
  have forward: "rust_sat_advance_scalar children True = Some [a',b',c',d']"
    and reverse: "rust_sat_advance_scalar [a',b',c',d'] True = Some children"
    and even: "rust_sat_advance_scalar children False = Some children"
    using aa bb cc dd by (simp_all add: children rust_sat_advance_scalar_def)
  show thesis using that[of "[a',b',c',d']"] after_keys forward reverse even pair by simp
qed


lemma sat_parent_step_moat:
  assumes length: "length children = 4"
    and keys: "set children \<subseteq> set (map fst rust_sat_phases)"
    and xy: "x < 16" "y < 16"
  obtains next_tiles where "length next_tiles = 4"
    "set next_tiles \<subseteq> set (map fst rust_sat_phases)"
    "rust_sat_advance_scalar children True = Some next_tiles"
    "rust_sat_advance_scalar next_tiles True = Some children"
    "rust_sat_advance_scalar children False = Some children"
    "packed_parent_grid next_tiles (int x,int y) = synchronous_step (packed_parent_grid children) (int x,int y)"
proof -
  obtain next_tiles where next_tiles: "length next_tiles = 4"
    "set next_tiles \<subseteq> set (map fst rust_sat_phases)"
    "rust_sat_advance_scalar children True = Some next_tiles"
    "rust_sat_advance_scalar next_tiles True = Some children"
    "rust_sat_advance_scalar children False = Some children"
    "\<And>q. q < 4 \<Longrightarrow> (children ! q, next_tiles ! q) \<in> set rust_sat_phases"
    using sat_scalar_four_children[OF length keys] by blast
  let ?q = "(y div 8) * 2 + x div 8"
  let ?u = "x mod 8"
  let ?v = "y mod 8"
  have xq: "x div 8 < 2" and yq: "y div 8 < 2" using xy by arith+
  have q: "?q < 4" using xq yq by arith
  have u: "?u < 8" and v: "?v < 8" by simp_all
  have lane: "?v * 8 + ?u < 64" using u v by arith
  have position: "(?q mod 2) * 8 + ?u = x" "(?q div 2) * 8 + ?v = y"
    using xq yq by (simp_all add: div_mult_mod_eq)
  have ports: "map (rust_joined_port children ?q) [0..<36] = replicate 36 0"
    by (rule nth_equalityI) (use sat_joined_port_zero[OF length keys q] in auto)
  have halo_eq: "finite_halo_grid (children ! ?q) (replicate 36 0) = finite_tile_grid (children ! ?q)"
    by (rule ext) (rule sat_zero_halo_is_tile)
  have step: "synchronous_step (finite_tile_grid (children ! ?q)) (int ?u,int ?v) =
      synchronous_step (packed_parent_grid children) (int x,int y)"
    using join_quadrant_tick_matches_parent[OF q u v, where children=children] ports position halo_eq
    by simp
  have local: "bit (next_tiles ! ?q) (?v*8+?u) =
      synchronous_step (finite_tile_grid (children ! ?q)) (int ?u,int ?v)"
    using rust_sat_isolated_phase_step[OF next_tiles(6)[OF q] lane] u v by simp
  have inside: "parent_box (int x,int y)" using xy by (auto simp: parent_box_def)
  have grid: "packed_parent_grid next_tiles (int x,int y) = bit (next_tiles ! ?q) (?v*8+?u)"
    using inside by (simp add: packed_parent_grid_def Let_def)
  show thesis using that[OF next_tiles(1-5)] grid local step by blast
qed

end
