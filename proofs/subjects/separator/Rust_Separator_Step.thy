theory Rust_Separator_Step
  imports Rust_Separator_Core Rust_Separator_Port_Counts
begin

lemma foldl_preserves_list_length:
  assumes "\<And>xs item. length (update xs item) = length xs"
  shows "length (foldl update initial items) = length initial"
  using assms by (induction items arbitrary: initial) simp_all

lemma foldl_updates_preserve_other_index:
  assumes index: "i < length initial"
    and other: "\<And>item. item \<in> set items \<Longrightarrow> target item \<noteq> i"
  shows "foldl (\<lambda>xs item. xs[target item := replacement xs item]) initial items ! i = initial ! i"
  using index other
proof (induction items arbitrary: initial)
  case Nil
  then show ?case by simp
next
  case (Cons item items)
  have different: "target item \<noteq> i" using Cons.prems(2) by simp
  have rest: "\<And>successor. successor \<in> set items \<Longrightarrow> target successor \<noteq> i"
    using Cons.prems(2) by simp
  have length: "i < length (initial[target item := replacement initial item])"
    using Cons.prems(1) by simp
  show ?case using Cons.IH[OF length rest] different Cons.prems(1) by simp
qed

lemma imported_port_counts_length:
  "length (rust_separator_port_counts ports) = 64"
  by (simp add: rust_separator_port_counts_def rust_separator_count_ports_at_def
      rust_separator_add_port_at_def Let_def foldl_preserves_list_length)

lemma imported_count_cell_rejects_large:
  fixes counts :: "8 word list" and a b c :: "64 word"
  assumes "unat (counts ! (y * 8 + x)) > 8"
  shows "rust_separator_count_cell counts x y (a,b,c) = None"
  using assms by (simp add: rust_separator_count_cell_def Let_def word_less_nat_alt)

lemma imported_count_cell_rejects_interior:
  fixes counts :: "8 word list" and a b c :: "64 word"
  assumes "0 < x" "x < 7" "0 < y" "y < 7" "counts ! (y * 8 + x) \<noteq> 0"
  shows "rust_separator_count_cell counts x y (a,b,c) = None"
  using assms by (simp add: rust_separator_count_cell_def Let_def)

lemma imported_count_cell_keeps_zero_interior:
  fixes counts :: "8 word list" and a b c :: "64 word"
  assumes "0 < x" "x < 7" "0 < y" "y < 7" "counts ! (y * 8 + x) = 0"
  shows "rust_separator_count_cell counts x y (a,b,c) = Some (a,b,c)"
  using assms by (simp add: rust_separator_count_cell_def Let_def)

lemma imported_count_cell_boundary:
  fixes counts :: "8 word list" and a b c :: "64 word"
  assumes "x = 0 \<or> x = 7 \<or> y = 0 \<or> y = 7"
    and "unat (counts ! (y * 8 + x)) \<le> 8"
  shows "rust_separator_count_cell counts x y (a,b,c) =
    Some (rust_separator_add_count a b c (push_bit (y * 8 + x) 1) (counts ! (y * 8 + x)))"
  using assms by (auto simp: rust_separator_count_cell_def Let_def word_less_nat_alt)

lemma imported_count_lane_preserves_validity:
  fixes a b c lane :: "64 word" and count :: "8 word"
  assumes "i < 64" "unat count \<le> 8"
    and "valid_saturated_planes (plane_at i (a,b,c))"
  shows "valid_saturated_planes (plane_at i (rust_separator_add_count a b c lane count))"
  using imported_saturated_count_bit[OF assms(1,2), where a=a and b=b and c=c and lane=lane]
    fold_plane_valid[OF assms(3), of "replicate (unat count) (bit lane i)"]
  by simp

lemma imported_count_other_lane:
  fixes a b c :: "64 word" and count :: "8 word"
  assumes "i < 64" "unat count \<le> 8" "i \<noteq> pos"
    and "valid_saturated_planes (plane_at i (a,b,c))"
  shows "plane_at i (rust_separator_add_count a b c (push_bit pos 1) count) =
    plane_at i (a,b,c)"
proof -
  have zero: "\<not> bit (push_bit pos (1 :: 64 word)) i"
    using assms(1,3) by (simp add: bit_simps; arith)
  have unchanged: "foldl add_plane (plane_at i (a,b,c)) (replicate n False) =
      plane_at i (a,b,c)" for n
    using assms(4) by (induction n) (simp_all add: add_plane_false_valid)
  show ?thesis using imported_saturated_count_bit[OF assms(1,2),
      where a=a and b=b and c=c and lane="push_bit pos 1"] zero unchanged by simp
qed

lemma imported_count_selected_lane:
  fixes a b c :: "64 word" and count :: "8 word"
  assumes "i < 64" "unat count \<le> 8"
  shows "decode_planes (plane_at i (rust_separator_add_count a b c (push_bit i 1) count)) =
    min 4 (decode_planes (plane_at i (a,b,c)) + unat count)"
proof -
  have one: "bit (push_bit i (1 :: 64 word)) i"
    using assms(1) by (simp add: bit_simps)
  show ?thesis using imported_saturated_count_bit[OF assms,
      where a=a and b=b and c=c and lane="push_bit i 1"] one
    by (simp add: decode_fold_plane)
qed

lemma imported_count_cell_other_bit:
  fixes counts :: "8 word list" and a b c :: "64 word"
  assumes xy: "x < 8" "y < 8"
    and range: "i < 64" and different: "i \<noteq> y * 8 + x"
    and bounded: "unat (counts ! (y * 8 + x)) \<le> 8"
    and interior_zero: "\<not> square_border 8 (x,y) \<Longrightarrow> counts ! (y * 8 + x) = 0"
    and valid: "valid_saturated_planes (plane_at i (a,b,c))"
  shows "\<exists>successor. rust_separator_count_cell counts x y (a,b,c) = Some successor \<and>
    plane_at i successor = plane_at i (a,b,c) \<and> valid_saturated_planes (plane_at i successor)"
proof (cases "square_border 8 (x,y)")
  case True
  have boundary: "x = 0 \<or> x = 7 \<or> y = 0 \<or> y = 7"
    using True unfolding square_border_def by auto
  let ?successor = "rust_separator_add_count a b c (push_bit (y * 8 + x) 1) (counts ! (y * 8 + x))"
  have cell: "rust_separator_count_cell counts x y (a,b,c) = Some ?successor"
    by (rule imported_count_cell_boundary[OF boundary bounded])
  have same: "plane_at i ?successor = plane_at i (a,b,c)"
    by (rule imported_count_other_lane[OF range bounded different valid])
  have still_valid: "valid_saturated_planes (plane_at i ?successor)"
    by (rule imported_count_lane_preserves_validity[OF range bounded valid])
  show ?thesis using cell same still_valid by blast
next
  case False
  have inside: "0 < x" "x < 7" "0 < y" "y < 7"
    using xy False unfolding square_border_def by auto
  have zero: "counts ! (y * 8 + x) = 0" by (rule interior_zero[OF False])
  have "rust_separator_count_cell counts x y (a,b,c) = Some (a,b,c)"
    by (rule imported_count_cell_keeps_zero_interior[OF inside zero])
  then show ?thesis using valid by blast
qed

lemma imported_count_cell_selected_boundary:
  fixes counts :: "8 word list" and a b c :: "64 word"
  assumes xy: "x < 8" "y < 8" and boundary: "square_border 8 (x,y)"
    and bounded: "unat (counts ! (y * 8 + x)) \<le> 8"
  shows "\<exists>successor. rust_separator_count_cell counts x y (a,b,c) = Some successor \<and>
    decode_planes (plane_at (y * 8 + x) successor) =
      min 4 (decode_planes (plane_at (y * 8 + x) (a,b,c)) +
        unat (counts ! (y * 8 + x)))"
proof -
  have border: "x = 0 \<or> x = 7 \<or> y = 0 \<or> y = 7"
    using boundary unfolding square_border_def by auto
  have range: "y * 8 + x < 64" using xy by arith
  let ?successor = "rust_separator_add_count a b c (push_bit (y * 8 + x) 1) (counts ! (y * 8 + x))"
  have cell: "rust_separator_count_cell counts x y (a,b,c) = Some ?successor"
    by (rule imported_count_cell_boundary[OF border bounded])
  have selected: "decode_planes (plane_at (y * 8 + x) ?successor) =
      min 4 (decode_planes (plane_at (y * 8 + x) (a,b,c)) +
        unat (counts ! (y * 8 + x)))"
    by (rule imported_count_selected_lane[OF range bounded])
  show ?thesis using cell selected by blast
qed

definition admissible_external_counts :: "8 word list \<Rightarrow> bool" where
  "admissible_external_counts counts \<longleftrightarrow>
    length counts = 64 \<and> (\<forall>x<8. \<forall>y<8.
      unat (counts ! (y * 8 + x)) \<le> 8 \<and>
      (square_border 8 (x,y) \<or> counts ! (y * 8 + x) = 0))"

lemma imported_port_counts_admissible:
  assumes length: "length ports = 36"
    and binary: "\<And>p. p \<in> set ports \<Longrightarrow> unat p \<le> 1"
  shows "admissible_external_counts (rust_separator_port_counts ports)"
proof -
  have bounded: "unat (rust_separator_port_counts ports ! (y * 8 + x)) \<le> 8"
    if "x < 8" "y < 8" for x y
    using rust_port_counts_match_exterior[OF length binary that] external_ring_count_bound by simp
  have interior: "rust_separator_port_counts ports ! (y * 8 + x) = 0"
    if "x < 8" "y < 8" "\<not> square_border 8 (x,y)" for x y
  proof -
    have bounds: "0 < x" "x < 7" "0 < y" "y < 7"
      using that unfolding square_border_def by auto
    have "external_ring_count ports x y = 0"
      using exterior_ring_neighbours_interior[OF bounds] by (simp add: external_ring_count_def)
    then have "unat (rust_separator_port_counts ports ! (y * 8 + x)) = 0"
      using rust_port_counts_match_exterior[OF length binary that(1,2)] by simp
    then show ?thesis by (simp add: unat_0_iff)
  qed
  show ?thesis using imported_port_counts_length bounded interior
    unfolding admissible_external_counts_def by blast
qed

lemma finite_tile_halo_disjoint:
  "\<not> (finite_tile_grid tile p \<and> finite_halo_grid 0 ports p)"
  by (cases p) (auto simp: finite_tile_grid_def finite_halo_grid_def bit_0_eq; arith)

lemma finite_halo_grid_union:
  "finite_halo_grid tile ports p = (finite_tile_grid tile p \<or> finite_halo_grid 0 ports p)"
  by (cases p) (auto simp: finite_tile_grid_def finite_halo_grid_def bit_0_eq)

lemma life_rule_tile_and_exterior:
  fixes ports :: "8 word list"
  assumes xy: "x < 8" "y < 8"
  defines "g \<equiv> finite_halo_grid 0 ports"
  shows "life_rule (finite_tile_grid tile (int x,int y))
    ([finite_tile_grid tile (int x - 1,int y), finite_tile_grid tile (int x + 1,int y),
      finite_tile_grid tile (int x,int y - 1), finite_tile_grid tile (int x,int y + 1),
      finite_tile_grid tile (int x - 1,int y - 1), finite_tile_grid tile (int x - 1,int y + 1),
      finite_tile_grid tile (int x + 1,int y - 1), finite_tile_grid tile (int x + 1,int y + 1)] @
      replicate (external_ring_count ports x y) True) =
    synchronous_step (finite_halo_grid tile ports) (int x,int y)"
proof -
  let ?inside = "[finite_tile_grid tile (int x - 1,int y), finite_tile_grid tile (int x + 1,int y),
      finite_tile_grid tile (int x,int y - 1), finite_tile_grid tile (int x,int y + 1),
      finite_tile_grid tile (int x - 1,int y - 1), finite_tile_grid tile (int x - 1,int y + 1),
      finite_tile_grid tile (int x + 1,int y - 1), finite_tile_grid tile (int x + 1,int y + 1)]"
  let ?outside = "[g (int x - 1,int y), g (int x + 1,int y), g (int x,int y - 1), g (int x,int y + 1),
      g (int x - 1,int y - 1), g (int x - 1,int y + 1), g (int x + 1,int y - 1), g (int x + 1,int y + 1)]"
  have outside: "external_ring_count ports x y = length (filter id ?outside)"
    using external_ring_count_neighbour_order[OF xy, where ports=ports] unfolding g_def by simp
  have disjoint: "\<forall>(a,b) \<in> set (zip ?inside ?outside). \<not> (a \<and> b)"
    unfolding g_def by (simp; meson finite_tile_halo_disjoint)
  have combine: "life_rule (finite_tile_grid tile (int x,int y))
      (?inside @ replicate (length (filter id ?outside)) True) =
    life_rule (finite_tile_grid tile (int x,int y))
      (map (\<lambda>(a,b). a \<or> b) (zip ?inside ?outside))"
    by (rule life_rule_disjoint_neighbours) (use disjoint in auto)
  have center: "finite_halo_grid 0 ports (int x,int y) = False"
    using xy by (auto simp: finite_halo_grid_def finite_tile_grid_def bit_0_eq; arith)
  have order: "life_rule (finite_tile_grid tile (int x,int y))
      [finite_halo_grid tile ports (int x - 1,int y), finite_halo_grid tile ports (int x + 1,int y),
       finite_halo_grid tile ports (int x,int y - 1), finite_halo_grid tile ports (int x,int y + 1),
       finite_halo_grid tile ports (int x - 1,int y - 1), finite_halo_grid tile ports (int x - 1,int y + 1),
       finite_halo_grid tile ports (int x + 1,int y - 1), finite_halo_grid tile ports (int x + 1,int y + 1)] =
      synchronous_step (finite_halo_grid tile ports) (int x,int y)"
    using life_rule_neighbour_order[where alive="finite_tile_grid tile (int x,int y)"
      and w="finite_halo_grid tile ports (int x - 1,int y)"
      and e="finite_halo_grid tile ports (int x + 1,int y)"
      and n="finite_halo_grid tile ports (int x,int y - 1)"
      and s="finite_halo_grid tile ports (int x,int y + 1)"
      and nw="finite_halo_grid tile ports (int x - 1,int y - 1)"
      and sw="finite_halo_grid tile ports (int x - 1,int y + 1)"
      and ne="finite_halo_grid tile ports (int x + 1,int y - 1)"
      and se="finite_halo_grid tile ports (int x + 1,int y + 1)"] center
    by (simp only: synchronous_step_def case_prod_conv finite_halo_grid_union[where tile=tile and ports=ports] center simp_thms)
  show ?thesis using combine outside order
    by (simp only: finite_halo_grid_union[where tile=tile and ports=ports] g_def list.simps zip.simps case_prod_conv simp_thms)
qed

definition tile_coordinates :: "(nat \<times> nat) list" where
  "tile_coordinates = concat (map (\<lambda>y. map (\<lambda>x. (x,y)) [0..<8]) [0..<8])"

lemma tile_coordinates_distinct: "distinct tile_coordinates"
  unfolding tile_coordinates_def by eval

lemma tile_coordinates_membership:
  "(x,y) \<in> set tile_coordinates \<longleftrightarrow> x < 8 \<and> y < 8"
  by (auto simp: tile_coordinates_def image_iff; metis)

lemma imported_border_mask_geometry:
  assumes "x < 8" "y < 8"
  shows "bit rust_separator_border (y * 8 + x) = square_border 8 (x,y)"
proof -
  have table: "list_all (\<lambda>(u,v).
      bit rust_separator_border (v * 8 + u) = square_border 8 (u,v)) tile_coordinates"
    unfolding tile_coordinates_def by eval
  show ?thesis using table assms by (auto simp: list_all_iff tile_coordinates_membership)
qed

lemma imported_count_fold_other_bit:
  fixes counts :: "8 word list"
  assumes counts: "admissible_external_counts counts" and range: "i < 64"
    and valid: "valid_saturated_planes (plane_at i initial)"
    and positions: "\<forall>(x,y) \<in> set positions. x < 8 \<and> y < 8 \<and> i \<noteq> y * 8 + x"
  shows "\<exists>successor. foldl (\<lambda>state (x,y). case state of None \<Rightarrow> None
      | Some planes \<Rightarrow> rust_separator_count_cell counts x y planes)
      (Some initial) positions = Some successor \<and>
    plane_at i successor = plane_at i initial \<and> valid_saturated_planes (plane_at i successor)"
  using valid positions
proof (induction positions arbitrary: initial)
  case Nil
  then show ?case by simp
next
  case (Cons position positions)
  obtain x y where position: "position = (x,y)" by (cases position) auto
  obtain a b c where initial: "initial = (a,b,c)" by (cases initial) auto
  have xy: "x < 8" "y < 8" and different: "i \<noteq> y * 8 + x"
    using Cons.prems(2) unfolding position by auto
  have bounded: "unat (counts ! (y * 8 + x)) \<le> 8"
    using counts xy unfolding admissible_external_counts_def by blast
  have interior: "\<not> square_border 8 (x,y) \<Longrightarrow> counts ! (y * 8 + x) = 0"
    using counts xy unfolding admissible_external_counts_def by blast
  obtain first where first: "rust_separator_count_cell counts x y (a,b,c) = Some first"
    "plane_at i first = plane_at i (a,b,c)" "valid_saturated_planes (plane_at i first)"
    using imported_count_cell_other_bit[OF xy range different bounded interior] Cons.prems(1)
    unfolding initial by blast
  have rest: "\<forall>(x,y) \<in> set positions. x < 8 \<and> y < 8 \<and> i \<noteq> y * 8 + x"
    using Cons.prems(2) unfolding position by simp
  obtain successor where successor: "foldl (\<lambda>state (x,y). case state of None \<Rightarrow> None
        | Some planes \<Rightarrow> rust_separator_count_cell counts x y planes)
        (Some first) positions = Some successor"
    "plane_at i successor = plane_at i first" "valid_saturated_planes (plane_at i successor)"
    using Cons.IH[OF first(3) rest] by blast
  show ?case using first successor unfolding initial position by simp
qed

lemma bounded_tile_coordinate_injective:
  fixes x y u v :: nat
  assumes "x < 8" "y < 8" "u < 8" "v < 8" "y * 8 + x = v * 8 + u"
  shows "x = u" "y = v"
proof -
  have x: "(y * 8 + x) mod 8 = x" using assms(1) by simp
  have u: "(v * 8 + u) mod 8 = u" using assms(3) by simp
  have y: "(y * 8 + x) div 8 = y" using assms(1) by (simp add: div_add1_eq)
  have v: "(v * 8 + u) div 8 = v" using assms(3) by (simp add: div_add1_eq)
  show "x = u" using assms(5) x u by simp
  show "y = v" using assms(5) y v by simp
qed

lemma imported_count_fold_interior_bit:
  fixes counts :: "8 word list"
  assumes counts: "admissible_external_counts counts" and xy: "x < 8" "y < 8"
    and interior: "\<not> square_border 8 (x,y)"
    and valid: "valid_saturated_planes (plane_at (y * 8 + x) initial)"
    and positions: "\<forall>(u,v) \<in> set positions. u < 8 \<and> v < 8"
  shows "\<exists>successor. foldl (\<lambda>state (u,v). case state of None \<Rightarrow> None
      | Some planes \<Rightarrow> rust_separator_count_cell counts u v planes)
      (Some initial) positions = Some successor \<and>
    plane_at (y * 8 + x) successor = plane_at (y * 8 + x) initial \<and>
    valid_saturated_planes (plane_at (y * 8 + x) successor)"
  using valid positions
proof (induction positions arbitrary: initial)
  case Nil
  then show ?case by simp
next
  case (Cons position positions)
  let ?i = "y * 8 + x"
  obtain u v where position: "position = (u,v)" by (cases position) auto
  obtain a b c where initial: "initial = (a,b,c)" by (cases initial) auto
  have uv: "u < 8" "v < 8" using Cons.prems(2) unfolding position by auto
  have range: "?i < 64" using xy by arith
  have bounded: "unat (counts ! (v * 8 + u)) \<le> 8"
    using counts uv unfolding admissible_external_counts_def by blast
  have zero: "\<not> square_border 8 (u,v) \<Longrightarrow> counts ! (v * 8 + u) = 0"
    using counts uv unfolding admissible_external_counts_def by blast
  have first: "\<exists>first. rust_separator_count_cell counts u v (a,b,c) = Some first \<and>
      plane_at ?i first = plane_at ?i (a,b,c) \<and> valid_saturated_planes (plane_at ?i first)"
  proof (cases "?i = v * 8 + u")
    case False
    show ?thesis using imported_count_cell_other_bit[OF uv range False bounded zero]
      Cons.prems(1) unfolding initial by blast
  next
    case True
    have equal: "x = u" "y = v"
      using bounded_tile_coordinate_injective[OF xy uv True] by auto
    have bounds: "0 < u" "u < 7" "0 < v" "v < 7"
      using xy interior unfolding equal square_border_def by auto
    have cell_zero: "counts ! (v * 8 + u) = 0"
      using zero interior unfolding equal by blast
    have "rust_separator_count_cell counts u v (a,b,c) = Some (a,b,c)"
      by (rule imported_count_cell_keeps_zero_interior[OF bounds cell_zero])
    then show ?thesis using Cons.prems(1) unfolding initial by blast
  qed
  obtain mid where mid: "rust_separator_count_cell counts u v (a,b,c) = Some mid"
    "plane_at ?i mid = plane_at ?i (a,b,c)" "valid_saturated_planes (plane_at ?i mid)"
    using first by blast
  have rest: "\<forall>(u,v) \<in> set positions. u < 8 \<and> v < 8"
    using Cons.prems(2) unfolding position by simp
  obtain successor where successor: "foldl (\<lambda>state (u,v). case state of None \<Rightarrow> None
        | Some planes \<Rightarrow> rust_separator_count_cell counts u v planes)
        (Some mid) positions = Some successor"
    "plane_at ?i successor = plane_at ?i mid" "valid_saturated_planes (plane_at ?i successor)"
    using Cons.IH[OF mid(3) rest] by blast
  show ?case using mid successor unfolding initial position by simp
qed

lemma imported_count_fold_selected_boundary:
  fixes counts :: "8 word list"
  assumes counts: "admissible_external_counts counts" and xy: "x < 8" "y < 8"
    and border: "square_border 8 (x,y)"
    and valid: "valid_saturated_planes (plane_at (y * 8 + x) initial)"
    and distinct: "distinct positions" and member: "(x,y) \<in> set positions"
    and positions: "\<forall>(u,v) \<in> set positions. u < 8 \<and> v < 8"
  shows "\<exists>successor. foldl (\<lambda>state (u,v). case state of None \<Rightarrow> None
      | Some planes \<Rightarrow> rust_separator_count_cell counts u v planes)
      (Some initial) positions = Some successor \<and>
    decode_planes (plane_at (y * 8 + x) successor) =
      min 4 (decode_planes (plane_at (y * 8 + x) initial) + unat (counts ! (y * 8 + x)))"
proof -
  let ?i = "y * 8 + x"
  let ?f = "\<lambda>state (u,v). case state of None \<Rightarrow> None
      | Some planes \<Rightarrow> rust_separator_count_cell counts u v planes"
  have range: "?i < 64" using xy by arith
  obtain before after where split: "positions = before @ (x,y) # after"
    using split_list[OF member] by blast
  have unique: "(x,y) \<notin> set before" "(x,y) \<notin> set after"
    using distinct unfolding split by simp_all
  have other: "\<And>part. set part \<subseteq> set positions \<Longrightarrow> (x,y) \<notin> set part \<Longrightarrow>
      \<forall>(u,v) \<in> set part. u < 8 \<and> v < 8 \<and> ?i \<noteq> v * 8 + u"
  proof -
    fix part
    assume subset: "set part \<subseteq> set positions" and absent: "(x,y) \<notin> set part"
    show "\<forall>(u,v) \<in> set part. u < 8 \<and> v < 8 \<and> ?i \<noteq> v * 8 + u"
    proof (intro ballI)
      fix pair
      assume member_pair: "pair \<in> set part"
      obtain u v where pair: "pair = (u,v)" by (cases pair) auto
      have member: "(u,v) \<in> set part" using member_pair pair by simp
      have uv: "u < 8" "v < 8" using member subset positions by auto
      have different: "?i \<noteq> v * 8 + u"
      proof
        assume eq: "?i = v * 8 + u"
        have xu: "x = u" by (rule bounded_tile_coordinate_injective(1)[OF xy uv eq])
        have yv: "y = v" by (rule bounded_tile_coordinate_injective(2)[OF xy uv eq])
        with xu member absent show False by simp
      qed
      show "case pair of (u,v) \<Rightarrow> u < 8 \<and> v < 8 \<and> ?i \<noteq> v * 8 + u"
        using uv different unfolding pair by simp
    qed
  qed
  have before: "\<forall>(u,v) \<in> set before. u < 8 \<and> v < 8 \<and> ?i \<noteq> v * 8 + u"
    by (rule other) (use split unique in auto)
  obtain prefix where prefix: "foldl ?f (Some initial) before = Some prefix"
    "plane_at ?i prefix = plane_at ?i initial" "valid_saturated_planes (plane_at ?i prefix)"
    using imported_count_fold_other_bit[OF counts range valid before] by blast
  obtain a b c where planes: "prefix = (a,b,c)" by (cases prefix) auto
  have bounded: "unat (counts ! ?i) \<le> 8"
    using counts xy unfolding admissible_external_counts_def by blast
  obtain selected where selected: "rust_separator_count_cell counts x y (a,b,c) = Some selected"
    "decode_planes (plane_at ?i selected) =
      min 4 (decode_planes (plane_at ?i (a,b,c)) + unat (counts ! ?i))"
    using imported_count_cell_selected_boundary[OF xy border bounded] by blast
  have sides: "x = 0 \<or> x = 7 \<or> y = 0 \<or> y = 7"
    using border unfolding square_border_def by auto
  have selected_eq: "selected = rust_separator_add_count a b c (push_bit ?i 1) (counts ! ?i)"
    using selected(1) imported_count_cell_boundary[OF sides bounded, where a=a and b=b and c=c]
    by simp
  have selected_valid: "valid_saturated_planes (plane_at ?i selected)"
    unfolding selected_eq
    using imported_count_lane_preserves_validity[OF range bounded] prefix(3)
    unfolding planes by blast
  have after: "\<forall>(u,v) \<in> set after. u < 8 \<and> v < 8 \<and> ?i \<noteq> v * 8 + u"
    by (rule other) (use split unique in auto)
  obtain successor where successor: "foldl ?f (Some selected) after = Some successor"
    "plane_at ?i successor = plane_at ?i selected" "valid_saturated_planes (plane_at ?i successor)"
    using imported_count_fold_other_bit[OF counts range selected_valid after] by blast
  show ?thesis using prefix selected successor unfolding split planes by simp
qed

lemma imported_count_step_boundary_cell:
  fixes tile :: "64 word" and counts :: "8 word list" and x y :: nat
  assumes counts: "admissible_external_counts counts" and xy: "x < 8" "y < 8"
    and boundary: "square_border 8 (x,y)"
  shows "\<exists>bits_out. rust_separator_step_counts tile 1 counts = Some bits_out \<and>
    bit bits_out (y * 8 + x) = life_rule (finite_tile_grid tile (int x,int y))
      ([finite_tile_grid tile (int x - 1,int y), finite_tile_grid tile (int x + 1,int y),
        finite_tile_grid tile (int x,int y - 1), finite_tile_grid tile (int x,int y + 1),
        finite_tile_grid tile (int x - 1,int y - 1), finite_tile_grid tile (int x - 1,int y + 1),
        finite_tile_grid tile (int x + 1,int y - 1), finite_tile_grid tile (int x + 1,int y + 1)] @
       replicate (unat (counts ! (y * 8 + x))) True)"
proof -
  let ?i = "y * 8 + x"
  let ?inside = "[finite_tile_grid tile (int x - 1,int y), finite_tile_grid tile (int x + 1,int y),
      finite_tile_grid tile (int x,int y - 1), finite_tile_grid tile (int x,int y + 1),
      finite_tile_grid tile (int x - 1,int y - 1), finite_tile_grid tile (int x - 1,int y + 1),
      finite_tile_grid tile (int x + 1,int y - 1), finite_tile_grid tile (int x + 1,int y + 1)]"
  have range: "?i < 64" using xy by arith
  have border: "bit rust_separator_border ?i"
    using imported_border_mask_geometry[OF xy] boundary by simp
  obtain outer a b c interior where h1: "rust_scalar_h1 tile = (outer,(a,b,c),interior)"
    by (cases "rust_scalar_h1 tile") auto
  have valid: "valid_saturated_planes (plane_at ?i (a,b,c))"
    using imported_h1_border_planes_valid[OF range border, where bits=tile] h1 by simp
  have member: "(x,y) \<in> set tile_coordinates"
    using xy by (simp add: tile_coordinates_membership)
  have positions: "\<forall>(u,v) \<in> set tile_coordinates. u < 8 \<and> v < 8"
    by (auto simp: tile_coordinates_membership)
  obtain successor where folded: "foldl (\<lambda>state (u,v). case state of None \<Rightarrow> None
      | Some planes \<Rightarrow> rust_separator_count_cell counts u v planes)
      (Some (a,b,c)) tile_coordinates = Some successor"
    and count: "decode_planes (plane_at ?i successor) =
      min 4 (decode_planes (plane_at ?i (a,b,c)) + unat (counts ! ?i))"
    using imported_count_fold_selected_boundary[OF counts xy boundary valid
      tile_coordinates_distinct member positions] by blast
  obtain p q r where successor: "successor = (p,q,r)" by (cases successor) auto
  let ?bits_out = "rust_separator_boundary_result interior p q r outer"
  have stepped: "rust_separator_step_counts tile 1 counts = Some ?bits_out"
    using counts h1 folded unfolding admissible_external_counts_def tile_coordinates_def successor
    by (simp add: rust_separator_step_counts_def Let_def)
  have h1_count: "decode_planes (plane_at ?i (a,b,c)) =
      min 4 (length (filter id ?inside))"
    using imported_h1_border_count(2)[OF range border, where bits=tile]
    by (simp only: h1 fst_conv snd_conv tile_neighbour_wiring[OF xy, where tile=tile])
  have outer: "bit outer ?i = bit tile ?i"
    using imported_h1_border_count(1)[OF range border, where bits=tile] h1 by simp
  have interior: "\<not> bit interior ?i"
    using imported_h1_border_interior_zero[OF xy boundary, where tile=tile] h1 by simp
  have bit_rule: "bit ?bits_out ?i =
    (decode_planes (plane_at ?i (p,q,r)) = 3 \<or>
      (bit outer ?i \<and> decode_planes (plane_at ?i (p,q,r)) = 2))"
    by (rule imported_boundary_rule[OF range border interior])
  have center: "finite_tile_grid tile (int x,int y) = bit tile ?i"
    using xy by (simp add: finite_tile_grid_def)
  have "bit ?bits_out ?i = life_rule (finite_tile_grid tile (int x,int y))
      (?inside @ replicate (unat (counts ! ?i)) True)"
    using bit_rule count h1_count outer center unfolding successor
    by (auto simp: life_rule_def filter_append min_def; arith)
  then show ?thesis using stepped by blast
qed

lemma imported_count_step_interior_cell:
  fixes tile :: "64 word" and counts :: "8 word list" and x y :: nat
  assumes counts: "admissible_external_counts counts" and xy: "x < 8" "y < 8"
    and interior: "\<not> square_border 8 (x,y)"
  shows "\<exists>bits_out. rust_separator_step_counts tile 1 counts = Some bits_out \<and>
    bit bits_out (y * 8 + x) = synchronous_step (finite_tile_grid tile) (int x,int y)"
proof -
  let ?i = "y * 8 + x"
  have bounds: "0 < x" "x < 7" "0 < y" "y < 7"
    using xy interior unfolding square_border_def by auto
  have not_border: "\<not> bit rust_separator_border ?i"
    using imported_border_mask_geometry[OF xy] interior by simp
  obtain outer a b c inner where h1: "rust_scalar_h1 tile = (outer,(a,b,c),inner)"
    by (cases "rust_scalar_h1 tile") auto
  have valid: "valid_saturated_planes (plane_at ?i (a,b,c))"
    using imported_h1_interior_planes_zero[OF not_border, where bits=tile] h1
    by (simp add: valid_saturated_planes_def)
  have positions: "\<forall>(u,v) \<in> set tile_coordinates. u < 8 \<and> v < 8"
    by (auto simp: tile_coordinates_membership)
  obtain successor where folded: "foldl (\<lambda>state (u,v). case state of None \<Rightarrow> None
      | Some planes \<Rightarrow> rust_separator_count_cell counts u v planes)
      (Some (a,b,c)) tile_coordinates = Some successor"
    using imported_count_fold_interior_bit[OF counts xy interior valid positions] by blast
  obtain p q r where successor: "successor = (p,q,r)" by (cases successor) auto
  let ?bits_out = "rust_separator_boundary_result inner p q r outer"
  have stepped: "rust_separator_step_counts tile 1 counts = Some ?bits_out"
    using counts h1 folded unfolding admissible_external_counts_def tile_coordinates_def successor
    by (simp add: rust_separator_step_counts_def Let_def)
  have bit: "bit ?bits_out ?i = bit inner ?i"
    using not_border by (simp add: rust_separator_boundary_result_def bit_or_iff bit_and_iff)
  have "bit inner ?i = synchronous_step (finite_tile_grid tile) (int x,int y)"
    using imported_h1_interior_grid[OF bounds, where tile=tile] h1 by simp
  then show ?thesis using stepped bit by blast
qed

lemma finite_tile_halo_agree_inside:
  assumes "parent_tile p"
  shows "finite_tile_grid tile p = finite_halo_grid tile ports p"
  using assms by (cases p) (auto simp: parent_tile_def finite_halo_grid_def; arith)

lemma rust_separator_step_refines:
  fixes tile :: "64 word" and ports :: "8 word list"
  assumes length: "length ports = 36"
    and binary: "\<And>p. p \<in> set ports \<Longrightarrow> unat p \<le> 1"
  shows "\<exists>bits_out. rust_separator_step_8 tile 1 ports = Some bits_out \<and>
    (\<forall>x<8. \<forall>y<8. bit bits_out (y * 8 + x) =
      synchronous_step (finite_halo_grid tile ports) (int x,int y))"
proof -
  let ?counts = "rust_separator_port_counts ports"
  have admissible: "admissible_external_counts ?counts"
    by (rule imported_port_counts_admissible[OF length binary])
  have origin: "square_border 8 (0,0)" by (simp add: square_border_def)
  obtain bits_out where count_result: "rust_separator_step_counts tile 1 ?counts = Some bits_out"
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
    using count_result length no_large by (simp add: rust_separator_step_8_def)
  have point: "bit bits_out (y * 8 + x) =
      synchronous_step (finite_halo_grid tile ports) (int x,int y)" if xy: "x < 8" "y < 8" for x y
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
    have equal: "selected = bits_out" using selected(1) count_result by simp
    have count: "unat (?counts ! (y * 8 + x)) = external_ring_count ports x y"
      by (rule rust_port_counts_match_exterior[OF length binary xy])
    show ?thesis using selected(2) equal count life_rule_tile_and_exterior[OF xy, where tile=tile and ports=ports]
      by simp
  next
    case False
    obtain selected where selected: "rust_separator_step_counts tile 1 ?counts = Some selected"
      "bit selected (y * 8 + x) = synchronous_step (finite_tile_grid tile) (int x,int y)"
      using imported_count_step_interior_cell[OF admissible xy False, where tile=tile] by blast
    have equal: "selected = bits_out" using selected(1) count_result by simp
    have inside: "parent_interior (int x,int y)"
      using xy False by (auto simp: parent_interior_def square_border_def; arith)
    have same: "synchronous_step (finite_tile_grid tile) (int x,int y) =
        synchronous_step (finite_halo_grid tile ports) (int x,int y)"
      by (rule interior_ignores_exterior[OF inside]) (rule finite_tile_halo_agree_inside)
    show ?thesis using selected(2) equal same by simp
  qed
  show ?thesis using step point by blast
qed

end
