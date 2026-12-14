theory Rust_Separator_Port_Counts
  imports Rust_Separator_Core
begin

definition exterior_ring_neighbours :: "nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) list" where
  "exterior_ring_neighbours x y = filter (square_border 10)
    [(x,y), (x+1,y), (x+2,y), (x,y+1), (x+2,y+1),
     (x,y+2), (x+1,y+2), (x+2,y+2)]"

definition external_ring_count :: "8 word list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "external_ring_count ports x y =
    length (filter (\<lambda>p. bit (ports ! border_index 10 p) 0) (exterior_ring_neighbours x y))"

lemma exterior_ring_neighbours_length:
  "length (exterior_ring_neighbours x y) \<le> 8"
proof -
  let ?points = "[(x,y), (x+1,y), (x+2,y), (x,y+1), (x+2,y+1),
    (x,y+2), (x+1,y+2), (x+2,y+2)]"
  have "length (exterior_ring_neighbours x y) \<le> length ?points"
    unfolding exterior_ring_neighbours_def by (rule length_filter_le)
  also have "\<dots> = 8" by simp
  finally show ?thesis .
qed

lemma external_ring_count_bound:
  "external_ring_count ports x y \<le> 8"
proof -
  have "external_ring_count ports x y \<le> length (exterior_ring_neighbours x y)"
    by (simp add: external_ring_count_def)
  also have "\<dots> \<le> 8" by (rule exterior_ring_neighbours_length)
  finally show ?thesis .
qed

lemma exterior_ring_neighbours_interior:
  assumes "0 < x" "x < 7" "0 < y" "y < 7"
  shows "exterior_ring_neighbours x y = []"
  using assms by (auto simp: exterior_ring_neighbours_def square_border_def; arith)

lemma port_fold_length:
  assumes "\<And>a v. length (step a v) = length a"
  shows "length (foldl step a items) = length a"
  using assms by (induction items arbitrary: a) simp_all

lemma port_fold_word_sum:
  fixes step :: "('a::monoid_add) list \<Rightarrow> 'b \<Rightarrow> 'a list"
    and initial :: "'a list"
  assumes length: "length initial = n"
    and len: "\<And>a v. length (step a v) = length a"
    and effect: "\<And>a v. length a = n \<Longrightarrow> v \<in> set items \<Longrightarrow>
      step a v ! i = a ! i + delta v"
  shows "foldl step initial items ! i = initial ! i + sum_list (map delta items)"
  using length effect
proof (induction items arbitrary: initial)
  case Nil
  then show ?case by simp
next
  case (Cons v items)
  have size: "length (step initial v) = n" using len Cons.prems(1) by simp
  have val_eq: "step initial v ! i = initial ! i + delta v" using Cons.prems by simp
  have rest: "\<And>a w. length a = n \<Longrightarrow> w \<in> set items \<Longrightarrow> step a w ! i = a ! i + delta w"
    using Cons.prems by simp
  show ?case using Cons.IH[OF size rest] val_eq by (simp add: add.assoc)
qed

lemma port_filter_sum:
  "sum_list (map (\<lambda>p. if P p then f p else 0) xs) = sum_list (map f (filter P xs))"
  for f :: "'a \<Rightarrow> ('b::monoid_add)"
  by (induction xs) simp_all

lemma imported_add_port_length [simp]:
  "length (rust_separator_add_port_at ports x y dx dy counts) = length counts"
  by (simp add: rust_separator_add_port_at_def Let_def)

lemma imported_add_port_lookup:
  assumes xy: "x < 8" "y < 8" and offsets: "dx < 3" "dy < 3" and i: "i < length counts"
  shows "rust_separator_add_port_at ports x y dx dy counts ! i =
    counts ! i + (if i = y*8+x \<and> square_border 10 (x+dx,y+dy)
      then ports ! border_index 10 (x+dx,y+dy) else 0)"
proof -
  have ring: "square_border 10 (x+dx,y+dy) =
      (x+dx = 0 \<or> x+dx = 9 \<or> y+dy = 0 \<or> y+dy = 9)"
    using xy offsets by (simp add: square_border_def; arith)
  have center: "\<not> square_border 10 (x+1,y+1)" using xy by (simp add: square_border_def; arith)
  have index: "unat (rust_port_index (of_nat (x+dx)) (of_nat (y+dy))) =
      border_index 10 (x+dx,y+dy)" if "square_border 10 (x+dx,y+dy)"
    using imported_port_index_geometry[OF that] by (simp add: imported_port_index_def)
  show ?thesis using i center ring index
    by (auto simp: rust_separator_add_port_at_def Let_def nth_list_update split: if_splits)
qed

lemma imported_count_ports_at_length [simp]:
  "length (rust_separator_count_ports_at ports x y counts) = length counts"
  by (simp add: rust_separator_count_ports_at_def port_fold_length)

lemma imported_count_ports_at_lookup:
  assumes xy: "x < 8" "y < 8" and index: "i < length counts"
  shows "rust_separator_count_ports_at ports x y counts ! i =
    counts ! i + (if i = y*8+x then
      sum_list (map (\<lambda>p. ports ! border_index 10 p) (exterior_ring_neighbours x y)) else 0)"
proof (cases "0 < x \<and> x < 7 \<and> 0 < y \<and> y < 7")
  case True
  have empty: "exterior_ring_neighbours x y = []"
    using True by (auto intro: exterior_ring_neighbours_interior)
  show ?thesis using True empty by (auto simp: rust_separator_count_ports_at_def)
next
  case False
  have run_counts: "\<not> (((x \<noteq> 0 \<and> x \<noteq> 7) \<and> y \<noteq> 0) \<and> y \<noteq> 7)"
    using False xy by arith
  let ?delta = "\<lambda>dy dx. if i = y*8+x \<and> square_border 10 (x+dx,y+dy)
      then ports ! border_index 10 (x+dx,y+dy) else 0"
  let ?row = "\<lambda>a dy. foldl (\<lambda>a dx. rust_separator_add_port_at ports x y dx dy a) a [0..<3]"
  have row_len: "length (?row a dy) = length a" for a dy by (simp add: port_fold_length)
  have row:
    "?row a dy ! i = a ! i + sum_list (map (?delta dy) [0..<3])"
    if "length a = length counts" "dy < 3" for a dy
  proof (rule port_fold_word_sum)
    show "length a = length counts" by (rule that(1))
    show "\<And>b dx. length (rust_separator_add_port_at ports x y dx dy b) = length b" by simp
    fix b :: "8 word list" and dx :: nat
    assume "length b = length counts" "dx \<in> set [0..<3]"
    with that index show "rust_separator_add_port_at ports x y dx dy b ! i = b ! i + ?delta dy dx"
      by (simp add: imported_add_port_lookup[OF xy])
  qed
  have sum_rows:
    "foldl ?row counts [0..<3] ! i = counts ! i +
      sum_list (map (\<lambda>dy. sum_list (map (?delta dy) [0..<3])) [0..<3])"
    by (rule port_fold_word_sum[OF refl row_len]) (auto intro: row)
  have three: "[0..<3] = [0,1,2]" by eval
  have center: "\<not> square_border 10 (x+1,y+1)" using xy by (simp add: square_border_def; arith)
  have imported:
    "rust_separator_count_ports_at ports x y counts ! i = counts ! i +
      sum_list (map (\<lambda>dy. sum_list (map (?delta dy) [0..<3])) [0..<3])"
    using run_counts xy by (simp add: rust_separator_count_ports_at_def sum_rows; arith)
  show ?thesis
    unfolding imported
    by (cases "i = y*8+x")
      (simp_all only: simp_thms if_True if_False three
        exterior_ring_neighbours_def port_filter_sum[symmetric] list.map sum_list_simps
        center add_0_left add_0_right add.assoc)
qed

lemma port_fold_rows:
  "foldl (\<lambda>a y. foldl (\<lambda>a x. step a (x,y)) a xs) initial ys =
    foldl step initial (concat (map (\<lambda>y. map (\<lambda>x. (x,y)) xs) ys))"
  by (induction ys arbitrary: initial) (simp_all add: foldl_map)

lemma sum_list_unique_selection:
  fixes contribution :: "'a \<Rightarrow> 'b::monoid_add"
  assumes distinct: "distinct xs" and item: "a \<in> set xs"
  shows "sum_list (map (\<lambda>x. if x = a then contribution x else 0) xs) = contribution a"
proof -
  have absent: "sum_list (map (\<lambda>x. if x = a then contribution x else 0) ys) = 0"
    if "a \<notin> set ys" for ys
    using that by (induction ys) auto
  show ?thesis using distinct item
    by (induction xs) (auto simp: absent)
qed

lemma binary_port_word_sum:
  fixes ws :: "8 word list"
  assumes binary: "\<And>w. w \<in> set ws \<Longrightarrow> unat w \<le> 1"
    and length: "length ws \<le> 8"
  shows "sum_list ws = of_nat (length (filter (\<lambda>w. bit w 0) ws))"
    and "unat (sum_list ws) = length (filter (\<lambda>w. bit w 0) ws)"
proof -
  have item: "w = of_nat (if bit w 0 then 1 else 0)" if "w \<in> set ws" for w :: "8 word"
  proof -
    have cases: "unat w = 0 \<or> unat w = 1" using binary[OF that] by arith
    have cast: "(of_nat (unat w) :: 8 word) = w" by simp
    have "w = 0 \<or> w = 1"
    proof (cases "unat w = 0")
      case True
      have "w = 0" using cast True by simp
      then show ?thesis by (rule disjI1)
    next
      case False
      have "unat w = 1" using cases False by blast
      with cast have "w = 1" by simp
      then show ?thesis by (rule disjI2)
    qed
    then show ?thesis by (auto simp: bit_1_iff)
  qed
  have source: "ws = map (\<lambda>w. of_nat (if bit w 0 then 1 else 0)) ws"
  proof (rule sym, rule map_idI)
    fix w assume w: "w \<in> set ws"
    show "of_nat (if bit w 0 then 1 else 0) = w" by (rule item[OF w, symmetric])
  qed
  have count: "sum_list (map (\<lambda>w. if bit w 0 then 1 else 0) zs) =
      length (filter (\<lambda>w. bit w 0) zs)" for zs :: "8 word list"
    by (induction zs) simp_all
  have cast: "sum_list (map (of_nat :: nat \<Rightarrow> 8 word) ns) = of_nat (sum_list ns)" for ns
    by (induction ns) simp_all
  have mapping: "map (\<lambda>w. of_nat (if bit w 0 then 1 else 0)) ws =
    map (of_nat :: nat \<Rightarrow> 8 word) (map (\<lambda>w. if bit w 0 then 1 else 0) ws)"
    by (simp add: comp_def)
  have "sum_list ws = sum_list (map (\<lambda>w. of_nat (if bit w 0 then 1 else 0)) ws)"
    by (rule arg_cong[OF source])
  also have "\<dots> = of_nat (length (filter (\<lambda>w. bit w 0) ws))"
    by (simp only: mapping cast count)
  finally show first: "sum_list ws = of_nat (length (filter (\<lambda>w. bit w 0) ws))" .
  have filtered_le: "length (filter (\<lambda>w. bit w 0) ws) \<le> length ws"
    by (rule length_filter_le)
  have small: "length (filter (\<lambda>w. bit w 0) ws) \<le> 8"
    by (rule order_trans[OF filtered_le length])
  have limit256: "length (filter (\<lambda>w. bit w 0) ws) < 256"
    using small by arith
  have limit: "length (filter (\<lambda>w. bit w 0) ws) < 2 ^ LENGTH(8)"
    using limit256 by simp
  show "unat (sum_list ws) = length (filter (\<lambda>w. bit w 0) ws)"
    by (simp only: first unat_of_nat mod_less[OF limit])
qed

theorem rust_port_counts_match_exterior:
  assumes len: "length ports = 36"
    and binary: "\<And>p. p \<in> set ports \<Longrightarrow> unat p \<le> 1"
    and xy: "x < 8" "y < 8"
  shows "unat (rust_separator_port_counts ports ! (y*8+x)) = external_ring_count ports x y"
proof -
  let ?positions = "concat (map (\<lambda>v. map (\<lambda>u. (u,v)) [0..<8]) [0..<8])"
  let ?i = "y*8+x"
  let ?step = "\<lambda>a (u,v). rust_separator_count_ports_at ports u v a"
  let ?words = "\<lambda>(u,v). map (\<lambda>p. ports ! border_index 10 p) (exterior_ring_neighbours u v)"
  let ?delta = "\<lambda>p. if p = (x,y) then sum_list (?words p) else 0"
  have positions: "(u,v) \<in> set ?positions \<longleftrightarrow> u < 8 \<and> v < 8" for u v by (auto; rule bexI[where x=v]; auto)
  have range: "?i < 64" using xy by arith
  have distinct: "distinct ?positions" by eval
  have same_len: "length (?step a p) = length a" for a p by (cases p) simp
  have selected: "(x,y) \<in> set ?positions" using xy positions by simp
  have added: "?step a p ! ?i = a ! ?i + ?delta p"
    if length: "length a = 64" and item: "p \<in> set ?positions" for a p
  proof -
    obtain u v where p: "p = (u,v)" by (cases p) auto
    have uv: "u < 8" "v < 8" using item positions p by simp_all
    have xm: "(y*8+x) mod 8 = x" using xy(1) by simp
    have um: "(v*8+u) mod 8 = u" using uv(1) by simp
    have yd: "(y*8+x) div 8 = y" using xy(1) by (simp add: div_add1_eq)
    have vd: "(v*8+u) div 8 = v" using uv(1) by (simp add: div_add1_eq)
    have unique: "(?i = v*8+u) = ((u,v) = (x,y))"
    proof
      assume eq: "?i = v*8+u"
      have "x = u" using eq xm um by simp
      moreover have "y = v" using eq yd vd by simp
      ultimately show "(u,v) = (x,y)" by simp
    next
      assume "(u,v) = (x,y)"
      then show "?i = v*8+u" by simp
    qed
    have "?i < length a" using length range by simp
    then show ?thesis
      by (simp add: p unique imported_count_ports_at_lookup[OF uv])
  qed
  have applied:
    "foldl ?step (replicate 64 0) ?positions ! ?i =
      (replicate 64 0) ! ?i + sum_list (map ?delta ?positions)"
    by (rule port_fold_word_sum[OF _ same_len added]) simp
  have unique_sum: "sum_list (map ?delta ?positions) = sum_list (?words (x,y))"
    using sum_list_unique_selection[OF distinct selected, where contribution="\<lambda>p. sum_list (?words p)"]
    by simp
  have rows: "rust_separator_port_counts ports = foldl ?step (replicate 64 0) ?positions"
    unfolding rust_separator_port_counts_def
    using port_fold_rows[where step="?step" and xs="[0..<8]" and ys="[0..<8]"
      and initial="replicate 64 0"]
    by (simp only: case_prod_conv)
  have lookup: "rust_separator_port_counts ports ! ?i = sum_list (?words (x,y))"
    using applied unique_sum range by (simp only: rows nth_replicate if_True add_0_left)
  have bin: "unat p \<le> 1" if "p \<in> set (?words (x,y))" for p
  proof -
    let ?port = "\<lambda>q. ports ! border_index 10 q"
    have member: "p \<in> ?port ` set (exterior_ring_neighbours x y)"
      using that by (simp only: case_prod_conv set_map)
    then obtain q where q: "q \<in> set (exterior_ring_neighbours x y)" "p = ?port q"
      by (elim imageE) blast
    have border: "square_border 10 q"
      using q(1) unfolding exterior_ring_neighbours_def
      by (simp only: set_filter mem_Collect_eq; blast)
    have index: "border_index 10 q < length ports"
      using border_index_bijection(1)[of 10 "fst q" "snd q"] border len by (cases q) simp
    show ?thesis using binary[OF nth_mem[OF index]] q(2) by simp
  qed
  have words_len: "length (?words (x,y)) \<le> 8"
    by (simp add: exterior_ring_neighbours_length)
  show ?thesis using binary_port_word_sum(2)[OF bin words_len] lookup
    by (simp add: external_ring_count_def filter_map comp_def)
qed


lemma zero_tile_halo_reads_exterior_ring:
  assumes "gx < 10" "gy < 10"
  shows "finite_halo_grid 0 ports (int gx - 1,int gy - 1) =
    (square_border 10 (gx,gy) \<and> bit (ports ! border_index 10 (gx,gy)) 0)"
proof -
  have bounds: "-1 \<le> int gx - 1" "int gx - 1 \<le> 8" "-1 \<le> int gy - 1" "int gy - 1 \<le> 8"
    using assms by arith+
  have ring: "square_border 10 (gx,gy) =
      (int gx - 1 = -1 \<or> int gx - 1 = 8 \<or> int gy - 1 = -1 \<or> int gy - 1 = 8)"
    using assms by (simp add: square_border_def; arith)
  show ?thesis using bounds
    by (simp add: finite_halo_grid_def finite_tile_grid_def ring)
qed

lemma external_ring_count_neighbour_order:
  fixes ports :: "8 word list"
  assumes xy: "x < 8" "y < 8"
  defines "g \<equiv> finite_halo_grid 0 ports" and "u \<equiv> int x" and "v \<equiv> int y"
  shows "external_ring_count ports x y = length (filter id
    [g (u-1,v), g (u+1,v), g (u,v-1), g (u,v+1),
     g (u-1,v-1), g (u-1,v+1), g (u+1,v-1), g (u+1,v+1)])"
proof -
  let ?points = "[(x,y), (x+1,y), (x+2,y), (x,y+1), (x+2,y+1),
    (x,y+2), (x+1,y+2), (x+2,y+2)]"
  let ?selected = "\<lambda>p. square_border 10 p \<and> bit (ports ! border_index 10 p) 0"
  have through: "length (filter (\<lambda>p. bit (ports ! border_index 10 p) 0)
       (filter (square_border 10) points)) = length (filter ?selected points)" for points
    by (induction points) auto
  have external: "external_ring_count ports x y = length (filter ?selected ?points)"
    by (simp only: external_ring_count_def exterior_ring_neighbours_def through)
  have positions:
    "map ?selected ?points = map (\<lambda>(a,b). g (int a - 1,int b - 1)) ?points"
  proof (rule map_cong[OF refl])
    fix p assume p: "p \<in> set ?points"
    obtain a b where ab: "p = (a,b)" by (cases p) auto
    have bounds: "a < 10" "b < 10" using p xy ab by (auto; arith)+
    show "?selected p = (case p of (a,b) \<Rightarrow> g (int a - 1,int b - 1))"
      by (simp only: ab g_def case_prod_conv zero_tile_halo_reads_exterior_ring[OF bounds])
  qed
  have order:
    "map (\<lambda>(a,b). g (int a - 1,int b - 1)) ?points =
      [g (u-1,v-1), g (u,v-1), g (u+1,v-1), g (u-1,v), g (u+1,v),
       g (u-1,v+1), g (u,v+1), g (u+1,v+1)]"
    by (simp add: u_def v_def add.commute)
  have filtered_length: "length (filter id bools) =
      sum_list (map (\<lambda>b. if b then 1 else 0) bools)" for bools :: "bool list"
    by (induction bools) simp_all
  have filter_map_length: "length (filter id (map ?selected ps)) = length (filter ?selected ps)" for ps
    by (induction ps) simp_all
  have "external_ring_count ports x y = length (filter id (map ?selected ?points))"
    by (simp only: external filter_map_length)
  also have "\<dots> = length (filter id
    [g (u-1,v), g (u+1,v), g (u,v-1), g (u,v+1),
     g (u-1,v-1), g (u-1,v+1), g (u+1,v-1), g (u+1,v+1)])"
  proof -
    have mapped: "map ?selected ?points =
      [g (u-1,v-1), g (u,v-1), g (u+1,v-1), g (u-1,v), g (u+1,v),
       g (u-1,v+1), g (u,v+1), g (u+1,v+1)]"
      using positions order by (rule trans)
    show ?thesis
      by (subst mapped) (simp only: filtered_length list.map sum_list_simps
          add.assoc add.commute add.left_commute)
  qed
  finally show ?thesis .
qed


lemma rust_port_counts_obey_cell_guards:
  assumes len: "length ports = 36"
    and binary: "\<And>p. p \<in> set ports \<Longrightarrow> unat p \<le> 1"
    and xy: "x < 8" "y < 8"
  shows "unat (rust_separator_port_counts ports ! (y * 8 + x)) \<le> 8"
    and "square_border 8 (x,y) \<or> rust_separator_port_counts ports ! (y * 8 + x) = 0"
proof -
  have val_eq: "unat (rust_separator_port_counts ports ! (y * 8 + x)) = external_ring_count ports x y"
    by (rule rust_port_counts_match_exterior[OF len binary xy])
  show "unat (rust_separator_port_counts ports ! (y * 8 + x)) \<le> 8"
    by (simp only: val_eq external_ring_count_bound)
  show "square_border 8 (x,y) \<or> rust_separator_port_counts ports ! (y * 8 + x) = 0"
  proof (cases "square_border 8 (x,y)")
    case True
    then show ?thesis by simp
  next
    case False
    have nonedge: "x \<noteq> 0" "x \<noteq> 7" "y \<noteq> 0" "y \<noteq> 7"
      using False xy by (auto simp: square_border_def)
    have interior: "0 < x" "x < 7" "0 < y" "y < 7" using xy nonedge by arith+
    have "external_ring_count ports x y = 0"
      by (simp add: external_ring_count_def exterior_ring_neighbours_interior[OF interior])
    with val_eq have zero: "unat (rust_separator_port_counts ports ! (y * 8 + x)) = 0" by simp
    have cast: "(of_nat (unat (rust_separator_port_counts ports ! (y * 8 + x))) :: 8 word) =
      rust_separator_port_counts ports ! (y * 8 + x)" by simp
    have "rust_separator_port_counts ports ! (y * 8 + x) = 0" using cast zero by simp
    then show ?thesis by simp
  qed
qed

theorem rust_separator_supported_input_bounds:
  assumes len: "length ports = 36"
    and binary: "\<And>p. p \<in> set ports \<Longrightarrow> unat p \<le> 1"
    and xy: "x < 8" "y < 8"
    and offsets: "dx < 3" "dy < 3"
  shows "y * 8 + x < 64"
    and "x + dx < 10" "y + dy < 10"
    and "square_border 10 (x+dx,y+dy) \<Longrightarrow>
      unat (rust_port_index (of_nat (x+dx)) (of_nat (y+dy))) < length ports"
    and "unat (rust_separator_port_counts ports ! (y*8+x)) \<le> 8"
proof -
  show "y * 8 + x < 64" using xy by arith
  show "x + dx < 10" "y + dy < 10" using xy offsets by arith+
  show "unat (rust_port_index (of_nat (x+dx)) (of_nat (y+dy))) < length ports"
    if border: "square_border 10 (x+dx,y+dy)"
  proof -
    have index: "unat (rust_port_index (of_nat (x+dx)) (of_nat (y+dy))) =
        border_index 10 (x+dx,y+dy)"
      using imported_port_index_geometry[OF border] by (simp add: imported_port_index_def)
    have ring: "border_index 10 (x+dx,y+dy) < 36"
      using border_index_bijection(1)[of 10 "x+dx" "y+dy"] border by simp
    show ?thesis using ring by (simp only: index len)
  qed
  show "unat (rust_separator_port_counts ports ! (y*8+x)) \<le> 8"
    by (rule rust_port_counts_obey_cell_guards[OF len binary xy])
qed

end
