theory Rust_Monge_Periodic
  imports Rust_Monge_Session Rust_D4_Morton
begin

text \<open>The importer checks the actual level, origin, framed-child and prefix
guards and the Morton-bit reader. This conditional theorem assumes that the
128-bit prefix decodes the top two framed quadrants, equal framed child IDs
produce equal physical quadrants, and the session frame maps the physical
coordinates to the owner. Those arena and bit-layout refinements are not
proved here.\<close>

text \<open>The occurrence frame is the physical-to-owner pullback. The
coordinate action and quadrant permutation are independently lowered from the
actual Rust D4 implementation. This finite certificate fixes direction,
including the two non-self-inverse quarter turns.\<close>

lemma monge_owner_frame_quadrant_table:
  "list_all (\<lambda>f. list_all (\<lambda>q.
    (let (u,v) = rust_d4_coordinate f 15 (int (8 * (q mod 2))) (int (8 * (q div 2)))
     in rust_uniform_quad_perms ! f ! q = nat (u div 8) + 2 * nat (v div 8))) [0..<4]) [0..<8]"
  by eval

lemma monge_owner_frame_quadrant_direction:
  assumes "f < 8" "q < 4"
  shows "(let (u,v) = rust_d4_coordinate f 15 (int (8 * (q mod 2))) (int (8 * (q div 2)))
     in rust_uniform_quad_perms ! f ! q = nat (u div 8) + 2 * nat (v div 8))"
  using monge_owner_frame_quadrant_table assms by (auto simp: list_all_iff)

lemma monge_owner_frame_coordinate_refines:
  fixes f :: nat and x y :: int
  assumes "f < 8" "0 \<le> x" "x \<le> 31" "0 \<le> y" "y \<le> 31"
  shows "rust_d4_coordinate f 31 x y = integer_square_map (rust_d4_action f) 31 (x,y)"
  using assms by (intro rust_d4_coordinate_refines; simp)

lemma monge_periodic_prefix_reader:
  fixes top canonical physical :: "nat \<Rightarrow> nat \<Rightarrow> bool"
    and physical_to_owner :: "nat \<times> nat \<Rightarrow> nat \<times> nat"
  assumes top: "\<And>x y. x < 16 \<Longrightarrow> y < 8 \<Longrightarrow> top x y = canonical x y"
      and repeat: "\<And>x y. x < 16 \<Longrightarrow> y < 16 \<Longrightarrow> canonical x (y mod 8) = canonical x y"
      and bounds: "fst (physical_to_owner (x,y)) < 16" "snd (physical_to_owner (x,y)) < 16"
      and physical: "physical x y = canonical (fst (physical_to_owner (x,y))) (snd (physical_to_owner (x,y)))"
  shows "rust_periodic_read top physical_to_owner x y = physical x y"
proof -
  let ?u = "fst (physical_to_owner (x,y))"
  let ?v = "snd (physical_to_owner (x,y))"
  have "top ?u (?v mod 8) = canonical ?u (?v mod 8)"
    by (rule top[OF bounds(1)]) simp
  also have "... = canonical ?u ?v" by (rule repeat[OF bounds])
  finally show ?thesis
    using physical by (cases "physical_to_owner (x,y)") (simp add: rust_periodic_read_def)
qed

lemma monge_tiled_prefix_reader:
  fixes top canonical physical :: "nat \<Rightarrow> nat \<Rightarrow> bool"
    and physical_to_owner :: "nat \<times> nat \<Rightarrow> nat \<times> nat"
  assumes top: "\<And>x y. x < 16 \<Longrightarrow> y < 8 \<Longrightarrow> top x y = canonical x y"
      and reflect: "\<And>x y. x < 16 \<Longrightarrow> y < 16 \<Longrightarrow>
        canonical x (if y < 8 then y else 15-y) = canonical x y"
      and tile: "\<And>x y. x < 32 \<Longrightarrow> y < 32 \<Longrightarrow> canonical (x mod 16) (y mod 16) = canonical x y"
      and bounds: "fst (physical_to_owner (x,y)) < 32" "snd (physical_to_owner (x,y)) < 32"
      and physical: "physical x y = canonical (fst (physical_to_owner (x,y))) (snd (physical_to_owner (x,y)))"
  shows "rust_tiled_periodic_read top physical_to_owner x y = physical x y"
proof -
  let ?u = "fst (physical_to_owner (x,y))"
  let ?v = "snd (physical_to_owner (x,y))"
  let ?a = "?u mod 16"
  let ?b = "?v mod 16"
  let ?row = "if ?b < 8 then ?b else 15 - ?b"
  have a: "?a < 16" and b: "?b < 16" by simp_all
  have row: "?row < 8" using b by auto
  have "top ?a ?row = canonical ?a ?row" by (rule top[OF a row])
  also have "... = canonical ?a ?b" by (rule reflect[OF a b])
  also have "... = canonical ?u ?v" by (rule tile[OF bounds])
  finally show ?thesis unfolding rust_tiled_periodic_read_def case_prod_beta Let_def physical .
qed

text \<open>The packed fallback opens the requested physical parent once (and
the outer parent once for level five), then uses four existing level-three
prefixes. The following statement assumes the arena's four physical child
references and their packed prefix bits denote the corresponding source
cells. It does not establish their lifetime or reconstruction invariant.\<close>

lemma monge_packed_parent_reader:
  fixes tiles :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool"
    and child_cell :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool"
    and physical :: "nat \<Rightarrow> nat \<Rightarrow> bool"
  assumes tile: "\<And>q x y. q < 4 \<Longrightarrow> x < 8 \<Longrightarrow> y < 8 \<Longrightarrow> tiles q x y = child_cell q x y"
      and parent: "\<And>x y. x < 16 \<Longrightarrow> y < 16 \<Longrightarrow>
        physical x y = child_cell (2 * (y div 8) + x div 8) (x mod 8) (y mod 8)"
      and bounds: "x < 16" "y < 16"
  shows "rust_packed_parent_read tiles x y = physical x y"
proof -
  have q: "2 * (y div 8) + x div 8 < 4" using bounds by arith
  have a: "x mod 8 < 8" and b: "y mod 8 < 8" by simp_all
  show ?thesis using tile[OF q a b] parent[OF bounds]
    by (simp add: rust_packed_parent_read_def)
qed

end
