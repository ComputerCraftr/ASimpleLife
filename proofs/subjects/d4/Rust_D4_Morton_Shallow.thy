theory Rust_D4_Morton_Shallow
  imports Rust_D4_Morton
begin

text \<open>These routes cover the actual one- and two-stage prefixes used
for framed level-one and level-two canonical rows. The coordinate identity
is independent of the row's contents and says nothing about row liveness.\<close>

definition shallow_origins :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat list" where
  "shallow_origins level f i = (if f=0 then [i] else if level=1 then
    digit_origins 1 0x1111111111111111 f i else
    concat (map (digit_origins 1 0x1111111111111111 f)
      (digit_origins 4 0x000f000f000f000f f i)))"

lemma shallow_origins_bit:
  assumes "level \<in> {1,2}"
  shows "bit (if level=1 then rust_morton_level_one f w else rust_morton_level_two f w) i =
    (\<exists>j\<in>set (shallow_origins level f i). bit w j)"
  using assms unfolding rust_morton_level_one_def rust_morton_level_two_def shallow_origins_def
  by (cases "f=0"; auto simp: digit_origins_bit set_concat)

lemma shallow_all_routes:
  "list_all (\<lambda>level. list_all (\<lambda>f. list_all (\<lambda>x. list_all (\<lambda>y.
      shallow_origins level f (63 - encoded_morton x y) =
      [morton_address (rust_d4_coordinate f (int (2^level - 1)) (int x) (int y))])
    [0..<2^level]) [0..<2^level]) [0..<8]) [1,2]"
  by eval

theorem rust_shallow_morton_coordinate:
  assumes level: "level \<in> {1,2}" and f: "f < 8" and x: "x < 2^level" and y: "y < 2^level"
  shows "bit (if level=1 then rust_morton_level_one f w else rust_morton_level_two f w)
      (63 - encoded_morton x y) =
    bit w (morton_address (integer_square_map (rust_d4_action f) (int (2^level - 1)) (int x,int y)))"
proof -
  have route: "shallow_origins level f (63 - encoded_morton x y) =
      [morton_address (rust_d4_coordinate f (int (2^level - 1)) (int x) (int y))]"
    using shallow_all_routes level f x y by (auto simp: list_all_iff)
  have coord: "rust_d4_coordinate f (int (2^level - 1)) (int x) (int y) =
      integer_square_map (rust_d4_action f) (int (2^level - 1)) (int x,int y)"
    using level x y by (intro rust_d4_coordinate_refines[OF f]; auto; presburger)
  have out: "bit (if level=1 then rust_morton_level_one f w else rust_morton_level_two f w)
      (63 - encoded_morton x y) =
    bit w (morton_address (rust_d4_coordinate f (int (2^level - 1)) (int x) (int y)))"
    using shallow_origins_bit[OF level, where f=f and w=w and i="63 - encoded_morton x y"] route
    by (simp only: route set_simps; blast)
  show ?thesis using out coord by metis
qed

end
