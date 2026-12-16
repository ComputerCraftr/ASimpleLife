theory Rust_D4_Quadrant_Routing
  imports Rust_D4_Uniform
begin

text \<open>Shared bounded physical quadrant routing, used by factor and packed-transform callers. The source-linked D4 action and quadrant tables determine geometry; owner identity and child fidelity remain separate contracts.\<close>

lemma d4_quadrant_split_routes:
  "list_all (\<lambda>half. list_all (\<lambda>f. list_all (\<lambda>q.
    list_all (\<lambda>y. list_all (\<lambda>x.
      let gx = x + (if q mod 2 = 1 then half else 0);
          gy = y + (if q div 2 = 1 then half else 0);
          whole = rust_d4_coordinate f (int (2 * half - 1)) (int gx) (int gy);
          local = rust_d4_coordinate f (int (half - 1)) (int x) (int y);
          selected = (if fst whole < int half then 0 else 1) +
                     (if snd whole < int half then 0 else 2)
      in selected = rust_uniform_quad_perms ! f ! q \<and>
         fst whole mod int half = fst local \<and> snd whole mod int half = snd local)
      [0..<half]) [0..<half]) [0..<4]) [0..<8]) [8,16,32]"
  by eval

lemma d4_quadrant_split_at:
  fixes half f q x y gx gy :: nat and whole local :: "int \<times> int"
  assumes "half \<in> {8,16,32}" "f < 8" "q < 4" "x < half" "y < half"
  defines "gx \<equiv> x + (if q mod 2 = 1 then half else 0)"
    and "gy \<equiv> y + (if q div 2 = 1 then half else 0)"
    and "whole \<equiv> rust_d4_coordinate f (int (2 * half - 1)) (int gx) (int gy)"
    and "local \<equiv> rust_d4_coordinate f (int (half - 1)) (int x) (int y)"
  shows "(if fst whole < int half then 0 else 1) + (if snd whole < int half then 0 else 2) = rust_uniform_quad_perms ! f ! q"
    "fst whole mod int half = fst local" "snd whole mod int half = snd local"
proof -
  have h: "half \<in> set [8,16,32]" using assms(1) by simp
  have f: "f \<in> set [0..<8]" using assms(2) by simp
  have q: "q \<in> set [0..<4]" using assms(3) by simp
  have y: "y \<in> set [0..<half]" using assms(5) by simp
  have x: "x \<in> set [0..<half]" using assms(4) by simp
  note result = d4_quadrant_split_routes[unfolded list_all_iff, rule_format, OF h f q y x]
  show "(if fst whole < int half then 0 else 1) + (if snd whole < int half then 0 else 2) = rust_uniform_quad_perms ! f ! q"
    "fst whole mod int half = fst local" "snd whole mod int half = snd local"
    using result by (simp_all only: Let_def gx_def gy_def whole_def local_def)
qed

end
