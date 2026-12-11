theory Rust_Candidate_Geometry
  imports Rust_Import
begin

unbundle bit_operations_syntax

text \<open>This finite certificate compares the source-derived seven neighbor
wires with cross-quadrant geometry on every one-hot source. It does not yet
prove the saturating fold, joined step, or centered candidate crop.\<close>

definition candidate_onehot :: "nat \<Rightarrow> nat \<Rightarrow> 64 word list" where
  "candidate_onehot source lane = (replicate 4 0)[source := push_bit lane 1]"

definition candidate_onehot_count :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "candidate_onehot_count receiver lane source source_lane =
     (let wire = rust_candidate_wiring (candidate_onehot source source_lane) ! receiver;
          neighbors = rust_candidate_neighbors (wire ! 1) (wire ! 2) (wire ! 3)
      in length (filter (\<lambda>w. bit w lane) neighbors))"

definition candidate_external_neighbour :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "candidate_external_neighbour receiver lane source source_lane \<longleftrightarrow>
    (let x = int ((receiver mod 2) * 8 + lane mod 8);
         y = int ((receiver div 2) * 8 + lane div 8);
         u = int ((source mod 2) * 8 + source_lane mod 8);
         v = int ((source div 2) * 8 + source_lane div 8)
     in receiver \<noteq> source \<and> abs (x-u) \<le> 1 \<and> abs (y-v) \<le> 1)"

lemma rust_candidate_onehot_certificate:
  "list_all (\<lambda>q. list_all (\<lambda>p. list_all (\<lambda>s. list_all (\<lambda>k.
    candidate_onehot_count q p s k = (if candidate_external_neighbour q p s k then 1 else 0))
    [0..<64]) [0..<4]) [0..<64]) [0..<4]"
  by eval

theorem rust_candidate_onehot_external_count:
  assumes "receiver < 4" "lane < 64" "source < 4" "source_lane < 64"
  shows "candidate_onehot_count receiver lane source source_lane =
    (if candidate_external_neighbour receiver lane source source_lane then 1 else 0)"
  using rust_candidate_onehot_certificate assms by (auto simp: list_all_iff)

text \<open>The imported neighbor moves preserve bitwise unions. This is a
building block for lifting the one-hot certificate to arbitrary source words.\<close>

lemma rust_candidate_neighbors_union:
  "rust_candidate_neighbors (h OR h') (v OR v') (d OR d') =
   map2 (OR) (rust_candidate_neighbors h v d) (rust_candidate_neighbors h' v' d')"
  by (simp add: rust_candidate_neighbors_def; intro conjI; rule bit_eqI; simp add: bit_simps; blast)

lemma rust_candidate_wiring_union:
  assumes "length xs = 4" "length ys = 4"
  shows "rust_candidate_wiring (map2 (OR) xs ys) =
    map2 (map2 (OR)) (rust_candidate_wiring xs) (rust_candidate_wiring ys)"
proof -
  have xlen: "length xs = Suc (Suc (Suc (Suc 0)))" using assms(1) by simp
  then obtain a b c d where xs: "xs = [a,b,c,d]"
    by (auto simp only: length_Suc_conv length_0_conv)
  have ylen: "length ys = Suc (Suc (Suc (Suc 0)))" using assms(2) by simp
  then obtain e f g h where ys: "ys = [e,f,g,h]"
    by (auto simp only: length_Suc_conv length_0_conv)
  show ?thesis
    by (simp add: xs ys rust_candidate_wiring_def; intro conjI; rule bit_eqI; simp add: bit_simps; blast)
qed

end
