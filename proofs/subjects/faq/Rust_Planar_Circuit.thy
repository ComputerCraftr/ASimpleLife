theory Rust_Planar_Circuit
  imports Rust_Faq_Circuit
begin

unbundle bit_operations_syntax

text \<open>This bounded theorem covers the imported 16-bit adapter and mask.
It does not prove the surrounding physical sampling loop or factor projection.\<close>

lemma rust_planar_next_life:
  fixes center n0 n1 n2 n3 n4 n5 n6 n7 :: "16 word"
  assumes "i < 16"
  shows "bit (rust_planar_next center [n0,n1,n2,n3,n4,n5,n6,n7]) i =
    life_rule (bit center i) (map (\<lambda>n. bit n i) [n0,n1,n2,n3,n4,n5,n6,n7])"
proof -
  have "i < 64" using assms by simp
  from rust_faq_next_cell_life[OF this, where center="ucast center" and
      n0="ucast n0" and n1="ucast n1" and n2="ucast n2" and n3="ucast n3" and
      n4="ucast n4" and n5="ucast n5" and n6="ucast n6" and n7="ucast n7"]
  show ?thesis using assms by (simp add: rust_planar_next_def bit_ucast_iff)
qed

lemma rust_planar_demand_fold:
  fixes acc :: "16 word"
  assumes "i < 16"
  shows "bit (foldl (\<lambda>bits (wanted, observed).
      bits AND (case wanted of None \<Rightarrow> -1 | Some True \<Rightarrow> observed | Some False \<Rightarrow> NOT observed)) acc xs) i =
    (bit acc i \<and> list_all (\<lambda>(wanted, observed).
       case wanted of None \<Rightarrow> True | Some b \<Rightarrow> bit observed i = b) xs)"
  using assms
proof (induction xs arbitrary: acc)
  case Nil
  then show ?case by simp
next
  case (Cons x xs)
  obtain wanted observed where "x = (wanted, observed)" by (cases x)
  then show ?case using Cons
    by (cases wanted; auto simp: bit_and_iff bit_not_iff split: bool.splits)
qed

lemma rust_planar_demand_correct:
  assumes "i < 16"
  shows "bit (rust_planar_demand marks demand) i =
    list_all (\<lambda>(wanted, observed).
      case wanted of None \<Rightarrow> True | Some b \<Rightarrow> bit observed i = b) (zip demand marks)"
  using rust_planar_demand_fold[OF assms, of "-1" "zip demand marks"] assms
  by (simp add: rust_planar_demand_def)

lemma rust_planar_lane_masks:
  assumes "i < 16" "p < 4"
  shows "bit (rust_planar_lanes ! p) i = bit i p"
proof -
  have check: "list_all (\<lambda>i. list_all (\<lambda>p. bit (rust_planar_lanes ! p) i = bit i p)
      [0..<4]) [0..<16]" by eval
  show ?thesis using assms check by (auto simp: list_all_iff)
qed

end
