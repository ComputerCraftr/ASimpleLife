theory Rust_Monge_Certificate
  imports Rust_Monge_Schedule
begin

lemma rust_monge_certify_adjacent:
  assumes "rust_monge_certify cost" "r < 3" "c < 3"
  shows "cost r c + cost (Suc r) (Suc c) \<le> cost r (Suc c) + cost (Suc r) c"
  using assms by (auto simp: rust_monge_certify_def list_all_iff)

lemma monotone_finite_chain:
  fixes g :: "nat \<Rightarrow> int"
  assumes "a \<le> b" "b < 4"
    and adjacent: "\<And>i. i < 3 \<Longrightarrow> g (Suc i) \<le> g i"
  shows "g b \<le> g a"
  using assms(1,2)
proof (induction b)
  case 0
  then show ?case by simp
next
  case (Suc b)
  show ?case
  proof (cases "a \<le> b")
    case True
    have h: "b < 3" using Suc.prems(2) by arith
    show ?thesis using adjacent[OF h] Suc.IH[OF True] h by auto
  next
    case False
    then have "a = Suc b" using Suc.prems(1) by arith
    then show ?thesis by simp
  qed
qed

lemma rust_monge_certify_global:
  fixes cost :: "nat \<Rightarrow> nat \<Rightarrow> nat"
  assumes certified: "rust_monge_certify cost"
    and rows: "r \<le> s" "s < 4" and cols: "c \<le> d" "d < 4"
  shows "cost r c + cost s d \<le> cost r d + cost s c"
proof -
  have horizontal: "int (cost s (Suc j)) - int (cost s j) \<le>
      int (cost r (Suc j)) - int (cost r j)" if j: "j < 3" for j
  proof (rule monotone_finite_chain[OF rows, where
      g="\<lambda>i. int (cost i (Suc j)) - int (cost i j)"])
    fix i :: nat assume i: "i < 3"
    have "int (cost i j + cost (Suc i) (Suc j)) \<le>
      int (cost i (Suc j) + cost (Suc i) j)"
      using rust_monge_certify_adjacent[OF certified i j] by simp
    then show "int (cost (Suc i) (Suc j)) - int (cost (Suc i) j) \<le>
      int (cost i (Suc j)) - int (cost i j)" by (simp; linarith)
  qed
  have total: "int (cost s d) - int (cost r d) \<le>
    int (cost s c) - int (cost r c)"
  proof (rule monotone_finite_chain[OF cols, where
      g="\<lambda>j. int (cost s j) - int (cost r j)"])
    fix j :: nat assume j: "j < 3"
    show "int (cost s (Suc j)) - int (cost r (Suc j)) \<le>
      int (cost s j) - int (cost r j)" using horizontal[OF j] by linarith
  qed
  have "int (cost r c + cost s d) \<le> int (cost r d + cost s c)"
    using total by (simp; linarith)
  then show ?thesis by simp
qed

lemma rust_monge_certify_orders_leftmost:
  fixes cost :: "nat \<Rightarrow> nat \<Rightarrow> nat"
  assumes certified: "rust_monge_certify cost"
    and rows: "r \<le> s" "s < 4" and bounds: "w < 4" "v < 4"
    and upper: "\<And>c. c < w \<Longrightarrow> cost r w < cost r c"
    and lower: "cost s v \<le> cost s w"
  shows "w \<le> v"
proof (rule ccontr)
  assume "\<not> w \<le> v"
  then have "v < w" by simp
  have "cost r v + cost s w \<le> cost r w + cost s v"
    by (rule rust_monge_certify_global[OF certified rows _ bounds(1)]) (use \<open>v < w\<close> in simp)
  moreover have "cost r w < cost r v" by (rule upper[OF \<open>v < w\<close>])
  ultimately show False using lower by arith
qed

end
