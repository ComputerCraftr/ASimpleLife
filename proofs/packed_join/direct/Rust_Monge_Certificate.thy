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


text \<open>Natural costs represent unsigned inputs. Elimination uses only
comparison and selection, so it needs no extra arithmetic width.\<close>

lemma rust_monge_all_completions:
  "rust_monge_eliminate a b = (min a b, a = min a b, b = min a b)"
  by (auto simp: rust_monge_eliminate_def min_def)

lemma rust_monge_labelled_completions:
  fixes costs :: "nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat"
    and rows cols :: "nat \<Rightarrow> nat" and i j :: nat
  defines "x \<equiv> costs (rows i) (cols j)"
  shows "rust_monge_eliminate (x False) (x True) =
    (Min (range x), (\<forall>z. x False \<le> x z), (\<forall>z. x True \<le> x z))"
proof -
  have "range x = {x False, x True}" by (auto simp: image_iff ex_bool_eq; metis bool.exhaust)
  then show ?thesis by (simp add: rust_monge_eliminate_def all_bool_eq min.commute)
qed

lemma rust_monge_certified_matches_full_scan:
  fixes cost :: "nat \<Rightarrow> nat \<Rightarrow> nat"
  assumes cert: "rust_monge_certify cost"
  defines "scan \<equiv> \<lambda>r lo hi. fst (rust_monge_scan cost r lo hi)"
    and "w \<equiv> \<lambda>r. fst (rust_monge_scan cost r 0 3)"
  shows "rust_monge_schedule scan = [w 0,w 1,w 2,w 3]"
proof -
  have full: "w r \<le> 3 \<and> cost r (w r) \<le> cost r c \<and>
    (c < w r \<longrightarrow> cost r (w r) < cost r c)" if "c \<le> 3" for r c
    using rust_monge_scan_leftmost[where low_col=0 and other=c and high_col=3 and cost=cost and row=r] that by (simp add: w_def)
  have bound: "w r < 4" for r using full[where c=0 and r=r] by auto
  have ordered: "w r \<le> w s" if "r \<le> s" "s < 4" for r s
  proof (rule rust_monge_certify_orders_leftmost[OF cert that bound bound])
    fix c assume "c < w r"
    then show "cost r (w r) < cost r c" using bound[of r] full[where c=c and r=r] by auto
  next
    show "cost s (w s) \<le> cost s (w r)" using full[where c="w r" and r=s] bound[of r] by auto
  qed
  show ?thesis
  proof (rule rust_monge_schedule_refines_ordered_minima[OF bound bound bound bound])
    show "w 0 \<le> w 1" "w 1 \<le> w 2" "w 2 \<le> w 3" by (auto intro: ordered)
  next
    fix r lo hi assume "r < 4" and lo: "lo \<le> w r" and hi: "w r \<le> hi" and h: "hi < 4"
    have part: "scan r lo hi \<le> hi \<and> cost r (scan r lo hi) \<le> cost r (w r) \<and>
      (w r < scan r lo hi \<longrightarrow> cost r (scan r lo hi) < cost r (w r))"
      using rust_monge_scan_leftmost[OF lo hi, where cost=cost and row=r] by (simp add: scan_def)
    have "scan r lo hi \<le> 3" using part h by arith
    then show "scan r lo hi = w r" using part full[where c="scan r lo hi" and r=r] by (cases "scan r lo hi < w r"; cases "w r < scan r lo hi"; auto)
  qed
qed

end
