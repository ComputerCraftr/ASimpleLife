theory Rust_Monge_Schedule
  imports Rust_Import
begin

text \<open>The imported outer schedule treats the scanner as a parameter. These
lemmas therefore do not yet verify the Rust closure, its strict comparison,
probe count, or the production guard.\<close>

lemma rust_monge_schedule_refines_ordered_minima:
  fixes scan :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat"
    and winner :: "nat \<Rightarrow> nat"
  assumes bounds: "winner 0 < 4" "winner 1 < 4" "winner 2 < 4" "winner 3 < 4"
    and ordered: "winner 0 \<le> winner 1" "winner 1 \<le> winner 2" "winner 2 \<le> winner 3"
    and scan: "\<And>r lo hi. r < 4 \<Longrightarrow> lo \<le> winner r \<Longrightarrow>
      winner r \<le> hi \<Longrightarrow> hi < 4 \<Longrightarrow> scan r lo hi = winner r"
  shows "rust_monge_schedule scan = [winner 0, winner 1, winner 2, winner 3]"
  using bounds ordered by (simp add: rust_monge_schedule_def Let_def scan)

definition birth_cost :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "birth_cost r c = (if r = 1 \<and> c = 1 then 1 else 0)"

lemma birth_cost_not_monge:
  "birth_cost 0 0 + birth_cost 1 1 > birth_cost 0 1 + birth_cost 1 0"
  by (simp add: birth_cost_def)


lemma rust_monge_scan_probes:
  "snd (rust_monge_scan cost row low_col high_col) = high_col - low_col + 1"
  by (simp add: rust_monge_scan_def; presburger)


lemma rust_monge_scan_leftmost_interval:
  fixes cost :: "nat \<Rightarrow> nat \<Rightarrow> nat" and row :: nat
  assumes "low_col \<le> high_col"
  defines "best \<equiv> fst (rust_monge_scan cost row low_col high_col)"
  shows "low_col \<le> best \<and> best \<le> high_col \<and>
    (\<forall>other \<in> {low_col..high_col}.
      cost row best \<le> cost row other \<and>
      (other < best \<longrightarrow> cost row best < cost row other))"
  unfolding best_def
  using assms(1)
proof (induction high_col)
  case 0
  then show ?case by (simp add: rust_monge_scan_def)
next
  case (Suc high_col)
  show ?case
  proof (cases "low_col \<le> high_col")
    case False
    then have "low_col = Suc high_col" using Suc.prems by arith
    then show ?thesis by (simp add: rust_monge_scan_def)
  next
    case True
    let ?prev = "fst (rust_monge_scan cost row low_col high_col)"
    let ?next = "fst (rust_monge_scan cost row low_col (Suc high_col))"
    have append: "[Suc low_col..<Suc (Suc high_col)] =
        [Suc low_col..<Suc high_col] @ [Suc high_col]"
      by (rule upt_Suc_append) (use True in simp)
    have update: "?next =
        (if cost row (Suc high_col) < cost row ?prev then Suc high_col else ?prev)"
      using True by (simp add: rust_monge_scan_def append Let_def)
    have lo: "low_col \<le> ?prev" and hi: "?prev \<le> high_col"
      and best: "\<And>other. low_col \<le> other \<Longrightarrow> other \<le> high_col
        \<Longrightarrow> cost row ?prev \<le> cost row other"
      and left: "\<And>other. low_col \<le> other \<Longrightarrow> other \<le> high_col
        \<Longrightarrow> other < ?prev \<Longrightarrow> cost row ?prev < cost row other"
      using Suc.IH[OF True] by auto
    have case_split: "{low_col..Suc high_col} = insert (Suc high_col) {low_col..high_col}"
      using True by (auto; arith)
    have improves: "cost row (Suc high_col) \<le> cost row other"
      if "cost row (Suc high_col) < cost row ?prev" "low_col \<le> other" "other \<le> high_col" for other
      using less_imp_le[OF less_le_trans[OF that(1) best[OF that(2,3)]]] .
    show ?thesis unfolding update case_split
      using lo hi best left True improves
      by (auto split: if_splits intro: less_le_trans)
  qed
qed

lemma rust_monge_scan_leftmost:
  fixes cost :: "nat \<Rightarrow> nat \<Rightarrow> nat" and row :: nat
  assumes "low_col \<le> other" "other \<le> high_col"
  defines "best \<equiv> fst (rust_monge_scan cost row low_col high_col)"
  shows "low_col \<le> best \<and> best \<le> high_col \<and>
    cost row best \<le> cost row other \<and>
    (other < best \<longrightarrow> cost row best < cost row other)"
  unfolding best_def
  using rust_monge_scan_leftmost_interval[of low_col high_col cost row] assms(1,2)
  by auto

end
