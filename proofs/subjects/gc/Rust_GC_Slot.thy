theory Rust_GC_Slot
  imports Rust_GC_Reserved
begin

text \<open>One current-epoch segment, with a faithful summary of its 64 free
words. The caller starts at the row after the largest child in the first
segment and at zero thereafter. Bounds on bit positions and the exclusion
of marked nodes are properties of the supplied free bitmap.\<close>

theorem rust_slot_least_eligible:
  assumes summary: "\<And>v. summary v = (\<exists>i. free v i)"
      and pick: "rust_slot_pick free summary w k = Some (v,i)"
  shows "free v i \<and> (w < v \<or> (w = v \<and> k \<le> i)) \<and>
    (\<forall>u j. free u j \<longrightarrow> (w < u \<or> (w = u \<and> k \<le> j)) \<longrightarrow>
      (v < u \<or> (v = u \<and> i \<le> j)))"
proof (cases "\<exists>b. free w b \<and> k \<le> b")
  case True
  have equation: "Some (w, LEAST b. free w b \<and> k \<le> b) = Some (v,i)"
    using pick by (simp only: rust_slot_pick_def True if_True)
  have vi: "v = w" "i = (LEAST b. free w b \<and> k \<le> b)"
    using equation by (auto simp only: option.inject prod.inject)
  have hit: "free w i \<and> k \<le> i" unfolding vi(2) by (rule LeastI_ex[OF True])
  have bound: "\<And>j. free w j \<and> k \<le> j \<Longrightarrow> i \<le> j"
    unfolding vi(2) by (rule Least_le)
  show ?thesis using vi(1) hit bound by auto
next
  case False
  have later: "\<exists>u. summary u \<and> w < u"
    using pick False by (auto simp: rust_slot_pick_def split: if_splits)
  have vi: "v = (LEAST u. summary u \<and> w < u)" "i = (LEAST j. free v j)"
    using pick False later by (auto simp: rust_slot_pick_def Let_def)
  have group: "summary v \<and> w < v" unfolding vi(1) by (rule LeastI_ex[OF later])
  have exists: "\<exists>j. free v j" using group summary by auto
  have hit: "free v i" unfolding vi(2) by (rule LeastI_ex[OF exists])
  have wb: "\<And>u. summary u \<and> w < u \<Longrightarrow> v \<le> u"
    unfolding vi(1) by (rule Least_le)
  have ib: "\<And>j. free v j \<Longrightarrow> i \<le> j" unfolding vi(2) by (rule Least_le)
  have cmp: "\<And>u j. free u j \<Longrightarrow> w < u \<Longrightarrow> v \<le> u"
    by (rule wb, auto simp: summary)
  show ?thesis using False group hit ib cmp by (metis le_eq_less_or_eq)
qed

theorem rust_slot_miss_exact:
  assumes "\<And>v. summary v = (\<exists>i. free v i)"
  shows "rust_slot_pick free summary w k = None \<longleftrightarrow>
    (\<nexists>u j. free u j \<and> (w < u \<or> (w = u \<and> k \<le> j)))"
  using assms by (auto simp: rust_slot_pick_def Let_def split: if_splits)

theorem rust_slot_after_child:
  assumes "\<And>v. summary v = (\<exists>i. free v i)"
    "rust_slot_pick free summary w k = Some (v,i)"
    "k < 64" "child < 64*w+k"
  shows "child < 64*v+i"
  using rust_slot_least_eligible[OF assms(1,2)] assms(3,4) by arith

theorem rust_slot_selected_claim_is_dead_and_after_child:
  assumes summary: "\<And>v. summary v = (\<exists>i. free v i)"
    and pick: "rust_slot_pick free summary w k = Some (v,i)"
    and faithful: "\<And>v i. free v i \<Longrightarrow>
      64 * v + i \<notin> marked \<and> gen (64 * v + i) < 2147483647"
    and row: "k < 64" "child < 64 * w + k"
  shows "64 * v + i \<notin> marked"
    "child < 64 * v + i"
    "rust_claim_slot (rust_publish_slot ((64 * v + i) \<in> marked) (gen (64 * v + i))) =
      Some (gen (64 * v + i) + 1)"
proof -
  have hit: "free v i" using rust_slot_least_eligible[OF summary pick] by simp
  have safe: "64 * v + i \<notin> marked" "gen (64 * v + i) < 2147483647"
    using faithful[OF hit] by auto
  show "64 * v + i \<notin> marked" by (rule safe)
  show "child < 64 * v + i" using rust_slot_after_child[OF summary pick row] .
  have bound: "gen (64 * v + i) < 2147483648" using safe by arith
  show "rust_claim_slot (rust_publish_slot ((64 * v + i) \<in> marked) (gen (64 * v + i))) =
      Some (gen (64 * v + i) + 1)"
    using safe bound by (simp add: rust_publish_slot_def rust_claim_slot_def mod_less)
qed

theorem rust_slot_probe_bound:
  assumes "b \<le> rust_gc_slice_units"
  shows "rust_slot_probe_budget b n \<le> 63"
    "min b 32 + 64 * rust_slot_probe_budget b n \<le> b"
  using assms unfolding rust_slot_probe_budget_def rust_gc_slice_units_def
  by (auto simp: min_def split: if_splits)

text \<open>The outer cursor scans at most 4096 segments starting at the
  segment containing the first index strictly after the children. Here hit
  abstracts the source-checked bitmap scan in one segment. Completeness
  assumes the free count is nonzero, the index is enabled, the slot revision
  can advance, minimum + 1 is representable and below the arena length,
  current epochs, a faithful free bitmap and summary, valid indices, stable
  snapshots, and nonoverflowing Rust arithmetic. The progress projection
  assumes full-budget polls with no earlier hit or invalidation. This is a
  manually related segment model, not a refinement of the Rust loop; it does
  not prove that an eligible slot exists outside this window or that the
  eventual allocation succeeds.\<close>

lemma rust_slot_scan_none:
  "rust_slot_scan hit first n = None \<longleftrightarrow>
    (\<forall>i. first \<le> i \<and> i < first + n \<longrightarrow> \<not> hit i)"
proof (induction n arbitrary: first)
  case 0
  then show ?case by (auto; arith)
next
  case (Suc n)
  have step: "(\<forall>i. first \<le> i \<and> i < first + Suc n \<longrightarrow> \<not> hit i) =
    (\<not> hit first \<and> (\<forall>i. Suc first \<le> i \<and> i < Suc first + n \<longrightarrow> \<not> hit i))"
  proof (intro iffI)
    assume a: "\<forall>i. first \<le> i \<and> i < first + Suc n \<longrightarrow> \<not> hit i"
    show "\<not> hit first \<and> (\<forall>i. Suc first \<le> i \<and> i < Suc first + n \<longrightarrow> \<not> hit i)"
      using a[rule_format, of first] a by (auto simp: Suc_le_eq)
  next
    assume a: "\<not> hit first \<and> (\<forall>i. Suc first \<le> i \<and> i < Suc first + n \<longrightarrow> \<not> hit i)"
    show "\<forall>i. first \<le> i \<and> i < first + Suc n \<longrightarrow> \<not> hit i"
    proof (intro allI impI)
      fix i
      assume b: "first \<le> i \<and> i < first + Suc n"
      show "\<not> hit i" using a b by (cases "i = first"; auto simp: Suc_le_eq less_le)
    qed
  qed
  show ?case using Suc.IH[of "Suc first"] by (simp only: step rust_slot_scan.simps; auto)
qed

lemma rust_slot_scan_first:
  assumes "rust_slot_scan hit first n = Some found"
  shows "first \<le> found \<and> found < first + n \<and> hit found \<and>
    (\<forall>i. first \<le> i \<and> i < found \<longrightarrow> \<not> hit i)"
  using assms
proof (induction n arbitrary: first)
  case 0
  then show ?case by simp
next
  case (Suc n)
  show ?case
  proof (cases "hit first")
    case True
    then have "found = first" using Suc.prems by simp
    then show ?thesis using True by (auto; arith)
  next
    case False
    have rest: "rust_slot_scan hit (Suc first) n = Some found" using Suc.prems False by simp
    have tail: "Suc first \<le> found \<and> found < Suc first + n \<and> hit found \<and>
       (\<forall>i. Suc first \<le> i \<and> i < found \<longrightarrow> \<not> hit i)" by (rule Suc.IH[OF rest])
    have earlier: "\<not> hit i" if "first \<le> i" "i < found" for i
    proof (cases "i = first")
      case True
      then show ?thesis using False by simp
    next
      case False
      then have "Suc first \<le> i" using that by arith
      then show ?thesis using tail that by blast
    qed
    then show ?thesis using tail by (auto simp: Suc_le_eq; arith)
  qed
qed

theorem rust_slot_bounded_window_miss:
  assumes faithful: "\<And>s. first \<le> s \<Longrightarrow> s < stop \<Longrightarrow>
    hit s = (\<exists>i. minimum < i \<and> i < len \<and> i div 4096 = s \<and> free i \<and> current s)"
    and ordered: "first \<le> stop"
  shows "rust_slot_scan hit first (stop - first) = None \<longleftrightarrow>
    (\<nexists>i. minimum < i \<and> i < len \<and> first \<le> i div 4096 \<and>
      i div 4096 < stop \<and> free i \<and> current (i div 4096))"
  using faithful ordered by (auto simp: rust_slot_scan_none; arith)

theorem rust_slot_bounded_window_first:
  assumes faithful: "\<And>s. first \<le> s \<Longrightarrow> s < stop \<Longrightarrow>
    hit s = (\<exists>i. minimum < i \<and> i < len \<and> i div 4096 = s \<and> free i \<and> current s)"
    and ordered: "first \<le> stop"
    and pick: "rust_slot_scan hit first (stop - first) = Some found"
  shows "\<exists>i. minimum < i \<and> i < len \<and> i div 4096 = found \<and>
    free i \<and> current found \<and>
    (\<forall>j. minimum < j \<and> j < len \<and> first \<le> j div 4096 \<and>
      j div 4096 < found \<and> free j \<and> current (j div 4096) \<longrightarrow> False)"
  using rust_slot_scan_first[OF pick] faithful ordered by (auto; arith)

theorem rust_slot_window_progress:
  assumes "first \<le> stop" "stop \<le> first + 4096"
  shows "rust_slot_probe_budget 4096 4096 = 63"
    "rust_slot_progress first stop 66 = stop"
    "first < stop \<Longrightarrow> first < rust_slot_progress first stop 1"
  using assms unfolding rust_slot_probe_budget_def rust_slot_progress_def
  by (auto simp: min_def split: if_splits)

theorem rust_slot_real_window_bound:
  assumes "rust_slot_first_segment minimum \<le> segments"
  shows "rust_slot_first_segment minimum \<le>
      rust_slot_window_end (rust_slot_first_segment minimum) segments"
    "rust_slot_window_end (rust_slot_first_segment minimum) segments \<le>
      rust_slot_first_segment minimum + 4096"
  using assms by (auto simp: rust_slot_window_end_def)

text \<open>Each outer option distinguishes a pending search from a completed
miss. A successful poll is terminal. A miss advances by exactly the number
of charged segments, without restarting at the first candidate. The theorem
concerns full-budget calls on one valid, unchanged snapshot.\<close>

fun slot_polls :: "(nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option option" where
  "slot_polls hit first n 0 = (if n = 0 then Some None else None)" |
  "slot_polls hit first n (Suc polls) =
     (let amount = rust_slot_probe_budget rust_gc_slice_units n in
        case rust_slot_scan hit first amount of
          Some i \<Rightarrow> Some (Some i)
        | None \<Rightarrow> slot_polls hit (first + amount) (n - amount) polls)"

lemma slot_scan_append:
  "rust_slot_scan hit first (a+b) =
     (case rust_slot_scan hit first a of
        Some i \<Rightarrow> Some i
      | None \<Rightarrow> rust_slot_scan hit (first+a) b)"
  by (induction a arbitrary: first) (auto split: option.splits)

lemma slot_polls_complete:
  assumes "n \<le> 63 * polls"
  shows "slot_polls hit first n polls = Some (rust_slot_scan hit first n)"
  using assms
proof (induction polls arbitrary: first n)
  case 0
  then show ?case by simp
next
  case (Suc polls)
  let ?a = "rust_slot_probe_budget rust_gc_slice_units n"
  have amount: "?a = min n 63"
    by (simp add: rust_slot_probe_budget_def rust_gc_slice_units_def min.assoc)
  have remaining: "n - ?a \<le> 63 * polls"
    using Suc.prems by (simp add: amount min_def split: if_splits; arith)
  have split: "rust_slot_scan hit first n =
     (case rust_slot_scan hit first ?a of
        Some i \<Rightarrow> Some i
      | None \<Rightarrow> rust_slot_scan hit (first+?a) (n-?a))"
    using slot_scan_append[where hit=hit and first=first and a="?a" and b="n-?a"] by (simp add: amount min_def)
  show ?case
    unfolding slot_polls.simps(2) Let_def
    by (subst split, cases "rust_slot_scan hit first ?a"; simp only: option.simps Suc.IH[OF remaining])
qed

theorem rust_slot_polls_preserve_first_hit:
  fixes first stop :: nat
  assumes "stop \<le> first + 4096"
  shows "slot_polls hit first (stop-first) 66 = Some (rust_slot_scan hit first (stop-first))"
  by (rule slot_polls_complete) (use assms in arith)

end
