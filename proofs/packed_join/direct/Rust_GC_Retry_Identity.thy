theory Rust_GC_Retry_Identity
  imports Rust_GC_Backoff Rust_GC_Walk Rust_GC_Pressure
begin

text \<open>The flag model distinguishes the checked pre-transaction injection
  gate from budget-denial recording. The source importer checks the current
  writer inventory in its pinned modules, but does not establish that every
  possible caller outside those pinned modules respects the same discipline,
  nor the semantics of arbitrary
  allocator failures. The dense model below assumes a valid marked,
  child-closed arena and a completed copy satisfying the stated row relation;
  it does not prove the column primitives or interrupted execution.\<close>

theorem rust_retry_injected_gate_exits_before_transaction:
  "\<not> rust_retry_gate True"
  by (simp add: rust_retry_gate_def)

theorem rust_retry_reset_and_budget_flag:
  "\<not> rust_retry_flag False" "rust_retry_flag True"
  by (simp_all add: rust_retry_flag_def)

theorem rust_retry_recorded_denial_has_budget_guard:
  "rust_retry_budget_recorded over_limit preflight_refused \<Longrightarrow> over_limit \<or> preflight_refused"
  by (simp add: rust_retry_budget_recorded_def)

theorem rust_retry_refused_preflight_was_not_initially_fit:
  assumes "\<not> rust_pressure_preflight retained transient bytes limit word_limit releasable secondary result_bytes enabled after"
  shows "\<not> rust_pressure_fits retained transient bytes limit word_limit"
  using assms by (auto simp: rust_pressure_preflight_def)

theorem rust_retry_published_root_is_walked:
  assumes run: "gc_steps ch {} (rust_walk_roots empty_nodes (rust_retry_publish_root root) dead live) M [] k"
  shows "root \<in> M"
proof -
  have reachable: "root \<in> gc_reachable ch (set empty_nodes \<union> {root} \<union> {dead,live})"
    by (auto simp: gc_reachable_def)
  show ?thesis using rust_walk_exact_on_completion[OF run] reachable
    by (simp add: rust_retry_publish_root_def)
qed

theorem rust_retry_live_root_remap_if_present:
  assumes "remap root = Some newroot"
  shows "rust_retry_remap_root remap root = [newroot]"
  using assms by (simp add: rust_retry_remap_root_def)

theorem rust_retry_missing_root_remap_is_empty:
  assumes "remap root = None"
  shows "rust_retry_remap_root remap root = []"
  using assms by (simp add: rust_retry_remap_root_def)


text \<open>Stable dense compaction assigns a marked row the number of marked
  rows before it. The following model isolates that order from the mutable
  column implementation. The copy relation is explicit: it is not a proof
  that the Rust column operations implement that relation.\<close>

fun gc_dense_rank :: "nat set \<Rightarrow> nat \<Rightarrow> nat" where
  "gc_dense_rank M 0 = 0"
| "gc_dense_rank M (Suc n) = gc_dense_rank M n + (if n \<in> M then 1 else 0)"

lemma gc_dense_rank_mono:
  assumes "a \<le> b"
  shows "gc_dense_rank M a \<le> gc_dense_rank M b"
  using assms
proof (induction b arbitrary: a)
  case 0
  then show ?case by simp
next
  case (Suc b)
  show ?case
  proof (cases "a = Suc b")
    case True
    then show ?thesis by simp
  next
    case False
    have "a \<le> b" using Suc.prems False by arith
    then have "gc_dense_rank M a \<le> gc_dense_rank M b" by (rule Suc.IH)
    then show ?thesis by simp
  qed
qed

theorem rust_gc_dense_marked_child_precedes:
  assumes "child < parent" "child \<in> M"
  shows "gc_dense_rank M child < gc_dense_rank M parent"
proof -
  have "Suc child \<le> parent" using assms by simp
  then have "gc_dense_rank M (Suc child) \<le> gc_dense_rank M parent"
    by (rule gc_dense_rank_mono)
  then show ?thesis using assms by simp
qed

definition gc_dense_remap :: "nat set \<Rightarrow> nat \<Rightarrow> nat option" where
  "gc_dense_remap M n = (if n \<in> M then Some (gc_dense_rank M n) else None)"


text \<open>This scan records a mapping after processing each marked old row.
  Its cursor and counter correspond to the two scalar fields in the pinned
  Rust loop; the proof does not model mutable column storage.\<close>
fun gc_dense_scan :: "nat set \<Rightarrow> nat \<Rightarrow> nat \<times> (nat \<Rightarrow> nat option)" where
  "gc_dense_scan M 0 = (0, \<lambda>_. None)"
| "gc_dense_scan M (Suc n) =
    (let (live, table) = gc_dense_scan M n in
      if n \<in> M then (Suc live, table(n := Some live)) else (live, table))"

lemma gc_dense_scan_count:
  "fst (gc_dense_scan M n) = gc_dense_rank M n"
  by (induction n) (auto simp: Let_def split: prod.splits)

lemma gc_dense_scan_mapping:
  "snd (gc_dense_scan M n) i = (if i < n then gc_dense_remap M i else None)"
proof (induction n)
  case 0
  then show ?case by simp
next
  case (Suc n)
  show ?case using Suc.IH gc_dense_scan_count[of M n]
    by (cases "gc_dense_scan M n")
       (auto simp: Let_def gc_dense_remap_def split: if_splits; arith)
qed

theorem rust_gc_dense_completed_scan_maps_marked:
  assumes "root < old_len" "root \<in> M"
  shows "snd (gc_dense_scan M old_len) root = Some (gc_dense_rank M root)"
  using assms by (simp add: gc_dense_scan_mapping gc_dense_remap_def)

theorem rust_gc_dense_live_root_has_remap:
  assumes run: "gc_steps ch {} (rust_walk_roots empty_nodes (rust_retry_publish_root root) dead live) M [] k"
  shows "gc_dense_remap M root = Some (gc_dense_rank M root)"
  using rust_retry_published_root_is_walked[OF run]
  by (simp add: gc_dense_remap_def)

fun gc_follow_path :: "gc_graph \<Rightarrow> nat \<Rightarrow> nat list \<Rightarrow> nat option" where
  "gc_follow_path ch n [] = Some n"
| "gc_follow_path ch n (q # qs) =
    (if q < length (ch n) then gc_follow_path ch (ch n ! q) qs else None)"

theorem rust_gc_dense_quadrant_paths:
  assumes closed: "gc_closed ch M"
    and copied: "\<And>n. n \<in> M \<Longrightarrow> compact (gc_dense_rank M n) = map (gc_dense_rank M) (ch n)"
    and marked: "root \<in> M"
  shows "gc_follow_path compact (gc_dense_rank M root) path =
    map_option (gc_dense_rank M) (gc_follow_path ch root path)"
  using marked
proof (induction path arbitrary: root)
  case Nil
  then show ?case by simp
next
  case (Cons q qs)
  have row: "compact (gc_dense_rank M root) = map (gc_dense_rank M) (ch root)"
    by (rule copied[OF Cons.prems])
  show ?case
  proof (cases "q < length (ch root)")
    case False
    then show ?thesis by (simp add: row)
  next
    case True
    have child: "ch root ! q \<in> M"
      using closed Cons.prems True by (auto simp: gc_closed_def dest: nth_mem)
    show ?thesis using True Cons.IH[OF child] by (simp add: row)
  qed
qed

theorem rust_gc_dense_path_observation:
  assumes closed: "gc_closed ch M"
    and copied: "\<And>n. n \<in> M \<Longrightarrow> compact (gc_dense_rank M n) = map (gc_dense_rank M) (ch n)"
    and values: "\<And>n. n \<in> M \<Longrightarrow> new_value (gc_dense_rank M n) = old_value n"
    and marked: "root \<in> M"
  shows "map_option new_value (gc_follow_path compact (gc_dense_rank M root) path) =
    map_option old_value (gc_follow_path ch root path)"
proof -
  have member: "gc_follow_path ch root path = Some n \<Longrightarrow> n \<in> M" for n
    using marked
  proof (induction path arbitrary: root)
    case Nil
    then show ?case by simp
  next
    case (Cons q qs)
    then show ?case using closed
      by (auto simp: gc_closed_def split: if_splits dest: nth_mem)
  qed
  show ?thesis using rust_gc_dense_quadrant_paths[OF closed copied marked, of path] values member
    by (cases "gc_follow_path ch root path") auto
qed


lemma gc_dense_rank_inj_on:
  "inj_on (gc_dense_rank M) M"
proof (rule inj_onI)
  fix x y
  assume x: "x \<in> M" and y: "y \<in> M"
    and equal: "gc_dense_rank M x = gc_dense_rank M y"
  show "x = y"
  proof (rule ccontr)
    assume "x \<noteq> y"
    then have "x < y \<or> y < x" by arith
    then show False using rust_gc_dense_marked_child_precedes[OF _ x]
      rust_gc_dense_marked_child_precedes[OF _ y] equal by auto
  qed
qed

definition gc_dense_graph :: "nat set \<Rightarrow> gc_graph \<Rightarrow> gc_graph" where
  "gc_dense_graph M ch n = map (gc_dense_rank M) (ch (inv_into M (gc_dense_rank M) n))"

definition gc_dense_value :: "nat set \<Rightarrow> (nat \<Rightarrow> 'a) \<Rightarrow> nat \<Rightarrow> 'a" where
  "gc_dense_value M value n = value (inv_into M (gc_dense_rank M) n)"

lemma gc_dense_inverse:
  "n \<in> M \<Longrightarrow> inv_into M (gc_dense_rank M) (gc_dense_rank M n) = n"
  by (rule inv_into_f_f[OF gc_dense_rank_inj_on]) assumption

theorem rust_gc_dense_constructed_board_paths:
  assumes "gc_closed ch M" "root \<in> M"
  shows "map_option (gc_dense_value M value)
      (gc_follow_path (gc_dense_graph M ch) (gc_dense_rank M root) path) =
    map_option value (gc_follow_path ch root path)"
  by (rule rust_gc_dense_path_observation[OF assms(1) _ _ assms(2)])
     (simp_all add: gc_dense_graph_def gc_dense_value_def gc_dense_inverse)

end
