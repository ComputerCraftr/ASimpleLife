theory Rust_GC_Retry_Identity
  imports Rust_GC_Backoff Rust_GC_Walk Rust_GC_Pressure
begin

text \<open>The flag model distinguishes the checked pre-transaction injection
  gate from budget-denial recording. The source importer checks the current
  writer inventory in its pinned modules, but does not establish that every
  possible caller outside those pinned modules respects the same discipline,
  nor the semantics of arbitrary
  allocator failures. The dense model below assumes a valid marked,
  child-closed arena and independent storage for marks, remaps and node columns;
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
    and copied_values: "\<And>n. n \<in> M \<Longrightarrow> new_value (gc_dense_rank M n) = old_value n"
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
  show ?thesis using rust_gc_dense_quadrant_paths[OF closed copied marked, of path] copied_values member
    by (cases "gc_follow_path ch root path") auto
qed



text \<open>Each write reads the source before updating the destination. The
  scan must not clobber an unread row. For child rows the mapping used is
  the one available at this iteration, not a completed table supplied by
  the caller.\<close>

lemma gc_dense_rank_bound: "gc_dense_rank M n \<le> n"
  by (induction n) (auto split: if_splits)

lemma gc_dense_rows_unread:
  "n \<le> i \<Longrightarrow> rust_dense_rows M f rows n i = rows i"
proof (induction n)
  case 0
  then show ?case by simp
next
  case (Suc n)
  have "gc_dense_rank M n < i" using gc_dense_rank_bound[of M n] Suc.prems by arith
  then show ?case using Suc.IH Suc.prems
    by (auto simp: gc_dense_scan_count Let_def)
qed

lemma gc_dense_rows_copied:
  assumes "i \<in> M" "i < n"
  shows "rust_dense_rows M f rows n (gc_dense_rank M i) =
    f (snd (gc_dense_scan M (Suc i))) (rows i)"
  using assms
proof (induction n)
  case 0
  then show ?case by simp
next
  case (Suc n)
  show ?case
  proof (cases "i = n")
    case True
    then show ?thesis using Suc.prems
      by (simp add: Let_def gc_dense_scan_count gc_dense_rows_unread)
  next
    case False
    have earlier: "i < n" using False Suc.prems by arith
    have neq: "gc_dense_rank M i \<noteq> gc_dense_rank M n"
      using rust_gc_dense_marked_child_precedes[OF earlier Suc.prems(1)] by arith
    show ?thesis using Suc.IH[OF Suc.prems(1) earlier] neq
      by (simp add: Let_def gc_dense_scan_count)
  qed
qed

theorem rust_gc_dense_in_place_board:
  fixes pop :: "nat \<Rightarrow> 'a"
  assumes closed: "gc_closed ch M"
    and topo: "\<And>i j. i \<in> M \<Longrightarrow> j \<in> set (ch i) \<Longrightarrow> j < i"
    and fits: "\<And>i. i \<in> M \<Longrightarrow> i < n"
    and marked: "root \<in> M"
  defines "edges \<equiv> rust_dense_rows M (\<lambda>t. map (\<lambda>j. the (t j))) ch n"
    and "cells \<equiv> rust_dense_rows M (\<lambda>_ x. x) pop n"
  shows "map_option cells (gc_follow_path edges (gc_dense_rank M root) path) =
    map_option pop (gc_follow_path ch root path)"
proof (rule rust_gc_dense_path_observation[OF closed _ _ marked])
  fix i assume m: "i \<in> M"
  have resolved: "the (snd (gc_dense_scan M (Suc i)) j) = gc_dense_rank M j"
    if child: "j \<in> set (ch i)" for j
  proof -
    have "j \<in> M" using m closed child by (auto simp: gc_closed_def)
    then show ?thesis using topo[OF m child]
      by (subst gc_dense_scan_mapping) (simp add: gc_dense_remap_def)
  qed
  show "edges (gc_dense_rank M i) = map (gc_dense_rank M) (ch i)"
    unfolding edges_def
    by (subst gc_dense_rows_copied[OF m fits[OF m]]) (rule map_cong[OF refl], rule resolved, assumption)
next
  fix i assume m: "i \<in> M"
  show "cells (gc_dense_rank M i) = pop i"
    unfolding cells_def by (simp only: gc_dense_rows_copied[OF m fits[OF m]])
qed

text \<open>Compose the completed walk, dense copy and retry caller. No premise
  supplies a successful remap or a correct copied board. The initial graph
  has valid child-before-parent references. The checked epoch increment has
  succeeded. This does not assume every pressure event chooses compaction.\<close>

theorem rust_retry_dense_publication:
  fixes pop :: "nat \<Rightarrow> 'a" and epoch checkpoint :: "64 word"
  assumes run: "gc_steps ch {} (rust_walk_roots empty_nodes (rust_retry_publish_root root) dead live) M [] k"
    and roots: "set empty_nodes \<union> {root,dead,live} \<subseteq> {..<n}"
    and topo: "\<And>i j. i < n \<Longrightarrow> j \<in> set (ch i) \<Longrightarrow> j < i"
    and capacity: "epoch \<noteq> -1"
  defines "r \<equiv> gc_dense_rank M root"
    and "table \<equiv> snd (gc_dense_scan M n)"
    and "edges \<equiv> rust_dense_rows M (\<lambda>t. map (\<lambda>j. the (t j))) ch n"
    and "cells \<equiv> rust_dense_rows M (\<lambda>_ x. x) pop n"
  shows "rust_retry_remap_root table root = [r]"
    and "rust_dense_epoch epoch = Some (epoch + 1)"
    and "r < fst (gc_dense_scan M n)"
    and "map_option cells (gc_follow_path edges r path) =
      map_option pop (gc_follow_path ch root path)"
    and "rust_retry_reload (rust_retry_remap_root table root)
      epoch (the (rust_dense_epoch epoch)) checkpoint previous b c =
      (Some r, Some r, checkpoint + 1, None, None)"
    and "checkpoint + 1 \<noteq> checkpoint"
    and "\<not> rust_walk_reuse safe root_total (Some (epoch,sz,e,shape,node_total,revision,old))
        (the (rust_dense_epoch epoch),sz',e',shape',node_total',revision',new)"
proof -
  let ?roots = "set empty_nodes \<union> set (rust_retry_publish_root root) \<union> {dead, live}"
  have start: "gc_frontier ch ?roots {} (rust_walk_roots empty_nodes (rust_retry_publish_root root) dead live)"
    by (auto simp: gc_frontier_def rust_walk_roots_def)
  have finish: "gc_frontier ch ?roots M []" by (rule gc_steps_frontier[OF run start])
  have closed: "gc_closed ch M" using finish by (auto simp: gc_frontier_def gc_closed_def)
  have initial: "?roots \<subseteq> {..<n}" using roots by (auto simp: rust_retry_publish_root_def)
  have valid: "gc_closed ch {..<n}" unfolding gc_closed_def using topo by (auto intro: less_trans)
  have subset: "M \<subseteq> {..<n}" using finish initial valid unfolding gc_frontier_def by blast
  have fits: "i < n" if "i \<in> M" for i using that subset by auto
  have marked: "root \<in> M" by (rule rust_retry_published_root_is_walked[OF run])
  have lt: "root < n" by (rule fits[OF marked])
  have ordered: "j < i" if "i \<in> M" "j \<in> set (ch i)" for i j
    by (rule topo[OF fits[OF that(1)] that(2)])
  have stored: "table root = Some r" unfolding table_def r_def
    by (rule rust_gc_dense_completed_scan_maps_marked[OF lt marked])
  show remapped: "rust_retry_remap_root table root = [r]"
    by (simp add: rust_retry_remap_root_def stored)
  show "r < fst (gc_dense_scan M n)"
    using rust_gc_dense_marked_child_precedes[OF lt marked]
    by (simp add: gc_dense_scan_count r_def)
  show "map_option cells (gc_follow_path edges r path) =
      map_option pop (gc_follow_path ch root path)"
    unfolding cells_def edges_def r_def
    by (rule rust_gc_dense_in_place_board[OF closed ordered fits marked])
  show "rust_dense_epoch epoch = Some (epoch + 1)" using capacity by (simp add: rust_dense_epoch_def)
  have changed: "the (rust_dense_epoch epoch) \<noteq> epoch"
    using capacity by (simp add: rust_dense_epoch_def)
  show "rust_retry_reload (rust_retry_remap_root table root)
      epoch (the (rust_dense_epoch epoch)) checkpoint previous b c =
      (Some r, Some r, checkpoint + 1, None, None)"
    by (simp add: rust_retry_reload_def Let_def remapped changed)
  show "checkpoint + 1 \<noteq> checkpoint" by simp
  show "\<not> rust_walk_reuse safe root_total (Some (epoch,sz,e,shape,node_total,revision,old))
      (the (rust_dense_epoch epoch),sz',e',shape',node_total',revision',new)"
    using changed by (auto simp: rust_walk_reuse_def)
qed

end
