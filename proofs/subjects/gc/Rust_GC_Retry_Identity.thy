theory Rust_GC_Retry_Identity
  imports Rust_GC_Backoff Rust_GC_Walk Rust_GC_Pressure Rust_GC_Packed_Lane
begin

text \<open>The flag model distinguishes the checked pre-transaction injection
  gate from budget-denial recording. The source importer checks the current
  writer inventory in its pinned modules, but does not establish that every
  possible caller outside those pinned modules respects the same discipline,
  nor the semantics of arbitrary
  allocator failures. The dense model below assumes a valid marked,
  child-closed arena and independent storage for marks, remaps and node columns;
  it does not prove the column primitives or interrupted execution.\<close>


text \<open>For split storage the source gate also checks the actual packed
  accessors, initialization routes and changed copy/write bodies. The following
  word-level bridge requires valid initialized, independent pool storage; it
  does not establish the ownership or liveness of that storage.\<close>
lemma rust_gc_dense_child_survives_remap_word:
  assumes rb: "r < 4096" and sb: "s < 4096"
    and max: "base + 23616 \<le> max_usize"
    and src: "rust_gc_pool_tile_index (rust_gc_pool_offset_nws base + r div 2) < length pool"
    and dst: "rust_gc_pool_tile_index (rust_gc_pool_offset_remap base + s div 2) < length pool"
    and shape: "\<forall>i<length pool. length (pool ! i) = 3"
  shows "rust_gc_pool_read (rust_gc_pool_write pool (rust_gc_pool_offset_remap base + s div 2) payload)
      (rust_gc_pool_offset_nws base + r div 2) =
    rust_gc_pool_read pool (rust_gc_pool_offset_nws base + r div 2)"
proof -
  have distinct: "rust_gc_pool_offset_remap base + s div 2 \<noteq> rust_gc_pool_offset_nws base + r div 2"
    using rust_gc_split_columns_no_alias[OF rb sb max] by auto
  show ?thesis
    by (rule rust_gc_pool_write_other_word[OF distinct dst src]) (use shape dst src in auto)
qed

lemma rust_gc_identity_orbit_survives_flag_word_write:
  assumes rb: "r < 4096" and sb: "s < 4096"
    and max: "base + 23616 \<le> max_usize"
    and src: "rust_gc_pool_tile_index (rust_gc_pool_offset_orbit_words base + s div 2) < length pool"
    and dst: "rust_gc_pool_tile_index (rust_gc_pool_offset_flags base + r div 8) < length pool"
    and shape: "\<forall>i<length pool. length (pool ! i) = 3"
  shows "rust_gc_pool_read (rust_gc_pool_write pool (rust_gc_pool_offset_flags base + r div 8) payload)
      (rust_gc_pool_offset_orbit_words base + s div 2) =
    rust_gc_pool_read pool (rust_gc_pool_offset_orbit_words base + s div 2)"
proof -
  have distinct: "rust_gc_pool_offset_flags base + r div 8 \<noteq> rust_gc_pool_offset_orbit_words base + s div 2"
    by (rule rust_gc_identity_columns_no_alias[OF rb sb max])
  show ?thesis
    by (rule rust_gc_pool_write_other_word[OF distinct dst src]) (use shape dst src in auto)
qed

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

text \<open>The rank scan preserves the entire identity pair in its row model.
  Relating that model to the pooled or owned Rust columns still requires the
  initialized-storage and identity getter/setter refinement.\<close>
lemma rust_gc_dense_identity_pair_at_rank:
  assumes "i \<in> M" "i < n"
  shows "rust_dense_rows M (\<lambda>_ identity. identity) identities n
           (gc_dense_rank M i) = identities i"
  using gc_dense_rows_copied[OF assms, where f="\<lambda>_ identity. identity" and rows=identities]
  by simp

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


text \<open>A claim window starts after free-slot publication and ends before
the next publication or moving collection. Pending and failed reserved
polls exclude a new walk. Rows carry ordered children and an arbitrary
observation, such as population, frame or leaf value. A successful write
changes only the claimed row and its generation in this projection.\<close>

inductive gc_claims :: "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> 'a) \<Rightarrow>
    (nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> 'a) \<Rightarrow> bool" where
  idle: "gc_claims g rows g rows"
| more: "rust_gc_claim_write g rows i row = Some (g1,rows1) \<Longrightarrow>
    gc_claims g1 rows1 g2 rows2 \<Longrightarrow> gc_claims g rows g2 rows2"

lemma gc_claims_preserve_occupied:
  assumes steps: "gc_claims g rows g' rows'" and occupied: "g p < 2147483648"
  shows "g' p = g p \<and> rows' p = rows p"
  using steps occupied
proof (induction rule: gc_claims.induct)
  case idle
  then show ?case by simp
next
  case (more g rows i row g1 rows1 g2 rows2)
  have unavailable: "rust_claim_slot (g p) = None"
    using more.prems by (simp add: rust_claim_slot_def)
  have other: "i \<noteq> p"
    using more.hyps(1) unavailable by (auto simp: rust_gc_claim_write_def)
  have same: "g1 p = g p \<and> rows1 p = rows p"
    using more.hyps(1) other by (auto simp: rust_gc_claim_write_def split: option.splits)
  then show ?case using more.IH more.prems by auto
qed

text \<open>A 2x2 result is observed through its immutable row payload.
A poll may claim any number of other holes without losing the row or
changing the answer. The cache uses physical slot IDs only within this
exclusive claim window. No assertion is made across a new publication.\<close>

theorem rust_gc_crop_hit_after_claims:
  assumes claims: "gc_claims g rows g' rows'"
    and valid: "gc_crop_valid (\<lambda>n. g n < 2147483648) (\<lambda>n. read (rows n)) cache"
    and hit: "(q,node) \<in> set (rust_crop_hits cache bits qs)"
    and bounds: "q < 4" "i < 4"
  shows "g' node = g node \<and> rows' node = rows node \<and>
    rust_claim_slot (g' node) = None \<and>
    read (rows' node) i =
      bit bits (4 * (2 * (q div 2) + i div 2) + 2 * (q mod 2) + i mod 2)"
proof -
  have current: "g node < 2147483648 \<and> read (rows node) i =
      bit bits (4 * (2 * (q div 2) + i div 2) + 2 * (q mod 2) + i mod 2)"
    by (rule rust_crop_hit_physical[OF valid hit bounds])
  have occupied: "g node < 2147483648" using current by simp
  have same: "g' node = g node \<and> rows' node = rows node"
    by (rule gc_claims_preserve_occupied[OF claims occupied])
  show ?thesis using same current by (simp add: rust_claim_slot_def)
qed

theorem rust_gc_inflight_claim_stable:
  assumes issued: "rust_gc_claim_write g rows i row = Some (g1,rows1)"
    and later: "gc_claims g1 rows1 g2 rows2"
  shows "g2 i = g i mod 2147483648 + 1 \<and> rows2 i = row \<and>
    rust_claim_slot (g2 i) = None"
proof -
  have initial: "g1 i = g i mod 2147483648 + 1 \<and> rows1 i = row \<and>
      g1 i < 2147483648"
    using issued by (auto simp: rust_gc_claim_write_def rust_claim_slot_def
      split: if_splits option.splits)
  have stable: "g2 i = g1 i \<and> rows2 i = rows1 i"
    by (rule gc_claims_preserve_occupied[OF later]) (use initial in simp)
  have "rust_claim_slot (g2 i) = None"
    using stable initial by (simp add: rust_claim_slot_def)
  then show ?thesis using stable initial by simp
qed

lemma gc_claims_preserve_path:
  assumes closed: "gc_closed ch M" and marked: "root \<in> M"
    and same: "\<And>i. i \<in> M \<Longrightarrow> rows i = (ch i, obs i)"
  shows "map_option rows (gc_follow_path (\<lambda>i. fst (rows i)) root path) =
    map_option (\<lambda>i. (ch i, obs i)) (gc_follow_path ch root path)"
  using marked
proof (induction path arbitrary: root)
  case Nil
  then show ?case by (simp add: same)
next
  case (Cons q qs)
  show ?case
  proof (cases "q < length (ch root)")
    case True
    have child: "ch root ! q \<in> M"
      using closed Cons.prems nth_mem[OF True] unfolding gc_closed_def by blast
    show ?thesis using Cons.IH[OF child] True
      by (simp only: gc_follow_path.simps same[OF Cons.prems] fst_conv if_True)
  next
    case False
    then show ?thesis by (simp add: same[OF Cons.prems])
  qed
qed

theorem rust_gc_reserved_rollback_board:
  assumes walk: "gc_steps ch {} (rust_walk_roots empty_nodes [root] dead live) M [] k"
    and valid: "\<And>i. i \<in> M \<Longrightarrow> gen i < 2147483648"
    and claims: "gc_claims (\<lambda>i. rust_publish_slot (i \<in> M) (gen i))
      (\<lambda>i. (ch i, obs i)) g' rows"
    and restored_fields: "rust_gc_restore_segment (Some root) x y time centered =
      (Some restored,x',y',time',centered',samples)"
  shows "restored = root \<and> g' restored = gen root"
    and "map_option rows (gc_follow_path (\<lambda>i. fst (rows i)) restored path) =
      map_option (\<lambda>i. (ch i, obs i)) (gc_follow_path ch root path)"
proof -
  let ?R = "set empty_nodes \<union> {root} \<union> {dead,live}"
  have start: "gc_frontier ch ?R {} (rust_walk_roots empty_nodes [root] dead live)"
    by (auto simp: gc_frontier_def rust_walk_roots_def)
  have finish: "gc_frontier ch ?R M []" by (rule gc_steps_frontier[OF walk start])
  have member: "root \<in> M" and closed: "gc_closed ch M"
    using finish by (auto simp: gc_frontier_def gc_closed_def)
  have saved: "restored = root" using restored_fields by (simp add: rust_gc_restore_segment_def)
  have keep: "g' i = gen i \<and> rows i = (ch i,obs i)" if mark: "i \<in> M" for i
  proof -
    have pub: "rust_publish_slot (i \<in> M) (gen i) = gen i"
      using mark valid[OF mark] by (simp add: rust_publish_slot_def)
    have bound: "rust_publish_slot (i \<in> M) (gen i) < 2147483648"
      using pub valid[OF mark] by simp
    show ?thesis using gc_claims_preserve_occupied[OF claims bound] pub by simp
  qed
  show "restored = root \<and> g' restored = gen root" using keep[OF member] saved by simp
  show "map_option rows (gc_follow_path (\<lambda>i. fst (rows i)) restored path) =
      map_option (\<lambda>i. (ch i, obs i)) (gc_follow_path ch root path)"
    unfolding saved by (rule gc_claims_preserve_path[OF closed member]) (use keep in blast)
qed

text \<open>A cancelled scattered publication may have visited only a prefix
  of arena slots. The prefix model follows the source-checked cursor and
  marked/free update. It assumes a completed authoritative mark, occupied
  marked rows before publication, and that subsequent mutations are exactly
  the checked slot-claim relation. It does not establish free-index search
  completeness, allocator progress, or correctness of arbitrary mutations.\<close>

theorem rust_gc_owned_partial_publication_preserves_board:
  assumes walk: "gc_steps ch {} (rust_walk_roots empty_nodes [root] dead live) M [] k"
    and valid: "\<And>i. i \<in> M \<Longrightarrow> gen i < 2147483648"
    and claims: "gc_claims (rust_publish_prefix M cursor gen)
      (\<lambda>i. (ch i, obs i)) g' rows"
  shows "g' root = gen root \<and> rust_claim_slot (g' root) = None"
    and "map_option rows (gc_follow_path (\<lambda>i. fst (rows i)) root path) =
      map_option (\<lambda>i. (ch i, obs i)) (gc_follow_path ch root path)"
proof -
  let ?R = "set empty_nodes \<union> {root} \<union> {dead,live}"
  have start: "gc_frontier ch ?R {} (rust_walk_roots empty_nodes [root] dead live)"
    by (auto simp: gc_frontier_def rust_walk_roots_def)
  have finish: "gc_frontier ch ?R M []" by (rule gc_steps_frontier[OF walk start])
  have member: "root \<in> M" and closed: "gc_closed ch M"
    using finish by (auto simp: gc_frontier_def gc_closed_def)
  have keep: "g' i = gen i \<and> rows i = (ch i,obs i)" if mark: "i \<in> M" for i
  proof -
    have pub: "rust_publish_prefix M cursor gen i = gen i"
      using mark valid[OF mark] by (simp add: rust_publish_prefix_def rust_publish_slot_def)
    have bound: "rust_publish_prefix M cursor gen i < 2147483648"
      using pub valid[OF mark] by simp
    show ?thesis using gc_claims_preserve_occupied[OF claims bound] pub by simp
  qed
  show "g' root = gen root \<and> rust_claim_slot (g' root) = None"
    using keep[OF member] valid[OF member] by (simp add: rust_claim_slot_def)
  show "map_option rows (gc_follow_path (\<lambda>i. fst (rows i)) root path) =
      map_option (\<lambda>i. (ch i, obs i)) (gc_follow_path ch root path)"
    by (rule gc_claims_preserve_path[OF closed member]) (use keep in blast)
qed


text \<open>The owner dispatch returns immediately while the producer is pending;
  failure also retains exclusion until the separately checked cleanup. This
  theorem concerns the identifiers currently held in the workspace, not old
  identifiers that the producer has replaced. It assumes every held row is
  occupied at the start of the claim trace and that all intervening arena
  mutations are captured by gc_claims. Those assumptions are not a refinement
  of arbitrary scheduler execution.\<close>

theorem rust_gc_pending_workspace_rows_stable:
  assumes claims: "gc_claims g rows g' rows'"
    and occupied: "\<And>i. i \<in> set siblings \<Longrightarrow> g i < 2147483648"
  shows "\<forall>i\<in>set siblings. g' i = g i \<and> rows' i = rows i \<and> rust_claim_slot (g' i) = None"
    and "\<not> rust_reserved_safe (fst (rust_reserved_poll False failed None root gen ep)) tx"
    and "snd (rust_reserved_poll False failed None root gen ep) = (root,gen,ep)"
proof -
  have keep: "g' i = g i \<and> rows' i = rows i \<and> rust_claim_slot (g' i) = None"
    if member: "i \<in> set siblings" for i
  proof -
    have bound: "g i < 2147483648" by (rule occupied[OF member])
    have stable: "g' i = g i \<and> rows' i = rows i"
      by (rule gc_claims_preserve_occupied[OF claims bound])
    show ?thesis using stable bound by (simp add: rust_claim_slot_def)
  qed
  show "\<forall>i\<in>set siblings. g' i = g i \<and> rows' i = rows i \<and> rust_claim_slot (g' i) = None"
    using keep by blast
  show "\<not> rust_reserved_safe (fst (rust_reserved_poll False failed None root gen ep)) tx"
    by (cases failed; simp add: rust_reserved_poll_def rust_reserved_safe_def)
  show "snd (rust_reserved_poll False failed None root gen ep) = (root,gen,ep)"
    by (cases failed; simp add: rust_reserved_poll_def)
qed

text \<open>The owned scattered cursor admits a completed current mark at a
  quiescent boundary, filters the node index, then advances the arena epoch
  before publishing free slots. The projection models cancellation as return
  of the owned session. It assumes the checked mark and filter primitives
  complete without panic, the saved mark remains authoritative under exclusive
  ownership, and a valid occupied generation; it does not establish allocator
  latency, concurrent mutation, or the tail-cutoff branch.\<close>

theorem rust_owned_scatter_cancel_after_publication:
  "rust_owned_cancel (rust_owned_publish root epoch 2) = (root, epoch + 1)"
  "rust_owned_scatter_step done 5 = (if done then 4 else 5)"
  by (simp_all add: rust_owned_cancel_def rust_owned_publish_def rust_owned_scatter_step_def)

theorem rust_owned_scatter_cancel_after_poll:
  "rust_owned_cancel (rust_owned_scatter_poll done (rust_owned_publish root epoch 2)) = (root, epoch + 1)"
  "snd (snd (rust_owned_scatter_poll done (rust_owned_publish root epoch 2))) = (if done then 4 else 5)"
  by (simp_all add: rust_owned_cancel_def rust_owned_publish_def rust_owned_scatter_poll_def rust_owned_scatter_step_def)

theorem rust_owned_scatter_live_root_not_claimable:
  assumes run: "gc_steps ch {} (rust_walk_roots empty_nodes [root] dead live) M [] k"
    and valid: "g < 2147483648"
  shows "rust_claim_slot (rust_publish_slot (root \<in> M) g) = None"
proof -
  have reachable: "root \<in> gc_reachable ch (set empty_nodes \<union> set [root] \<union> {dead,live})"
    by (auto simp: gc_reachable_def)
  show ?thesis using rust_walk_live_not_claimable(2)[OF run reachable valid] .
qed

end
