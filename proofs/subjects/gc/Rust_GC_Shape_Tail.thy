theory Rust_GC_Shape_Tail
  imports Rust_GC_Mark Rust_GC_Pressure
begin

text \<open>The importer checks the Rust loop, driver, and its post-compaction call
position. Each capacity in this model is the actual segment capacity in bytes
(capacity times size_of::<T>); the vector directory remains allocated. The
model assumes valid Rust arithmetic, exact segment storage accounting, and that
compaction has already published all live rows and invalidated epoch-bound
state. It does not prove those preceding operations or allocator latency.\<close>

lemma rust_shape_tail_slice_budget:
  assumes "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
  shows "remaining \<le> budget"
    "length capacities - length kept \<le> budget"
  using assms by (auto simp: rust_shape_tail_slice_def Let_def)

lemma rust_shape_tail_slice_exact:
  assumes "rust_shape_tail_required live \<le> length capacities"
    "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
  shows "kept = take (length capacities - min budget (length capacities - rust_shape_tail_required live)) capacities"
    "released = sum_list (drop (length kept) capacities)"
    "remaining + (length capacities - length kept) = budget"
    "rust_shape_tail_required live \<le> length kept"
  using assms by (auto simp: rust_shape_tail_slice_def Let_def min_def split: if_splits)

lemma rust_shape_tail_slice_preserves_live_segment:
  assumes "rust_shape_tail_required live \<le> length capacities"
    "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
    "i < rust_shape_tail_required live"
  shows "kept ! i = capacities ! i"
  using rust_shape_tail_slice_exact[OF assms(1,2)] assms(3)
  by (simp add: nth_take)

lemma rust_shape_tail_preserves_live_content:
  assumes "rust_shape_tail_required live \<le> length segments"
    "i < rust_shape_tail_required live"
  shows "take (length segments - min budget (length segments - rust_shape_tail_required live)) segments ! i = segments ! i"
  using assms by (simp add: nth_take min_def split: if_splits)

lemma rust_shape_tail_bytes_conserved:
  assumes "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
  shows "sum_list kept + released = sum_list capacities"
  using assms by (auto simp: rust_shape_tail_slice_def Let_def sum_list_append[symmetric])

text \<open>The projected operation has no root or epoch argument; this frame fact
is conditional on the source-level isolation checked by the importer.\<close>
lemma rust_shape_tail_root_epoch_frame:
  assumes "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
  shows "(root, epoch, rust_shape_tail_slice live budget capacities) =
    (root, epoch, (remaining, kept, released))"
  using assms by simp

lemma rust_shape_tail_slice_4096:
  assumes "budget \<le> rust_gc_slice_units"
    "rust_shape_tail_slice live budget capacities = (remaining, kept, released)"
  shows "length capacities - length kept \<le> 4096"
  using rust_shape_tail_slice_budget[OF assms(2)] assms(1)
  by (simp add: rust_gc_slice_units_def)

text \<open>After logical invalidation each enabled workspace has zero live rows.
A disabled workspace has zero pages. The two cursors pass one remaining
budget through transform nodes, packed roots and dense active rows.\<close>

lemma rust_empty_page_count:
  assumes "rust_shape_tail_slice 0 b xs = (left, kept, released)"
  shows "length kept = length xs - b \<and> left = b - length xs"
  using assms by (auto simp: rust_shape_tail_slice_def rust_shape_tail_required_def
    Let_def min_def split: if_splits)

lemma rust_optional_pages_exact:
  "rust_optional_pages n r a b =
    (n + r + a - b, b - (n + r + a), n + r + a \<le> b)"
  by (auto simp: rust_optional_pages_def split: if_splits; presburger)

lemma rust_page_join_count:
  fixes b x y :: nat
  shows "(x - b) + (y - (b - x)) = x + y - b"
  by arith

lemma rust_optional_pages_composition:
  assumes "rust_shape_tail_slice 0 b ns = (b1, ns', x)"
    "rust_shape_tail_slice 0 b1 rs = (b2, rs', y)"
    "rust_shape_tail_slice 0 b2 ds = (b3, ds', z)"
  shows "rust_optional_pages (length ns) (length rs) (length ds) b =
    (length ns' + length rs' + length ds', b3,
      length ns' + length rs' + length ds' = 0)"
proof -
  note n = rust_empty_page_count[OF assms(1)]
  note r = rust_empty_page_count[OF assms(2)]
  note d = rust_empty_page_count[OF assms(3)]
  have rem: "length ns' + length rs' + length ds' =
      length ns + length rs + length ds - b"
    by (simp only: n[THEN conjunct1] r[THEN conjunct1] d[THEN conjunct1]
       n[THEN conjunct2] r[THEN conjunct2] diff_diff_left rust_page_join_count)
  have left: "b3 = b - (length ns + length rs + length ds)"
    by (simp only: n[THEN conjunct2] r[THEN conjunct2] d[THEN conjunct2]
       diff_diff_left add.assoc)
  show ?thesis by (simp only: rust_optional_pages_exact rem left; simp)
qed

lemma rust_optional_pages_poll:
  assumes "rust_optional_pages n r a rust_gc_slice_units = (pending, left, done)"
  shows "(n + r + a - pending) + left = 4096 \<and>
    (done \<longleftrightarrow> pending = 0) \<and>
    (\<not>done \<longrightarrow> pending + 4096 = n + r + a)"
  using assms unfolding rust_optional_pages_exact rust_gc_slice_units_def
  by (auto; presburger)

text \<open>The owned cursor skips empty shards within its charged budget
  and releases at most one allocated shard per poll. The source retains rows
  until all shards are gone. The empty-prefix argument assumes accurate byte
  accounting and describes the actual consecutive empty shards; the model
  does not establish allocator latency or the table-to-row lookup invariant.\<close>

lemma rust_owned_shard_release_progress:
  "cursor < shards \<Longrightarrow> 0 < budget \<Longrightarrow>
    rust_owned_shard_release True shards cursor budget empty_count = (shards,budget - 1,True)"
  "cursor < shards \<Longrightarrow> 0 < budget \<Longrightarrow>
    rust_owned_shard_release False shards cursor budget 0 = (cursor + 1, budget - 1, False)"
  "budget = 0 \<Longrightarrow> cursor < shards \<Longrightarrow>
    rust_owned_shard_release vacant shards cursor budget empty_count = (cursor, budget, False)"
  "shards = cursor \<Longrightarrow> rust_owned_shard_release vacant shards cursor budget empty_count = (cursor,budget,True)"
  by (simp_all add: rust_owned_shard_release_def Let_def)

lemma rust_owned_shard_page_budget:
  assumes shard: "rust_owned_shard_release vacant shards cursor budget empty_count = (next,rest,True)"
      and pages: "rust_optional_pages n r a rest = (pending,left,done)"
  shows "rest \<le> budget" "budget - rest + (n + r + a - pending) + left = budget"
    "pending \<noteq> 0 \<Longrightarrow> pending + rest = n + r + a"
proof -
  show bound: "rest \<le> budget"
    using shard by (auto simp: rust_owned_shard_release_def Let_def split: if_splits)
  show "budget - rest + (n + r + a - pending) + left = budget"
    using bound pages unfolding rust_optional_pages_exact by (auto; presburger)
  show "pending \<noteq> 0 \<Longrightarrow> pending + rest = n + r + a"
    using pages unfolding rust_optional_pages_exact by (auto; presburger)
qed

text \<open>The importer checks the complete nine-owner Rust match, the
  allocation guard, cursor increment, budget debit and early return. The
  list model below represents the ordered suffix beginning at the cursor:
  None is a table with no allocated storage and Some is an allocated owner.
  It assumes each checked release changes only that table, preserves the
  other owners, does not panic, and that no external mutation occurs during
  the exclusive poll. It is not a refinement proof of ProbeTable allocation,
  process memory accounting or allocator/OS latency.\<close>

lemma rust_result_owner_checked_order:
  "rust_result_owner_names = [''jump'', ''root'', ''overlap'', ''oriented'', ''materialized_packed'',
    ''structural_fast_path'', ''packed_structural_fast_path'', ''shells'', ''bounds'']"
  "length rust_result_owner_names = length rust_result_owner_order"
  by (simp_all add: rust_result_owner_names_def rust_result_owner_order_def)

lemma rust_result_owner_changes_refl [simp]:
  "rust_result_owner_changes xs xs = 0"
  by (induction xs) auto

lemma rust_result_owner_poll_invariants:
  assumes poll: "rust_result_owner_poll xs budget = (ys, left, visited, complete_flag)"
  shows "length ys = length xs \<and> left + visited = budget \<and>
    visited \<le> length xs \<and> drop visited ys = drop visited xs \<and>
    rust_result_owner_changes xs ys \<le> 1 \<and>
    (\<forall>i<length xs. xs ! i \<noteq> ys ! i \<longrightarrow> xs ! i \<noteq> None \<and> ys ! i = None) \<and>
    (complete_flag \<longrightarrow> visited = length xs \<and> ys = xs) \<and>
    (xs \<noteq> [] \<and> 0 < budget \<longrightarrow> 0 < visited)"
  using poll
proof (induction xs arbitrary: budget ys left visited complete_flag)
  case Nil
  then show ?case by auto
next
  case (Cons x xs)
  show ?case
  proof (cases budget)
    case 0
    then show ?thesis using Cons.prems by auto
  next
    case (Suc b)
    show ?thesis
    proof (cases x)
      case None
      obtain zs remaining count finished where inner:
        "rust_result_owner_poll xs b = (zs, remaining, count, finished)"
        by (metis prod.exhaust)
      have ih: "length zs = length xs \<and> remaining + count = b \<and>
        count \<le> length xs \<and> drop count zs = drop count xs \<and>
        rust_result_owner_changes xs zs \<le> 1 \<and>
        (\<forall>i<length xs. xs ! i \<noteq> zs ! i \<longrightarrow> xs ! i \<noteq> None \<and> zs ! i = None) \<and>
        (finished \<longrightarrow> count = length xs \<and> zs = xs) \<and>
        (xs \<noteq> [] \<and> 0 < b \<longrightarrow> 0 < count)"
        by (rule Cons.IH[OF inner])
      show ?thesis using Cons.prems Suc None inner ih
        by (auto simp: nth_Cons split: nat.splits)
    next
      case (Some a)
      then show ?thesis using Cons.prems Suc
        by (auto simp: nth_Cons split: nat.splits)
    qed
  qed
qed

theorem rust_result_owner_poll_budget_suffix_and_single_release:
  assumes poll: "rust_result_owner_poll xs budget = (ys, left, visited, done)"
  shows "left + visited = budget" "visited \<le> length xs"
    "drop visited ys = drop visited xs" "rust_result_owner_changes xs ys \<le> 1"
    "\<And>i. i < length xs \<Longrightarrow> xs ! i \<noteq> ys ! i \<Longrightarrow> xs ! i \<noteq> None \<and> ys ! i = None"
    "done \<Longrightarrow> visited = length xs \<and> ys = xs"
    "xs \<noteq> [] \<Longrightarrow> 0 < budget \<Longrightarrow> 0 < visited"
  using rust_result_owner_poll_invariants[OF poll] by blast+

theorem rust_result_owner_cursor_bound:
  assumes "cursor \<le> length rust_result_owner_order"
    "length xs = length rust_result_owner_order - cursor"
    "rust_result_owner_poll xs budget = (ys,left,visited,done)"
  shows "cursor + visited \<le> 9" "left + visited = budget"
proof -
  show "cursor + visited \<le> 9"
    using assms(1,2) rust_result_owner_poll_budget_suffix_and_single_release(2)[OF assms(3)]
    by (simp add: rust_result_owner_order_def; arith)
  show "left + visited = budget"
    by (rule rust_result_owner_poll_budget_suffix_and_single_release(1)[OF assms(3)])
qed

text \<open>After all active shards are invalidated, both owned cursors use the
smaller page quota. For a nonterminal page poll every charged unit
corresponds to one discarded page, and the count decreases strictly.\<close>

lemma rust_owned_tail_page_progress:
  assumes "rust_optional_pages n r a rust_tail_page_quota = (pending, left, done)"
  shows "rust_tail_page_quota = 64 \<and> rust_tail_page_quota \<le> rust_gc_slice_units \<and>
    n + r + a - pending + left = 64 \<and> (done \<longleftrightarrow> pending = 0) \<and>
    (\<not>done \<longrightarrow> pending < n + r + a \<and> pending + 64 = n + r + a)"
  using assms unfolding rust_optional_pages_exact rust_tail_page_quota_def rust_gc_slice_units_def
  by (auto; presburger)

lemma rust_owned_shape_page_progress:
  assumes "rust_optional_pages n r a (min rust_gc_slice_units rust_tail_page_quota) = (pending, left, done)"
  shows "rust_tail_page_quota = 64 \<and> rust_tail_page_quota \<le> rust_gc_slice_units \<and>
    n + r + a - pending + left = 64 \<and> (done \<longleftrightarrow> pending = 0) \<and>
    (\<not>done \<longrightarrow> pending < n + r + a \<and> pending + 64 = n + r + a)"
  using assms unfolding rust_optional_pages_exact rust_tail_page_quota_def rust_gc_slice_units_def
  by (auto; presburger)

text \<open>The compact backing importer pins the growth plan, reservation,
  transaction and its mandatory preflight order. The model below projects
  page owners and row contents after the transaction. It assumes successful
  reservations have the requested exact capacity, Rust's checked arithmetic
  succeeds, and vector operations complete without panic; it does not prove
  allocator latency or process-wide memory accounting.\<close>

theorem rust_shape_backing_first_replacement_charged:
  assumes "old < first_new"
  shows "first_new * row_bytes \<le>
    rust_shape_backing_charge old first_new full_pages page_size row_bytes directory_bytes"
  using assms by (simp add: rust_shape_backing_charge_def)

text \<open>The checked projection now includes the actual empty-first-page
subtraction and directory flag, with Rust's usize and u128 overflow checks.
It takes the growth plan as input: the validity of that plan, exact allocator
capacities and complete retained/transient accounting are still assumptions.
The pressure theorem uses the independently checked preflight and explicitly
distinguishes a fit before reclamation from a fit after reclamation. It does
not assert allocator success or a bound on external process memory.\<close>

theorem rust_shape_backing_checked_exact:
  assumes "rust_shape_backing_checked old first_new missing gc_empty gc_target gc_page row_bytes gc_entry gc_directory usize_limit wide_limit = Some bytes"
  shows "bytes = rust_shape_backing_charge old first_new
    (missing - (if gc_empty \<and> missing > 0 then 1 else 0)) gc_page row_bytes
    (if gc_directory then gc_target * gc_entry else 0)"
  using assms
  by (auto simp: rust_shape_backing_checked_def rust_shape_backing_charge_def Let_def algebra_simps split: if_splits)

theorem rust_shape_backing_checked_page_overflow:
  assumes "(missing - (if gc_empty \<and> missing > 0 then 1 else 0)) * gc_page > usize_limit"
  shows "rust_shape_backing_checked old first_new missing gc_empty gc_target gc_page row_bytes gc_entry gc_directory usize_limit wide_limit = None"
  using assms by (simp add: rust_shape_backing_checked_def Let_def)

theorem rust_shape_backing_checked_first_and_directory:
  assumes "rust_shape_backing_checked old first_new missing gc_empty gc_target gc_page row_bytes gc_entry gc_directory usize_limit wide_limit = Some bytes"
  shows "(if first_new > old then first_new * row_bytes else 0) +
    (if gc_directory then gc_target * gc_entry else 0) \<le> bytes"
  using rust_shape_backing_checked_exact[OF assms]
  by (auto simp: rust_shape_backing_charge_def split: if_splits)

theorem rust_shape_backing_admitted_budget:
  assumes charge: "rust_shape_backing_checked old first_new missing gc_empty gc_target gc_page row_bytes gc_entry gc_directory usize_limit wide_limit = Some metadata"
    and admitted: "rust_pressure_preflight retained transient (table + metadata + arena + gc_intern) limit wide_limit releasable secondary result_bytes enabled after"
  defines "gc_physical \<equiv> rust_shape_backing_charge old first_new
    (missing - (if gc_empty \<and> missing > 0 then 1 else 0)) gc_page row_bytes
    (if gc_directory then gc_target * gc_entry else 0)"
  shows "rust_pressure_fits retained transient gc_physical limit wide_limit \<or>
    rust_pressure_fits after transient gc_physical limit wide_limit"
proof -
  have eq: "metadata = gc_physical"
    unfolding gc_physical_def by (rule rust_shape_backing_checked_exact[OF charge])
  show ?thesis using rust_pressure_success_fits[OF admitted]
    unfolding rust_pressure_fits_def eq by (auto; linarith)
qed

theorem rust_shape_backing_failure_preserves_owners:
  "rust_shape_backing_commit False old replacement new_pages = old"
  by (simp add: rust_shape_backing_commit_def)

theorem rust_shape_backing_preserves_old_contents:
  "map snd (take (length old) (rust_shape_backing_commit success old replacement new_pages)) = map snd old"
  by (cases success; cases old; auto simp: rust_shape_backing_commit_def split: prod.splits option.splits)

theorem rust_shape_backing_first_owner:
  "hd (rust_shape_backing_commit True ((owner, contents) # tail) (Some fresh) new_pages) = (fresh, contents)"
  "hd (rust_shape_backing_commit True ((owner, contents) # tail) None new_pages) = (owner, contents)"
  by (simp_all add: rust_shape_backing_commit_def)

text \<open>During a pending idle release, shards denotes the unvisited suffix
of the fixed directory. Zero means that the shard owns no allocation. A poll
examines only a prefix of that suffix and stops at the first allocated shard.
A live answer prevents any disposal. The progress measure is conditional on
continued idle polls without new reservations or writes.\<close>

lemma rust_idle_scan_bound:
  "rust_idle_scan xs b \<le> length xs \<and> 3 * rust_idle_scan xs b \<le> b"
proof (induction xs arbitrary: b)
  case Nil
  then show ?case by simp
next
  case (Cons x xs)
  from Cons.IH[of "b - 3"] show ?case by (auto split: if_splits; presburger)
qed

lemma rust_idle_scan_one_owner:
  "length (filter (\<lambda>x. x \<noteq> 0) (take (rust_idle_scan xs b) xs)) \<le> 1"
proof (induction xs arbitrary: b)
  case Nil
  then show ?case by simp
next
  case (Cons x xs)
  from Cons.IH[of "b - 3"] show ?case by (auto split: if_splits)
qed

lemma rust_idle_scan_progress:
  "xs \<noteq> [] \<Longrightarrow> 3 \<le> b \<Longrightarrow> rust_idle_scan xs b > 0"
  by (cases xs) auto

theorem rust_idle_trim_live:
  "live > 0 \<Longrightarrow> rust_idle_trim live pages shards = (0,pages,shards,False)"
  by (simp add: rust_idle_trim_def)

text \<open>In the soft-pressure branch, a live answer leaves the optional
cache poll available. A charged pending trim consumes the poll even when
it frees no bytes. This proves dispatch, assuming a fresh zeroed report,
not completion of a cache pass under concurrent foreground changes.\<close>

theorem rust_idle_live_allows_poll:
  assumes "live > 0" "rust_idle_trim live pages shards = (units,kept,rest,finish)"
  shows "rust_idle_poll True pending units False True"
  using assms by (simp add: rust_idle_trim_live rust_idle_poll_def)

theorem rust_idle_poll_exclusive:
  "rust_idle_poll True True units changed pressure =
    (units = 0 \<and> \<not> changed \<and> pressure)"
  by (auto simp: rust_idle_poll_def Let_def split: if_splits)

text \<open>The active-pressure projection checks the exact Rust guard and its
poll ordering. The two consequences below depend on independent facts: each
cleared bitmap word consumes a unit, and the three accounted allocations remain
owned and included in the total after optional cache release. They do not prove
allocator accounting, marking equivalence, or any global memory bound. The
numerical inputs denote the already-computed Rust values, including saturation.\<close>

theorem rust_active_skip_requires_fresh_incomplete_clear:
  assumes "rust_active_skip changed needed safe roots fresh words budget urgent mandatory threshold"
    "cleared \<le> budget"
  shows "fresh \<and> cleared < words"
  using assms unfolding rust_active_skip_def by (auto; meson le_less_trans)

theorem rust_active_skip_excludes_cache_only_under_bound:
  assumes "rust_active_skip changed needed safe roots fresh words budget True mandatory threshold"
    "mandatory \<le> remaining"
  shows "threshold \<le> remaining"
  using assms unfolding rust_active_skip_def by (meson order_trans)

theorem rust_idle_trim_budget:
  assumes "rust_idle_trim live pages shards = (units,kept,rest,finish)"
  shows "units \<le> 64 \<and>
    units = length pages - length kept + 3 * (length shards - length rest) + (if finish then 1 else 0) \<and>
    (finish \<longrightarrow> live = 0 \<and> kept = [] \<and> rest = [])"
  using assms rust_idle_scan_bound[of shards "64 - min 64 (length pages)"]
  unfolding rust_idle_trim_def rust_shape_tail_slice_def rust_idle_budget_def
    rust_shape_tail_required_def Let_def
  by (auto simp: min_def split: if_splits; presburger)

theorem rust_idle_trim_complete:
  assumes "rust_idle_trim 0 pages shards = (units,kept,rest,False)"
  shows "length kept + length rest < length pages + length shards"
proof (cases pages)
  case Nil
  then show ?thesis
    using assms rust_idle_scan_progress[of shards 64]
    by (cases shards) (auto simp: rust_idle_trim_def rust_shape_tail_slice_def rust_idle_budget_def
        rust_shape_tail_required_def Let_def split: if_splits)
next
  case (Cons page pages')
  then show ?thesis using assms
    unfolding rust_idle_trim_def rust_shape_tail_slice_def rust_idle_budget_def
      rust_shape_tail_required_def Let_def
    by (auto simp: min_def split: if_splits; presburger)
qed

theorem rust_idle_trim_restart:
  "table_changed \<or> rows_changed \<Longrightarrow> rust_idle_restart (Some k) table_changed rows_changed = Some 0"
  "rust_idle_restart pending False False = pending"
  "rust_idle_restart None table_changed rows_changed = None"
  by (simp_all add: rust_idle_restart_def)

text \<open>Owner-control projection only. Helper correctness, uninterrupted publication,
and preservation of live contents and accounting are independent obligations.\<close>

theorem rust_batch_owner_disposition:
  "rust_batch_disposition False poll_failed valid = 0"
  "rust_batch_disposition True True valid = 1"
  "rust_batch_disposition True False False = 1"
  "rust_batch_disposition True False True = 2"
  by (simp_all add: rust_batch_disposition_def)

end
