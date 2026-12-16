theory Rust_GC_Reserved
  imports Rust_GC_Mark
begin

text \<open>The input ready value is the pending or completed producer result.
The exclusive owner may cancel before starting the next poll. The theorem
assumes the transaction and producer preserve the retained root and the
engine flag until the imported publication point. Allocation, table probes
and tile semantics are outside this control-flow refinement.\<close>

theorem rust_reserved_nibble_physical:
  assumes "q < 4" "i < 4"
  shows "bit (rust_reserved_nibble bits q) i =
    bit bits (4 * (2 * (q div 2) + i div 2) + 2 * (q mod 2) + i mod 2)"
proof -
  have four: "n < 4 \<Longrightarrow> n = 0 \<or> n = 1 \<or> n = 2 \<or> n = 3" for n :: nat
    by arith
  have pair: "Suc (Suc 0) = 2" and triple: "Suc (Suc (Suc 0)) = 3" by arith+
  show ?thesis using four[OF assms(1)] four[OF assms(2)]
    by (elim disjE; simp add: rust_reserved_nibble_def Let_def bit_or_iff
        bit_and_iff bit_push_bit_iff bit_drop_bit_eq possible_bit_word pair triple Suc_numeral)
qed

text \<open>The local nibble table belongs to one exclusive tick. A valid
entry names a live row with the four requested cells. We assume that a
successful nested join realizes its leaf inputs. The stability premise for
an intervening poll concerns only previously cached rows.\<close>

definition gc_crop_valid where
  "gc_crop_valid live read cache \<longleftrightarrow>
    (\<forall>k node. cache k = Some node \<longrightarrow> live node \<and> (\<forall>i<4. read node i = bit (k::16 word) i))"

theorem rust_crop_key_bound:
  "unat (rust_reserved_nibble bits q) < 16"
proof -
  have masked: "rust_reserved_nibble bits q \<le> (15::16 word)"
    unfolding rust_reserved_nibble_def Let_def by (rule word_and_le1)
  have "rust_reserved_nibble bits q < (16::16 word)"
    using masked by (rule le_less_trans) simp
  then show ?thesis using unat_mono by fastforce
qed

lemma gc_crop_leaf_exact:
  assumes "i < 4"
  shows "rust_crop_leaf key i = bit key i"
proof -
  have "i = 0 \<or> i = 1 \<or> i = 2 \<or> i = 3" using assms by arith
  then show ?thesis by (auto simp: rust_crop_leaf_def)
qed

theorem rust_crop_unpublished:
  "rust_crop_fill cache key None failed = cache"
  "rust_crop_fill cache key ready True = cache"
  by (auto simp: rust_crop_fill_def split: option.splits)

theorem rust_crop_fresh_tick:
  "gc_crop_valid live read (rust_reserved_workspace False saved (\<lambda>k. None))"
  by (simp add: gc_crop_valid_def rust_reserved_workspace_def)

theorem rust_crop_join_preserves:
  assumes valid: "gc_crop_valid live read cache"
    and row: "live node"
    and joined: "\<And>i. i < 4 \<Longrightarrow> read node i = rust_crop_leaf key i"
  shows "gc_crop_valid live read (rust_crop_fill cache key (Some node) False)"
proof -
  have correct: "\<And>i. i < 4 \<Longrightarrow> read node i = bit key i"
    using joined gc_crop_leaf_exact by metis
  show ?thesis using valid row correct
    by (auto simp: gc_crop_valid_def rust_crop_fill_def split: if_splits)
qed

theorem rust_crop_resume_preserves:
  assumes valid: "gc_crop_valid live read cache"
    and occupied: "\<And>k n. cache k = Some n \<Longrightarrow> live n \<Longrightarrow> live' n"
    and stable: "\<And>k n i. cache k = Some n \<Longrightarrow> i < 4 \<Longrightarrow> read' n i = read n i"
  shows "gc_crop_valid live' read' (rust_reserved_workspace True cache fresh)"
  using valid occupied stable by (auto simp: gc_crop_valid_def rust_reserved_workspace_def)

theorem rust_crop_first_miss:
  "map fst (rust_crop_hits cache bits qs) =
    takeWhile (\<lambda>q. cache (rust_reserved_nibble bits q) \<noteq> None) qs"
  by (induction qs) (auto split: option.splits)

theorem rust_crop_hit_physical:
  assumes valid: "gc_crop_valid live read cache"
    and hit: "(q,node) \<in> set (rust_crop_hits cache bits qs)"
    and bounds: "q < 4" "i < 4"
  shows "live node \<and> read node i =
    bit bits (4 * (2 * (q div 2) + i div 2) + 2 * (q mod 2) + i mod 2)"
proof -
  have key: "cache (rust_reserved_nibble bits q) = Some node"
    using hit by (induction qs) (auto split: option.splits)
  show ?thesis using valid key bounds rust_reserved_nibble_physical[OF bounds, of bits]
    unfolding gc_crop_valid_def by blast
qed

theorem rust_reserved_pending_excludes_collection:
  assumes "rust_reserved_poll False False None root gen ep = (active,r,g,e)"
  shows "\<not> rust_reserved_safe active tx" "r = root" "g = gen" "e = ep"
  using assms by (simp_all add: rust_reserved_poll_def rust_reserved_safe_def)

theorem rust_reserved_resume_identity:
  assumes "rust_reserved_resume active (r,ep,slot) (r',ep',slot')"
  shows "\<not> rust_reserved_safe active tx" "r' = r" "ep' = ep" "slot' = slot"
  using assms by (simp_all add: rust_reserved_safe_def rust_reserved_resume_def)

theorem rust_reserved_cancel_or_failure:
  "cancelled \<Longrightarrow> rust_reserved_poll cancelled failed ready root gen ep = (False,root,gen,ep)"
  "\<not> cancelled \<Longrightarrow> failed \<Longrightarrow> rust_reserved_poll cancelled failed ready root gen ep = (True,root,gen,ep)"
  by (auto simp: rust_reserved_poll_def)

theorem rust_reserved_failure_cleanup_safe:
  "rust_reserved_failure_cleanup root gen ep = (False,root,gen,ep)"
  by (simp add: rust_reserved_failure_cleanup_def)

text \<open>The reserved allocation-error branch calls the imported session
rollback before deferring cleanup. This projection establishes the fields
written by that callee and the two invalidated samples. It does not assert
that the restored root remains live or that any arena slots are unchanged.\<close>

theorem rust_reserved_error_restores_session:
  "rust_gc_restore_segment root x y generation centered =
    (root,x,y,generation,centered,None,None)"
  by (simp add: rust_gc_restore_segment_def)

theorem rust_reserved_failed_rollback_excludes_gc:
  "\<not> rust_reserved_safe (fst (rust_reserved_poll False True ready root generation epoch)) tx"
  "rust_gc_restore_segment (Some root) x y generation_word centered =
    (Some root,x,y,generation_word,centered,None,None)"
  by (simp_all add: rust_reserved_poll_def rust_reserved_safe_def rust_gc_restore_segment_def)

text \<open>The source checks cancellation after a bounded build and before
clearing scheduler ownership or publishing a new root. The old root remains
published and the owned stream stays active until the owner handles cancellation.\<close>

theorem rust_reserved_late_cancellation_preserves_root:
  "rust_reserved_after_build True result root gen ep = (True,root,gen,ep)"
  "rust_reserved_after_build False result root gen ep = (False,result,Suc gen,ep+1)"
  by (simp_all add: rust_reserved_after_build_def rust_reserved_poll_def)

theorem rust_reserved_late_result_retained:
  "rust_reserved_result_cache True result = Some result"
  "rust_reserved_ready (rust_reserved_result_cache True result) built = Some result"
  "rust_reserved_result_cache False result = None"
  by (simp_all add: rust_reserved_result_cache_def rust_reserved_ready_def)

theorem rust_reserved_publication:
  "rust_reserved_poll False False (Some result) root gen ep = (False,result,Suc gen,ep+1)"
  by (simp add: rust_reserved_poll_def)

theorem rust_reserved_pending_sequence:
  assumes "list_all (\<lambda>state. state = rust_reserved_poll False False None root gen ep) states"
    and "state \<in> set states"
  shows "\<not> rust_reserved_safe (fst state) tx \<and> snd state = (root,gen,ep)"
  using assms by (auto simp: list_all_iff rust_reserved_poll_def rust_reserved_safe_def)

text \<open>The list contains root, generation, arena epoch, slot revision,
shape epoch, shape revision, node and shape row counts, and the two index
lengths, in that order. This checks the admission decision against its saved
snapshot; uniqueness and non-wrapping of revision values are external engine
invariants, and the remaining admission checks are represented by extra.\<close>

theorem rust_prepared_admission_identity:
  assumes "rust_prepared_admit
    [root,gen,epoch,slot,shape_epoch,shape_rev,nodes,shapes,node_index,shape_index]
    [root',gen',epoch',slot',shape_epoch',shape_rev',nodes',shapes',node_index',shape_index'] extra"
  shows "root = root'" "gen = gen'" "epoch = epoch'" "slot = slot'"
    "shape_epoch = shape_epoch'" "shape_rev = shape_rev'" "nodes = nodes'"
    "shapes = shapes'" "node_index = node_index'" "shape_index = shape_index'" "extra"
  using assms by (auto simp: rust_prepared_admit_def rust_prepared_identity_def)

theorem rust_prepared_stale_identity_refused:
  assumes "slot \<noteq> slot' \<or> shape_rev \<noteq> shape_rev' \<or> nodes \<noteq> nodes' \<or> shapes \<noteq> shapes'"
  shows "\<not> rust_prepared_admit
    [root,gen,epoch,slot,shape_epoch,shape_rev,nodes,shapes,node_index,shape_index]
    [root',gen',epoch',slot',shape_epoch',shape_rev',nodes',shapes',node_index',shape_index'] extra"
  using assms by (auto simp: rust_prepared_admit_def rust_prepared_identity_def)

text \<open>This projection describes issuance of a fresh reservation after
cleanup. Outcome means a successful or cancelled operation, including return
of an unfinished owner. The current identity is supplied by the exclusive
session. An explicit traversal alone cannot establish prior admission.\<close>

theorem rust_prepared_return_exact:
  "rust_prepared_return admitted active failed outcome safe rooted nodes rows capacity current
    = Some (saved, limit) \<longleftrightarrow>
    admitted \<and> active \<and> \<not> failed \<and> outcome \<and> safe \<and> rooted \<and>
    nodes \<le> rows \<and> rows \<le> capacity \<and> saved = current \<and> limit = rows"
  by (auto simp: rust_prepared_return_def Let_def split: if_splits)

theorem rust_prepared_return_refused:
  assumes "\<not> admitted \<or> \<not> active \<or> failed \<or> \<not> outcome \<or> \<not> safe \<or> \<not> rooted \<or>
    rows < nodes \<or> capacity < rows"
  shows "rust_prepared_return admitted active failed outcome safe rooted nodes rows capacity current = None"
  using assms by (auto simp: rust_prepared_return_def Let_def)

theorem rust_prepared_retry_revalidates:
  assumes "rust_prepared_return admitted active failed outcome safe rooted nodes rows capacity current
    = Some (saved, limit)"
  shows "rust_prepared_admit saved later extra \<longleftrightarrow> current = later \<and> extra"
  using assms by (auto simp: rust_prepared_return_exact rust_prepared_admit_def rust_prepared_identity_def)

text \<open>Trace entries describe one attempted producer stage. A true flag
selects a tile or zero-block stage. The second component records units
consumed by nested joins, assuming they never overdraw the passed balance.
This is a bound on charged work, not a bound on rehash or wall time.\<close>

fun gc_stage_prefix :: "nat \<Rightarrow> nat \<Rightarrow> (bool \<times> nat) list \<Rightarrow> bool" where
  "gc_stage_prefix n b [] = True"
| "gc_stage_prefix 0 b (x # xs) = False"
| "gc_stage_prefix (Suc n) b ((tile,j) # xs) =
   (rust_reserved_cost tile + j \<le> b \<and>
     gc_stage_prefix n (b - (rust_reserved_cost tile + j)) xs)"

lemma gc_stage_prefix_bound:
  assumes "gc_stage_prefix n b xs"
  shows "length xs \<le> n \<and> sum_list (map (\<lambda>(tile,j). rust_reserved_cost tile + j) xs) \<le> b"
  using assms
  by (induction n b xs rule: gc_stage_prefix.induct; auto; arith)

theorem rust_reserved_stage_debits:
  assumes "gc_stage_prefix rust_reserved_stages rust_gc_slice_units xs"
  shows "length xs \<le> 64 \<and>
    sum_list (map (\<lambda>(tile,j). (if tile then 1024 else 32) + j) xs) \<le> 4096"
  using gc_stage_prefix_bound[OF assms]
  by (simp add: rust_reserved_stages_def rust_gc_slice_units_def rust_reserved_cost_def)


text \<open>The source-pinned workspace wrapper returns the updated scratch
  after each build slice. The sibling projection checks one row's order;
  liveness of the saved identifiers relies on the existing exclusive-owner
  and no-collection premises, and the join itself remains opaque.\<close>

theorem rust_reserved_workspace_selection:
  "rust_reserved_workspace True saved fresh = saved"
  "rust_reserved_workspace False saved fresh = fresh"
  by (simp_all add: rust_reserved_workspace_def)

theorem rust_reserved_sibling_write_preserves_other:
  assumes "i < length row" "j < length row" "i \<noteq> j"
  shows "rust_reserved_sibling_write row i node ! j = row ! j"
  using assms by (simp add: rust_reserved_sibling_write_def)

theorem rust_reserved_sibling_join_order:
  assumes "length row = 3"
  shows "rust_reserved_sibling_join row node = row @ [node]"
proof -
  have "length row = Suc (Suc (Suc 0))" using assms by simp
  then obtain a b c where "row = [a,b,c]"
    by (auto simp only: length_Suc_conv length_0_conv)
  then show ?thesis by (simp add: rust_reserved_sibling_join_def)
qed

text \<open>Only the decision to keep a completed physical probe is modeled here.
Current packs the arena and shape epochs, reuse revisions, row counts and
available index revisions. Absence of a revision cannot match a saved numeric
revision. The guarded decision does not prove that every mutation bumps its
revision or that the index itself is well formed.\<close>

theorem rust_reserved_vacancy_preserved:
  "rust_reserved_vacancy need idle vacant active saved current cursor = Some slot
    \<longleftrightarrow> need \<and> idle \<and> vacant \<and> active \<and> saved \<noteq> None \<and> saved = current \<and> cursor = Some slot"
  by (auto simp: rust_reserved_vacancy_def)

theorem rust_reserved_vacancy_restart:
  assumes "i < length prior" "i < length current" "prior ! i \<noteq> current ! i"
  shows "rust_reserved_vacancy need idle vacant active (Some prior) (Some current) cursor = None"
  using assms by (auto simp: rust_reserved_vacancy_def)

end
