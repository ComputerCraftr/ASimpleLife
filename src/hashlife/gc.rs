use super::arena::NodeColumns;
use super::cache_lifecycle::{CacheStorageLifecycle, clear_reclamation_table};
use super::{CanonicalNodeRef, HashLifeEngine, NodeId, PackedNodeKey};
use crate::RequiredExt;
use crate::cache_policy::{
    HASHLIFE_GC_MIN_NODES, HASHLIFE_GC_MIN_RECLAIM, HASHLIFE_TRANSIENT_CACHE_GROWTH_TRIGGER,
};
use crate::hashlife::work::{PrimitiveWorkV1, WorkPhase};
use crate::probe_table::{ProbeInsertCursor, SliceReport};

#[cfg(feature = "resumable-gc")]
pub(super) mod quiescent;
#[cfg(feature = "resumable-gc")]
mod root_walk;
pub(super) const GC_SLICE_UNITS: usize = 4096;

#[derive(Debug, Default)]
pub(super) struct LastCollection {
    pub(super) nodes: usize,
    pub(super) needs_repack: bool,
    #[cfg(feature = "resumable-gc")]
    pub(super) pending_mark: Option<PendingMark>,
    #[cfg(feature = "resumable-gc")]
    pub(super) pending_cache_reclamation: Option<quiescent::CacheReclamation>,
    #[cfg(feature = "resumable-gc")]
    pub(super) run_slot_revision: u64,
}

impl LastCollection {
    fn completed(nodes: usize, needs_repack: bool) -> Self {
        Self {
            nodes,
            needs_repack,
            #[cfg(feature = "resumable-gc")]
            pending_mark: None,
            #[cfg(feature = "resumable-gc")]
            pending_cache_reclamation: None,
            #[cfg(feature = "resumable-gc")]
            run_slot_revision: 0,
        }
    }
}

#[derive(Debug)]
struct MarkCursor {
    clear_word: usize,
    root: usize,
    next_node: usize,
    live: usize,
    #[cfg(feature = "resumable-gc")]
    highest_live: usize,
    work: PrimitiveWorkV1,
    #[cfg(feature = "resumable-gc")]
    walk: root_walk::RootWalk,
}

#[cfg(feature = "resumable-gc")]
#[derive(Debug, PartialEq, Eq)]
struct MarkSnapshot {
    epoch: u64,
    nodes: usize,
    empty_levels: usize,
    slot_revision: u64,
    retained_root: Option<(NodeId, u32)>,
}

#[cfg(feature = "resumable-gc")]
#[derive(Debug)]
pub(super) struct PendingMark {
    snapshot: MarkSnapshot,
    cursor: MarkCursor,
    complete: bool,
}

/// An exclusive marking pass. The borrow keeps roots and arena topology stable
/// across polls; dropping an incomplete pass is safe because a new pass clears
/// all mark bits before visiting roots.
struct MarkSession<'a> {
    engine: &'a mut HashLifeEngine,
    cursor: MarkCursor,
    complete: bool,
}

impl MarkSession<'_> {
    fn poll(&mut self, budget: usize) -> Option<usize> {
        if self.complete {
            return Some(self.cursor.live);
        }
        let started = std::time::Instant::now();
        self.complete = self.engine.mark_live_nodes_slice(&mut self.cursor, budget);
        self.engine.stats.gc.record_slice_elapsed(started);
        self.complete.then_some(self.cursor.live)
    }
}

impl Drop for MarkSession<'_> {
    fn drop(&mut self) {
        self.engine.record_reclamation_work(self.cursor.work);
    }
}

struct RepackCursor {
    next_node: usize,
    live: usize,
    old_len: usize,
    work: PrimitiveWorkV1,
}

struct InternCursor {
    next_node: usize,
    pending: Option<ProbeInsertCursor<PackedNodeKey, NodeId>>,
    work: PrimitiveWorkV1,
}

impl super::stats::GcStats {
    pub(in crate::hashlife) fn record_cache_slices(&mut self, report: SliceReport) {
        self.gc_cache_slice_count += report.count;
        self.gc_cache_slice_max_units = self.gc_cache_slice_max_units.max(report.max_units);
        self.gc_slice_max_elapsed_ns = self.gc_slice_max_elapsed_ns.max(report.max_elapsed_ns);
    }

    pub(in crate::hashlife) fn record_slice_elapsed(&mut self, started: std::time::Instant) {
        self.gc_slice_max_elapsed_ns = self
            .gc_slice_max_elapsed_ns
            .max(started.elapsed().as_nanos());
    }
}

impl HashLifeEngine {
    pub(in crate::hashlife) fn record_gc_engine_slice(&mut self, limit: usize, remaining: usize) {
        let consumed = limit.saturating_sub(remaining);
        if consumed != 0 {
            self.stats.gc.gc_engine_slice_count += 1;
            self.stats.gc.gc_engine_slice_max_units =
                self.stats.gc.gc_engine_slice_max_units.max(consumed);
        }
    }

    fn record_reclamation_work(&mut self, work: PrimitiveWorkV1) {
        self.future_state
            .admission
            .record_phase_work(WorkPhase::Reclamation, work);
    }

    fn dynamic_total_hot_budget(&self) -> usize {
        let canonical_entries = self.canonical_cache_entries().max(1);
        let transient_entries = self.transient_cache_entries().max(canonical_entries);
        let observed_before = self
            .stats
            .gc
            .gc_canonical_cache_entries_before
            .max(canonical_entries);
        let min_budget = (HASHLIFE_TRANSIENT_CACHE_GROWTH_TRIGGER / 1024).max(64);
        let max_budget = (HASHLIFE_TRANSIENT_CACHE_GROWTH_TRIGGER / 4).max(min_budget);
        (observed_before / 4 + transient_entries / 16).clamp(min_budget, max_budget)
    }

    pub(super) fn rebalance_hot_canonical_budgets(&mut self) {
        let total_budget = self.dynamic_total_hot_budget();
        let packed_weight = self
            .stats
            .canonical_cache
            .canonical_packed_cache_hits
            .max(1);
        let oriented_weight = self
            .stats
            .canonical_cache
            .canonical_oriented_cache_hits
            .max(1);
        let direct_parent_weight = (self.stats.canonical_cache.direct_parent_cached_result_hits
            + self.stats.canonical_cache.direct_parent_winner_hits)
            .max(1);
        let total_weight = packed_weight + oriented_weight + direct_parent_weight;

        self.canonical_caches.hot_packed_budget =
            (total_budget * packed_weight / total_weight).max(1);
        self.canonical_caches.hot_oriented_budget =
            (total_budget * oriented_weight / total_weight).max(1);
        self.canonical_caches.hot_direct_parent_budget =
            (total_budget * direct_parent_weight / total_weight).max(1);

        let assigned = self.canonical_caches.hot_packed_budget
            + self.canonical_caches.hot_oriented_budget
            + self.canonical_caches.hot_direct_parent_budget;
        if assigned < total_budget {
            self.canonical_caches.hot_direct_parent_budget += total_budget - assigned;
        }

        self.trim_hot_canonical_caches_to_budget();
    }

    fn trim_hot_canonical_caches_to_budget(&mut self) {
        if self.canonical_caches.hot_packed.len() > self.canonical_caches.hot_packed_budget {
            self.canonical_caches.hot_packed.clear();
        }
        if self.canonical_caches.hot_oriented.len() > self.canonical_caches.hot_oriented_budget {
            self.canonical_caches.hot_oriented.clear();
        }
        if self.canonical_caches.hot_direct_parent.len()
            > self.canonical_caches.hot_direct_parent_budget
        {
            self.canonical_caches.hot_direct_parent.clear();
        }
    }

    pub(super) fn canonical_cache_entries(&self) -> usize {
        self.canonical_caches.packed.len()
            + self.canonical_caches.hot_packed.len()
            + self.canonical_caches.oriented.len()
            + self.canonical_caches.hot_oriented.len()
            + self.canonical_caches.direct_parent.len()
            + self.canonical_caches.hot_direct_parent.len()
            + self.result_caches.structural_fast_path.len()
            + self.result_caches.packed_structural_fast_path.len()
            + self.canonical_caches.symmetry_refs.len()
    }

    pub(super) fn transient_cache_entries(&self) -> usize {
        self.result_caches.jump.len()
            + self.result_caches.root.len()
            + self.result_caches.overlap.len()
            + self.result_caches.oriented.len()
            + self.result_caches.shells.len()
            + self.result_caches.bounds.len()
            + self.canonical_caches.packed.len()
            + self.canonical_caches.hot_packed.len()
            + self.canonical_caches.oriented.len()
            + self.canonical_caches.hot_oriented.len()
            + self.canonical_caches.direct_parent.len()
            + self.canonical_caches.hot_direct_parent.len()
            + self.result_caches.structural_fast_path.len()
            + self.result_caches.packed_structural_fast_path.len()
            + self.transform_state.canonical_cache.len()
            + self.transform_state.intern.len()
            + self.result_caches.materialized_packed.len()
            + self.embed_layout_cache.len()
            + self.future_state.result_len()
    }

    pub(super) fn transient_cache_pressure_entries(&self) -> usize {
        self.result_caches.jump.len()
            + self.result_caches.root.len()
            + self.result_caches.overlap.len()
            + self.result_caches.oriented.len()
            + self.result_caches.shells.len()
            + self.result_caches.bounds.len()
            + self.canonical_caches.packed.len()
            + self.canonical_caches.oriented.len()
            + self.canonical_caches.direct_parent.len()
            + self.result_caches.structural_fast_path.len()
            + self.result_caches.packed_structural_fast_path.len()
            + self.transform_state.canonical_cache.len()
            + self.transform_state.intern.len()
            + self.result_caches.materialized_packed.len()
            + self.embed_layout_cache.len()
            + self.future_state.result_len()
    }

    pub(super) fn initialize_runtime_state(&mut self) {
        let dead_shape = self.intern_canonical_shape(super::CanonicalStructKey::leaf(false));
        let live_shape = self.intern_canonical_shape(super::CanonicalStructKey::leaf(true));
        debug_assert_eq!(
            (dead_shape, live_shape),
            (CanonicalNodeRef::DEAD, CanonicalNodeRef::LIVE)
        );
        self.dead_leaf = self.intern_leaf(false);
        self.live_leaf = self.intern_leaf(true);
        if !self.reserve_empty_level_slot() {
            return;
        }
        self.empty_by_level.push(self.dead_leaf);
        self.reset_packed_transform_state();
    }

    pub(super) fn clear_transient_state(&mut self, preserve_hot_canonical: bool) {
        self.rebalance_hot_canonical_budgets();
        self.result_caches
            .apply_lifecycle(CacheStorageLifecycle::RetainCapacity);
        self.embed_layout_cache.clear();
        self.clear_packed_transform_state();
        self.canonical_caches.apply_lifecycle(
            CacheStorageLifecycle::RetainCapacity,
            preserve_hot_canonical,
        );
        self.clear_future_results();
    }

    pub(super) fn release_optional_cache_storage(&mut self) {
        self.result_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage);
        self.canonical_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage, false);
        self.embed_layout_cache = std::collections::HashMap::new();
        self.release_packed_transform_state();
        self.release_future_state();
    }

    pub(super) fn maybe_garbage_collect_with_budget(
        &mut self,
        reason: &'static str,
        hard_memory_bytes: u128,
    ) {
        if !self.at_gc_safepoint() {
            self.stats.gc.gc_reason = if self.scheduler_active {
                "scheduler_active"
            } else {
                "transaction_active"
            };
            self.stats.gc.gc_skips += 1;
            return;
        }
        if reason == "skip" {
            self.stats.gc.gc_reason = "skip";
            self.stats.gc.gc_skips += 1;
            if self.transient_cache_pressure_entries() >= HASHLIFE_TRANSIENT_CACHE_GROWTH_TRIGGER {
                self.stats.gc.gc_skipped_with_transient_growth += 1;
            }
            return;
        }

        let started = std::time::Instant::now();
        self.stats.gc.gc_runs += 1;
        self.stats.gc.gc_transient_pressure_entries_before =
            self.transient_cache_pressure_entries();
        self.stats.gc.gc_canonical_cache_entries_before = self.canonical_cache_entries();
        let release_threshold = hard_memory_bytes.saturating_sub(hard_memory_bytes / 5);
        if reason == "budget_pressure" {
            self.release_optional_cache_storage();
            if super::memory::wide_allocated_bytes(self.allocated_bytes()) < release_threshold {
                self.stats.gc.gc_reason = "pressure_cache_release";
                self.stats.gc.nodes_before_mark = self.node_count();
                self.stats.gc.nodes_after_mark = 0;
                self.stats.gc.nodes_before_compact = self.node_count();
                self.stats.gc.nodes_after_compact = self.node_count();
                self.stats.gc.gc_elapsed_ns += started.elapsed().as_nanos();
                return;
            }
        }
        let live_nodes = self.mark_live_nodes();
        self.stats.gc.nodes_before_mark = self.node_count();
        self.stats.gc.nodes_after_mark = live_nodes;
        let reclaimable = self.node_count().saturating_sub(live_nodes);
        let stale_shapes = self.canonical_caches.shapes.len() > live_nodes;
        let ordinary_compaction = self.node_count() >= HASHLIFE_GC_MIN_NODES
            && reclaimable >= HASHLIFE_GC_MIN_RECLAIM
            && reclaimable * 4 >= self.node_count();
        let pressure_compaction = reason == "budget_pressure" && (reclaimable != 0 || stale_shapes);
        let should_compact = ordinary_compaction || pressure_compaction;

        if should_compact && self.can_repack_mandatory_indexes(live_nodes) {
            self.stats.gc.gc_reason = "compacted";
            self.stats.gc.nodes_before_compact = self.node_count();
            self.compact_marked_nodes();
            self.stats.gc.nodes_after_compact = self.node_count();
            self.last_collection = LastCollection::completed(self.node_count(), false);
        } else {
            self.stats.gc.gc_reason = if reason == "root_changed" {
                "root_changed_mark_only"
            } else {
                reason
            };
            self.stats.gc.nodes_before_compact = self.node_count();
            self.stats.gc.nodes_after_compact = self.node_count();
            self.last_collection =
                LastCollection::completed(self.node_count(), reclaimable != 0 || stale_shapes);
            self.filter_caches_to_live_nodes();
            self.clear_packed_transform_state_sliced();
            #[cfg(feature = "resumable-gc")]
            self.publish_reusable_slots();
        }
        if super::memory::wide_allocated_bytes(self.allocated_bytes()) >= release_threshold {
            self.release_optional_cache_storage();
        }
        self.stats.gc.gc_elapsed_ns += started.elapsed().as_nanos();
    }

    fn can_repack_mandatory_indexes(&self, live_nodes: usize) -> bool {
        // A surviving occurrence can only reuse an orbit present before GC.
        // The physical arena and its exact node index still need one row per node.
        let live_shapes = if cfg!(feature = "authoritative-d4") {
            live_nodes.min(self.canonical_caches.shapes.len())
        } else {
            live_nodes
        };
        self.at_gc_safepoint()
            && !self.allocation_failed()
            && self.intern.can_rebuild_without_allocation(live_nodes)
            && self
                .canonical_caches
                .shape_intern
                .can_rebuild_without_allocation(live_shapes)
            && self.canonical_caches.shapes.capacity() >= live_shapes
    }

    pub(in crate::hashlife) fn filter_caches_to_live_nodes(&mut self) {
        let checks = std::cell::Cell::new(0_u128);
        let packed_checks = std::cell::Cell::new(0_u128);
        let node_is_live = |node: NodeId, columns: &NodeColumns| {
            checks.set(checks.get() + 1);
            columns.is_marked(node.index())
        };
        let packed_node_is_live = |node: super::PackedNodeKey, columns: &NodeColumns| {
            packed_checks.set(packed_checks.get() + 1);
            node.level == 0
                || node
                    .children
                    .into_iter()
                    .all(|child| node_is_live(child, columns))
        };
        let columns = &self.node_columns;
        let (receipt, slices) = self.intern.retain_for_gc_observed(|key, node| {
            node_is_live(node, columns) && packed_node_is_live(key, columns)
        });
        self.future_state
            .admission
            .record_probe_receipt(WorkPhase::Reclamation, receipt);
        self.stats.gc.record_cache_slices(slices);
        macro_rules! retain_metered {
            ($table:expr, $predicate:expr) => {{
                let (receipt, slices) = $table.retain_for_gc_observed($predicate);
                self.future_state
                    .admission
                    .record_probe_receipt(WorkPhase::Reclamation, receipt);
                self.stats.gc.record_cache_slices(slices);
            }};
        }
        retain_metered!(self.result_caches.jump, |_, result| packed_node_is_live(
            result.packed,
            columns
        ));
        retain_metered!(self.result_caches.root, |_, result| packed_node_is_live(
            result.packed,
            columns
        ));
        retain_metered!(self.result_caches.overlap, |_, nodes| nodes
            .into_iter()
            .all(|node| node_is_live(node, columns)));
        retain_metered!(self.result_caches.oriented, |key, value| {
            packed_node_is_live(key.packed, columns) && packed_node_is_live(value, columns)
        });
        retain_metered!(
            self.result_caches.materialized_packed,
            |key, node| packed_node_is_live(key, columns) && node_is_live(node, columns)
        );
        retain_metered!(self.result_caches.structural_fast_path, |node, identity| {
            node_is_live(node, columns) && packed_node_is_live(identity.packed, columns)
        });
        retain_metered!(
            self.result_caches.packed_structural_fast_path,
            |key, identity| {
                packed_node_is_live(key, columns) && packed_node_is_live(identity.packed, columns)
            }
        );
        retain_metered!(self.result_caches.shells, |key, shell| node_is_live(
            key.node, columns
        ) && node_is_live(
            shell, columns
        ));
        retain_metered!(self.result_caches.bounds, |node, _| node_is_live(
            node, columns
        ));

        retain_metered!(self.canonical_caches.node, |node, identity| {
            node_is_live(node, columns) && packed_node_is_live(identity.packed, columns)
        });
        retain_metered!(self.canonical_caches.packed, |key, identity| {
            packed_node_is_live(key, columns) && packed_node_is_live(identity.packed, columns)
        });
        retain_metered!(self.canonical_caches.hot_packed, |key, identity| {
            packed_node_is_live(key, columns) && packed_node_is_live(identity.packed, columns)
        });
        retain_metered!(self.canonical_caches.oriented, |key, identity| {
            packed_node_is_live(key.packed, columns)
                && packed_node_is_live(identity.packed, columns)
        });
        retain_metered!(self.canonical_caches.hot_oriented, |key, identity| {
            packed_node_is_live(key.packed, columns)
                && packed_node_is_live(identity.packed, columns)
        });
        retain_metered!(self.canonical_caches.direct_parent, |_, identity| {
            packed_node_is_live(identity.packed, columns)
        });
        retain_metered!(self.canonical_caches.hot_direct_parent, |_, identity| {
            packed_node_is_live(identity.packed, columns)
        });
        // Orientation records never root shapes. Active filtering retains owned
        // capacity; the separate hard-pressure path releases their backing store.
        let slices = clear_reclamation_table(&mut self.canonical_caches.symmetry_refs);
        self.stats.gc.record_cache_slices(slices);
        self.record_reclamation_work(PrimitiveWorkV1 {
            logical_compare: checks.get() + packed_checks.get(),
            word_load_64: checks.get(),
            ..PrimitiveWorkV1::default()
        });
        self.filter_future_results_to_live_nodes();
    }

    fn new_mark_cursor(&self) -> MarkCursor {
        MarkCursor {
            clear_word: 0,
            root: 0,
            next_node: self.node_count(),
            live: 0,
            #[cfg(feature = "resumable-gc")]
            highest_live: 0,
            work: PrimitiveWorkV1 {
                word_store_64: self.node_columns.capacity().div_ceil(64) as u128,
                ..PrimitiveWorkV1::default()
            },
            #[cfg(feature = "resumable-gc")]
            walk: root_walk::RootWalk::default(),
        }
    }

    fn begin_mark_session(&mut self) -> MarkSession<'_> {
        let cursor = self.new_mark_cursor();
        MarkSession {
            engine: self,
            cursor,
            complete: false,
        }
    }

    pub(super) fn mark_live_nodes(&mut self) -> usize {
        #[cfg(feature = "resumable-gc")]
        if let Some(pending) = self.last_collection.pending_mark.take() {
            self.record_reclamation_work(pending.cursor.work);
            if pending.complete
                && self.retained_roots.len() <= 1
                && pending.snapshot == self.mark_snapshot()
            {
                return pending.cursor.live;
            }
        }
        let mut session = self.begin_mark_session();
        loop {
            if let Some(live) = session.poll(GC_SLICE_UNITS) {
                return live;
            }
        }
    }

    #[cfg(feature = "resumable-gc")]
    fn mark_snapshot(&self) -> MarkSnapshot {
        MarkSnapshot {
            epoch: self.arena_epoch,
            nodes: self.node_count(),
            empty_levels: self.empty_by_level.len(),
            slot_revision: self.node_columns.slot_revision(),
            retained_root: self
                .retained_roots
                .first()
                .copied()
                .map(|root| (root, self.node_columns.slot_generation(root))),
        }
    }

    /// Advance marking only at a quiescent boundary. Node records are immutable
    /// between compactions; arena size, epoch and published roots therefore
    /// identify the graph being marked. A changed graph restarts the pass.
    #[cfg(feature = "resumable-gc")]
    pub(super) fn poll_incremental_mark(&mut self) -> Option<usize> {
        if !self.at_gc_safepoint() || self.retained_roots.len() > 1 {
            if let Some(pending) = self.last_collection.pending_mark.take() {
                self.record_reclamation_work(pending.cursor.work);
            }
            return None;
        }
        let snapshot = self.mark_snapshot();
        let mut pending = match self.last_collection.pending_mark.take() {
            Some(pending) if pending.snapshot == snapshot => pending,
            stale => {
                if let Some(stale) = stale {
                    self.record_reclamation_work(stale.cursor.work);
                }
                PendingMark {
                    snapshot,
                    cursor: self.new_mark_cursor(),
                    complete: false,
                }
            }
        };
        if !pending.complete {
            let started = std::time::Instant::now();
            pending.complete = self.mark_live_nodes_slice(&mut pending.cursor, GC_SLICE_UNITS);
            self.stats.gc.record_slice_elapsed(started);
            self.record_reclamation_work(std::mem::take(&mut pending.cursor.work));
        }
        let result = pending.complete.then_some(pending.cursor.live);
        self.last_collection.pending_mark = Some(pending);
        result
    }

    /// Count complete trailing segments with no marked nodes. This is only a
    /// candidate until all weak indexes have been filtered under ownership.
    #[cfg(feature = "resumable-gc")]
    pub(super) fn poll_incremental_dead_tail(&mut self) -> Option<usize> {
        self.poll_incremental_mark()?;
        let pending = self.last_collection.pending_mark.as_ref()?;
        let keep = pending.cursor.highest_live / super::arena::NODE_SEGMENT_LEN + 1;
        let used = self.node_count().div_ceil(super::arena::NODE_SEGMENT_LEN);
        Some(used.saturating_sub(keep))
    }

    fn mark_live_nodes_slice(&mut self, cursor: &mut MarkCursor, budget: usize) -> bool {
        #[cfg(feature = "resumable-gc")]
        if !cursor.walk.fallback {
            return self.root_walk_slice(cursor, budget);
        }
        self.mark_live_nodes_dense_slice(cursor, budget)
    }

    fn mark_live_nodes_dense_slice(&mut self, cursor: &mut MarkCursor, mut budget: usize) -> bool {
        let limit = budget;
        if !self
            .node_columns
            .clear_marks_slice(&mut cursor.clear_word, &mut budget)
        {
            self.record_gc_engine_slice(limit, budget);
            return false;
        }
        let empty_count = self.empty_by_level.len();
        let retained_end = empty_count + self.retained_roots.len();
        let root_count = retained_end + 2;
        while cursor.root < root_count && budget > 0 {
            let root = if cursor.root < empty_count {
                self.empty_by_level[cursor.root]
            } else if cursor.root < retained_end {
                self.retained_roots[cursor.root - empty_count]
            } else if cursor.root == retained_end {
                self.dead_leaf
            } else {
                self.live_leaf
            };
            cursor.work.logical_compare += 1;
            self.node_columns.mark(root);
            cursor.root += 1;
            budget -= 1;
        }
        if cursor.root != root_count {
            self.record_gc_engine_slice(limit, budget);
            return false;
        }
        let node_units = if cfg!(feature = "resumable-gc") { 6 } else { 5 };
        while cursor.next_node > 0 && budget >= node_units {
            cursor.next_node -= 1;
            let index = cursor.next_node;
            budget -= node_units;
            if !self.node_columns.is_marked(index) {
                cursor.work.logical_compare += 1;
                continue;
            }
            cursor.live += 1;
            #[cfg(feature = "resumable-gc")]
            {
                cursor.highest_live = cursor.highest_live.max(index);
                cursor.work.logical_compare += 1;
            }
            cursor.work.logical_compare += 1;
            cursor.work.logical_boolean += 1;
            cursor.work.word_load_64 += 1;
            self.stats.gc.gc_mark_batches += 1;
            let node = NodeId::try_from(index)
                .or_invariant("HashLife arena exceeded u32 capacity during marking");
            if self.node_columns.level(node) == 0 {
                cursor.work.logical_compare += 1;
                continue;
            }
            cursor.work.logical_compare += 1;
            cursor.work.word_load_64 += 4;
            cursor.work.word_store_64 += 4;
            for child in self.node_columns.quadrants(node) {
                debug_assert!(
                    child.precedes(node),
                    "HashLife child must precede parent during GC"
                );
                self.node_columns.mark(child);
            }
        }

        self.record_gc_engine_slice(limit, budget);
        cursor.next_node == 0
    }

    pub(super) fn record_retained_root(&mut self, root: NodeId) {
        if let Some(retained) = self.retained_roots.first_mut() {
            *retained = root;
        } else {
            // One slot is reserved with the engine; root publication cannot grow it.
            self.retained_roots.push(root);
        }
    }

    pub(super) fn compact_marked_nodes(&mut self) {
        assert!(
            self.at_gc_safepoint(),
            "HashLife arena repacking requires an explicit quiescent safepoint"
        );
        let old_len = self.node_columns.len();
        let mut mark_count_cursor = 0;
        let mut live_nodes = 0;
        loop {
            let started = std::time::Instant::now();
            let mut budget = GC_SLICE_UNITS;
            let done = self.node_columns.count_marks_slice(
                &mut mark_count_cursor,
                &mut live_nodes,
                &mut budget,
            );
            self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
            std::thread::yield_now();
        }
        assert!(
            self.can_repack_mandatory_indexes(live_nodes),
            "mandatory HashLife indexes must be prevalidated before arena repacking"
        );
        // Future results contain weak arena IDs. Discard the registry and all
        // dependent caches before any ID is rewritten.
        self.prepare_future_for_shape_rebuild();
        let mut clear_cursor = 0;
        loop {
            let started = std::time::Instant::now();
            let mut budget = GC_SLICE_UNITS;
            let done = self
                .node_columns
                .clear_remap_slice(&mut clear_cursor, &mut budget);
            self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
            std::thread::yield_now();
        }
        let mut cursor = RepackCursor {
            next_node: 0,
            live: 0,
            old_len,
            work: PrimitiveWorkV1::default(),
        };
        loop {
            let started = std::time::Instant::now();
            let done = self.repack_nodes_slice(&mut cursor, GC_SLICE_UNITS);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
            std::thread::yield_now();
        }
        let live = cursor.live;
        let mut work = cursor.work;
        self.node_columns.set_len_after_compaction(live);
        self.arena_epoch = self
            .arena_epoch
            .checked_add(1)
            .or_invariant("HashLife arena epoch overflow");
        self.rebuild_canonical_shapes_sliced();
        let mut table_clear_cursor = 0;
        loop {
            let started = std::time::Instant::now();
            let mut budget = GC_SLICE_UNITS;
            let done = self
                .intern
                .clear_slice(&mut table_clear_cursor, &mut budget);
            self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
            std::thread::yield_now();
        }
        let mut intern_cursor = InternCursor {
            next_node: 0,
            pending: None,
            work: PrimitiveWorkV1::default(),
        };
        loop {
            let started = std::time::Instant::now();
            let done = self.rebuild_intern_slice(&mut intern_cursor, GC_SLICE_UNITS);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
            std::thread::yield_now();
        }
        work.logical_compare += intern_cursor.work.logical_compare;
        work.word_load_64 += intern_cursor.work.word_load_64;
        remap_root_list(
            &self.node_columns,
            &mut self.retained_roots,
            &mut self.stats.gc,
        );
        remap_root_list(
            &self.node_columns,
            &mut self.empty_by_level,
            &mut self.stats.gc,
        );
        self.dead_leaf = self
            .node_columns
            .remap(self.dead_leaf)
            .or_invariant("dead leaf must survive compaction");
        self.live_leaf = self
            .node_columns
            .remap(self.live_leaf)
            .or_invariant("live leaf must survive compaction");

        work.logical_boolean += old_len.saturating_sub(live) as u128;
        loop {
            let started = std::time::Instant::now();
            let mut budget = GC_SLICE_UNITS;
            let done = self.node_columns.release_tail_segments_slice(&mut budget);
            self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
            std::thread::yield_now();
        }
        let mut mark_cursor = 0;
        loop {
            let started = std::time::Instant::now();
            let mut budget = GC_SLICE_UNITS;
            let done = self
                .node_columns
                .clear_marks_slice(&mut mark_cursor, &mut budget);
            self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
            std::thread::yield_now();
        }
        let mut remap_cursor = 0;
        loop {
            let started = std::time::Instant::now();
            let mut budget = GC_SLICE_UNITS;
            let done = self
                .node_columns
                .clear_remap_slice(&mut remap_cursor, &mut budget);
            self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
            self.stats.gc.record_slice_elapsed(started);
            if done {
                break;
            }
            std::thread::yield_now();
        }

        self.discard_epoch_bound_state();
        self.record_reclamation_work(work);
    }

    fn repack_nodes_slice(&mut self, cursor: &mut RepackCursor, mut budget: usize) -> bool {
        let limit = budget;
        while cursor.next_node < cursor.old_len && budget >= 32 {
            let current_idx = cursor.next_node;
            cursor.next_node += 1;
            budget -= 32;
            if current_idx.is_multiple_of(8) {
                self.stats.gc.gc_remap_batches += 1;
            }
            if !self.node_columns.is_marked(current_idx) {
                cursor.work.logical_compare += 1;
                continue;
            }
            cursor.work.logical_compare += 1;
            cursor.work.word_load_64 += 11;
            cursor.work.word_store_64 += 11;
            cursor.work.copy_word += 11;
            let remapped_node = NodeId::try_from(cursor.live)
                .or_invariant("HashLife compacted arena exceeded u32 capacity");
            self.node_columns.set_remap(current_idx, remapped_node);
            self.node_columns.copy_node(current_idx, cursor.live);
            if self.node_columns.level(remapped_node) == 0 {
                cursor.work.logical_compare += 1;
                let population = self.node_columns.population_stat(remapped_node);
                self.node_columns.set_fingerprint(
                    remapped_node,
                    crate::hashing::hash_leaf_population(population.lo),
                );
            } else {
                cursor.work.logical_compare += 1;
                cursor.work.word_load_64 += 4;
                cursor.work.word_store_64 += 4;
                let remapped_children = self.node_columns.quadrants(remapped_node).map(|child| {
                    self.node_columns
                        .remap(child)
                        .or_invariant("live child must have a compaction remap")
                });
                self.node_columns
                    .set_quadrants(remapped_node, remapped_children);
                debug_assert!(
                    self.node_columns
                        .quadrants(remapped_node)
                        .into_iter()
                        .all(|child| child.precedes(remapped_node)),
                    "stable arena packing must preserve child-before-parent topology"
                );
                self.node_columns.set_fingerprint(
                    remapped_node,
                    crate::hashing::hash_u64_words_with_level(
                        self.node_columns.level(remapped_node),
                        self.node_columns.quadrants(remapped_node).map(u64::from),
                    ),
                );
            }
            cursor.live += 1;
        }
        self.record_gc_engine_slice(limit, budget);
        cursor.next_node == cursor.old_len
    }

    fn rebuild_intern_slice(&mut self, cursor: &mut InternCursor, mut budget: usize) -> bool {
        let limit = budget;
        while budget >= 16 && cursor.next_node < self.node_count() {
            if cursor.pending.is_none() {
                if budget < 17 {
                    break;
                }
                budget -= 1;
                cursor.work.logical_compare += 1;
                cursor.work.word_load_64 += 5;
                let node_id = NodeId::try_from(cursor.next_node)
                    .or_invariant("HashLife rebuilt arena exceeded u32 capacity");
                let key = if self.node_columns.level(node_id) == 0 {
                    HashLifeEngine::packed_leaf_key(self.node_columns.population(node_id) == 1)
                } else {
                    self.node_columns.packed_key(node_id)
                };
                cursor.pending = Some(
                    self.intern
                        .begin_insert_slice(key, self.node_columns.fingerprint(node_id), node_id)
                        .or_invariant("prevalidated intern table has storage"),
                );
            }
            let pending = cursor
                .pending
                .as_mut()
                .or_invariant("intern insertion cursor");
            let result = self
                .intern
                .insert_slice(pending, &mut budget)
                .or_invariant("prevalidated intern table has capacity");
            if result.is_some() {
                self.future_state
                    .admission
                    .record_probe_receipt(WorkPhase::Reclamation, pending.take_receipt());
                cursor.pending = None;
                cursor.next_node += 1;
            }
        }
        self.record_gc_engine_slice(limit, budget);
        cursor.next_node == self.node_count()
    }

    /// No cache containing an arena-local node reference may survive an epoch change.
    /// Mandatory structural indexes are rebuilt above from compacted node semantics;
    /// all acceleration state is complete-or-discarded.
    fn discard_epoch_bound_state(&mut self) {
        let slices = self
            .result_caches
            .apply_lifecycle(CacheStorageLifecycle::Reclaim);
        self.stats.gc.record_cache_slices(slices);
        let slices = self
            .canonical_caches
            .apply_lifecycle(CacheStorageLifecycle::Reclaim, false);
        self.stats.gc.record_cache_slices(slices);
        self.embed_layout_cache = std::collections::HashMap::new();
        self.clear_packed_transform_state_sliced();
    }
}

fn remap_root_list(
    columns: &NodeColumns,
    roots: &mut Vec<NodeId>,
    stats: &mut super::stats::GcStats,
) {
    let mut read = 0_usize;
    let mut written = 0_usize;
    while read < roots.len() {
        let started = std::time::Instant::now();
        let end = read.saturating_add(GC_SLICE_UNITS).min(roots.len());
        let units = end - read;
        while read < end {
            if let Some(root) = columns.remap(roots[read]) {
                roots[written] = root;
                written += 1;
            }
            read += 1;
        }
        stats.gc_engine_slice_count += 1;
        stats.gc_engine_slice_max_units = stats.gc_engine_slice_max_units.max(units);
        stats.record_slice_elapsed(started);
        if read < roots.len() {
            std::thread::yield_now();
        }
    }
    roots.truncate(written);
}

fn node_is_live(node: NodeId, columns: &NodeColumns) -> bool {
    columns.is_marked(node.index())
}

pub(super) fn packed_node_is_live_for_cache(
    node: super::PackedNodeKey,
    columns: &NodeColumns,
) -> bool {
    node.level == 0
        || node
            .children
            .into_iter()
            .all(|child| node_is_live(child, columns))
}

#[cfg(test)]
mod tests;
