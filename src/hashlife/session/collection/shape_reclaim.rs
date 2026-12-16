//! Exclusive, allocation-free filtering and publication of dead shape rows.
#[cfg(test)]
use super::BitGrid;
#[cfg(all(test, feature = "pressure-dense-active"))]
use super::HashLifeLimits;
use super::HashLifeSession;
#[cfg(any(test, feature = "compact-node-index"))]
use super::NodeId;
#[cfg(feature = "compact-node-index")]
use super::{HashLifeEngine, RequiredExt};
use crate::hashlife::gc::{GC_SLICE_UNITS, packed_node_is_live_for_cache};
use crate::hashlife::work::WorkPhase;
use crate::probe_table::{ProbeRetainCursor, ProbeWorkReceipt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashLifeShapeReclaimPoll {
    Pending,
    Complete { free_rows: usize },
    Unavailable,
}

/// Owns exclusive access until the filtered index and free chain are safe.
pub struct HashLifeShapeReclamation<'a> {
    session: &'a mut HashLifeSession,
    state: ShapeReclaimCursor,
}

#[derive(Debug)]
pub(in crate::hashlife::session) struct ShapeReclaimCursor {
    cursor: ProbeRetainCursor,
    row: usize,
    shard_cursor: usize,
    result_cursor: u8,
    head: Option<super::super::super::CanonicalNodeRef>,
    count: usize,
    next_epoch: u64,
    phase: u8,
    invalid: bool,
}

pub(super) fn begin(session: &mut HashLifeSession) -> Option<HashLifeShapeReclamation<'_>> {
    let state = begin_state(session)?;
    Some(HashLifeShapeReclamation { session, state })
}

pub(super) fn begin_state(session: &HashLifeSession) -> Option<ShapeReclaimCursor> {
    if !session.engine.at_gc_safepoint()
        || session.engine.retained_roots.len() > 1
        || session.engine.retained_roots.first().copied() != session.current_root
        || !session.engine.completed_shape_mark()
    {
        return None;
    }
    let next_epoch = session.engine.canonical_caches.shape_epoch.checked_add(1)?;
    Some(ShapeReclaimCursor {
        cursor: ProbeRetainCursor::default(),
        row: 0,
        shard_cursor: 0,
        result_cursor: 0,
        head: None,
        count: 0,
        next_epoch,
        phase: 0,
        invalid: false,
    })
}

impl HashLifeShapeReclamation<'_> {
    /// Perform one bounded slice. Allocator and OS latency are not work units.
    pub fn poll(&mut self) -> HashLifeShapeReclaimPoll {
        self.state.poll(self.session)
    }
}

impl ShapeReclaimCursor {
    pub(super) fn poll(&mut self, session: &mut HashLifeSession) -> HashLifeShapeReclaimPoll {
        let engine = &mut session.engine;
        if engine
            .last_collection
            .pending_shape_mark
            .as_ref()
            .is_some_and(|mark| !mark.pool_is_current(&engine.node_columns))
        {
            return HashLifeShapeReclaimPoll::Unavailable;
        }
        let started = std::time::Instant::now();
        let changes_allocation = matches!(self.phase, 0 | 4 | 7);
        let mut budget = GC_SLICE_UNITS;
        match self.phase {
            0 => {
                engine.begin_owned_optional_release();
                budget = 0; // Reserve the full fixed cache-release allowance.
                self.phase = 7;
            }
            7 => {
                let page_limit = budget.min(super::tail::OPTIONAL_PAGE_RELEASE_UNITS);
                let mut page_budget = page_limit;
                if engine.release_optional_pages_slice(
                    &mut page_budget,
                    &mut self.result_cursor,
                    &mut self.shard_cursor,
                ) {
                    self.phase = 1;
                }
                budget -= page_limit - page_budget;
            }
            1 => {
                // A dead physical node can otherwise be resurrected through
                // the mandatory node index after its shape row is reclaimed.
                let columns = &engine.node_columns;
                let mut receipt = ProbeWorkReceipt::default();
                #[cfg(not(feature = "compact-node-index"))]
                let done = engine.intern.retain_for_gc_bounded(
                    &mut self.cursor,
                    &mut budget,
                    &mut receipt,
                    |key, node| {
                        columns.is_marked(node.index())
                            && packed_node_is_live_for_cache(key, columns)
                    },
                );
                #[cfg(feature = "compact-node-index")]
                let done = engine.intern.retain_for_gc_bounded(
                    &mut self.cursor,
                    &mut budget,
                    &mut receipt,
                    |raw| {
                        let node = NodeId::try_from(raw as usize).or_invariant("node handle");
                        if node.index() >= columns.len() || !columns.is_marked(node.index()) {
                            return false;
                        }
                        let key = if columns.level(node) == 0 {
                            HashLifeEngine::packed_leaf_key(columns.population(node) == 1)
                        } else {
                            columns.packed_key(node)
                        };
                        packed_node_is_live_for_cache(key, columns)
                    },
                );
                #[cfg(feature = "future-memory-audit")]
                {
                    let cleared = self.cursor.take_reclaimed_tombstones();
                    engine.stats.gc.continuation_events[0] =
                        engine.stats.gc.continuation_events[0].saturating_add(cleared);
                }
                engine
                    .future_state
                    .admission
                    .record_probe_receipt(WorkPhase::Reclamation, receipt);
                if done {
                    self.cursor = ProbeRetainCursor::default();
                    self.phase = 2;
                }
            }
            2 => {
                let Some(mark) = engine.last_collection.pending_shape_mark.as_ref() else {
                    return HashLifeShapeReclaimPoll::Unavailable;
                };
                let shapes = &engine.canonical_caches.shapes;
                let mut receipt = ProbeWorkReceipt::default();
                #[cfg(not(feature = "compact-shape-index"))]
                let done = engine.canonical_caches.shape_intern.retain_for_gc_bounded(
                    &mut self.cursor,
                    &mut budget,
                    &mut receipt,
                    |key, value| {
                        let Some(meta) = shapes.get(value.index()) else {
                            self.invalid = true;
                            return true;
                        };
                        if mark.contains(&engine.node_columns, value.index()) {
                            if key != meta.key {
                                self.invalid = true;
                            }
                            true
                        } else {
                            false
                        }
                    },
                );
                #[cfg(feature = "compact-shape-index")]
                let done = engine.canonical_caches.shape_intern.retain_for_gc_bounded(
                    &mut self.cursor,
                    &mut budget,
                    &mut receipt,
                    |raw| {
                        let id = super::super::super::CanonicalNodeRef::from_raw(raw);
                        if shapes.get(id.index()).is_none() {
                            self.invalid = true;
                            true
                        } else {
                            mark.contains(&engine.node_columns, id.index())
                        }
                    },
                );
                #[cfg(feature = "future-memory-audit")]
                {
                    let cleared = self.cursor.take_reclaimed_tombstones();
                    engine.stats.gc.continuation_events[1] =
                        engine.stats.gc.continuation_events[1].saturating_add(cleared);
                }
                engine
                    .future_state
                    .admission
                    .record_probe_receipt(WorkPhase::Reclamation, receipt);
                if done {
                    if self.invalid {
                        self.phase = 5;
                    } else {
                        // Withdraw an older published chain before its dead rows
                        // can be rewritten; cancellation may leave them unused.
                        engine.canonical_caches.free_shape_head = None;
                        engine.canonical_caches.free_shape_count = 0;
                        self.phase = 3;
                    }
                }
            }
            3 => {
                let Some(mark) = engine.last_collection.pending_shape_mark.as_ref() else {
                    return HashLifeShapeReclaimPoll::Unavailable;
                };
                while self.row < engine.canonical_caches.shapes.len() && budget > 0 {
                    let row = self.row;
                    self.row += 1;
                    budget -= 1;
                    if !mark.contains(&engine.node_columns, row) {
                        let Ok(id) = super::super::super::CanonicalNodeRef::try_from(row) else {
                            self.phase = 5;
                            break;
                        };
                        engine.canonical_caches.shapes[row].key.children[0] = self
                            .head
                            .unwrap_or(super::super::super::CanonicalNodeRef::DEAD);
                        self.head = Some(id);
                        self.count += 1;
                    }
                }
                if self.row == engine.canonical_caches.shapes.len() && self.phase == 3 {
                    self.phase = 4;
                }
            }
            4 => {
                engine.canonical_caches.shape_epoch = self.next_epoch;
                engine.canonical_caches.free_shape_head = self.head;
                engine.canonical_caches.free_shape_count = self.count;
                #[cfg(feature = "future-memory-audit")]
                {
                    engine.stats.gc.continuation_events[3] = engine.stats.gc.continuation_events[3]
                        .saturating_add(u64::try_from(self.count).unwrap_or(u64::MAX));
                }
                engine.release_future_state();
                // Rebinding the empty future registry clears its fixed ticket
                // arrays, so reserve the same bound as the initial release.
                budget = 0;
                self.phase = 6;
            }
            5 => return HashLifeShapeReclaimPoll::Unavailable,
            _ => {
                return HashLifeShapeReclaimPoll::Complete {
                    free_rows: self.count,
                };
            }
        }
        engine.record_gc_engine_slice(GC_SLICE_UNITS, budget);
        engine.stats.gc.record_slice_elapsed(started);
        if changes_allocation {
            engine.sample_allocation_lifetime();
            session
                .memory_budget
                .sync_retained(session.allocated_bytes());
        }
        if self.phase == 5 {
            HashLifeShapeReclaimPoll::Unavailable
        } else if self.phase == 6 {
            HashLifeShapeReclaimPoll::Complete {
                free_rows: self.count,
            }
        } else {
            HashLifeShapeReclaimPoll::Pending
        }
    }
}

impl Drop for HashLifeShapeReclamation<'_> {
    fn drop(&mut self) {
        clear_mark(self.session);
    }
}

pub(super) fn clear_mark(session: &mut HashLifeSession) {
    session.engine.retire_shape_mark();
    session
        .memory_budget
        .sync_retained(session.allocated_bytes());
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "pressure-dense-active")]
    use super::HashLifeLimits;
    use super::{
        super::HashLifeShapeMarkPoll, BitGrid, GC_SLICE_UNITS, HashLifeSession,
        HashLifeShapeReclaimPoll, NodeId, ShapeReclaimCursor, begin,
    };
    use crate::RequiredExt;
    use crate::generators::random_soup;

    #[cfg(feature = "pressure-dense-active")]
    #[test]
    fn shape_owned_page_release_yields_and_recovers_after_cancel() {
        let (mut session, grid) = fixture();
        session
            .engine
            .active_jump_results
            .try_reserve_for_metered(0, 130 * 4096)
            .0
            .or_invariant("active pages");
        let cap = session.allocated_bytes();
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: cap,
            hard_memory_bytes: cap,
        });
        let partial;
        {
            let mut guard = begin(&mut session).or_invariant("shape mark admitted");
            assert_eq!(guard.poll(), HashLifeShapeReclaimPoll::Pending);
            assert_eq!(guard.state.phase, 7);
            let mut owner_polls = 0;
            while guard.state.shard_cursor == 0 {
                assert_eq!(guard.poll(), HashLifeShapeReclaimPoll::Pending);
                owner_polls += 1;
                assert!(owner_polls < 128);
            }
            assert_eq!(guard.state.shard_cursor, 1);
            assert_eq!(guard.poll(), HashLifeShapeReclaimPoll::Pending);
            assert_eq!(guard.state.shard_cursor, 64);
            let before = guard.session.engine.active_jump_results.allocated_bytes();
            assert_eq!(guard.poll(), HashLifeShapeReclaimPoll::Pending);
            assert_eq!(guard.state.phase, 7, "more than one batch must remain");
            partial = guard.session.engine.active_jump_results.allocated_bytes();
            assert!(partial < before && partial > 0);
        }
        assert_eq!(session.sample_grid().or_invariant("cancelled root"), grid);
        // Save the cancelled session with only the room freed by its first batch.
        let mut snapshot = Vec::new();
        assert!(
            session
                .write_binary_snapshot(&mut snapshot)
                .or_invariant("snapshot")
        );
        let mut restored = HashLifeSession::new();
        restored
            .load_binary_snapshot_reader(snapshot.as_slice())
            .or_invariant("snapshot reload");
        assert_eq!(restored.sample_grid().or_invariant("saved root"), grid);
        let mut marks = 0;
        while session.poll_gc_mark().is_none() {
            marks += 1;
            assert!(marks < 100_000);
        }
        let mut shape_polls = 0;
        loop {
            shape_polls += 1;
            assert!(shape_polls < 100_000);
            match session.poll_gc_shape_mark() {
                HashLifeShapeMarkPoll::Pending => {}
                HashLifeShapeMarkPoll::Complete { .. } => break,
                HashLifeShapeMarkPoll::Unavailable => {
                    crate::invariant_failure!("restarted shape mark")
                }
            }
        }
        {
            let mut guard = begin(&mut session).or_invariant("retry admitted");
            let mut polls = 0;
            loop {
                polls += 1;
                assert!(polls < 100_000);
                match guard.poll() {
                    HashLifeShapeReclaimPoll::Pending => {}
                    HashLifeShapeReclaimPoll::Complete { .. } => break,
                    HashLifeShapeReclaimPoll::Unavailable => {
                        crate::invariant_failure!("retry reclaim")
                    }
                }
            }
            assert!(polls > 1);
        }
        assert!(session.engine.active_jump_results.allocated_bytes() < partial);
        assert!(session.allocated_bytes() <= cap);
        assert_eq!(session.sample_grid().or_invariant("reclaimed root"), grid);
        session.advance_root(1).or_invariant("same-cap advance");
        assert_eq!(
            session.sample_grid().or_invariant("advanced root"),
            crate::life::step_grid(&grid)
        );
        assert!(session.allocated_bytes() <= cap);
    }

    fn fixture() -> (HashLifeSession, BitGrid) {
        let mut session = HashLifeSession::new();
        let mut grid = random_soup(96, 96, 37, 0x2398_1827);
        session.try_load_grid(&grid).or_invariant("first root");
        grid.set(47, 47, !grid.get(47, 47));
        session.try_load_grid(&grid).or_invariant("second root");
        while session.poll_gc_mark().is_none() {}
        loop {
            match session.poll_gc_shape_mark() {
                HashLifeShapeMarkPoll::Pending => {}
                HashLifeShapeMarkPoll::Complete { .. } => break,
                HashLifeShapeMarkPoll::Unavailable => crate::invariant_failure!("mark admitted"),
            }
        }
        (session, grid)
    }

    fn live_index(
        session: &HashLifeSession,
    ) -> Vec<(
        super::super::super::super::CanonicalStructKey,
        super::super::super::super::CanonicalNodeRef,
    )> {
        let mark = session
            .engine
            .last_collection
            .pending_shape_mark
            .as_ref()
            .or_invariant("mark");
        session
            .engine
            .canonical_caches
            .shapes
            .iter()
            .enumerate()
            .filter(|(index, _)| mark.contains(&session.engine.node_columns, *index))
            .map(|(index, meta)| {
                (
                    meta.key,
                    super::super::super::super::CanonicalNodeRef::try_from(index)
                        .or_invariant("shape id"),
                )
            })
            .collect()
    }

    #[test]
    fn shape_filter_publishes_only_dead_rows_and_preserves_live_index() {
        println!(
            "shape_cursor_inline_bytes={}",
            std::mem::size_of::<Option<ShapeReclaimCursor>>()
        );
        println!(
            "session_inline_bytes={}",
            std::mem::size_of::<HashLifeSession>()
        );
        let (mut session, grid) = fixture();
        let expected = live_index(&session);
        let total = session.engine.canonical_caches.shapes.len();
        let epoch = session.engine.canonical_caches.shape_epoch;
        let mut guard = begin(&mut session).or_invariant("guard admitted");
        let count = loop {
            match guard.poll() {
                HashLifeShapeReclaimPoll::Pending => {}
                HashLifeShapeReclaimPoll::Complete { free_rows } => break free_rows,
                HashLifeShapeReclaimPoll::Unavailable => crate::invariant_failure!("valid index"),
            }
        };
        drop(guard);
        assert!(count > 0);
        assert_eq!(count, total - expected.len());
        assert_eq!(session.engine.canonical_caches.shape_epoch, epoch + 1);
        assert_eq!(session.engine.canonical_caches.free_shape_count, count);
        #[cfg(feature = "future-memory-audit")]
        assert_eq!(session.engine.stats.gc.continuation_events[3], count as u64);
        let live: std::collections::HashSet<_> =
            expected.iter().map(|(_, id)| id.index()).collect();
        let mut seen = std::collections::HashSet::new();
        let mut cursor = session.engine.canonical_caches.free_shape_head;
        while let Some(id) = cursor {
            assert!(!live.contains(&id.index()));
            assert!(seen.insert(id.index()), "free chain has a cycle");
            let next = session.engine.canonical_caches.shapes[id.index()]
                .key
                .children[0];
            cursor = (next != super::super::super::super::CanonicalNodeRef::DEAD).then_some(next);
        }
        assert_eq!(seen.len(), count);
        for (key, id) in expected {
            assert_eq!(session.engine.find_canonical_shape(&key), Some(id));
        }
        assert_eq!(session.sample_grid().or_invariant("same cells"), grid);
        assert!(session.engine.stats.gc.gc_engine_slice_max_units <= GC_SLICE_UNITS);
    }

    #[test]
    fn cancellation_in_each_destructive_phase_preserves_live_index() {
        for stop in [7, 1, 2, 3, 4] {
            let (mut session, grid) = fixture();
            let expected = live_index(&session);
            let epoch = session.engine.canonical_caches.shape_epoch;
            let mut guard = begin(&mut session).or_invariant("guard admitted");
            while guard.state.phase != stop {
                assert_eq!(guard.poll(), HashLifeShapeReclaimPoll::Pending);
            }
            if stop == 1 || stop == 2 || stop == 3 {
                assert_eq!(guard.poll(), HashLifeShapeReclaimPoll::Pending);
            }
            drop(guard);
            assert_eq!(session.engine.canonical_caches.shape_epoch, epoch);
            for (key, id) in expected {
                assert_eq!(session.engine.find_canonical_shape(&key), Some(id));
            }
            assert_eq!(session.sample_grid().or_invariant("same cells"), grid);
            assert!(session.engine.canonical_caches.free_shape_head.is_none());
        }
    }

    #[test]
    fn dead_physical_index_entries_cannot_resurrect_overwritten_shapes() {
        let (mut session, grid) = fixture();
        let engine = &session.engine;
        let key = (2..engine.node_count())
            .find_map(|index| {
                let node = NodeId::try_from(index).ok()?;
                if engine.node_columns.is_marked(index) || engine.node_columns.level(node) == 0 {
                    return None;
                }
                let key = engine.node_columns.packed_key(node);
                (key.children
                    .iter()
                    .all(|child| engine.node_columns.is_marked(child.index()))
                    && engine.find_node(&key) == Some(node))
                .then_some(key)
            })
            .or_invariant("orphan with live children");
        {
            let mut guard = begin(&mut session).or_invariant("guard admitted");
            loop {
                match guard.poll() {
                    HashLifeShapeReclaimPoll::Pending => {}
                    HashLifeShapeReclaimPoll::Complete { .. } => break,
                    HashLifeShapeReclaimPoll::Unavailable => {
                        crate::invariant_failure!("valid index")
                    }
                }
            }
        }
        assert_eq!(session.engine.find_node(&key), None);
        let [nw, ne, sw, se] = key.children;
        let node = session.engine.join(nw, ne, sw, se);
        assert!(!session.engine.allocation_failed());
        assert_eq!(session.engine.node_columns.packed_key(node), key);
        assert_eq!(session.sample_grid().or_invariant("same cells"), grid);
    }

    #[test]
    fn cancelled_second_pass_withdraws_the_previously_published_chain() {
        let (mut session, grid) = fixture();
        {
            let mut guard = begin(&mut session).or_invariant("first guard");
            while guard.poll() == HashLifeShapeReclaimPoll::Pending {}
        }
        assert!(session.engine.canonical_caches.free_shape_head.is_some());
        while session.poll_gc_mark().is_none() {}
        while session.poll_gc_shape_mark() == HashLifeShapeMarkPoll::Pending {}
        let expected = live_index(&session);
        {
            let mut guard = begin(&mut session).or_invariant("second guard");
            while guard.state.phase != 3 {
                assert_eq!(guard.poll(), HashLifeShapeReclaimPoll::Pending);
            }
            assert!(
                guard
                    .session
                    .engine
                    .canonical_caches
                    .free_shape_head
                    .is_none()
            );
            assert_eq!(guard.poll(), HashLifeShapeReclaimPoll::Pending);
        }
        assert!(session.engine.canonical_caches.free_shape_head.is_none());
        assert_eq!(session.engine.canonical_caches.free_shape_count, 0);
        for (key, id) in expected {
            assert_eq!(session.engine.find_canonical_shape(&key), Some(id));
        }
        assert_eq!(session.sample_grid().or_invariant("same cells"), grid);
    }

    #[test]
    fn novel_shape_reuses_a_published_row_at_the_exact_id_and_memory_limit() {
        let (mut session, grid) = fixture();
        let live = live_index(&session);
        {
            let mut guard = begin(&mut session).or_invariant("guard admitted");
            loop {
                match guard.poll() {
                    HashLifeShapeReclaimPoll::Pending => {}
                    HashLifeShapeReclaimPoll::Complete { .. } => break,
                    HashLifeShapeReclaimPoll::Unavailable => {
                        crate::invariant_failure!("valid index")
                    }
                }
            }
        }
        let children: Vec<_> = live
            .iter()
            .filter(|(key, _)| key.level == 2)
            .map(|(_, id)| *id)
            .take(32)
            .collect();
        assert!(children.len() >= 4);
        let engine = &mut session.engine;
        let old_len = engine.canonical_caches.shapes.len();
        let old_free = engine.canonical_caches.free_shape_count;
        let old_reuses = engine.canonical_caches.shape_reuse_revision;
        let bytes = engine.allocated_bytes();
        engine.id_capacity.canonical_count = old_len;
        engine.allocation_hard_limit = bytes as u128;
        let mut reused = None;
        for i in 0..children.len() {
            for j in 0..children.len() {
                let key = engine.canonical_parent_key(
                    3,
                    [
                        children[i],
                        children[j],
                        children[(i + j) % children.len()],
                        children[(i * 7 + j * 11) % children.len()],
                    ],
                );
                let id = engine.intern_canonical_shape(key);
                assert!(!engine.allocation_failed());
                if engine.canonical_caches.free_shape_count < old_free {
                    assert_eq!(engine.oriented_shape_key(id), key);
                    reused = Some(id);
                    break;
                }
            }
            if reused.is_some() {
                break;
            }
        }
        assert!(reused.is_some());
        assert_eq!(engine.canonical_caches.shapes.len(), old_len);
        assert_eq!(engine.canonical_caches.free_shape_count, old_free - 1);
        assert_eq!(engine.canonical_caches.shape_reuse_revision, old_reuses + 1);
        assert!(engine.allocated_bytes() <= bytes);
        let head = engine.canonical_caches.free_shape_head;
        let remaining = engine.canonical_caches.free_shape_count;
        let mut novel = None;
        for i in 0..children.len() {
            let key = engine
                .canonical_parent_key(3, [children[i], children[0], children[1], children[2]]);
            if engine.lookup_owned_shape(key).is_none() {
                novel = Some(key);
                break;
            }
        }
        let key = novel.or_invariant("second novel key");
        engine.reject_allocation(1);
        let _ = engine.intern_canonical_shape(key);
        assert!(engine.allocation_failed());
        assert_eq!(engine.canonical_caches.free_shape_head, head);
        assert_eq!(engine.canonical_caches.free_shape_count, remaining);
        engine.allocation_failure = None;
        assert_eq!(session.sample_grid().or_invariant("same cells"), grid);
    }
}
