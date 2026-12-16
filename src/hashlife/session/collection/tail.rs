#[cfg(test)]
use super::BitGrid;
use super::HashLifeSession;
#[cfg(any(test, feature = "compact-node-index"))]
use super::NodeId;
#[cfg(feature = "compact-node-index")]
use super::{HashLifeEngine, RequiredExt};
use crate::hashlife::gc::{GC_SLICE_UNITS, packed_node_is_live_for_cache};
use crate::hashlife::work::WorkPhase;
use crate::probe_table::{ProbeRetainCursor, ProbeWorkReceipt};

// Page deallocation is much more expensive per unit than scanning a node.
// Return to the owner after at most this many page releases.
pub(super) const OPTIONAL_PAGE_RELEASE_UNITS: usize = 64;

/// Exclusive nonmoving tail reclamation. Dropping before publication cancels
/// the remaining work; after publication it may leave unused segments reserved.
pub struct HashLifeTailReclamation<'a> {
    session: &'a mut HashLifeSession,
    state: TailCursor,
}

/// An owned session and its nonmoving tail cursor. The session cannot be
/// accessed while the continuation is retained by the caller.
pub struct HashLifeOwnedTailReclamation {
    session: HashLifeSession,
    state: Option<TailCursor>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashLifeTailPoll {
    Pending,
    Complete,
    Unavailable,
}

#[derive(Clone, Copy)]
struct TailCursor {
    cutoff: Option<usize>,
    cursor: ProbeRetainCursor,
    slot_cursor: usize,
    shard_cursor: usize,
    result_cursor: u8,
    phase: u8,
    released_bytes: usize,
}

pub(super) fn begin(session: &mut HashLifeSession) -> Option<HashLifeTailReclamation<'_>> {
    if session.engine.retained_roots.first().copied() != session.current_root
        || session.engine.arena_epoch.checked_add(1).is_none()
    {
        return None;
    }
    let cutoff = session.engine.completed_dead_tail_cutoff()?;
    Some(HashLifeTailReclamation {
        session,
        state: TailCursor {
            cutoff: Some(cutoff),
            cursor: ProbeRetainCursor::default(),
            slot_cursor: 0,
            shard_cursor: 0,
            result_cursor: 0,
            phase: 0,
            released_bytes: 0,
        },
    })
}

pub(super) fn begin_owned(mut session: HashLifeSession) -> HashLifeOwnedTailReclamation {
    let state = begin(&mut session).map(|guard| guard.state);
    HashLifeOwnedTailReclamation { session, state }
}

/// Start a nonmoving scattered-slot publication after a complete, current mark.
/// The owned session prevents reads and mutation until every weak index is safe.
pub(super) fn begin_scattered_owned(session: HashLifeSession) -> HashLifeOwnedTailReclamation {
    let admitted = session.engine.retained_roots.first().copied() == session.current_root
        && session.engine.arena_epoch.checked_add(1).is_some()
        && session.engine.completed_scattered_dead_slots().is_some();
    let state = admitted.then(|| TailCursor {
        cutoff: None,
        cursor: ProbeRetainCursor::default(),
        slot_cursor: 0,
        shard_cursor: 0,
        result_cursor: 0,
        phase: 0,
        released_bytes: 0,
    });
    HashLifeOwnedTailReclamation { session, state }
}

impl HashLifeOwnedTailReclamation {
    #[cfg(any(
        all(test, feature = "reserved-gc-step"),
        feature = "future-memory-audit"
    ))]
    pub(super) fn committed_generation(&self) -> u64 {
        self.session.current_generation
    }

    /// Advance at most one reclamation slice without borrowing the session
    /// across calls. The continuation retains exclusive ownership.
    pub fn poll(&mut self) -> HashLifeTailPoll {
        let Some(state) = self.state.as_mut() else {
            return HashLifeTailPoll::Unavailable;
        };
        let done = state.poll(&mut self.session);
        if done {
            HashLifeTailPoll::Complete
        } else {
            HashLifeTailPoll::Pending
        }
    }

    pub fn released_bytes(&self) -> usize {
        self.state.map_or(0, |state| state.released_bytes)
    }

    /// Return the session, cancelling any unfinished work.
    pub fn into_session(self) -> HashLifeSession {
        self.session
    }
}

impl HashLifeTailReclamation<'_> {
    /// Perform one bounded slice and report completion. Allocator and operating
    /// system latency are measured but are outside the work-unit bound.
    pub fn poll(&mut self) -> bool {
        self.state.poll(self.session)
    }

    /// Arena backing bytes physically released by this guard.
    pub fn released_bytes(&self) -> usize {
        self.state.released_bytes
    }
}

impl TailCursor {
    fn poll(&mut self, session: &mut HashLifeSession) -> bool {
        let started = std::time::Instant::now();
        let changes_allocation = matches!(self.phase, 0 | 3 | 6);
        match self.phase {
            0 => {
                // All weak holders are discarded before any mandatory entry is
                // removed. The fixed future ticket arrays are bounded; table
                // and vector storage is released rather than scanned.
                session.engine.begin_owned_optional_release();
                // Charge the entire slice as a reserved upper bound for the
                // fixed ticket arrays and fixed number of storage releases.
                session.engine.record_gc_engine_slice(GC_SLICE_UNITS, 0);
                self.phase = 6;
            }
            6 => {
                let mut budget = OPTIONAL_PAGE_RELEASE_UNITS;
                let done = session.engine.release_optional_pages_slice(
                    &mut budget,
                    &mut self.result_cursor,
                    &mut self.shard_cursor,
                );
                session
                    .engine
                    .record_gc_engine_slice(OPTIONAL_PAGE_RELEASE_UNITS, budget);
                if done {
                    self.phase = 1;
                }
            }
            1 => {
                let engine = &mut session.engine;
                let columns = &engine.node_columns;
                let mut budget = GC_SLICE_UNITS;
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
                engine.record_gc_engine_slice(GC_SLICE_UNITS, budget);
                if done {
                    self.phase = 2;
                }
            }
            2 => {
                let engine = &mut session.engine;
                if let Some(cutoff) = self.cutoff {
                    engine.node_columns.set_len_after_compaction(cutoff);
                }
                engine.arena_epoch += 1;
                engine.last_collection.pending_mark = None;
                session.previous_root = session.current_root;
                session.checkpoint_epoch = session.checkpoint_epoch.wrapping_add(1);
                session.clear_cached_samples();
                session
                    .engine
                    .record_gc_engine_slice(GC_SLICE_UNITS, GC_SLICE_UNITS - 1);
                self.phase = if self.cutoff.is_some() { 3 } else { 5 };
            }
            3 => {
                let engine = &mut session.engine;
                let before = engine.node_columns.allocated_bytes();
                let mut budget = 1;
                let done = engine.node_columns.release_tail_segments_slice(&mut budget);
                self.released_bytes = self
                    .released_bytes
                    .saturating_add(before.saturating_sub(engine.node_columns.allocated_bytes()));
                engine.record_gc_engine_slice(1, budget);
                if done {
                    self.phase = 4;
                }
            }
            5 => {
                let engine = &mut session.engine;
                let mut budget = GC_SLICE_UNITS;
                #[cfg(feature = "future-memory-audit")]
                let before = engine.node_columns.audit_free_slots();
                let done = engine
                    .node_columns
                    .publish_free_slots_slice(&mut self.slot_cursor, &mut budget);
                #[cfg(feature = "future-memory-audit")]
                {
                    engine.stats.gc.continuation_events[2] = engine.stats.gc.continuation_events[2]
                        .saturating_add(
                            u64::try_from(
                                engine
                                    .node_columns
                                    .audit_free_slots()
                                    .saturating_sub(before),
                            )
                            .unwrap_or(u64::MAX),
                        );
                }
                engine.record_gc_engine_slice(GC_SLICE_UNITS, budget);
                if done {
                    engine.last_collection.nodes = engine.node_count();
                    engine.last_collection.needs_repack = false;
                    engine.stats.gc.gc_reason = "scattered_slots";
                    self.phase = 4;
                }
            }
            _ => return true,
        }
        session.engine.stats.gc.record_slice_elapsed(started);
        if changes_allocation {
            session.engine.sample_allocation_lifetime();
            session
                .memory_budget
                .sync_retained(session.allocated_bytes());
        }
        self.phase == 4
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BitGrid, GC_SLICE_UNITS, HashLifeSession, HashLifeTailPoll, NodeId, begin_scattered_owned,
    };
    use crate::RequiredExt;
    use crate::generators::random_soup;

    #[cfg(feature = "pressure-dense-active")]
    #[test]
    fn owned_release_yields_between_page_batches_and_recovers_from_cancel() {
        let mut session = HashLifeSession::new();
        let old = random_soup(128, 128, 37, 0x28a3_7681_4376_b519);
        let current = random_soup(128, 128, 37, 0x7b15_217c_3451_29ad);
        session.try_load_grid(&old).or_invariant("old root");
        session.try_load_grid(&current).or_invariant("current root");
        let mut snapshot = Vec::new();
        assert!(
            session
                .write_binary_snapshot(&mut snapshot)
                .or_invariant("snapshot")
        );
        session
            .engine
            .active_jump_results
            .try_reserve_for_metered(0, 130 * 4096)
            .0
            .or_invariant("active pages");
        let mut marks = 0;
        while session.poll_gc_mark().is_none() {
            marks += 1;
            assert!(marks < 100_000);
        }
        let mut reclaim = begin_scattered_owned(session);
        assert_eq!(reclaim.poll(), HashLifeTailPoll::Pending);
        assert_eq!(reclaim.state.or_invariant("guard").phase, 6);
        let mut owner_polls = 0;
        while reclaim.state.or_invariant("guard").shard_cursor == 0 {
            assert_eq!(reclaim.poll(), HashLifeTailPoll::Pending);
            owner_polls += 1;
            assert!(owner_polls < 128);
        }
        assert_eq!(reclaim.state.or_invariant("guard").shard_cursor, 1);
        assert_eq!(reclaim.poll(), HashLifeTailPoll::Pending);
        assert_eq!(reclaim.state.or_invariant("guard").shard_cursor, 64);
        let before = reclaim.session.engine.active_jump_results.allocated_bytes();
        assert_eq!(reclaim.poll(), HashLifeTailPoll::Pending);
        assert_eq!(reclaim.state.or_invariant("guard").phase, 6);
        let partial = reclaim.session.engine.active_jump_results.allocated_bytes();
        assert!(partial < before && partial > 0);
        let mut session = reclaim.into_session();
        assert_eq!(
            session.sample_grid().or_invariant("cancelled root"),
            current
        );
        let mut restored = HashLifeSession::new();
        restored
            .load_binary_snapshot_reader(snapshot.as_slice())
            .or_invariant("snapshot reload");
        assert_eq!(
            restored.sample_grid().or_invariant("snapshot root"),
            current
        );
        let mut marks = 0;
        while session.poll_gc_mark().is_none() {
            marks += 1;
            assert!(marks < 100_000);
        }
        let mut retry = begin_scattered_owned(session);
        let mut polls = 0;
        loop {
            match retry.poll() {
                HashLifeTailPoll::Pending => {
                    polls += 1;
                    assert!(polls < 100_000);
                }
                HashLifeTailPoll::Complete => break,
                HashLifeTailPoll::Unavailable => crate::invariant_failure!("retry must reclaim"),
            }
        }
        assert!(polls > 1);
        let mut session = retry.into_session();
        assert!(session.engine.active_jump_results.allocated_bytes() < partial);
        assert_eq!(
            session.sample_grid().or_invariant("reclaimed root"),
            current
        );
        session
            .advance_root(1)
            .or_invariant("advance after reclaim");
        assert_eq!(
            session.sample_grid().or_invariant("advanced root"),
            crate::life::step_grid(&current)
        );
    }

    #[cfg(feature = "pressure-dense-active")]
    #[test]
    fn cancelled_owned_shards_keep_unreleased_answers_and_live_root() {
        let mut session = HashLifeSession::new();
        let old = random_soup(128, 128, 37, 0x28a3_7681_4376_b519);
        let grid = random_soup(128, 128, 37, 0x7b15_217c_3451_29ad);
        session.try_load_grid(&old).or_invariant("old root");
        session.try_load_grid(&grid).or_invariant("current root");
        let root = session.current_root.or_invariant("root");
        let probe = session.engine.canonical_jump_probe((root, 1));
        let value = crate::hashlife::PackedSymmetryKey {
            packed: probe.node.packed,
            symmetry: probe.node.symmetry,
        };
        let h0 = 0_u64;
        let h1 = 1_u64 << 58;
        for hash in [h0, h1] {
            session
                .engine
                .active_jump_results
                .try_reserve_for_metered(hash, 1)
                .0
                .or_invariant("reserve");
            session
                .engine
                .active_jump_results
                .try_insert_with_fingerprint(probe.key, hash, value)
                .or_invariant("insert");
        }
        let mut polls = 0;
        while session.poll_gc_mark().is_none() {
            polls += 1;
            assert!(polls < 100_000);
        }
        let mut reclaim = begin_scattered_owned(session);
        assert_eq!(reclaim.poll(), HashLifeTailPoll::Pending);
        let mut owner_polls = 0;
        while reclaim.state.or_invariant("guard").shard_cursor == 0 {
            assert_eq!(reclaim.poll(), HashLifeTailPoll::Pending);
            owner_polls += 1;
            assert!(owner_polls < 128);
        }
        assert_eq!(reclaim.state.or_invariant("guard").shard_cursor, 1);
        let mut session = reclaim.into_session();
        assert_eq!(
            session
                .engine
                .active_jump_results
                .get_with_fingerprint(&probe.key, h0),
            None
        );
        assert_eq!(
            session
                .engine
                .active_jump_results
                .get_with_fingerprint(&probe.key, h1),
            Some(value)
        );
        assert_eq!(session.sample_grid().or_invariant("cancelled root"), grid);
        session.advance_root(1).or_invariant("resume");
        assert_eq!(
            session.sample_grid().or_invariant("evolved root"),
            crate::life::step_grid(&grid)
        );
    }

    #[test]
    fn cancelled_result_owner_release_preserves_remaining_cache_and_root() {
        let mut session = HashLifeSession::new();
        let old = random_soup(128, 128, 37, 0x28a3_7681_4376_b519);
        let grid = random_soup(128, 128, 37, 0x7b15_217c_3451_29ad);
        session.try_load_grid(&old).or_invariant("old root");
        session.try_load_grid(&grid).or_invariant("current root");
        let root = session.current_root.or_invariant("root");
        session.engine.release_optional_cache_storage();
        session
            .engine
            .result_caches
            .root
            .try_reserve(256)
            .or_invariant("first result owner");
        // A retained cache must contain the real bounds, including after cancellation.
        session
            .engine
            .node_bounds(root, 0, 0)
            .or_invariant("nonempty root");
        let bounds_bytes = session.engine.result_caches.bounds.allocated_bytes();
        assert!(bounds_bytes > 0);
        let mut no_budget = 0;
        let mut owner_cursor = 0;
        assert!(
            !session
                .engine
                .result_caches
                .release_owned_result_slice(&mut owner_cursor, &mut no_budget)
        );
        assert_eq!(owner_cursor, 0);
        assert!(session.engine.result_caches.bounds.get(&root).is_some());
        let mut marks = 0;
        while session.poll_gc_mark().is_none() {
            marks += 1;
            assert!(marks < 100_000);
        }
        let mut reclaim = begin_scattered_owned(session);
        assert_eq!(reclaim.poll(), HashLifeTailPoll::Pending);
        assert_eq!(reclaim.poll(), HashLifeTailPoll::Pending);
        assert_eq!(reclaim.state.or_invariant("guard").result_cursor, 2);
        assert_eq!(
            reclaim.session.engine.result_caches.root.allocated_bytes(),
            0
        );
        assert_eq!(
            reclaim
                .session
                .engine
                .result_caches
                .bounds
                .allocated_bytes(),
            bounds_bytes
        );
        let mut session = reclaim.into_session();
        assert!(session.engine.result_caches.bounds.get(&root).is_some());
        assert_eq!(session.sample_grid().or_invariant("cancelled root"), grid);
        session
            .advance_root(1)
            .or_invariant("advance after cancellation");
        assert_eq!(
            session.sample_grid().or_invariant("advanced root"),
            crate::life::step_grid(&grid)
        );
    }

    #[test]
    fn scattered_publication_is_bounded_and_keeps_the_committed_root() {
        let mut session = HashLifeSession::new();
        let mut grid = random_soup(128, 128, 37, 0x28a3_7681_4376_b519);
        session.try_load_grid(&grid).or_invariant("original loads");
        grid.set(63, 63, !grid.get(63, 63));
        session
            .try_load_grid(&grid)
            .or_invariant("edited grid loads");
        let old_root = session.current_root.or_invariant("root exists");
        let old_key = session.engine.node_columns.packed_key(old_root);
        let old_epoch = session.engine.arena_epoch;
        let dead_tail = loop {
            if let Some(dead) = session.poll_gc_dead_tail_segments() {
                break dead;
            }
        };
        assert_eq!(dead_tail, 0);
        assert!(session.engine.completed_scattered_dead_slots().is_some());
        let mut reclaim = begin_scattered_owned(session);
        let mut polls = 0;
        loop {
            match reclaim.poll() {
                HashLifeTailPoll::Pending => {
                    polls += 1;
                    assert!(polls < 10000);
                }
                HashLifeTailPoll::Complete => break,
                HashLifeTailPoll::Unavailable => {
                    crate::invariant_failure!("mark must admit reclaim")
                }
            }
        }
        assert!(polls > 1);
        assert_eq!(reclaim.released_bytes(), 0);
        let mut session = reclaim.into_session();
        assert_eq!(session.engine.arena_epoch, old_epoch + 1);
        assert_eq!(session.current_root, Some(old_root));
        assert_eq!(session.engine.node_columns.packed_key(old_root), old_key);
        assert!(session.engine.node_columns.has_free_slots());
        assert_eq!(session.sample_grid().or_invariant("exact root"), grid);
        assert!(session.engine.stats.gc.gc_engine_slice_max_units <= GC_SLICE_UNITS);
    }

    #[test]
    fn cancelling_during_scattered_publication_keeps_a_valid_session() {
        let mut session = HashLifeSession::new();
        let original = random_soup(128, 128, 37, 0x28a3_7681_4376_b519);
        let grid = random_soup(128, 128, 37, 0x7b15_217c_3451_29ad);
        session
            .try_load_grid(&original)
            .or_invariant("original loads");
        session
            .try_load_grid(&grid)
            .or_invariant("edited grid loads");
        while session.poll_gc_mark().is_none() {}
        let mut reclaim = begin_scattered_owned(session);
        while reclaim.state.or_invariant("scattered guard").phase != 5 {
            assert_eq!(reclaim.poll(), HashLifeTailPoll::Pending);
        }
        while !reclaim.session.engine.node_columns.has_free_slots() {
            assert_eq!(reclaim.poll(), HashLifeTailPoll::Pending);
        }
        assert_eq!(reclaim.state.or_invariant("scattered guard").phase, 5);
        let mut session = reclaim.into_session();
        assert_eq!(session.sample_grid().or_invariant("cancelled root"), grid);
        assert!(session.engine.node_columns.has_free_slots());
        session
            .advance_root(1)
            .or_invariant("advance after cancellation");
        assert_eq!(
            session.sample_grid().or_invariant("advanced root"),
            crate::life::step_grid(&grid)
        );
    }

    #[test]
    fn public_session_reclaims_a_dead_tail_without_moving_root() {
        let mut session = HashLifeSession::new();
        let small = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let large = random_soup(512, 512, 37, 0x1f12_4312_8821_aa03);
        session
            .try_load_grid(&small)
            .or_invariant("small root loads");
        session
            .try_load_grid(&large)
            .or_invariant("large root loads");
        session
            .try_load_grid(&small)
            .or_invariant("small root reloads");
        let before = session.allocated_bytes();
        let before_nodes = session.engine.node_count();
        let epoch = session.execution_stats().arena_epoch;
        let root = session.current_root.or_invariant("root exists");
        let key = session.engine.node_columns.packed_key(root);
        let address = session.engine.node_columns.quadrant_column_address(root);
        let dead = loop {
            if let Some(count) = session.poll_gc_dead_tail_segments() {
                break count;
            }
        };
        assert!(dead > 0);
        let released = {
            let mut reclaim = session
                .begin_gc_dead_tail_reclamation()
                .or_invariant("dead tail is eligible");
            let mut polls = 0;
            while !reclaim.poll() {
                polls += 1;
                assert!(polls < 10000);
            }
            assert!(polls > 1);
            reclaim.released_bytes()
        };
        assert!(released > 0);
        assert!(session.allocated_bytes() < before);
        assert_eq!(session.execution_stats().arena_epoch, epoch + 1);
        assert_eq!(session.current_root, Some(root));
        assert_eq!(session.engine.find_node(&key), Some(root));
        assert_eq!(
            session.engine.node_columns.quadrant_column_address(root),
            address
        );
        let reused_index = session.engine.node_count();
        assert!(reused_index < before_nodes);
        assert_eq!(session.sample_grid().or_invariant("exact cells"), small);
        let mut snapshot = Vec::new();
        assert!(
            session
                .write_binary_snapshot(&mut snapshot)
                .or_invariant("snapshot writes")
        );
        let mut restored = HashLifeSession::new();
        restored
            .load_binary_snapshot_reader(snapshot.as_slice())
            .or_invariant("snapshot loads");
        assert_eq!(restored.sample_grid().or_invariant("restored cells"), small);
        session
            .try_load_grid(&large)
            .or_invariant("large root loads after release");
        assert!(session.engine.node_count() > reused_index);
        assert_eq!(
            session
                .engine
                .node_columns
                .slot_generation(NodeId::try_from(reused_index).or_invariant("reused id")),
            1
        );
        assert_eq!(session.sample_grid().or_invariant("reloaded cells"), large);
    }

    #[test]
    fn cancellation_and_foreground_retry_preserve_the_session() {
        let mut session = HashLifeSession::new();
        let small = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let large = random_soup(512, 512, 37, 0x1f12_4312_8821_aa03);
        session
            .try_load_grid(&small)
            .or_invariant("small root loads");
        session
            .try_load_grid(&large)
            .or_invariant("large root loads");
        session
            .try_load_grid(&small)
            .or_invariant("small root reloads");
        while session.poll_gc_dead_tail_segments().is_none() {}
        {
            let mut reclaim = session
                .begin_gc_dead_tail_reclamation()
                .or_invariant("eligible");
            assert!(!reclaim.poll());
            assert_eq!(reclaim.state.phase, 6);
            while reclaim.state.phase == 6 {
                assert!(!reclaim.poll());
            }
            assert_eq!(reclaim.state.phase, 1);
            assert!(!reclaim.poll());
            assert!(reclaim.state.cursor.has_progress());
        }
        assert_eq!(session.sample_grid().or_invariant("cancelled cells"), small);
        session
            .try_load_grid(&small)
            .or_invariant("foreground retry loads");
        assert!(session.begin_gc_dead_tail_reclamation().is_none());
        while session.poll_gc_dead_tail_segments().is_none() {}
        {
            let mut reclaim = session
                .begin_gc_dead_tail_reclamation()
                .or_invariant("retry eligible");
            while reclaim.state.phase != 3 {
                assert!(!reclaim.poll());
            }
        }
        assert_eq!(session.sample_grid().or_invariant("published cells"), small);
        session
            .advance_root(1)
            .or_invariant("advance after cancellation");
        assert_eq!(session.sample_grid().or_invariant("advanced cells"), small);
    }

    #[test]
    fn existing_free_holes_refuse_tail_publication() {
        let mut session = HashLifeSession::new();
        let small = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let large = random_soup(512, 512, 37, 0x1f12_4312_8821_aa03);
        session.try_load_grid(&small).or_invariant("small loads");
        session.try_load_grid(&large).or_invariant("large loads");
        session.try_load_grid(&small).or_invariant("small reloads");
        while session.poll_gc_dead_tail_segments().is_none() {}
        let mut cursor = 0;
        loop {
            let mut budget = GC_SLICE_UNITS;
            if session
                .engine
                .node_columns
                .publish_free_slots_slice(&mut cursor, &mut budget)
            {
                break;
            }
        }
        assert!(session.engine.node_columns.has_free_slots());
        assert!(session.begin_gc_dead_tail_reclamation().is_none());
    }

    #[test]
    fn owned_continuation_yields_cancels_and_returns_the_exact_session() {
        let mut unavailable = HashLifeSession::new().into_gc_dead_tail_reclamation();
        assert_eq!(unavailable.poll(), HashLifeTailPoll::Unavailable);
        let mut session = unavailable.into_session();
        let small = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let large = random_soup(512, 512, 37, 0x1f12_4312_8821_aa03);
        session.try_load_grid(&small).or_invariant("small loads");
        session.try_load_grid(&large).or_invariant("large loads");
        session.try_load_grid(&small).or_invariant("small reloads");
        while session.poll_gc_dead_tail_segments().is_none() {}
        #[cfg(feature = "segmented-transform-storage")]
        {
            session.engine.ensure_packed_transform_state();
            session
                .engine
                .transform_state
                .nodes
                .try_reserve_exact(8192)
                .or_invariant("transform test pages");
        }
        let mut continuation = session.into_gc_dead_tail_reclamation();
        assert_eq!(continuation.poll(), HashLifeTailPoll::Pending);
        #[cfg(feature = "segmented-transform-storage")]
        let invalidated = continuation.session.engine.allocated_bytes();
        assert_eq!(continuation.poll(), HashLifeTailPoll::Pending);
        let mut session = continuation.into_session();
        #[cfg(feature = "segmented-transform-storage")]
        {
            assert!(session.engine.allocated_bytes() < invalidated);
            assert!(session.engine.transform_state.nodes.is_empty());
            assert!(session.engine.stats.gc.gc_engine_slice_max_units <= GC_SLICE_UNITS);
            session.engine.ensure_packed_transform_state();
            assert_eq!(session.engine.transform_state.nodes.len(), 2);
        }
        assert_eq!(session.sample_grid().or_invariant("cancelled cells"), small);
        session.try_load_grid(&small).or_invariant("root reloads");
        while session.poll_gc_dead_tail_segments().is_none() {}
        let mut continuation = session.into_gc_dead_tail_reclamation();
        let mut polls = 0;
        while continuation.poll() == HashLifeTailPoll::Pending {
            polls += 1;
            assert!(polls < 10_000);
        }
        assert!(continuation.released_bytes() > 0);
        assert_eq!(continuation.poll(), HashLifeTailPoll::Complete);
        let mut session = continuation.into_session();
        assert_eq!(session.sample_grid().or_invariant("completed cells"), small);
        session
            .advance_root(1)
            .or_invariant("advance after continuation");
        assert_eq!(session.sample_grid().or_invariant("advanced cells"), small);
    }
}
