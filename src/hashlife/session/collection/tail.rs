use super::*;
use crate::hashlife::gc::{GC_SLICE_UNITS, packed_node_is_live_for_cache};
use crate::hashlife::work::WorkPhase;
use crate::probe_table::ProbeWorkReceipt;

/// Exclusive nonmoving tail reclamation. Dropping before publication cancels
/// the remaining work; after publication it may leave unused segments reserved.
pub struct HashLifeTailReclamation<'a> {
    session: &'a mut HashLifeSession,
    cutoff: usize,
    cursor: usize,
    phase: u8,
    released_bytes: usize,
}

/// An owned session and its nonmoving tail cursor. The session cannot be
/// accessed while the continuation is retained by the caller.
pub struct HashLifeOwnedTailReclamation {
    session: HashLifeSession,
    state: Option<OwnedTailState>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashLifeTailPoll {
    Pending,
    Complete,
    Unavailable,
}

#[derive(Clone, Copy)]
struct OwnedTailState {
    cutoff: usize,
    cursor: usize,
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
        cutoff,
        cursor: 0,
        phase: 0,
        released_bytes: 0,
    })
}

pub(super) fn begin_owned(mut session: HashLifeSession) -> HashLifeOwnedTailReclamation {
    let state = begin(&mut session).map(|guard| OwnedTailState {
        cutoff: guard.cutoff,
        cursor: guard.cursor,
        phase: guard.phase,
        released_bytes: guard.released_bytes,
    });
    HashLifeOwnedTailReclamation { session, state }
}

impl HashLifeOwnedTailReclamation {
    /// Advance at most one reclamation slice without borrowing the session
    /// across calls. The continuation retains exclusive ownership.
    pub fn poll(&mut self) -> HashLifeTailPoll {
        let Some(state) = self.state.as_mut() else {
            return HashLifeTailPoll::Unavailable;
        };
        let mut guard = HashLifeTailReclamation {
            session: &mut self.session,
            cutoff: state.cutoff,
            cursor: state.cursor,
            phase: state.phase,
            released_bytes: state.released_bytes,
        };
        let done = guard.poll();
        state.cursor = guard.cursor;
        state.phase = guard.phase;
        state.released_bytes = guard.released_bytes;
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
        let started = std::time::Instant::now();
        let changes_allocation = self.phase == 0 || self.phase == 3;
        match self.phase {
            0 => {
                // All weak holders are discarded before any mandatory entry is
                // removed. The fixed future ticket arrays are bounded; table
                // and vector storage is released rather than scanned.
                self.session.engine.release_optional_cache_storage();
                self.session.engine.active_jump_results.release_storage();
                // Charge the entire slice as a reserved upper bound for the
                // fixed ticket arrays and fixed number of storage releases.
                self.session
                    .engine
                    .record_gc_engine_slice(GC_SLICE_UNITS, 0);
                self.phase = 1;
            }
            1 => {
                let engine = &mut self.session.engine;
                let columns = &engine.node_columns;
                let mut budget = GC_SLICE_UNITS;
                let mut receipt = ProbeWorkReceipt::default();
                let done = engine.intern.retain_for_gc_bounded(
                    &mut self.cursor,
                    &mut budget,
                    &mut receipt,
                    |key, node| {
                        columns.is_marked(node.index())
                            && packed_node_is_live_for_cache(key, columns)
                    },
                );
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
                let engine = &mut self.session.engine;
                engine.node_columns.set_len_after_compaction(self.cutoff);
                engine.arena_epoch += 1;
                engine.last_collection.pending_mark = None;
                self.session.previous_root = self.session.current_root;
                self.session.checkpoint_epoch = self.session.checkpoint_epoch.wrapping_add(1);
                self.session.clear_cached_samples();
                self.session
                    .engine
                    .record_gc_engine_slice(GC_SLICE_UNITS, GC_SLICE_UNITS - 1);
                self.phase = 3;
            }
            3 => {
                let engine = &mut self.session.engine;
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
            _ => return true,
        }
        self.session.engine.stats.gc.record_slice_elapsed(started);
        if changes_allocation {
            self.session.engine.sample_allocation_lifetime();
            self.session
                .memory_budget
                .sync_retained(self.session.allocated_bytes());
        }
        self.phase == 4
    }

    /// Arena backing bytes physically released by this guard.
    pub fn released_bytes(&self) -> usize {
        self.released_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RequiredExt;
    use crate::generators::random_soup;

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
        assert_eq!(session.engine.intern.get(&key), Some(root));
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
            assert!(!reclaim.poll());
            assert_eq!(reclaim.phase, 1);
            assert!(reclaim.cursor > 0);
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
            while reclaim.phase != 3 {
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
        let mut continuation = session.into_gc_dead_tail_reclamation();
        assert_eq!(continuation.poll(), HashLifeTailPoll::Pending);
        assert_eq!(continuation.poll(), HashLifeTailPoll::Pending);
        let mut session = continuation.into_session();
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
