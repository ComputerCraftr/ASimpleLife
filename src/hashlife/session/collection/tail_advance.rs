#[cfg(test)]
use super::{BitGrid, HashLifeLimits};
use super::{
    HashLifeAdvanceError, HashLifeOwnedTailReclamation, HashLifeSession, HashLifeShapeMarkPoll,
    HashLifeShapeReclaimPoll, HashLifeTailPoll, SessionAdvanceStats,
};
use crate::RequiredExt;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashLifeAdvancePoll {
    Pending,
    Complete(Result<SessionAdvanceStats, HashLifeAdvanceError>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Mark,
    Reclaim,
    ShapeMark,
    ShapeReclaim,
    Advance,
    Done,
}

enum Owner {
    Session(HashLifeSession),
    Reclaim(HashLifeOwnedTailReclamation),
    Vacant,
}

/// Owns the session while optional bounded reclamation yields between polls.
pub struct HashLifeOwnedAdvance {
    #[cfg(feature = "reserved-gc-step")]
    stream: Option<super::reserved_step::Stream>,
    #[cfg(feature = "reserved-gc-step")]
    prepared_at_entry: bool,
    #[cfg(feature = "gc-between-jumps")]
    split_jumps: bool,
    owner: Owner,
    generations: u64,
    phase: Phase,
    result: Option<Result<SessionAdvanceStats, HashLifeAdvanceError>>,
    released_bytes: usize,
    starting_generation: u64,
    cancellation: Option<[Arc<AtomicBool>; 2]>,
}

pub(super) fn begin(
    session: HashLifeSession,
    generations: u64,
    cancellation: Option<[Arc<AtomicBool>; 2]>,
) -> HashLifeOwnedAdvance {
    let allocated = session.allocated_bytes();
    let limits = session.limits();
    #[cfg(feature = "compact-node-index")]
    let node_forecast = {
        let index = &session.engine.intern;
        let batch = index.len().div_ceil(16).max(1);
        session.engine.node_count() > session.engine.last_collection.nodes
            && index.reservation_bytes(batch).is_ok_and(|bytes| bytes != 0)
    };
    #[cfg(not(feature = "compact-node-index"))]
    let node_forecast = false;
    let mark = generations != 0
        && session.current_root.is_some()
        && session.engine.at_gc_safepoint()
        && session.engine.retained_roots.len() <= 1
        && session.engine.retained_roots.first().copied() == session.current_root
        && (allocated >= limits.soft_memory_bytes
            || node_forecast
            || session.shape_reclaim_after_node)
        && allocated <= limits.hard_memory_bytes;
    let starting_generation = session.current_generation;
    #[cfg(feature = "reserved-gc-step")]
    let stream = super::reserved_step::Stream::from_prepared(&session, generations);
    #[cfg(feature = "reserved-gc-step")]
    let stream_admitted = stream.is_some();
    HashLifeOwnedAdvance {
        #[cfg(feature = "reserved-gc-step")]
        stream,
        #[cfg(feature = "reserved-gc-step")]
        prepared_at_entry: stream_admitted,
        #[cfg(feature = "gc-between-jumps")]
        split_jumps: false,
        owner: Owner::Session(session),
        generations,
        #[cfg(feature = "reserved-gc-step")]
        phase: if mark || stream_admitted {
            Phase::Mark
        } else {
            Phase::Advance
        },
        #[cfg(not(feature = "reserved-gc-step"))]
        phase: if mark { Phase::Mark } else { Phase::Advance },
        result: None,
        released_bytes: 0,
        starting_generation,
        cancellation,
    }
}

impl HashLifeOwnedAdvance {
    #[cfg(feature = "gc-between-jumps")]
    pub(super) fn enable_jump_boundaries(&mut self, enabled: bool) {
        self.split_jumps = enabled;
        #[cfg(feature = "reserved-gc-step")]
        let prepared = self.stream.is_some();
        #[cfg(not(feature = "reserved-gc-step"))]
        let prepared = false;
        if enabled
            && !prepared
            && let Owner::Session(session) = &self.owner
            && session.allocated_bytes() < session.limits.soft_memory_bytes
        {
            self.phase = Phase::Advance;
        }
    }

    #[cfg(any(
        all(test, feature = "reserved-gc-step"),
        feature = "future-memory-audit"
    ))]
    pub(super) fn committed_generation(&self) -> u64 {
        match &self.owner {
            Owner::Session(session) => session.current_generation,
            Owner::Reclaim(reclaim) => reclaim.committed_generation(),
            Owner::Vacant => crate::invariant_failure!("owned session exists"),
        }
    }

    #[cfg(all(test, feature = "reserved-gc-step"))]
    pub(super) fn stream_gc_guard_active(&self) -> bool {
        matches!(&self.owner, Owner::Session(session) if session.engine.scheduler_active)
    }

    #[cfg(all(test, feature = "reserved-gc-step"))]
    pub(super) fn has_prepared_stream(&self) -> bool {
        self.stream.is_some()
    }

    #[cfg(all(test, feature = "reserved-gc-step"))]
    pub(super) fn stream_progress(&self) -> u32 {
        self.stream.as_ref().map_or(0, |s| s.next)
    }
    #[cfg(feature = "reserved-gc-step")]
    pub(super) fn use_reserved_step(&mut self, stream: super::reserved_step::Stream) {
        self.stream = Some(stream);
        self.phase = Phase::Mark;
    }

    /// Committed progress and stream admission for allocation-audit reporting.
    #[cfg(feature = "future-memory-audit")]
    pub fn audit_committed_generations(&self) -> u64 {
        self.committed_generation()
            .saturating_sub(self.starting_generation)
    }

    #[cfg(feature = "future-memory-audit")]
    pub fn audit_reserved_stream(&self) -> bool {
        #[cfg(feature = "reserved-gc-step")]
        {
            self.stream.is_some()
        }
        #[cfg(not(feature = "reserved-gc-step"))]
        {
            false
        }
    }

    /// Index for fixed-size pressure audit counters. Reporting happens after the window.
    #[cfg(feature = "future-memory-audit")]
    pub fn audit_phase(&self) -> usize {
        match self.phase {
            Phase::Mark => 0,
            Phase::Reclaim => 1,
            Phase::ShapeMark => 2,
            Phase::ShapeReclaim => 3,
            Phase::Advance => 4,
            Phase::Done => 5,
        }
    }

    pub(crate) fn is_reclaiming(&self) -> bool {
        matches!(
            self.phase,
            Phase::Reclaim | Phase::ShapeMark | Phase::ShapeReclaim
        )
    }

    fn has_reserved_failure(&self) -> bool {
        #[cfg(feature = "reserved-gc-step")]
        {
            self.stream
                .as_ref()
                .is_some_and(|cursor| cursor.has_pending_failure())
        }
        #[cfg(not(feature = "reserved-gc-step"))]
        {
            false
        }
    }

    /// Poll at most one GC slice or one prepared packed-tile batch. An
    /// unprepared advance uses the synchronous scheduler. Individual packed
    /// tile joins can still exceed the GC work-unit budget.
    pub fn poll(&mut self) -> HashLifeAdvancePoll {
        if self.phase != Phase::Done
            && !self.has_reserved_failure()
            && self
                .cancellation
                .as_ref()
                .is_some_and(|tokens| tokens.iter().any(|token| token.load(Ordering::Relaxed)))
        {
            if matches!(self.owner, Owner::Reclaim(_)) {
                let Owner::Reclaim(reclaim) = std::mem::replace(&mut self.owner, Owner::Vacant)
                else {
                    crate::invariant_failure!("owned reclamation exists");
                };
                self.released_bytes = reclaim.released_bytes();
                self.owner = Owner::Session(reclaim.into_session());
            }
            if matches!(self.phase, Phase::ShapeMark | Phase::ShapeReclaim)
                && let Owner::Session(session) = &mut self.owner
            {
                super::shape_reclaim::clear_mark(session);
                session.pending_shape_reclaim = None;
            }
            #[cfg(feature = "reserved-gc-step")]
            if self
                .stream
                .as_ref()
                .is_some_and(|cursor| cursor.is_started())
                && let Owner::Session(session) = &mut self.owner
            {
                session.engine.scheduler_active = false;
            }
            let reached_generation = match &self.owner {
                Owner::Session(session) => session.current_generation,
                Owner::Reclaim(_) | Owner::Vacant => {
                    crate::invariant_failure!("cancelled session exists")
                }
            };
            let result = Err(HashLifeAdvanceError::Cancelled {
                starting_generation: self.starting_generation,
                requested_delta: self.generations,
                completed_generations: reached_generation.saturating_sub(self.starting_generation),
                reached_generation,
            });
            self.result = Some(result);
            self.phase = Phase::Done;
            return HashLifeAdvancePoll::Complete(result);
        }
        match self.phase {
            Phase::Mark => {
                let Owner::Session(session) = &mut self.owner else {
                    crate::invariant_failure!("owned session exists");
                };
                let Some(dead) = session.poll_gc_dead_tail_segments() else {
                    return HashLifeAdvancePoll::Pending;
                };
                let near_hard = session.allocated_bytes()
                    >= session
                        .limits
                        .hard_memory_bytes
                        .saturating_sub(session.limits.hard_memory_bytes / 5);
                // At soft pressure, a nearly full compact index can require a
                // whole-table replacement during the next operation. Forecast
                // a bounded 1/16-index batch without reserving or allocating.
                #[cfg(feature = "compact-shape-index")]
                let shape_forecast = {
                    let index = &session.engine.canonical_caches.shape_intern;
                    let batch = index.len().div_ceil(16).max(1);
                    session.allocated_bytes() >= session.limits.soft_memory_bytes
                        && index.reservation_bytes(batch) != Ok(0)
                };
                #[cfg(not(feature = "compact-shape-index"))]
                let shape_forecast = false;
                #[cfg(feature = "compact-node-index")]
                let node_forecast = {
                    let index = &session.engine.intern;
                    let batch = index.len().div_ceil(16).max(1);
                    session.engine.node_count() > session.engine.last_collection.nodes
                        && index.reservation_bytes(batch).is_ok_and(|bytes| bytes != 0)
                };
                #[cfg(not(feature = "compact-node-index"))]
                let node_forecast = false;
                #[cfg(feature = "reserved-gc-step")]
                let reserved = self.stream.is_some();
                #[cfg(not(feature = "reserved-gc-step"))]
                let reserved = false;
                let scattered = (dead == 0 || reserved)
                    && session.engine.completed_scattered_dead_slots().is_some()
                    && (near_hard || node_forecast || reserved);
                if session.engine.node_columns.has_free_slots() || (dead == 0 && !scattered) {
                    self.phase = if near_hard
                        || reserved
                        || shape_forecast
                        || node_forecast
                        || session.shape_reclaim_after_node
                    {
                        Phase::ShapeMark
                    } else {
                        Phase::Advance
                    };
                } else {
                    session.shape_reclaim_after_node = scattered || shape_forecast || node_forecast;
                    let Owner::Session(session) = std::mem::replace(&mut self.owner, Owner::Vacant)
                    else {
                        crate::invariant_failure!("owned session exists");
                    };
                    self.owner = Owner::Reclaim(if scattered {
                        super::tail::begin_scattered_owned(session)
                    } else {
                        session.into_gc_dead_tail_reclamation()
                    });
                    self.phase = Phase::Reclaim;
                }
                HashLifeAdvancePoll::Pending
            }
            Phase::Reclaim => {
                let Owner::Reclaim(reclaim) = &mut self.owner else {
                    crate::invariant_failure!("owned reclamation exists");
                };
                match reclaim.poll() {
                    HashLifeTailPoll::Pending => HashLifeAdvancePoll::Pending,
                    HashLifeTailPoll::Complete | HashLifeTailPoll::Unavailable => {
                        let Owner::Reclaim(reclaim) =
                            std::mem::replace(&mut self.owner, Owner::Vacant)
                        else {
                            crate::invariant_failure!("owned reclamation exists");
                        };
                        self.released_bytes = reclaim.released_bytes();
                        let session = reclaim.into_session();
                        self.phase = if session.shape_reclaim_after_node {
                            Phase::ShapeMark
                        } else {
                            Phase::Advance
                        };
                        self.owner = Owner::Session(session);
                        HashLifeAdvancePoll::Pending
                    }
                }
            }
            Phase::ShapeMark => {
                let Owner::Session(session) = &mut self.owner else {
                    crate::invariant_failure!("owned session exists");
                };
                match session.poll_gc_shape_mark() {
                    HashLifeShapeMarkPoll::Pending => HashLifeAdvancePoll::Pending,
                    HashLifeShapeMarkPoll::Unavailable => {
                        self.phase = Phase::Advance;
                        HashLifeAdvancePoll::Pending
                    }
                    HashLifeShapeMarkPoll::Complete { .. } => {
                        session.pending_shape_reclaim = super::shape_reclaim::begin_state(session);
                        self.phase = if session.pending_shape_reclaim.is_some() {
                            Phase::ShapeReclaim
                        } else {
                            super::shape_reclaim::clear_mark(session);
                            Phase::Advance
                        };
                        HashLifeAdvancePoll::Pending
                    }
                }
            }
            Phase::ShapeReclaim => {
                let Owner::Session(session) = &mut self.owner else {
                    crate::invariant_failure!("owned session exists");
                };
                let mut cursor = session
                    .pending_shape_reclaim
                    .take()
                    .or_invariant("shape cursor exists");
                match cursor.poll(session) {
                    HashLifeShapeReclaimPoll::Pending => {
                        session.pending_shape_reclaim = Some(cursor);
                        HashLifeAdvancePoll::Pending
                    }
                    HashLifeShapeReclaimPoll::Complete { .. } => {
                        super::shape_reclaim::clear_mark(session);
                        session.shape_reclaim_after_node = false;
                        self.phase = Phase::Advance;
                        HashLifeAdvancePoll::Pending
                    }
                    HashLifeShapeReclaimPoll::Unavailable => {
                        super::shape_reclaim::clear_mark(session);
                        self.phase = Phase::Advance;
                        HashLifeAdvancePoll::Pending
                    }
                }
            }
            Phase::Advance => {
                let Owner::Session(session) = &mut self.owner else {
                    crate::invariant_failure!("owned session exists");
                };
                #[cfg(feature = "reserved-gc-step")]
                if let Some(cursor) = &mut self.stream {
                    let Some(result) = cursor.poll(session, self.cancellation.as_ref()) else {
                        return HashLifeAdvancePoll::Pending;
                    };
                    match result {
                        Ok(_) => {
                            let completed = session
                                .current_generation
                                .saturating_sub(self.starting_generation);
                            if completed < self.generations {
                                if let Some(next) = super::reserved_step::Stream::new(session) {
                                    *cursor = next;
                                    self.phase = Phase::Mark;
                                    return HashLifeAdvancePoll::Pending;
                                }
                                // Preserve exact behavior if a later root no longer
                                // admits this optional stream. The ordinary path owns
                                // the remaining ticks; allocation is not promised.
                                self.stream = None;
                                self.phase = Phase::Advance;
                                return HashLifeAdvancePoll::Pending;
                            }
                            let completed = Ok(SessionAdvanceStats {
                                requested_generations: self.generations,
                                completed_generations: completed,
                                starting_generation: self.starting_generation,
                                reached_generation: session.current_generation,
                            });
                            self.result = Some(completed);
                            self.phase = Phase::Done;
                            return HashLifeAdvancePoll::Complete(completed);
                        }
                        Err(error) => {
                            // A failed tick preserves the latest committed root.
                            let failed = Err(super::advance_error::rebase_error(
                                error,
                                self.starting_generation,
                                self.generations,
                                session.current_generation,
                            ));
                            self.result = Some(failed);
                            self.phase = Phase::Done;
                            return HashLifeAdvancePoll::Complete(failed);
                        }
                    }
                }
                let already = session
                    .current_generation
                    .saturating_sub(self.starting_generation);
                let remaining = self.generations.saturating_sub(already);
                #[cfg(feature = "gc-between-jumps")]
                let remaining = if self.split_jumps && remaining != 0 {
                    1_u64 << remaining.trailing_zeros()
                } else {
                    remaining
                };
                #[cfg(feature = "gc-between-jumps")]
                let deferred = self.split_jumps;
                #[cfg(not(feature = "gc-between-jumps"))]
                let deferred = false;
                let result = match &self.cancellation {
                    Some([pause, stop]) => session.advance_root_interruptible_impl(
                        remaining, pause, stop, deferred, deferred,
                    ),
                    None => session.advance_root_impl(remaining, deferred, deferred),
                };
                #[cfg(feature = "gc-between-jumps")]
                if self.split_jumps {
                    let completed = session
                        .current_generation
                        .saturating_sub(self.starting_generation);
                    match result {
                        Ok(_) if completed < self.generations => {
                            if session.engine.at_gc_safepoint()
                                && session.engine.retained_roots.len() <= 1
                                && let Some(root) = session.current_root
                            {
                                session.engine.record_retained_root(root);
                            }
                            let at_boundary = session.engine.at_gc_safepoint()
                                && session.engine.retained_roots.len() <= 1
                                && session.engine.retained_roots.first().copied()
                                    == session.current_root;
                            self.phase = if at_boundary
                                && session.allocated_bytes() >= session.limits.soft_memory_bytes
                            {
                                Phase::Mark
                            } else {
                                Phase::Advance
                            };
                            return HashLifeAdvancePoll::Pending;
                        }
                        Ok(_) => {
                            let complete = Ok(SessionAdvanceStats {
                                requested_generations: self.generations,
                                completed_generations: completed,
                                starting_generation: self.starting_generation,
                                reached_generation: session.current_generation,
                            });
                            self.result = Some(complete);
                            self.phase = Phase::Done;
                            return HashLifeAdvancePoll::Complete(complete);
                        }
                        Err(error) => {
                            let failed = Err(super::advance_error::rebase_error(
                                error,
                                self.starting_generation,
                                self.generations,
                                session.current_generation,
                            ));
                            self.result = Some(failed);
                            self.phase = Phase::Done;
                            return HashLifeAdvancePoll::Complete(failed);
                        }
                    }
                }
                #[cfg(feature = "reserved-gc-step")]
                let result = if already == 0 {
                    result
                } else {
                    result
                        .map(|_| SessionAdvanceStats {
                            requested_generations: self.generations,
                            completed_generations: session
                                .current_generation
                                .saturating_sub(self.starting_generation),
                            starting_generation: self.starting_generation,
                            reached_generation: session.current_generation,
                        })
                        .map_err(|error| {
                            super::advance_error::rebase_error(
                                error,
                                self.starting_generation,
                                self.generations,
                                session.current_generation,
                            )
                        })
                };
                self.result = Some(result);
                self.phase = Phase::Done;
                HashLifeAdvancePoll::Complete(result)
            }
            Phase::Done => {
                HashLifeAdvancePoll::Complete(self.result.or_invariant("advance result exists"))
            }
        }
    }

    pub fn released_bytes(&self) -> usize {
        self.released_bytes
    }

    /// Return the last committed session, cancelling any unfinished advance.
    pub fn into_session(self) -> HashLifeSession {
        let shape_mark = matches!(self.phase, Phase::ShapeMark | Phase::ShapeReclaim);
        #[cfg(feature = "reserved-gc-step")]
        let stream_started = self
            .stream
            .as_ref()
            .is_some_and(|cursor| cursor.is_started());
        #[cfg(feature = "reserved-gc-step")]
        let failed_stream = self.has_reserved_failure();
        let session = match self.owner {
            Owner::Session(mut session) => {
                #[cfg(feature = "reserved-gc-step")]
                if failed_stream {
                    super::reserved_step::cleanup_failed_stream(&mut session);
                } else if stream_started {
                    session.engine.scheduler_active = false;
                }
                if shape_mark {
                    super::shape_reclaim::clear_mark(&mut session);
                    session.pending_shape_reclaim = None;
                }
                session
            }
            Owner::Reclaim(reclaim) => reclaim.into_session(),
            Owner::Vacant => crate::invariant_failure!("owned session exists"),
        };
        #[cfg(feature = "reserved-gc-step")]
        if self.prepared_at_entry {
            let mut session = session;
            let reusable = self.stream.is_some()
                && !failed_stream
                && matches!(
                    self.result,
                    None | Some(Ok(_) | Err(HashLifeAdvanceError::Cancelled { .. }))
                );
            session.renew_step_rows(reusable);
            return session;
        }
        session
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gc-between-jumps")]
    use super::Owner;
    use super::{
        Arc, AtomicBool, BitGrid, HashLifeAdvanceError, HashLifeAdvancePoll, HashLifeLimits,
        HashLifeSession, Ordering, Phase, RequiredExt,
    };
    use crate::generators::random_soup;

    #[cfg(feature = "gc-between-jumps")]
    #[test]
    fn committed_jump_boundaries_preserve_progress_and_cancellation() {
        let grid = random_soup(24, 24, 37, 0x7132);
        let mut expected = HashLifeSession::new();
        expected.try_load_grid(&grid).or_invariant("reference root");
        expected.advance_root(3).or_invariant("reference advance");
        let mut session = HashLifeSession::new();
        session.try_load_grid(&grid).or_invariant("root");
        let mut advance = session.into_jump_polled_advance(3);
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        let mut session = advance.into_session();
        assert_eq!(session.generation(), 1);
        let mut resumed = session.into_jump_polled_advance(2);
        let result = loop {
            match resumed.poll() {
                HashLifeAdvancePoll::Pending => {}
                HashLifeAdvancePoll::Complete(result) => break result,
            }
        };
        assert_eq!(
            result.or_invariant("remaining advance").reached_generation,
            3
        );
        session = resumed.into_session();
        assert_eq!(
            session.sample_grid().or_invariant("result"),
            expected.sample_grid().or_invariant("reference")
        );
    }

    #[cfg(feature = "gc-between-jumps")]
    #[test]
    fn committed_jump_publishes_root_and_enters_bounded_mark() {
        let mut session = HashLifeSession::new();
        let grid = random_soup(48, 48, 37, 0x9532);
        session.try_load_grid(&grid).or_invariant("root");
        let hard = session.allocated_bytes() * 8;
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: 0,
            hard_memory_bytes: hard,
        });
        let mut advance = session.into_jump_polled_advance(3);
        let mut polls = 0;
        let mut before_jump = None;
        loop {
            if advance.phase == Phase::Advance
                && let Owner::Session(session) = &advance.owner
                && session.current_generation == 0
            {
                before_jump = Some(session.engine.stats.gc.gc_runs);
            }
            assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
            polls += 1;
            assert!(polls < 100_000);
            if let Owner::Session(session) = &advance.owner
                && session.current_generation == 1
            {
                assert_eq!(Some(session.engine.stats.gc.gc_runs), before_jump);
                assert_eq!(advance.phase, Phase::Mark);
                assert!(session.engine.at_gc_safepoint());
                assert_eq!(
                    session.engine.retained_roots.first().copied(),
                    session.current_root
                );
                break;
            }
        }
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        let mut session = advance.into_session();
        assert_eq!(session.current_generation, 1);
        let mut expected = HashLifeSession::new();
        expected.try_load_grid(&grid).or_invariant("reference root");
        expected.advance_root(1).or_invariant("reference step");
        assert_eq!(
            session.sample_grid().or_invariant("result"),
            expected.sample_grid().or_invariant("reference")
        );
    }

    #[cfg(feature = "gc-between-jumps")]
    #[test]
    fn committed_jump_boundary_rejects_whole_request_overflow() {
        let mut session = HashLifeSession::new();
        session
            .try_load_grid_at_generation(&BitGrid::from_cells(&[(0, 0)]), u64::MAX - 1)
            .or_invariant("root");
        let mut advance = session.into_jump_polled_advance(3);
        assert!(matches!(
            advance.poll(),
            HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::GenerationOverflow {
                completed_generations: 0,
                ..
            }))
        ));
        assert_eq!(advance.into_session().generation(), u64::MAX - 1);
    }

    #[cfg(feature = "gc-between-jumps")]
    #[test]
    fn internal_segment_returns_only_after_first_committed_jump() {
        let grid = random_soup(24, 24, 37, 0x8a72);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&grid).or_invariant("root");
        let first = session
            .advance_root_impl(3, true, true)
            .or_invariant("first jump");
        assert_eq!(first.requested_generations, 3);
        assert_eq!(first.completed_generations, 1);
        assert_eq!(session.generation(), 1);
        session.advance_root(2).or_invariant("remaining jumps");
        let mut expected = HashLifeSession::new();
        expected.try_load_grid(&grid).or_invariant("reference root");
        expected.advance_root(3).or_invariant("reference advance");
        assert_eq!(
            session.sample_grid().or_invariant("result"),
            expected.sample_grid().or_invariant("reference")
        );
    }

    #[test]
    fn scattered_shape_reclaim_yields_and_cancels_without_losing_cells() {
        let mut session = HashLifeSession::new();
        let mut grid = random_soup(96, 96, 37, 0x2398_1827);
        session.try_load_grid(&grid).or_invariant("first root");
        grid.set(47, 47, !grid.get(47, 47));
        session.try_load_grid(&grid).or_invariant("second root");
        let hard = session.allocated_bytes() * 6 / 5;
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: 0,
            hard_memory_bytes: hard,
        });
        let pause = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let mut advance = session.into_polled_advance_interruptible(1, pause.clone(), stop);
        let mut polls = 0;
        while advance.phase != Phase::ShapeReclaim {
            assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
            polls += 1;
            assert!(polls < 100_000);
        }
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        pause.store(true, Ordering::Relaxed);
        assert!(matches!(
            advance.poll(),
            HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled { .. }))
        ));
        let mut session = advance.into_session();
        assert_eq!(session.generation(), 0);
        assert_eq!(session.sample_grid().or_invariant("same cells"), grid);
        pause.store(false, Ordering::Relaxed);
        let mut retry = session.into_polled_advance(1);
        let mut polls = 0;
        while retry.phase != Phase::ShapeReclaim {
            assert_eq!(retry.poll(), HashLifeAdvancePoll::Pending);
            polls += 1;
            assert!(polls < 100_000);
        }
        let mut session = retry.into_session();
        assert_eq!(session.sample_grid().or_invariant("retry cells"), grid);
    }

    #[test]
    fn polled_advance_yields_reclaims_and_preserves_exact_state() {
        let mut session = HashLifeSession::new();
        let small = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let large = random_soup(512, 512, 37, 0x1f12_4312_8821_aa03);
        session.try_load_grid(&small).or_invariant("small loads");
        session.try_load_grid(&large).or_invariant("large loads");
        session.try_load_grid(&small).or_invariant("small reloads");
        let hard = session.allocated_bytes() * 2;
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: 0,
            hard_memory_bytes: hard,
        });
        let pause = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let mut advance = session.into_polled_advance_interruptible(1, pause.clone(), stop);
        while advance.phase != Phase::Reclaim {
            assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        }
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        pause.store(true, Ordering::Relaxed);
        assert_eq!(
            advance.poll(),
            HashLifeAdvancePoll::Complete(Err(HashLifeAdvanceError::Cancelled {
                starting_generation: 0,
                requested_delta: 1,
                completed_generations: 0,
                reached_generation: 0,
            }))
        );
        let mut session = advance.into_session();
        assert_eq!(session.current_generation, 0);
        assert_eq!(session.sample_grid().or_invariant("cancelled cells"), small);
        let mut advance = session.into_polled_advance(1);
        let mut polls = 0;
        let result = loop {
            match advance.poll() {
                HashLifeAdvancePoll::Pending => {
                    polls += 1;
                    assert!(polls < 10_000);
                }
                HashLifeAdvancePoll::Complete(result) => break result,
            }
        };
        assert!(polls > 1);
        assert!(advance.released_bytes() > 0);
        assert_eq!(
            result.or_invariant("advance completes").reached_generation,
            1
        );
        let mut session = advance.into_session();
        assert_eq!(session.sample_grid().or_invariant("exact cells"), small);
    }

    #[test]
    fn urgent_pressure_uses_the_same_synchronous_fallback() {
        fn fixture() -> HashLifeSession {
            let mut session = HashLifeSession::new();
            session
                .try_load_grid(&BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]))
                .or_invariant("root loads");
            session.set_limits(HashLifeLimits {
                soft_memory_bytes: 0,
                hard_memory_bytes: 1,
            });
            session
        }
        let expected = fixture().advance_root(1);
        let mut advance = fixture().into_polled_advance(1);
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Complete(expected));
    }
}
