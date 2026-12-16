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
    #[cfg(feature = "reserved-gc-step")]
    Prepare,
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

#[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
use crate::hashlife::node::join_preflight::StreamFailureAudit;

#[cfg(feature = "reserved-gc-step")]
enum ReservedState {
    Empty,
    Preparation(super::reserved_prepare::Preparation),
    Stream(super::reserved_step::Stream),
}

#[cfg(feature = "reserved-gc-step")]
impl ReservedState {
    fn stream(&self) -> Option<&super::reserved_step::Stream> {
        if let Self::Stream(stream) = self {
            Some(stream)
        } else {
            None
        }
    }
    fn stream_mut(&mut self) -> Option<&mut super::reserved_step::Stream> {
        if let Self::Stream(stream) = self {
            Some(stream)
        } else {
            None
        }
    }
    #[cfg(any(test, feature = "future-memory-audit"))]
    fn preparation(&self) -> Option<&super::reserved_prepare::Preparation> {
        if let Self::Preparation(preparation) = self {
            Some(preparation)
        } else {
            None
        }
    }
    fn preparation_mut(&mut self) -> Option<&mut super::reserved_prepare::Preparation> {
        if let Self::Preparation(preparation) = self {
            Some(preparation)
        } else {
            None
        }
    }
    fn take_preparation(&mut self) -> Option<super::reserved_prepare::Preparation> {
        if matches!(self, Self::Preparation(_))
            && let Self::Preparation(preparation) = std::mem::replace(self, Self::Empty)
        {
            return Some(preparation);
        }
        None
    }
    fn from_stream(stream: Option<super::reserved_step::Stream>) -> Self {
        stream.map_or(Self::Empty, Self::Stream)
    }
}

/// Owns the session while optional bounded reclamation yields between polls.
pub struct HashLifeOwnedAdvance {
    #[cfg(feature = "reserved-gc-step")]
    reserved: ReservedState,
    #[cfg(feature = "reserved-gc-step")]
    auto_stream: bool,
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    auto_preparation_status: u8,
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    fallback_pending: bool,
    #[cfg(feature = "reserved-gc-step")]
    mark_after_preparation: bool,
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
    #[cfg(all(feature = "reserved-gc-step", feature = "pooled-loader-scratch"))]
    let pooled_pressure_horizon = generations > 1
        && allocated > limits.hard_memory_bytes / 2
        && (session.engine.node_columns.pool_join_available()
            || session.engine.node_columns.pool_join_is_published())
        && super::reserved_step::Stream::supports_horizon(&session, generations);
    #[cfg(all(feature = "reserved-gc-step", not(feature = "pooled-loader-scratch")))]
    let pooled_pressure_horizon = false;
    #[cfg(feature = "reserved-gc-step")]
    let preparation = if stream_admitted {
        None
    } else {
        super::reserved_prepare::Preparation::begin(
            &session,
            if pooled_pressure_horizon {
                1
            } else {
                generations
            },
        )
    };
    #[cfg(feature = "reserved-gc-step")]
    let preparing = preparation.is_some();
    HashLifeOwnedAdvance {
        #[cfg(feature = "reserved-gc-step")]
        reserved: if let Some(stream) = stream {
            ReservedState::Stream(stream)
        } else if let Some(preparation) = preparation {
            ReservedState::Preparation(preparation)
        } else {
            ReservedState::Empty
        },
        #[cfg(feature = "reserved-gc-step")]
        auto_stream: false,
        #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
        auto_preparation_status: 0,
        #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
        fallback_pending: false,
        #[cfg(feature = "reserved-gc-step")]
        mark_after_preparation: mark,
        #[cfg(feature = "reserved-gc-step")]
        prepared_at_entry: stream_admitted,
        #[cfg(feature = "gc-between-jumps")]
        split_jumps: false,
        owner: Owner::Session(session),
        generations,
        #[cfg(feature = "reserved-gc-step")]
        phase: if preparing {
            Phase::Prepare
        } else if mark || stream_admitted {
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
        let prepared = self.reserved.stream().is_some();
        #[cfg(feature = "reserved-gc-step")]
        let preparing = matches!(&self.reserved, ReservedState::Preparation(_));
        #[cfg(not(feature = "reserved-gc-step"))]
        let prepared = false;
        #[cfg(not(feature = "reserved-gc-step"))]
        let preparing = false;
        if enabled
            && !prepared
            && !preparing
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
    pub(super) fn active_preparation(&self) -> bool {
        self.reserved
            .preparation()
            .is_some_and(super::reserved_prepare::Preparation::has_active_batch)
    }

    #[cfg(all(test, feature = "reserved-gc-step"))]
    pub(super) fn has_prepared_stream(&self) -> bool {
        self.reserved.stream().is_some()
    }

    #[cfg(all(test, feature = "reserved-gc-step"))]
    pub(super) fn growth_is_pending(&self) -> bool {
        matches!((self.reserved.stream(), &self.owner), (Some(stream), Owner::Session(session)) if stream.growth_is_pending(&session.engine))
    }

    #[cfg(all(test, feature = "reserved-gc-step"))]
    pub(super) fn stream_progress(&self) -> u32 {
        self.reserved.stream().map_or(0, |s| s.next)
    }
    #[cfg(feature = "reserved-gc-step")]
    pub(super) fn use_reserved_step(&mut self, stream: super::reserved_step::Stream) {
        self.reserved = ReservedState::Stream(stream);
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
            self.reserved.stream().is_some()
        }
        #[cfg(not(feature = "reserved-gc-step"))]
        {
            false
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub fn audit_auto_preparation_status(&self) -> u8 {
        #[cfg(feature = "reserved-gc-step")]
        {
            self.auto_preparation_status
        }
        #[cfg(not(feature = "reserved-gc-step"))]
        {
            0
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub fn audit_preparation_stage(&self) -> usize {
        #[cfg(feature = "reserved-gc-step")]
        if matches!(self.phase, Phase::Prepare) {
            return self.reserved.preparation().map_or(
                0,
                super::reserved_prepare::Preparation::audit_preparation_stage,
            );
        }
        0
    }

    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub fn audit_reserved_cursor(&self) -> Option<(u8, u32, bool, bool, bool, bool)> {
        let Owner::Session(session) = &self.owner else {
            return None;
        };
        Some(self.reserved.stream()?.audit_cursor(&session.engine))
    }

    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub fn audit_first_stream_failure(&self) -> Option<StreamFailureAudit> {
        match &self.owner {
            Owner::Session(session) => session
                .engine
                .node_columns
                .join_first()
                .and_then(|slot| slot.first_stream_failure),
            Owner::Reclaim(_) | Owner::Vacant => None,
        }
    }

    /// Conservative owned bytes while raw acquisition storage remains private.
    #[cfg(feature = "future-memory-audit")]
    pub fn audit_owned_with_staging(&self) -> u128 {
        match &self.owner {
            Owner::Session(session) => session
                .allocated_bytes()
                .saturating_add(session.engine.allocation_transient_reserved)
                .saturating_add(size_of::<Self>() as u128),
            Owner::Reclaim(_) | Owner::Vacant => 0,
        }
    }

    /// Index for fixed-size pressure audit counters. Reporting happens after the window.
    #[cfg(feature = "future-memory-audit")]
    pub fn audit_phase(&self) -> usize {
        match self.phase {
            #[cfg(feature = "reserved-gc-step")]
            Phase::Prepare => 0,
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
            self.reserved
                .stream()
                .is_some_and(|cursor| cursor.has_pending_failure())
        }
        #[cfg(not(feature = "reserved-gc-step"))]
        {
            false
        }
    }

    /// Begin a diagnostic relocation preflight on the actual suspended stream.
    /// No node or root is relocated; continuing the advance discards the plan.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub fn audit_begin_relocation_plan(&mut self) -> bool {
        if let (Some(cursor), Owner::Session(session)) = (self.reserved.stream(), &mut self.owner) {
            cursor.begin_relocation_plan(&mut session.engine)
        } else {
            false
        }
    }

    /// Poll one bounded plan slice. `Some((true, live, spare))` means the
    /// mapping is ready and reports potential append slots after relocation.
    /// `Some((false, 0, 0))` is pending and `None` means refusal.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub fn audit_poll_relocation_plan(&mut self) -> Option<(bool, usize, usize)> {
        let cancelled = self
            .cancellation
            .as_ref()
            .is_some_and(|tokens| tokens.iter().any(|token| token.load(Ordering::Relaxed)));
        if let (Some(cursor), Owner::Session(session)) = (self.reserved.stream(), &mut self.owner) {
            if cancelled {
                cursor.abort_relocation_plan(&mut session.engine);
                None
            } else {
                cursor.poll_relocation_plan(&mut session.engine)
            }
        } else {
            None
        }
    }

    /// Bytes of physical node payload copied into each staged row. Index,
    /// marking, generation, and publication metadata are not included.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub fn audit_relocation_row_payload_bytes(&self) -> usize {
        2 * std::mem::size_of::<u8>()
            + 3 * std::mem::size_of::<u64>()
            + 4 * std::mem::size_of::<crate::hashlife::NodeId>()
            + std::mem::size_of::<u32>()
    }

    /// Start staging into already free physical rows. This does not publish
    /// any node or change the current root; normal polling discards the stage.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub fn audit_begin_relocation_stage(&mut self) -> bool {
        if let (Some(cursor), Owner::Session(session)) = (self.reserved.stream(), &mut self.owner) {
            cursor.begin_relocation_stage(&mut session.engine)
        } else {
            false
        }
    }

    /// Poll a bounded staging slice: (complete, fixed, required, available,
    /// copied, candidate tail segments, live rows in the last segment).
    /// Completion is not publication and may represent only a partial suffix.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub fn audit_poll_relocation_stage(
        &mut self,
    ) -> Option<(bool, usize, usize, usize, usize, usize, usize)> {
        let cancelled = self
            .cancellation
            .as_ref()
            .is_some_and(|tokens| tokens.iter().any(|token| token.load(Ordering::Relaxed)));
        if let (Some(cursor), Owner::Session(session)) = (self.reserved.stream(), &mut self.owner) {
            if cancelled {
                cursor.abort_relocation_plan(&mut session.engine);
                None
            } else {
                cursor.poll_relocation_stage(&mut session.engine)
            }
        } else {
            None
        }
    }

    /// Topology obstructions in the completed low-first staged assignment.
    #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
    pub fn audit_relocation_stage_order_obstructions(&self) -> Option<(usize, usize)> {
        if let (Some(cursor), Owner::Session(session)) = (self.reserved.stream(), &self.owner) {
            cursor.relocation_stage_order_obstructions(&session.engine)
        } else {
            None
        }
    }

    /// Poll one explicit known-cap acquisition slice. `Some(Ok(true))` means
    /// raw capacities are reserved; initialization and publication remain
    /// pending for `poll`. `Some(Ok(false))` leaves the exact fallback available.
    /// Cancellation returns the same error as the owned advance.
    #[cfg(feature = "reserved-gc-step")]
    pub fn poll_reserved_acquisition(&mut self) -> Option<Result<bool, HashLifeAdvanceError>> {
        if !matches!(self.phase, Phase::Prepare) {
            return Some(Ok(false));
        }
        if self
            .cancellation
            .as_ref()
            .is_some_and(|tokens| tokens.iter().any(|token| token.load(Ordering::Relaxed)))
        {
            return match self.poll() {
                HashLifeAdvancePoll::Complete(Err(error)) => Some(Err(error)),
                _ => crate::invariant_failure!("cancelled acquisition completes"),
            };
        }
        let Owner::Session(session) = &mut self.owner else {
            return Some(Ok(false));
        };
        let preparation = self.reserved.preparation_mut()?;
        match preparation.poll_acquisition(session) {
            Some(false) => {
                #[cfg(feature = "future-memory-audit")]
                {
                    self.fallback_pending = true;
                }
                self.reserved = ReservedState::Empty;
                self.phase = if self.mark_after_preparation {
                    Phase::Mark
                } else {
                    Phase::Advance
                };
                Some(Ok(false))
            }
            Some(true) => Some(Ok(true)),
            None => None,
        }
    }

    // Owner-changing paths move the complete session. Keep their stack
    // frames out of the ordinary preparation and successor poll paths.
    #[inline(never)]
    fn poll_cancelled(&mut self) -> HashLifeAdvancePoll {
        #[cfg(feature = "reserved-gc-step")]
        if let (Some(mut preparation), Owner::Session(session)) =
            (self.reserved.take_preparation(), &mut self.owner)
        {
            preparation.abort(session);
        }
        if matches!(self.owner, Owner::Reclaim(_)) {
            let Owner::Reclaim(reclaim) = std::mem::replace(&mut self.owner, Owner::Vacant) else {
                crate::invariant_failure!("owned reclamation exists");
            };
            self.released_bytes = self.released_bytes.saturating_add(reclaim.released_bytes());
            self.owner = Owner::Session(reclaim.into_session());
        }
        if matches!(self.phase, Phase::ShapeMark | Phase::ShapeReclaim)
            && let Owner::Session(session) = &mut self.owner
        {
            super::shape_reclaim::clear_mark(session);
            session.pending_shape_reclaim = None;
        }
        #[cfg(feature = "reserved-gc-step")]
        if let (Some(cursor), Owner::Session(session)) =
            (self.reserved.stream_mut(), &mut self.owner)
        {
            cursor.abort_growth(&mut session.engine);
            session.engine.allocation_hard_limit = session.limits.hard_memory_bytes;
            if cursor.is_started() {
                session.engine.scheduler_active = false;
            }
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
        HashLifeAdvancePoll::Complete(result)
    }

    #[inline(never)]
    fn poll_mark(&mut self) -> HashLifeAdvancePoll {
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
        let reserved = self.reserved.stream().is_some();
        #[cfg(not(feature = "reserved-gc-step"))]
        let reserved = false;
        // Release a wholly dead tail before falling back to scattered
        // holes; the stream has not acquired unpublished IDs yet.
        let scattered = dead == 0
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
            let Owner::Session(session) = std::mem::replace(&mut self.owner, Owner::Vacant) else {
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

    #[inline(never)]
    fn poll_reclaim(&mut self) -> HashLifeAdvancePoll {
        let Owner::Reclaim(reclaim) = &mut self.owner else {
            crate::invariant_failure!("owned reclamation exists");
        };
        match reclaim.poll() {
            HashLifeTailPoll::Pending => HashLifeAdvancePoll::Pending,
            HashLifeTailPoll::Complete | HashLifeTailPoll::Unavailable => {
                let Owner::Reclaim(reclaim) = std::mem::replace(&mut self.owner, Owner::Vacant)
                else {
                    crate::invariant_failure!("owned reclamation exists");
                };
                self.released_bytes = self.released_bytes.saturating_add(reclaim.released_bytes());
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
            return self.poll_cancelled();
        }
        match self.phase {
            #[cfg(feature = "reserved-gc-step")]
            Phase::Prepare => {
                let Owner::Session(session) = &mut self.owner else {
                    crate::invariant_failure!("owned session exists")
                };
                let preparation = self
                    .reserved
                    .preparation_mut()
                    .or_invariant("preparation exists");
                match preparation.poll(session) {
                    None => HashLifeAdvancePoll::Pending,
                    Some(admitted) => {
                        self.reserved = ReservedState::Empty;
                        self.reserved = ReservedState::from_stream(if admitted {
                            super::reserved_step::Stream::from_prepared(session, self.generations)
                        } else {
                            None
                        });
                        self.auto_stream = self.reserved.stream().is_some();
                        #[cfg(feature = "future-memory-audit")]
                        {
                            self.fallback_pending = !self.auto_stream;
                        }
                        #[cfg(feature = "future-memory-audit")]
                        {
                            self.auto_preparation_status = if self.auto_stream {
                                2
                            } else if admitted {
                                3
                            } else {
                                4
                            };
                        }
                        self.prepared_at_entry = self.auto_stream;
                        self.phase = if self.auto_stream || self.mark_after_preparation {
                            Phase::Mark
                        } else {
                            Phase::Advance
                        };
                        HashLifeAdvancePoll::Pending
                    }
                }
            }
            Phase::Mark => self.poll_mark(),
            Phase::Reclaim => self.poll_reclaim(),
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
                if let Some(cursor) = self.reserved.stream_mut() {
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
                                #[cfg(feature = "future-memory-audit")]
                                {
                                    self.fallback_pending = true;
                                }
                                self.reserved = ReservedState::Empty;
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
                            if self.auto_stream
                                && matches!(
                                    error,
                                    HashLifeAdvanceError::AllocationFailed { .. }
                                        | HashLifeAdvanceError::MemoryBudgetExceeded { .. }
                                )
                            {
                                #[cfg(feature = "future-memory-audit")]
                                {
                                    let failure = (
                                        error,
                                        session.engine.allocation_lifetime.last_denial,
                                        session.engine.allocation_lifetime.strict_d4_failure,
                                    );
                                    if let Some(slot) = session.engine.node_columns.join_first_mut()
                                    {
                                        slot.first_stream_failure = Some(failure);
                                    }
                                }
                                // The failed stream has already restored the committed root and
                                // cleaned its unpublished owners. Retry through the exact path.
                                #[cfg(feature = "future-memory-audit")]
                                {
                                    self.fallback_pending = true;
                                }
                                self.reserved = ReservedState::Empty;
                                self.auto_stream = false;
                                self.prepared_at_entry = false;
                                session.reserved_step = None;
                                self.phase = Phase::Advance;
                                return HashLifeAdvancePoll::Pending;
                            }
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
                #[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
                if self.fallback_pending {
                    session.engine.stats.gc.continuation_events[4] =
                        session.engine.stats.gc.continuation_events[4].saturating_add(1);
                    self.fallback_pending = false;
                }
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
        #[cfg(feature = "reserved-gc-step")]
        let mut owner = self;
        #[cfg(not(feature = "reserved-gc-step"))]
        let owner = self;
        #[cfg(feature = "reserved-gc-step")]
        if let (Some(mut preparation), Owner::Session(session)) =
            (owner.reserved.take_preparation(), &mut owner.owner)
        {
            preparation.abort(session);
        }
        let shape_mark = matches!(owner.phase, Phase::ShapeMark | Phase::ShapeReclaim);
        #[cfg(feature = "reserved-gc-step")]
        let stream_started = owner
            .reserved
            .stream()
            .is_some_and(|cursor| cursor.is_started());
        #[cfg(feature = "reserved-gc-step")]
        let failed_stream = owner.has_reserved_failure();
        let session = match owner.owner {
            Owner::Session(mut session) => {
                #[cfg(feature = "reserved-gc-step")]
                if let Some(cursor) = owner.reserved.stream_mut() {
                    cursor.abort_growth(&mut session.engine);
                    session.engine.allocation_hard_limit = session.limits.hard_memory_bytes;
                }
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
        if owner.prepared_at_entry {
            let mut session = session;
            let reusable = owner.reserved.stream().is_some()
                && !failed_stream
                && matches!(
                    owner.result,
                    None | Some(Ok(_) | Err(HashLifeAdvanceError::Cancelled { .. }))
                );
            session.renew_step_rows(reusable);
            return session;
        }
        session
    }
}

#[cfg(test)]
mod tests;
