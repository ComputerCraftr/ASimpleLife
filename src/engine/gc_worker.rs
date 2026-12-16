use super::{
    AdvanceStats, HashLifeAdvanceError, HashLifeSession, SimulationAuthority, SimulationBackend,
    SimulationSession,
};
use crate::hashlife::{HashLifeAdvancePoll, HashLifeOwnedAdvance};
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, atomic::AtomicBool};

#[expect(
    clippy::large_enum_variant,
    reason = "Keep bounded continuation inline so starting a pressure step never allocates a box."
)]
pub(super) enum HashLifeSlot {
    Ready(HashLifeSession),
    Pending {
        inner: HashLifeOwnedAdvance,
        start: u64,
    },
    Vacant,
}
impl std::fmt::Debug for HashLifeSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ready(session) => f.debug_tuple("Ready").field(session).finish(),
            Self::Pending { start, .. } => f
                .debug_struct("Pending")
                .field("start", start)
                .finish_non_exhaustive(),
            Self::Vacant => f.write_str("Vacant"),
        }
    }
}
impl Default for HashLifeSlot {
    fn default() -> Self {
        Self::Ready(HashLifeSession::default())
    }
}
impl HashLifeSlot {
    pub(super) fn new(session: HashLifeSession) -> Self {
        Self::Ready(session)
    }
}
impl Deref for HashLifeSlot {
    type Target = HashLifeSession;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Ready(session) => session,
            _ => crate::invariant_failure!("suspended session is inaccessible"),
        }
    }
}
impl DerefMut for HashLifeSlot {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Ready(session) => session,
            _ => crate::invariant_failure!("suspended session is inaccessible"),
        }
    }
}
#[cfg(all(feature = "future-memory-audit", feature = "gc-between-jumps"))]
#[derive(Clone, Copy, Default)]
struct AdvanceWindow {
    polls: usize,
    stream_polls: usize,
    ordinary_polls: usize,
    peak: u128,
    released: usize,
    max_ns: u128,
    baseline_events: [u64; 7],
    baseline_node_reuses: u64,
    baseline_shape_reuses: u64,
}

#[cfg(all(feature = "future-memory-audit", feature = "gc-between-jumps"))]
thread_local! {
    // Only the headless thread which requested a receipt records a window.
    static WINDOW: std::cell::Cell<Option<AdvanceWindow>> = const { std::cell::Cell::new(None) };
}

impl SimulationSession {
    #[cfg(all(feature = "future-memory-audit", feature = "gc-between-jumps"))]
    pub(super) fn trace_advance_window(&self, phase: &str) {
        if phase == "loaded" {
            let enabled = std::env::var_os("ASL_AUDIT_HEADLESS_ADVANCE").as_deref()
                == Some(std::ffi::OsStr::new("1"));
            WINDOW.set(enabled.then(|| {
                AdvanceWindow {
                    baseline_events: self
                        .hashlife_session
                        .reclamation_stats()
                        .continuation_events,
                    baseline_node_reuses: self
                        .hashlife_session
                        .execution_stats()
                        .reclaimed_slot_reuses,
                    baseline_shape_reuses: self
                        .hashlife_session
                        .reclamation_stats()
                        .reclaimed_shape_row_reuses,
                    ..AdvanceWindow::default()
                }
            }));
        } else if phase == "target"
            && let Some(w) = WINDOW.take()
        {
            let stats = self.hashlife_session.reclamation_stats();
            let events = std::array::from_fn::<_, 7, _>(|i| {
                stats.continuation_events[i].saturating_sub(w.baseline_events[i])
            });
            eprintln!(
                concat!(
                    "hashlife_receipt ",
                    r#"{{"version":1,"kind":"advance_window","polls":{},"stream_polls":{},"ordinary_polls":{},"max_ns":{},"staging_peak":{},"released":{},"engine_scoped_peak":{},"gc_max_units":{},"shape_reuses":{},"node_tombstones_cleared":{},"shape_tombstones_cleared":{},"node_slots_marked_free":{},"shape_rows_published":{},"node_slots_reused":{},"shape_rows_reused":{},"sync_fallbacks":{},"join_restarts":{},"mark_restarts":{}}}"#
                ),
                w.polls,
                w.stream_polls,
                w.ordinary_polls,
                w.max_ns,
                w.peak,
                w.released,
                stats.engine_scoped_total_peak_bytes,
                stats.gc_max_slice_units,
                stats.reclaimed_shape_row_reuses,
                events[0],
                events[1],
                events[2],
                events[3],
                self.hashlife_session
                    .execution_stats()
                    .reclaimed_slot_reuses
                    .saturating_sub(w.baseline_node_reuses),
                stats
                    .reclaimed_shape_row_reuses
                    .saturating_sub(w.baseline_shape_reuses),
                events[4],
                events[5],
                events[6]
            );
        }
    }

    #[cfg(feature = "gc-between-jumps")]
    pub(super) fn advance_at_jump_boundaries(
        &mut self,
        generations: u64,
        cancelled: Option<(&Arc<AtomicBool>, &Arc<AtomicBool>)>,
    ) -> Result<crate::hashlife::SessionAdvanceStats, HashLifeAdvanceError> {
        // A synchronous single tick has no intervening jump boundary. Below
        // pressure, retain the ordinary arena so a recurrence probe can reuse
        // its normalized witness across successive observations.
        #[cfg(feature = "reserved-gc-step")]
        if generations == 1 {
            let limits = self.hashlife_session.limits();
            if self.hashlife_session.allocated_bytes()
                < limits.soft_memory_bytes.min(limits.hard_memory_bytes / 2)
            {
                return match cancelled {
                    Some((pause, stop)) => self
                        .hashlife_session
                        .advance_root_interruptible(1, pause, stop),
                    None => self.hashlife_session.advance_root(1),
                };
            }
        }
        let HashLifeSlot::Ready(session) =
            std::mem::replace(&mut self.hashlife_session, HashLifeSlot::Vacant)
        else {
            crate::invariant_failure!("session is not already suspended");
        };
        let mut advance = match cancelled {
            Some((pause, stop)) => session.into_jump_polled_advance_interruptible(
                generations,
                Arc::clone(pause),
                Arc::clone(stop),
            ),
            None => session.into_jump_polled_advance(generations),
        };
        #[cfg(feature = "future-memory-audit")]
        let mut window = WINDOW.get();
        let result = loop {
            #[cfg(feature = "future-memory-audit")]
            let start = window.as_mut().map(|w| {
                w.polls += 1;
                w.peak = w.peak.max(advance.audit_owned_with_staging());
                if advance.audit_phase() == 4 {
                    if advance.audit_reserved_stream() {
                        w.stream_polls += 1;
                    } else {
                        w.ordinary_polls += 1;
                    }
                }
                std::time::Instant::now()
            });
            let poll = advance.poll();
            #[cfg(feature = "future-memory-audit")]
            if let (Some(w), Some(start)) = (&mut window, start) {
                w.max_ns = w.max_ns.max(start.elapsed().as_nanos());
                w.peak = w.peak.max(advance.audit_owned_with_staging());
                w.released = advance.released_bytes();
            }
            match poll {
                HashLifeAdvancePoll::Pending => continue,
                HashLifeAdvancePoll::Complete(result) => break result,
            }
        };
        #[cfg(feature = "future-memory-audit")]
        WINDOW.set(window);
        self.hashlife_session = HashLifeSlot::Ready(advance.into_session());
        result
    }
    pub(crate) fn has_polled_advance(&self) -> bool {
        matches!(self.hashlife_session, HashLifeSlot::Pending { .. })
    }
    pub(crate) fn polled_is_reclaiming(&self) -> bool {
        match &self.hashlife_session {
            HashLifeSlot::Pending { inner, .. } => inner.is_reclaiming(),
            _ => false,
        }
    }
    pub(crate) fn polled_released_bytes(&self) -> usize {
        match &self.hashlife_session {
            HashLifeSlot::Pending { inner, .. } => inner.released_bytes(),
            _ => 0,
        }
    }
    pub(crate) fn polled_start_generation(&self) -> Option<u64> {
        match &self.hashlife_session {
            HashLifeSlot::Pending { start, .. } => Some(*start),
            _ => None,
        }
    }
    pub(crate) fn start_polled_advance(
        &mut self,
        generations: u64,
        pause: Arc<AtomicBool>,
        stop: Arc<AtomicBool>,
    ) {
        let HashLifeSlot::Ready(session) =
            std::mem::replace(&mut self.hashlife_session, HashLifeSlot::Vacant)
        else {
            crate::invariant_failure!("session is not already suspended");
        };
        let start = session.generation();
        #[cfg(feature = "gc-between-jumps")]
        let inner = session.into_jump_polled_advance_interruptible(generations, pause, stop);
        #[cfg(not(feature = "gc-between-jumps"))]
        let inner = session.into_polled_advance_interruptible(generations, pause, stop);
        self.hashlife_session = HashLifeSlot::Pending { inner, start };
    }
    pub(crate) fn cancel_polled_advance(&mut self) {
        if self.has_polled_advance() {
            let HashLifeSlot::Pending { inner, start } =
                std::mem::replace(&mut self.hashlife_session, HashLifeSlot::Vacant)
            else {
                crate::invariant_failure!("owned advance exists");
            };
            let session = inner.into_session();
            if session.generation() != start {
                self.state_revision = self.state_revision.wrapping_add(1);
            }
            self.hashlife_session = HashLifeSlot::Ready(session);
        }
    }
    pub(crate) fn poll_polled_advance(
        &mut self,
    ) -> Option<Result<AdvanceStats, HashLifeAdvanceError>> {
        let result = match &mut self.hashlife_session {
            HashLifeSlot::Pending { inner, .. } => match inner.poll() {
                HashLifeAdvancePoll::Pending => return None,
                HashLifeAdvancePoll::Complete(result) => result,
            },
            _ => crate::invariant_failure!("owned advance exists"),
        };
        let HashLifeSlot::Pending { inner, start } =
            std::mem::replace(&mut self.hashlife_session, HashLifeSlot::Vacant)
        else {
            crate::invariant_failure!("owned advance exists");
        };
        let session = inner.into_session();
        if session.generation() != start {
            self.state_revision = self.state_revision.wrapping_add(1);
        }
        self.hashlife_session = HashLifeSlot::Ready(session);
        Some(result.map(|advanced| {
            self.preferred_backend = Some(SimulationBackend::HashLife);
            self.authority = SimulationAuthority::HashLife;
            AdvanceStats {
                backend: SimulationBackend::HashLife,
                requested_generations: advanced.requested_generations,
                completed_generations: advanced.completed_generations,
                starting_generation: advanced.starting_generation,
                reached_generation: advanced.reached_generation,
                simd_generations: 0,
                hashlife_generations: advanced.completed_generations,
                repeat_skip_events: 0,
                repeat_skip_generations: 0,
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{HashLifeSession, HashLifeSlot};

    #[test]
    fn parked_slot_does_not_reserve_a_second_session() {
        assert!(
            std::mem::size_of::<HashLifeSlot>() <= std::mem::size_of::<HashLifeSession>() + 512
        );
    }

    #[cfg(feature = "gc-between-jumps")]
    #[test]
    fn committed_segment_pause_and_retry_preserves_board_and_revision() {
        use super::{HashLifeAdvanceError, SimulationSession};
        use crate::RequiredExt;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let grid = crate::generators::random_soup(24, 24, 37, 0x7183);
        let mut expected = HashLifeSession::new();
        expected.try_load_grid(&grid).or_invariant("reference root");
        expected
            .advance_root(1)
            .or_invariant("reference first step");
        let first = expected.sample_grid().or_invariant("reference first board");
        expected
            .advance_root(2)
            .or_invariant("reference remaining steps");
        let final_board = expected.sample_grid().or_invariant("reference final board");

        for direct_cancel in [false, true] {
            let mut simulation = SimulationSession::new();
            simulation
                .try_load_hashlife_state(&grid)
                .or_invariant("root");
            let revision = simulation.state_revision;
            let pause = Arc::new(AtomicBool::new(false));
            let stop = Arc::new(AtomicBool::new(false));
            simulation.start_polled_advance(3, Arc::clone(&pause), Arc::clone(&stop));
            assert!(simulation.poll_polled_advance().is_none());
            if direct_cancel {
                simulation.cancel_polled_advance();
            } else {
                pause.store(true, Ordering::Relaxed);
                assert!(matches!(
                    simulation.poll_polled_advance(),
                    Some(Err(HashLifeAdvanceError::Cancelled {
                        completed_generations: 1,
                        reached_generation: 1,
                        ..
                    }))
                ));
                pause.store(false, Ordering::Relaxed);
            }
            assert_eq!(simulation.hashlife_session.generation(), 1);
            assert_eq!(simulation.state_revision, revision.wrapping_add(1));
            assert_eq!(
                simulation
                    .hashlife_session
                    .sample_grid()
                    .or_invariant("first board"),
                first
            );
            simulation.start_polled_advance(2, pause, stop);
            let result = loop {
                if let Some(result) = simulation.poll_polled_advance() {
                    break result;
                }
            };
            assert_eq!(result.or_invariant("retry").reached_generation, 3);
            assert_eq!(simulation.state_revision, revision.wrapping_add(2));
            assert_eq!(
                simulation
                    .hashlife_session
                    .sample_grid()
                    .or_invariant("final board"),
                final_board
            );
        }
    }
}
