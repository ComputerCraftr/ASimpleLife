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
impl SimulationSession {
    #[cfg(feature = "gc-between-jumps")]
    pub(super) fn advance_at_jump_boundaries(
        &mut self,
        generations: u64,
        cancelled: Option<(&Arc<AtomicBool>, &Arc<AtomicBool>)>,
    ) -> Result<crate::hashlife::SessionAdvanceStats, HashLifeAdvanceError> {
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
        let result = loop {
            match advance.poll() {
                HashLifeAdvancePoll::Pending => continue,
                HashLifeAdvancePoll::Complete(result) => break result,
            }
        };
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
