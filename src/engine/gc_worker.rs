use super::*;
use crate::hashlife::{HashLifeAdvancePoll, HashLifeOwnedAdvance};
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, atomic::AtomicBool};

#[cfg_attr(
    feature = "reserved-gc-step",
    expect(
        clippy::large_enum_variant,
        reason = "Keep bounded continuation inline so starting a pressure step never allocates a box."
    )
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
        self.hashlife_session = HashLifeSlot::Pending {
            inner: session.into_polled_advance_interruptible(generations, pause, stop),
            start,
        };
    }
    pub(crate) fn cancel_polled_advance(&mut self) {
        if self.has_polled_advance() {
            let HashLifeSlot::Pending { inner, .. } =
                std::mem::replace(&mut self.hashlife_session, HashLifeSlot::Vacant)
            else {
                crate::invariant_failure!("owned advance exists");
            };
            self.hashlife_session = HashLifeSlot::Ready(inner.into_session());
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
    use super::*;

    #[test]
    fn parked_slot_does_not_reserve_a_second_session() {
        assert!(
            std::mem::size_of::<HashLifeSlot>() <= std::mem::size_of::<HashLifeSession>() + 512
        );
    }
}
