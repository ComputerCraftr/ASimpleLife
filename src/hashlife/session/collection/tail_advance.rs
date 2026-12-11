use super::*;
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Mark,
    Reclaim,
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
    let mark = generations != 0
        && session.current_root.is_some()
        && session.engine.at_gc_safepoint()
        && session.engine.retained_roots.len() <= 1
        && session.engine.retained_roots.first().copied() == session.current_root
        && allocated >= limits.soft_memory_bytes
        && allocated <= limits.hard_memory_bytes;
    let starting_generation = session.current_generation;
    HashLifeOwnedAdvance {
        owner: Owner::Session(session),
        generations,
        phase: if mark { Phase::Mark } else { Phase::Advance },
        result: None,
        released_bytes: 0,
        starting_generation,
        cancellation,
    }
}

impl HashLifeOwnedAdvance {
    pub(crate) fn is_reclaiming(&self) -> bool {
        self.phase == Phase::Reclaim
    }

    /// Poll at most one GC slice. Once GC preparation is finished, the Life
    /// advance is synchronous and may take longer than a GC slice.
    pub fn poll(&mut self) -> HashLifeAdvancePoll {
        if self.phase != Phase::Done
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
            let result = Err(HashLifeAdvanceError::Cancelled {
                starting_generation: self.starting_generation,
                requested_delta: self.generations,
                completed_generations: 0,
                reached_generation: self.starting_generation,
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
                let scattered = dead == 0
                    && session.engine.completed_scattered_dead_slots().is_some()
                    && session.allocated_bytes()
                        >= session
                            .limits
                            .hard_memory_bytes
                            .saturating_sub(session.limits.hard_memory_bytes / 5);
                if dead == 0 && !scattered {
                    self.phase = Phase::Advance;
                } else {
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
                        self.owner = Owner::Session(reclaim.into_session());
                        self.phase = Phase::Advance;
                        HashLifeAdvancePoll::Pending
                    }
                }
            }
            Phase::Advance => {
                let Owner::Session(session) = &mut self.owner else {
                    crate::invariant_failure!("owned session exists");
                };
                let result = match &self.cancellation {
                    Some([pause, stop]) => {
                        session.advance_root_interruptible(self.generations, pause, stop)
                    }
                    None => session.advance_root(self.generations),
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
        match self.owner {
            Owner::Session(session) => session,
            Owner::Reclaim(reclaim) => reclaim.into_session(),
            Owner::Vacant => crate::invariant_failure!("owned session exists"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generators::random_soup;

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
