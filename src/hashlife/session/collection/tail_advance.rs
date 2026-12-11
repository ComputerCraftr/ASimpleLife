use super::*;
use crate::RequiredExt;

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

/// Owns the session while optional bounded reclamation yields between polls.
pub struct HashLifeOwnedAdvance {
    session: Option<HashLifeSession>,
    reclaim: Option<HashLifeOwnedTailReclamation>,
    generations: u64,
    phase: Phase,
    result: Option<Result<SessionAdvanceStats, HashLifeAdvanceError>>,
    released_bytes: usize,
}

pub(super) fn begin(session: HashLifeSession, generations: u64) -> HashLifeOwnedAdvance {
    let allocated = session.allocated_bytes();
    let limits = session.limits();
    let urgent = allocated
        >= limits
            .hard_memory_bytes
            .saturating_sub(limits.hard_memory_bytes / 5);
    let mark = generations != 0
        && session.current_root.is_some()
        && session.engine.at_gc_safepoint()
        && session.engine.retained_roots.len() <= 1
        && session.engine.retained_roots.first().copied() == session.current_root
        && allocated >= limits.soft_memory_bytes
        && !urgent;
    HashLifeOwnedAdvance {
        session: Some(session),
        reclaim: None,
        generations,
        phase: if mark { Phase::Mark } else { Phase::Advance },
        result: None,
        released_bytes: 0,
    }
}

impl HashLifeOwnedAdvance {
    /// Poll at most one GC slice. Once GC preparation is finished, the Life
    /// advance is synchronous and may take longer than a GC slice.
    pub fn poll(&mut self) -> HashLifeAdvancePoll {
        match self.phase {
            Phase::Mark => {
                let session = self.session.as_mut().or_invariant("owned session exists");
                let Some(dead) = session.poll_gc_dead_tail_segments() else {
                    return HashLifeAdvancePoll::Pending;
                };
                if dead == 0 {
                    self.phase = Phase::Advance;
                } else {
                    let session = self.session.take().or_invariant("owned session exists");
                    self.reclaim = Some(session.into_gc_dead_tail_reclamation());
                    self.phase = Phase::Reclaim;
                }
                HashLifeAdvancePoll::Pending
            }
            Phase::Reclaim => {
                let reclaim = self
                    .reclaim
                    .as_mut()
                    .or_invariant("owned reclamation exists");
                match reclaim.poll() {
                    HashLifeTailPoll::Pending => HashLifeAdvancePoll::Pending,
                    HashLifeTailPoll::Complete | HashLifeTailPoll::Unavailable => {
                        let reclaim = self.reclaim.take().or_invariant("owned reclamation exists");
                        self.released_bytes = reclaim.released_bytes();
                        self.session = Some(reclaim.into_session());
                        self.phase = Phase::Advance;
                        HashLifeAdvancePoll::Pending
                    }
                }
            }
            Phase::Advance => {
                let result = self
                    .session
                    .as_mut()
                    .or_invariant("owned session exists")
                    .advance_root(self.generations);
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
        if let Some(reclaim) = self.reclaim {
            reclaim.into_session()
        } else {
            self.session.or_invariant("owned session exists")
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
        let mut advance = session.into_polled_advance(1);
        while advance.phase != Phase::Reclaim {
            assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        }
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
        assert_eq!(advance.poll(), HashLifeAdvancePoll::Pending);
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
