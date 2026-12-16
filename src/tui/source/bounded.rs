//! Incremental source construction for the opt-in bounded HashLife loader.
use crate::bitgrid::BitGrid;
use crate::engine::SimulationSession;
use crate::hashlife::{
    GridPreparationPoll, HashLifeGridPreparation, HashLifeLimits, HashLifeSession,
};
use std::sync::atomic::AtomicBool;

use super::super::protocol::PreparedSource;

#[cfg(feature = "future-memory-audit")]
pub(in crate::tui) fn trace_bounded(event: &str) {
    static TRACE_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TRACE_ENABLED.get_or_init(|| {
        std::env::var_os("ASL_TRACE_HASHLIFE_RECEIPT").as_deref() == Some(std::ffi::OsStr::new("1"))
    }) {
        eprintln!("hashlife_receipt {{\"version\":1,\"kind\":\"bounded_loader_{event}\"}}");
    }
}

enum Phase {
    Prepare,
    Admit,
    Build,
}

pub(in crate::tui) struct GridFallback {
    pub(in crate::tui) grid: BitGrid,
    pub(in crate::tui) label: String,
    pub(in crate::tui) limits: HashLifeLimits,
}

pub(in crate::tui) struct BoundedGridSource {
    owner: Option<HashLifeGridPreparation>,
    label: String,
    limits: HashLifeLimits,
    phase: Phase,
}

pub(in crate::tui) enum GridPoll {
    Pending,
    Ready(Box<PreparedSource>),
    Fallback(GridFallback),
    Failed(String),
}

impl BoundedGridSource {
    fn handoff_hard_limit(label: &String, limits: HashLifeLimits) -> Option<u128> {
        // HashLifeGridPreparation already charges its own inline size. Reserve
        // the additional wrapper and final prepared-source handoff concurrently.
        let overhead = size_of::<Self>()
            .checked_sub(size_of::<HashLifeGridPreparation>())
            .and_then(|bytes| bytes.checked_add(size_of::<PreparedSource>()))
            .and_then(|bytes| bytes.checked_add(label.capacity()))? as u128;
        limits.hard_memory_bytes.checked_sub(overhead)
    }

    pub(in crate::tui) fn can_start(label: &String, limits: HashLifeLimits) -> bool {
        Self::handoff_hard_limit(label, limits).is_some()
    }

    pub(in crate::tui) fn new(
        grid: BitGrid,
        label: String,
        limits: HashLifeLimits,
    ) -> Result<Self, String> {
        let hard = Self::handoff_hard_limit(&label, limits)
            .ok_or("memory limit cannot accommodate source handoff")?;
        let session = HashLifeSession::with_limits(HashLifeLimits {
            soft_memory_bytes: limits.soft_memory_bytes.min(hard),
            hard_memory_bytes: hard,
        });
        Ok(Self {
            owner: Some(session.into_grid_preparation(grid)),
            label,
            limits,
            phase: Phase::Prepare,
        })
    }

    fn fallback(&mut self) -> GridPoll {
        #[cfg(feature = "future-memory-audit")]
        trace_bounded("fallback");
        let Some(owner) = self.owner.take() else {
            return GridPoll::Failed("source preparation already finished".to_string());
        };
        let (session, grid) = owner.into_parts();
        drop(session);
        GridPoll::Fallback(GridFallback {
            grid,
            label: std::mem::take(&mut self.label),
            limits: self.limits,
        })
    }

    /// Poll one bounded step, leaving the input and unpublished session owned here.
    pub(in crate::tui) fn poll(&mut self) -> GridPoll {
        match self.phase {
            Phase::Prepare => self.poll_prepare(),
            Phase::Admit => self.poll_admit(),
            Phase::Build => self.poll_build(),
        }
    }

    fn poll_prepare(&mut self) -> GridPoll {
        let Some(owner) = self.owner.as_mut() else {
            return GridPoll::Failed("source preparation already finished".to_string());
        };
        match owner.poll(false) {
            Ok(GridPreparationPoll::Pending { .. }) => GridPoll::Pending,
            Ok(GridPreparationPoll::Prepared { .. }) => {
                if !owner.begin_reserved_admission() {
                    return self.fallback();
                }
                self.phase = Phase::Admit;
                GridPoll::Pending
            }
            Err(_) => self.fallback(),
        }
    }

    fn poll_admit(&mut self) -> GridPoll {
        let Some(owner) = self.owner.as_mut() else {
            return GridPoll::Failed("source preparation already finished".to_string());
        };
        match owner.poll_reserved_admission(false) {
            None => GridPoll::Pending,
            Some(Ok(true)) if owner.begin_bounded_build() => {
                self.phase = Phase::Build;
                GridPoll::Pending
            }
            Some(_) => self.fallback(),
        }
    }

    fn poll_build(&mut self) -> GridPoll {
        let Some(owner) = self.owner.as_mut() else {
            return GridPoll::Failed("source preparation already finished".to_string());
        };
        match owner.poll_bounded_build(&AtomicBool::new(false)) {
            None => GridPoll::Pending,
            Some(Ok(true)) => {
                let Some(owner) = self.owner.take() else {
                    return GridPoll::Failed("source preparation already finished".to_string());
                };
                let (mut session, grid) = owner.into_parts();
                drop(grid);
                session.set_limits(self.limits);
                let session = SimulationSession::from_prepared_hashlife(session);
                #[cfg(feature = "future-memory-audit")]
                trace_bounded("complete");
                GridPoll::Ready(Box::new(PreparedSource {
                    session,
                    label: std::mem::take(&mut self.label),
                }))
            }
            Some(_) => self.fallback(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BitGrid, BoundedGridSource, GridPoll, HashLifeLimits};
    use crate::RequiredExt;
    use crate::hashlife::GridExtractionPolicy;

    #[test]
    fn bounded_source_publishes_the_exact_grid() -> Result<(), String> {
        let grid = BitGrid::from_cells(&[
            (-24, 40),
            (-9, 40),
            (-24, 55),
            (-9, 55),
            (-22, 43),
            (-20, 49),
            (-13, 46),
        ]);
        let limits = HashLifeLimits {
            soft_memory_bytes: 20 * 1024 * 1024,
            hard_memory_bytes: 32 * 1024 * 1024,
        };
        let mut source = BoundedGridSource::new(grid.clone(), "glider".into(), limits)?;
        for _ in 0..100_000 {
            match source.poll() {
                GridPoll::Pending => {}
                GridPoll::Ready(mut prepared) => {
                    assert_eq!(prepared.label, "glider");
                    assert_eq!(prepared.session.hashlife_generation(), 0);
                    let actual = prepared
                        .session
                        .sample_hashlife_state_grid(GridExtractionPolicy::FullGridIfUnder {
                            max_population: 100_000,
                            max_chunks: 100_000,
                            max_bounds_span: 100_000,
                        })
                        .or_invariant("sample prepared source");
                    assert_eq!(actual, grid);
                    return Ok(());
                }
                GridPoll::Fallback(_) => return Err("supported grid unexpectedly fell back".into()),
                GridPoll::Failed(error) => return Err(error),
            }
        }
        Err("preparation did not finish".into())
    }

    #[test]
    fn insufficient_budget_returns_the_original_input() -> Result<(), String> {
        let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1)]);
        let limits = HashLifeLimits {
            soft_memory_bytes: 1,
            hard_memory_bytes: 1,
        };
        assert!(BoundedGridSource::new(grid, "small".into(), limits).is_err());
        Ok(())
    }
}
