//! Experimental bounded twelve-port query on the current session.
use super::HashLifeSession;
use crate::bitgrid::Coord;

impl crate::hashlife::HashLifeEngine {
    // A discretionary query may refuse its buffer without poisoning the next
    // operation. Never clear a pre-existing failure or a cancellation.
    pub(super) fn try_query_buffer<T>(&mut self, capacity: usize) -> Option<Vec<T>> {
        if self.poll_advance_cancellation() {
            return None;
        }
        let result = self.try_transient_vec(capacity);
        if result.is_none()
            && matches!(
                self.allocation_failure,
                Some(crate::hashlife::memory::EngineAllocationFailure::Allocation { .. })
            )
        {
            self.allocation_failure = None;
        }
        result
    }
}

impl HashLifeSession {
    /// Evaluate a guarded twelve-port six-tick chart. This experimental query
    /// does not advance the universe; `reduce` selects conservative support pruning.
    #[cfg(feature = "experimental-future")]
    pub fn marked_six_tick(
        &mut self,
        origin: (Coord, Coord),
        demand: crate::hashlife::MarkedSixTickDemand,
        budget: usize,
        reduce: bool,
    ) -> Option<crate::hashlife::MarkedSixTickResponse> {
        use crate::hashlife::scheduler::packed_parent::faq_six_tick;
        if !faq_six_tick::valid_chart(demand) || self.engine.poll_advance_cancellation() {
            return None;
        }
        origin.0.checked_add(23)?;
        origin.1.checked_add(23)?;
        let root = self.current_root?;
        let epoch = self.engine.arena_epoch;
        let acquisition =
            576_usize.checked_mul(usize::try_from(self.engine.node_columns.level(root)).ok()?)?;
        let factor_budget = budget.checked_sub(acquisition)?;
        let source_origin = (self.current_origin_x, self.current_origin_y);
        let mut answer = self.engine.with_transient_allocation_scope(|engine| {
            let reduced = engine.try_query_buffer(4096)?;
            faq_six_tick::solve(demand, factor_budget, reduce, reduced, |point| {
                if engine.poll_advance_cancellation() {
                    return None;
                }
                Some(match point {
                    Some((x, y)) => engine.node_cell_alive(
                        root,
                        source_origin.0,
                        source_origin.1,
                        origin.0 + Coord::from(x),
                        origin.1 + Coord::from(y),
                    ),
                    None => false,
                })
            })
        })?;
        answer.work_bound = answer.work_bound.checked_add(acquisition)?;
        if self.engine.arena_epoch != epoch || self.engine.poll_advance_cancellation() {
            return None;
        }
        Some(answer)
    }
}

#[cfg(test)]
mod tests {
    use super::HashLifeSession;
    use crate::RequiredExt;
    use crate::bitgrid::BitGrid;
    #[cfg(feature = "experimental-future")]
    #[test]
    fn twelve_port_query_cancelled_session_retries_without_publication() {
        let mut session = HashLifeSession::default();
        session
            .try_load_grid(&BitGrid::from_cells(&[(10, 11), (11, 11), (12, 11)]))
            .or_invariant("fixture loads");
        let demand = crate::hashlife::MarkedSixTickDemand {
            frame: 0,
            seam: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            marks: [(10, 11), (12, 11)],
            weights: [3, 7],
            prior: [1, 2],
        };
        let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        session.engine.advance_cancellation = Some([cancelled.clone(), cancelled]);
        assert!(
            session
                .marked_six_tick((0, 0), demand, 10_000_000, true)
                .is_none()
        );
        session.engine.advance_cancellation = None;
        let _ = session.engine.take_allocation_failure();
        let answer = session
            .marked_six_tick((0, 0), demand, 10_000_000, true)
            .or_invariant("retry succeeds");
        assert_eq!(answer.outcomes().len(), 4096);
        assert_eq!(session.generation(), 0);
    }
}
