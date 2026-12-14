use super::{Coord, EngineAllocationFailure, HashLifeAdvanceError, HashLifeSession, NodeId};

impl HashLifeSession {
    pub(super) fn coordinate_error(
        &self,
        requested_delta: u64,
        starting_generation: u64,
        required_level: u32,
    ) -> HashLifeAdvanceError {
        HashLifeAdvanceError::CoordinateRangeExceeded {
            starting_generation,
            requested_delta,
            completed_generations: self.current_generation - starting_generation,
            reached_generation: self.current_generation,
            required_level,
        }
    }
    pub(super) fn take_segment_allocation_error(
        &mut self,
        saved: (Option<NodeId>, Coord, Coord, u64, bool),
        starting_generation: u64,
        requested_delta: u64,
    ) -> Option<HashLifeAdvanceError> {
        self.take_segment_allocation_error_inner(saved, starting_generation, requested_delta, true)
    }

    #[cfg(feature = "reserved-gc-step")]
    pub(super) fn take_reserved_segment_allocation_error(
        &mut self,
        saved: (Option<NodeId>, Coord, Coord, u64, bool),
        starting_generation: u64,
        requested_delta: u64,
    ) -> Option<HashLifeAdvanceError> {
        self.take_segment_allocation_error_inner(saved, starting_generation, requested_delta, false)
    }

    fn take_segment_allocation_error_inner(
        &mut self,
        saved: (Option<NodeId>, Coord, Coord, u64, bool),
        starting_generation: u64,
        requested_delta: u64,
        clear_transient: bool,
    ) -> Option<HashLifeAdvanceError> {
        self.engine.poll_advance_cancellation();
        let retained = self.allocated_bytes();
        self.memory_budget.sync_retained(retained);
        let failure = self.engine.take_allocation_failure()?;
        let (root, origin_x, origin_y, generation, centered) = saved;
        self.restore_segment_state(root, origin_x, origin_y, generation, centered);
        if clear_transient {
            self.engine.clear_transient_state(false);
        }
        let completed_generations = generation - starting_generation;
        Some(match failure {
            EngineAllocationFailure::Cancelled => HashLifeAdvanceError::Cancelled {
                starting_generation,
                requested_delta,
                completed_generations,
                reached_generation: generation,
            },
            EngineAllocationFailure::Allocation { requested_bytes } => {
                HashLifeAdvanceError::AllocationFailed {
                    starting_generation,
                    requested_delta,
                    completed_generations,
                    reached_generation: generation,
                    requested_bytes,
                }
            }
            EngineAllocationFailure::NodeIdExhausted => HashLifeAdvanceError::NodeIdExhausted {
                starting_generation,
                requested_delta,
                completed_generations,
                reached_generation: generation,
            },
            EngineAllocationFailure::CanonicalReferenceExhausted => {
                HashLifeAdvanceError::CanonicalReferenceExhausted {
                    starting_generation,
                    requested_delta,
                    completed_generations,
                    reached_generation: generation,
                }
            }
        })
    }
}
