use super::HashLifeAdvanceError;

pub(super) fn rebase_error(
    error: HashLifeAdvanceError,
    start: u64,
    requested: u64,
    reached: u64,
) -> HashLifeAdvanceError {
    let completed = reached.saturating_sub(start);
    match error {
        HashLifeAdvanceError::Cancelled { .. } => HashLifeAdvanceError::Cancelled {
            starting_generation: start,
            requested_delta: requested,
            completed_generations: completed,
            reached_generation: reached,
        },
        HashLifeAdvanceError::NotLoaded { .. } => HashLifeAdvanceError::NotLoaded {
            starting_generation: start,
            requested_delta: requested,
            completed_generations: completed,
            reached_generation: reached,
        },
        HashLifeAdvanceError::MemoryBudgetExceeded {
            allocated_bytes,
            limit_bytes,
            ..
        } => HashLifeAdvanceError::MemoryBudgetExceeded {
            starting_generation: start,
            requested_delta: requested,
            completed_generations: completed,
            requested_generation: start.saturating_add(requested),
            reached_generation: reached,
            allocated_bytes,
            limit_bytes,
        },
        HashLifeAdvanceError::GenerationOverflow { .. } => {
            HashLifeAdvanceError::GenerationOverflow {
                starting_generation: start,
                requested_delta: requested,
                completed_generations: completed,
                reached_generation: reached,
            }
        }
        HashLifeAdvanceError::CoordinateRangeExceeded { required_level, .. } => {
            HashLifeAdvanceError::CoordinateRangeExceeded {
                starting_generation: start,
                requested_delta: requested,
                completed_generations: completed,
                reached_generation: reached,
                required_level,
            }
        }
        HashLifeAdvanceError::AllocationFailed {
            requested_bytes, ..
        } => HashLifeAdvanceError::AllocationFailed {
            starting_generation: start,
            requested_delta: requested,
            completed_generations: completed,
            reached_generation: reached,
            requested_bytes,
        },
        HashLifeAdvanceError::NodeIdExhausted { .. } => HashLifeAdvanceError::NodeIdExhausted {
            starting_generation: start,
            requested_delta: requested,
            completed_generations: completed,
            reached_generation: reached,
        },
        HashLifeAdvanceError::CanonicalReferenceExhausted { .. } => {
            HashLifeAdvanceError::CanonicalReferenceExhausted {
                starting_generation: start,
                requested_delta: requested,
                completed_generations: completed,
                reached_generation: reached,
            }
        }
    }
}
