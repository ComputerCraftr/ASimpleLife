use super::*;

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
}
