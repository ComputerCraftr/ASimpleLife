use super::{
    EngineAllocationFailure, HashLifeAllocationClass, HashLifeSession, HashLifeSnapshotError, Write,
};

impl HashLifeSession {
    pub fn write_macrocell(
        &mut self,
        writer: &mut dyn Write,
    ) -> Result<bool, HashLifeSnapshotError> {
        let Some(root) = self.current_root else {
            return Ok(false);
        };
        let estimated_bytes = (self.engine.node_count() as u128)
            .saturating_mul(128)
            .saturating_add(1024);
        self.allocation_gate
            .check(HashLifeAllocationClass::SnapshotExport, estimated_bytes)
            .map_err(|_| HashLifeSnapshotError::allocation(estimated_bytes))?;
        self.engine
            .begin_allocation_transaction(self.limits.hard_memory_bytes);
        let result = self.engine.write_macrocell(
            root,
            self.current_origin_x,
            self.current_origin_y,
            self.current_generation,
            writer,
        );
        if let Some(failure) = self.engine.take_allocation_failure() {
            let bytes = match failure {
                EngineAllocationFailure::Allocation { requested_bytes } => requested_bytes,
                _ => 0,
            };
            return Err(HashLifeSnapshotError::allocation(bytes));
        }
        result.map(|()| true)
    }
}
