use super::*;

impl HashLifeEngine {
    // With side S, the four S/2 inputs start at S/8 and 3S/8 along each axis.
    // Each S/4 output has S/8 of halo. For a jump within that halo, use the
    // time-zero centers in place of the usual nine half-time successors.
    pub(super) fn schedule_spatial_batch(
        &mut self,
        projected: &[DiscoveredJumpTask],
        candidates: &mut Vec<SimdProvisionalRecord>,
        state: &mut RecursiveSchedulerState<'_>,
    ) -> bool {
        debug_assert!(candidates.is_empty());
        let Some(records) = self.build_step0_provisional_records_staged(projected) else {
            return false;
        };
        for mut record in records.into_iter().take(projected.len()) {
            let task_id = state.tasks.len();
            record.payload = SimdProvisionalPayload::PhaseOne {
                source_task_id: task_id,
                next_exp: record.cache_key.step_exp,
            };
            if !self.try_push_transient(state.tasks, None)
                || !self.try_push_transient(state.task_keys, None)
                || !self.try_push_transient(candidates, record)
            {
                return false;
            }
            self.stats.scheduler.scheduler_tasks += 1;
        }
        self.flush_recursive_kernel_candidates(false, candidates, state);
        !self.allocation_failed()
    }
}
