use super::{
    CanonicalJumpKey, DISCOVER_BATCH, DiscoveredJumpTask, HashLifeEngine, PackedSymmetryKey,
    RecursiveSchedulerState, Step0SchedulerState, notify_dependents, notify_step0_dependents,
};
use crate::hashlife::work::WorkPhase;

#[cfg(test)]
std::thread_local! {
    pub(in crate::hashlife::scheduler) static PACKED_PARENT_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl HashLifeEngine {
    pub(super) fn probe_packed_step0_discovery_wave(
        &mut self,
        batch: &[DiscoveredJumpTask],
        present: &[bool],
        state: &mut Step0SchedulerState<'_>,
    ) -> Option<[bool; DISCOVER_BATCH]> {
        let mut keys = [CanonicalJumpKey::empty(); DISCOVER_BATCH];
        let mut lanes = [0usize; DISCOVER_BATCH];
        let mut handled = [false; DISCOVER_BATCH];
        let mut count = 0;
        for (lane, task) in batch.iter().enumerate() {
            if present[lane] || state.task_index.contains_key(&task.key) {
                continue;
            }
            if keys[..count].contains(&task.key) {
                handled[lane] = true;
                continue;
            }
            keys[count] = task.key;
            lanes[count] = lane;
            count += 1;
        }
        let mut results = [None; DISCOVER_BATCH];
        self.probe_packed_discovery_batch(&keys[..count], &mut results[..count]);
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return None;
        }
        for index in 0..count {
            let Some(entry) = results[index] else {
                continue;
            };
            let lane = lanes[index];
            let task = batch[lane];
            self.publish_packed_discovery_hit(task, entry)?;
            notify_step0_dependents(
                self,
                task.key,
                state.tasks,
                state.dependents,
                state.dependent_edges,
                state.ready,
            );
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return None;
            }
            self.stats.scheduler.scheduler_ready_max = self
                .stats
                .scheduler
                .scheduler_ready_max
                .max(state.ready.len());
            handled[lane] = true;
        }
        Some(handled)
    }

    pub(super) fn probe_packed_discovery_wave(
        &mut self,
        batch: &[DiscoveredJumpTask],
        present: &[bool],
        state: &mut RecursiveSchedulerState<'_>,
    ) -> Option<[bool; DISCOVER_BATCH]> {
        let mut keys = [CanonicalJumpKey::empty(); DISCOVER_BATCH];
        let mut lanes = [0usize; DISCOVER_BATCH];
        let mut handled = [false; DISCOVER_BATCH];
        let mut count = 0;
        for (lane, task) in batch.iter().enumerate() {
            if present[lane] || state.task_index.contains_key(&task.key) {
                continue;
            }
            #[cfg(test)]
            crate::hashlife::future::POISON_FUTURE_ACQUISITION.with(|poison| {
                assert!(
                    !poison.get() || task.key.structural.level != 4 || task.key.step_exp != 1,
                    "eligible packed future acquisition was poisoned"
                );
            });
            #[cfg(test)]
            crate::hashlife::future::POISON_DEEP_KEY.with(|poison| {
                assert_ne!(
                    poison.get(),
                    Some(task.key),
                    "deep packed future acquisition was poisoned"
                )
            });
            if keys[..count].contains(&task.key) {
                handled[lane] = true;
                continue;
            }
            keys[count] = task.key;
            lanes[count] = lane;
            count += 1;
        }
        let mut results = [None; DISCOVER_BATCH];
        self.probe_packed_discovery_batch(&keys[..count], &mut results[..count]);
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return None;
        }
        for index in 0..count {
            let Some(entry) = results[index] else {
                continue;
            };
            let lane = lanes[index];
            let task = batch[lane];
            self.publish_packed_discovery_hit(task, entry)?;
            notify_dependents(
                self,
                &task.key,
                state.tasks,
                state.dependents,
                state.dependent_edges,
                state.ready,
            );
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return None;
            }
            self.stats.scheduler.scheduler_ready_max = self
                .stats
                .scheduler
                .scheduler_ready_max
                .max(state.ready.len());
            handled[lane] = true;
        }
        Some(handled)
    }

    fn publish_packed_discovery_hit(
        &mut self,
        task: DiscoveredJumpTask,
        entry: PackedSymmetryKey,
    ) -> Option<()> {
        let _phase = self
            .future_state
            .admission
            .work_phase_scope(WorkPhase::Adaptation);
        let probe = self.canonical_jump_probe((task.source_node, task.key.step_exp));
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return None;
        }
        debug_assert_eq!(probe.key, task.key);
        let result = self.materialize_oriented_packed_result(
            entry.packed,
            entry.symmetry,
            probe.node.symmetry.inverse(),
        );
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return None;
        }
        self.insert_jump_result((task.source_node, task.key.step_exp), result);
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return None;
        }
        self.finish_parametric_adapter(task.key, true);
        Some(())
    }
}
