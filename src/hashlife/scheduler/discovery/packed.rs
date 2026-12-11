use super::*;
use crate::hashlife::work::WorkPhase;

#[cfg(test)]
std::thread_local! {
    pub(in crate::hashlife::scheduler) static PACKED_PARENT_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Copy)]
pub(super) struct PackedWaveAlias {
    producer: DiscoveredJumpTask,
    consumer: DiscoveredJumpTask,
    symmetry: Symmetry,
}

impl PackedWaveAlias {
    pub(super) fn consumer_key(self) -> CanonicalJumpKey {
        self.consumer.key
    }
}

impl HashLifeEngine {
    pub(super) fn register_packed_wave_aliases(
        &self,
        batch: &[DiscoveredJumpTask],
        present: &[bool],
        task_index: &ProbeTable<CanonicalJumpKey, usize>,
        handled: &mut [bool; DISCOVER_BATCH],
        aliases: &mut [Option<PackedWaveAlias>; DISCOVER_BATCH],
    ) {
        for (lane, consumer) in batch.iter().copied().enumerate() {
            if present[lane] || handled[lane] || task_index.contains_key(&consumer.key) {
                continue;
            }
            if aliases
                .iter()
                .flatten()
                .any(|alias| alias.consumer.key == consumer.key)
            {
                handled[lane] = true;
                continue;
            }
            let Some(slot) = aliases.iter().position(Option::is_none) else {
                break;
            };
            for (producer_lane, producer) in batch[..lane].iter().copied().enumerate() {
                if present[producer_lane]
                    || handled[producer_lane]
                    || task_index.contains_key(&producer.key)
                    || producer.key == consumer.key
                    || producer.key.structural.level != consumer.key.structural.level
                {
                    continue;
                }
                if let Some(symmetry) = self.packed_alias(producer.key, consumer.key) {
                    aliases[slot] = Some(PackedWaveAlias {
                        producer,
                        consumer,
                        symmetry,
                    });
                    handled[lane] = true;
                    break;
                }
            }
        }
    }

    fn resolve_packed_wave_alias(&mut self, alias: PackedWaveAlias) -> Option<bool> {
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return None;
        }
        let key = alias.producer.key;
        let fingerprint = key.fingerprint();
        let (retained, receipt) = self
            .result_caches
            .jump
            .get_with_fingerprint_metered(&key, fingerprint);
        self.future_state
            .admission
            .record_probe_receipt(WorkPhase::AdmissionProbing, receipt);
        let entry = if let Some(entry) = retained {
            Some(entry)
        } else {
            let (active, receipt) = self
                .active_jump_results
                .get_with_fingerprint_metered(&key, fingerprint);
            self.future_state
                .admission
                .record_probe_receipt(WorkPhase::AdmissionProbing, receipt);
            active
        };
        let Some(entry) = entry else {
            return Some(false);
        };
        let canonical = {
            let _adaptation = self
                .future_state
                .admission
                .work_phase_scope(WorkPhase::Adaptation);
            self.materialize_oriented_packed_result(entry.packed, entry.symmetry, alias.symmetry)
        };
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return None;
        }
        self.insert_canonical_jump_result(alias.consumer.key, canonical);
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return None;
        }
        self.record_packed_alias_completion(alias.consumer.key);
        Some(true)
    }

    pub(super) fn resolve_recursive_wave_aliases(
        &mut self,
        aliases: &mut [Option<PackedWaveAlias>; DISCOVER_BATCH],
        state: &mut RecursiveSchedulerState<'_>,
    ) -> Option<()> {
        for slot in aliases {
            let Some(alias) = *slot else { continue };
            if !self.resolve_packed_wave_alias(alias)? {
                continue;
            }
            *slot = None;
            notify_dependents(
                self,
                &alias.consumer.key,
                state.tasks,
                state.dependents,
                state.dependent_edges,
                state.ready,
            );
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return None;
            }
        }
        self.stats.scheduler.scheduler_ready_max = self
            .stats
            .scheduler
            .scheduler_ready_max
            .max(state.ready.len());
        Some(())
    }

    pub(super) fn resolve_step0_wave_aliases(
        &mut self,
        aliases: &mut [Option<PackedWaveAlias>; DISCOVER_BATCH],
        state: &mut Step0SchedulerState<'_>,
    ) -> Option<()> {
        for slot in aliases {
            let Some(alias) = *slot else { continue };
            if !self.resolve_packed_wave_alias(alias)? {
                continue;
            }
            *slot = None;
            notify_step0_dependents(
                self,
                alias.consumer.key,
                state.tasks,
                state.dependents,
                state.dependent_edges,
                state.ready,
            );
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return None;
            }
        }
        self.stats.scheduler.scheduler_ready_max = self
            .stats
            .scheduler
            .scheduler_ready_max
            .max(state.ready.len());
        Some(())
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_waits_for_exact_producer_before_publishing() {
        for active_only in [false, true] {
            let mut engine = HashLifeEngine::default();
            let producer_node = engine.empty(3);
            let live = engine.live_leaf;
            let one = engine.join(live, live, live, live);
            let two = engine.join(one, one, one, one);
            let consumer_node = engine.join(two, two, two, two);
            let producer_probe = engine.canonical_jump_probe((producer_node, 0));
            let consumer_probe = engine.canonical_jump_probe((consumer_node, 0));
            let alias = PackedWaveAlias {
                producer: DiscoveredJumpTask {
                    key: producer_probe.key,
                    source_node: producer_node,
                    canonical_packed: producer_probe.node.packed,
                },
                consumer: DiscoveredJumpTask {
                    key: consumer_probe.key,
                    source_node: consumer_node,
                    canonical_packed: consumer_probe.node.packed,
                },
                symmetry: Symmetry::Rotate90,
            };
            assert_eq!(engine.resolve_packed_wave_alias(alias), Some(false));
            assert!(!engine.probe_jump_cache_presence_batch(&[consumer_probe.key], 1)[0]);
            let dead = engine.dead_leaf;
            let corner = engine.join(live, dead, dead, dead);
            let empty = engine.empty(1);
            let result = engine.join(corner, empty, empty, empty);
            let expected = engine.materialize_oriented_packed_result(
                engine.node_columns.packed_key(result),
                Symmetry::Identity,
                Symmetry::Rotate90,
            );
            engine.insert_jump_result((producer_node, 0), result);
            if active_only {
                engine.result_caches.jump.release_storage();
            }
            assert_eq!(engine.resolve_packed_wave_alias(alias), Some(true));
            assert!(engine.probe_jump_cache_presence_batch(&[consumer_probe.key], 1)[0]);
            assert_eq!(
                engine.cached_jump_result((consumer_node, 0)),
                Some(expected)
            );
        }
    }
}
