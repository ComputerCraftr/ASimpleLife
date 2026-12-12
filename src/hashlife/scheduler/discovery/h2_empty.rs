//! A bounded-horizon result certified by the immutable shape metadata.

use super::*;

impl HashLifeEngine {
    pub(super) fn try_h2_empty_crop(&mut self, node: NodeId, step_exp: u32) -> Option<NodeId> {
        let result_level = self.h2_empty_result_level(node, step_exp)?;
        Some(self.materialize_h2_empty_crop(result_level))
    }

    fn h2_empty_result_level(&mut self, node: NodeId, step_exp: u32) -> Option<u32> {
        let level = self.node_columns.level(node);
        if level < 3 || step_exp == 0 || step_exp > level - 2 {
            return None;
        }
        self.stats.scheduler.h2_guard.attempts += 1;
        self.h2_empty_certified(node).then_some(level - 1)
    }

    fn materialize_h2_empty_crop(&mut self, level: u32) -> NodeId {
        if self.poll_advance_cancellation() {
            return self.dead_leaf;
        }
        let empty = self.empty(level);
        if self.poll_advance_cancellation() {
            return self.dead_leaf;
        }
        self.stats.scheduler.h2_guard.hits += 1;
        empty
    }

    pub(super) fn complete_h2_empty_wave(
        &mut self,
        batch: &[DiscoveredJumpTask],
        present: &mut [bool],
        task_index: &ProbeTable<CanonicalJumpKey, usize>,
    ) -> bool {
        for (task, ready) in batch.iter().zip(present) {
            if *ready {
                continue;
            }
            let Some(level) = self.h2_empty_result_level(task.source_node, task.key.step_exp)
            else {
                continue;
            };
            if task_index.contains_key(&task.key) {
                continue;
            }
            let empty = self.materialize_h2_empty_crop(level);
            if self.allocation_failed() {
                return false;
            }
            // The crop is invariant under D4. Record only the result needed by
            // dependency consumers, without opening parametric analysis tickets.
            let entry = PackedSymmetryKey {
                packed: self.node_columns.packed_key(empty),
                symmetry: Symmetry::Identity,
            };
            let fingerprint = task.key.fingerprint();
            if !self.record_active_jump_result(task.key, fingerprint, entry)
                || self.poll_advance_cancellation()
            {
                return false;
            }
            self.stats.scheduler.h2_guard.wave_hits += 1;
            *ready = true;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hashlife::scheduler::packed_parent::tile_node;
    use std::sync::{Arc, atomic::AtomicBool};

    // Three free sites yield a nonempty result at one tick.
    const INPUT: u64 = (1 << 18) | (1 << 27) | (1 << 36);

    fn enabled_engine() -> HashLifeEngine {
        let mut engine = HashLifeEngine::default();
        engine.future_state.experimental.h2_empty_guard = true;
        engine
    }

    #[test]
    fn certified_h2_jumps_preserve_input_and_never_expand_dependencies() {
        let mut engine = enabled_engine();
        let tile = tile_node(&mut engine, INPUT, 8);
        let one_tick = engine.advance_pow2(tile, 0);
        assert_ne!(engine.node_columns.population(one_tick), 0);
        assert_eq!(engine.stats.scheduler.h2_guard.hits, 0);

        for transform in Symmetry::ALL {
            let mut source = engine.transform_node(tile, transform);
            for level in 3..=6 {
                let expected = engine.empty(level - 1);
                let before = engine.stats;
                assert_eq!(engine.try_h2_empty_crop(source, level - 1), None);
                for _ in 0..2 {
                    assert_eq!(engine.advance_pow2(source, level - 2), expected);
                }
                assert_eq!(
                    engine.stats.scheduler.scheduler_tasks,
                    before.scheduler.scheduler_tasks
                );
                assert_eq!(
                    engine.stats.simd.overlap_prep_batches,
                    before.simd.overlap_prep_batches
                );
                assert_eq!(
                    engine.stats.scheduler.h2_guard.table_builds,
                    before.scheduler.h2_guard.table_builds
                );
                assert_eq!(
                    engine.stats.scheduler.h2_guard.hits,
                    before.scheduler.h2_guard.hits + 2
                );
                assert_ne!(engine.node_columns.population(source), 0);
                source = engine.join(source, source, source, source);
            }
        }
    }

    #[test]
    fn certified_wave_result_uses_active_publication_and_can_retry() {
        let mut engine = enabled_engine();
        let source = tile_node(&mut engine, INPUT, 8);
        let expected = engine.empty(2);
        let probe = engine.canonical_jump_probe((source, 1));
        let batch = [DiscoveredJumpTask {
            key: probe.key,
            source_node: source,
            canonical_packed: Some(probe.node.packed),
        }];
        let task_index = ProbeTable::new(ProbeMode::Mutable);
        let cancellation = Arc::new(AtomicBool::new(true));
        engine.advance_cancellation = Some([cancellation.clone(), cancellation]);
        let mut present = [false];
        engine.begin_allocation_transaction(u128::MAX);
        assert!(!engine.complete_h2_empty_wave(&batch, &mut present, &task_index));
        assert_eq!(present, [false]);
        assert_eq!(engine.active_jump_results.len(), 0);
        assert_eq!(
            engine.take_allocation_failure(),
            Some(EngineAllocationFailure::Cancelled)
        );
        engine.advance_cancellation = None;
        engine.active_jump_results.release_storage();
        #[cfg(feature = "pressure-result-reclaim")]
        let limit = {
            let requested = engine
                .active_jump_results
                .reservation_bytes_for_insert_with_fingerprint(&probe.key, probe.fingerprint)
                .or_invariant("active result reservation");
            engine.allocated_bytes() as u128 + requested
                - engine.canonical_caches.releasable_mapping_bytes()
                - engine.result_caches.allocated_bytes() as u128
                - 1
        };
        #[cfg(not(feature = "pressure-result-reclaim"))]
        let limit = {
            let requested = engine
                .active_jump_results
                .reservation_bytes_for_insert_with_fingerprint(&probe.key, probe.fingerprint)
                .or_invariant("active result reservation");
            engine.allocated_bytes() as u128 + requested
                - engine.canonical_caches.releasable_mapping_bytes()
                - engine.result_caches.releasable_secondary_bytes()
                - 1
        };
        engine.begin_allocation_transaction(limit);
        assert!(!engine.complete_h2_empty_wave(&batch, &mut present, &task_index));
        assert_eq!(present, [false]);
        assert_eq!(engine.active_jump_results.len(), 0);
        assert!(matches!(
            engine.take_allocation_failure(),
            Some(EngineAllocationFailure::Allocation { .. })
        ));

        engine.begin_allocation_transaction(u128::MAX);
        assert!(engine.complete_h2_empty_wave(&batch, &mut present, &task_index));
        assert_eq!(engine.take_allocation_failure(), None);
        assert_eq!(present, [true]);
        assert_eq!(engine.result_caches.jump.len(), 0);
        assert_eq!(engine.active_jump_results.len(), 1);
        assert_eq!(engine.cached_jump_result((source, 1)), Some(expected));
        assert_eq!(engine.stats.scheduler.h2_guard.table_builds, 0);
        assert_eq!(engine.stats.scheduler.h2_guard.wave_hits, 1);
    }
}
