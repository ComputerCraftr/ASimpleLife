//! A bounded-horizon result certified by the immutable shape metadata.

use super::{
    CanonicalJumpKey, DiscoveredJumpTask, HashLifeEngine, NodeId, PackedSymmetryKey, ProbeKey,
    ProbeTable,
};
#[cfg(test)]
use super::{EngineAllocationFailure, ProbeMode, RequiredExt};
use crate::hashlife::Symmetry;

/// Every three horizontally consecutive cells in each periodic row contain
/// at least two live cells. Every 3x3 neighborhood therefore has at least
/// six live cells, so its center has at least five live neighbors.
#[cfg(all(feature = "authoritative-d4", feature = "packed-leaf"))]
fn periodic_dense_extinction(bits: u64) -> bool {
    let holes = !bits;
    let one = ((holes << 1) & 0xfefe_fefe_fefe_fefe) | ((holes >> 7) & 0x0101_0101_0101_0101);
    let two = ((holes << 2) & 0xfcfc_fcfc_fcfc_fcfc) | ((holes >> 6) & 0x0303_0303_0303_0303);
    holes & (one | two) == 0
}

impl HashLifeEngine {
    pub(super) fn try_h2_empty_crop(&mut self, node: NodeId, step_exp: u32) -> Option<NodeId> {
        let result_level = self.h2_empty_result_level(node, step_exp)?;
        Some(self.materialize_empty_crop(result_level, false))
    }

    /// The centered jump has a halo of at least the requested time. Check
    /// physical children, rather than orbit IDs: relative frames matter.
    #[cfg(all(feature = "authoritative-d4", feature = "packed-leaf"))]
    #[inline(never)]
    pub(super) fn try_periodic_dense_empty(
        &mut self,
        node: NodeId,
        step_exp: u32,
    ) -> Option<NodeId> {
        // Experimental profiles need the ordinary result publication to
        // train and check their own aliases, even for an empty successor.
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.profile
            != crate::hashlife::future::runtime::ExecutionProfile::Interface8
        {
            return None;
        }
        let level = self.node_columns.level(node);
        if level < 4 || step_exp == 0 || step_exp > level - 2 {
            return None;
        }
        // Every admitted periodic row contains at least six live cells.
        // Reject sparse roots before opening any children; oversized levels
        // conservatively take the exact fallback.
        let area = 1_u128.checked_shl(level.checked_mul(2)?)?;
        if self.node_columns.population(node) < (area >> 2) * 3 {
            return None;
        }
        let mut tile = node;
        for _ in 3..level {
            let children = self.node_columns.quadrants(tile);
            if children[1..].iter().any(|child| *child != children[0]) {
                return None;
            }
            tile = children[0];
        }
        if !periodic_dense_extinction(self.packed_level_three_word(tile)) {
            return None;
        }
        Some(self.materialize_empty_crop(level - 1, true))
    }

    fn h2_empty_result_level(&mut self, node: NodeId, step_exp: u32) -> Option<u32> {
        let level = self.node_columns.level(node);
        if level < 3 || step_exp == 0 || step_exp > level - 2 {
            return None;
        }
        self.stats.scheduler.h2_guard.attempts += 1;
        self.h2_empty_certified(node).then_some(level - 1)
    }

    fn materialize_empty_crop(&mut self, level: u32, dense: bool) -> NodeId {
        if self.poll_advance_cancellation() {
            return self.dead_leaf;
        }
        let empty = self.empty(level);
        if self.poll_advance_cancellation() {
            return self.dead_leaf;
        }
        if dense {
            #[cfg(all(
                any(test, feature = "experimental-future"),
                feature = "authoritative-d4",
                feature = "packed-leaf"
            ))]
            {
                self.stats.scheduler.frames.periodic_dense_empty_hits += 1;
            }
        } else {
            self.stats.scheduler.h2_guard.hits += 1;
        }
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
            let empty = self.materialize_empty_crop(level, false);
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
    #[cfg(all(feature = "authoritative-d4", feature = "packed-leaf"))]
    use super::periodic_dense_extinction;
    use super::{
        DiscoveredJumpTask, EngineAllocationFailure, HashLifeEngine, ProbeMode, ProbeTable,
        RequiredExt,
    };
    use crate::hashlife::Symmetry;
    use crate::hashlife::scheduler::packed_parent::tile_node;
    use std::sync::{Arc, atomic::AtomicBool};

    #[cfg(all(feature = "authoritative-d4", feature = "packed-leaf"))]
    #[test]
    fn periodic_dense_guard_matches_literal_row_condition_and_physical_frames() {
        for row in 0_u64..256 {
            let bits = row.wrapping_mul(0x0101_0101_0101_0101);
            let expected =
                (0..8).all(|x| (0..3).filter(|d| row & (1 << ((x + d) % 8)) != 0).count() >= 2);
            assert_eq!(periodic_dense_extinction(bits), expected);
        }
        let mut engine = enabled_engine();
        for bits in [0x77df_bfee_77fd_fbee, 0x7ff7_ffed_b7ff_effe] {
            let base = tile_node(&mut engine, bits, 8);
            for frame in Symmetry::ALL {
                let tile = engine.transform_node(base, frame);
                let root = engine.join(tile, tile, tile, tile);
                let root = engine.join(root, root, root, root);
                let expected = engine.empty(4);
                let admissible = periodic_dense_extinction(engine.packed_level_three_word(tile));
                assert_eq!(
                    engine.try_periodic_dense_empty(root, 2),
                    admissible.then_some(expected)
                );
                assert_eq!(engine.advance_pow2(root, 2), expected);
                assert_eq!(engine.try_periodic_dense_empty(root, 4), None);
            }
            let other = engine.transform_node(base, Symmetry::Rotate90);
            if other != base {
                let root = engine.join(base, other, base, base);
                assert_eq!(engine.try_periodic_dense_empty(root, 1), None);
            }
        }
        assert!(!periodic_dense_extinction(0));
    }

    #[cfg(all(feature = "authoritative-d4", feature = "packed-leaf"))]
    #[test]
    fn periodic_dense_guard_dispatches_without_dependency_expansion() {
        let mut engine = HashLifeEngine::default();
        engine.future_state.experimental.h2_empty_guard = false;
        let tile = tile_node(&mut engine, 0x77df_bfee_77fd_fbee, 8);
        let root = engine.join(tile, tile, tile, tile);
        let root = engine.join(root, root, root, root);
        let expected = engine.empty(4);
        let before = engine.stats;
        assert_eq!(engine.advance_pow2(root, 2), expected);
        assert_eq!(
            engine.stats.scheduler.frames.periodic_dense_empty_hits,
            before.scheduler.frames.periodic_dense_empty_hits + 1
        );
        assert_eq!(
            engine.stats.scheduler.scheduler_tasks,
            before.scheduler.scheduler_tasks
        );
        assert_eq!(
            engine.stats.scheduler.h2_guard.hits,
            before.scheduler.h2_guard.hits
        );
        assert_eq!(engine.take_allocation_failure(), None);
    }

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
