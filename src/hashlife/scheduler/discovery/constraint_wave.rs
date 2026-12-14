//! Constraint-first handling of exact-miss recursive discovery lanes.
#[cfg(test)]
use super::ProbeMode;
use super::{CanonicalJumpKey, DiscoveredJumpTask, HashLifeEngine, ProbeTable};

impl HashLifeEngine {
    pub(super) fn complete_constraint_wave(
        &mut self,
        batch: &[DiscoveredJumpTask],
        present: &mut [bool],
        task_index: &ProbeTable<CanonicalJumpKey, usize>,
        action_owners: &super::owners::ActionOwners,
    ) -> bool {
        for (task, ready) in batch.iter().zip(present) {
            if *ready
                || task_index.contains_key(&task.key)
                || action_owners.contains_consumer(task.key)
            {
                continue;
            }
            let level = self.node_columns.level(task.source_node);
            let result = match (level, task.key.step_exp) {
                (4, 1) => self.try_constraint_separator_parent(task.source_node),
                (5, 2) => self.try_deep_constraint_parent(task.source_node),
                (5, 3) => self.try_through_eight_parent(task.source_node),
                _ => None,
            };
            let Some(result) = result else {
                continue;
            };
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return false;
            }
            // Existing publication converts the concrete result into this
            // structural key's canonical frame and populates the active table.
            self.insert_jump_result((task.source_node, task.key.step_exp), result);
            if self.allocation_failed() || self.poll_advance_cancellation() {
                return false;
            }
            *ready = true;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::{HashLifeEngine, ProbeMode, ProbeTable};
    use crate::RequiredExt;
    use crate::hashlife::Symmetry;
    use crate::hashlife::future::POISON_FUTURE_ACQUISITION;
    use crate::hashlife::scheduler::packed_parent::tile_node;

    #[test]
    fn pointed_constraint_wave_publishes_an_adaptable_exact_frame() {
        struct PoisonGuard;
        impl Drop for PoisonGuard {
            fn drop(&mut self) {
                POISON_FUTURE_ACQUISITION.with(|flag| flag.set(false));
            }
        }
        let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(u32::MAX, u64::MAX);
        engine
            .future_state
            .experimental
            .constraint_separator
            .enabled = true;
        engine.future_state.experimental.h2_empty_guard = false;
        let inputs = [
            0xa51b_738e_49c2_3f80,
            0x41f1_609f_d003_a583,
            0x5ca2_e7f9_a15b_9073,
            0x8902_b58a_b308_c051,
        ];
        let children = inputs.map(|bits| tile_node(&mut engine, bits, 8));
        let source = engine.join(children[0], children[1], children[2], children[3]);
        let rotated = engine.transform_node(source, Symmetry::Rotate90);
        let batch = engine.discovered_jump_tasks_from_nodes([source], 1);
        let index = ProbeTable::new(ProbeMode::Mutable);
        let owners = super::super::owners::ActionOwners::new();
        let mut present = [false];
        engine.begin_allocation_transaction(u128::MAX);
        let guard = PoisonGuard;
        POISON_FUTURE_ACQUISITION.with(|flag| flag.set(true));
        assert!(engine.complete_constraint_wave(&batch, &mut present, &index, &owners));
        assert_eq!(present, [true]);
        let original = engine
            .cached_jump_result((source, 1))
            .or_invariant("published original frame");
        let adapted = engine
            .cached_jump_result((rotated, 1))
            .or_invariant("published rotated frame");
        drop(guard);
        let expected = engine.transform_node(original, Symmetry::Rotate90);
        assert_eq!(adapted, expected);
        assert!(engine.stats.result_cache.symmetric_jump_result_cache_hits > 0);
        assert_eq!(engine.stats.scheduler.constraint_separator.hits, 1);
    }
}
