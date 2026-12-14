use super::{
    CanonicalJumpKey, CanonicalNodeIdentity, CanonicalStructKey, ChunkChildState,
    CompactedDiscoveredTask, DISCOVER_BATCH, DependentEdge, DiscoveredJumpTask, HashLifeEngine,
    JoinIntent, JumpQuery, NO_DEPENDENT, NodeId, PackedNodeKey, PackedSymmetryKey, PendingTask,
    Phase1CommitLane, Phase1ReadyLane, Phase2CommitLane, Phase2ReadyLane, ProbeKey, ProbeTable,
    RecursiveParentBatchRecord, RecursiveParentChildRef, SIMD_BATCH_LANES, SimdBatchResult,
    SimdLaneResult, SimdProvisionalInputs, SimdProvisionalPayload, SimdProvisionalRecord,
    Step0LaneDispatch, Step0TaskRecord, TaskRecord,
};
#[cfg(test)]
use super::{CanonicalShapeId, EngineAllocationFailure, ProbeMode};

mod deps;
mod discovery;
#[cfg(test)]
pub(in crate::hashlife) use discovery::POISON_DEPENDENCY_EXPANSION;
#[cfg(test)]
mod failure_tests;
mod flush;
pub(in crate::hashlife) mod packed_parent;
mod task_slots;

// (ordered separator, packed H1)
pub(in crate::hashlife) const DEFAULT_EXACT_JOINS: (bool, bool) = (true, true);

pub(super) struct RecursiveSchedulerState<'a> {
    pub(super) discover: &'a mut Vec<DiscoveredJumpTask>,
    pub(super) task_index: &'a mut ProbeTable<CanonicalJumpKey, usize>,
    pub(super) tasks: &'a mut Vec<Option<TaskRecord>>,
    pub(super) task_keys: &'a mut Vec<Option<CanonicalJumpKey>>,
    pub(super) dependents: &'a mut ProbeTable<CanonicalJumpKey, usize>,
    pub(super) dependent_edges: &'a mut Vec<DependentEdge>,
    pub(super) ready: &'a mut Vec<usize>,
}

pub(super) struct Step0SchedulerState<'a> {
    pub(super) discover: &'a mut Vec<DiscoveredJumpTask>,
    pub(super) task_index: &'a mut ProbeTable<CanonicalJumpKey, usize>,
    pub(super) tasks: &'a mut Vec<Option<Step0TaskRecord>>,
    pub(super) task_keys: &'a mut Vec<Option<CanonicalJumpKey>>,
    pub(super) dependents: &'a mut ProbeTable<CanonicalJumpKey, usize>,
    pub(super) dependent_edges: &'a mut Vec<DependentEdge>,
    pub(super) ready: &'a mut Vec<usize>,
}

impl HashLifeEngine {
    pub(super) fn advance_power_of_two_recursive(
        &mut self,
        root_node: NodeId,
        root_step_exp: u32,
    ) -> NodeId {
        self.advance_power_of_two_recursive_impl(root_node, root_step_exp)
    }

    pub(super) fn advance_one_generation_centered(&mut self, root_node: NodeId) -> NodeId {
        self.advance_one_generation_centered_impl(root_node)
    }
}

#[cfg(feature = "reserved-gc-step")]
pub(in crate::hashlife) fn pressure_crop(input: [u16; 4]) -> u16 {
    packed_parent::packed_parent_h1(input)
}

#[cfg(test)]
mod tests {
    use super::{
        CanonicalJumpKey, CanonicalShapeId, CanonicalStructKey, EngineAllocationFailure,
        HashLifeEngine, NO_DEPENDENT, ProbeMode, ProbeTable, deps,
    };
    use crate::RequiredExt;

    #[test]
    fn dependent_lookup_records_observed_probe_work() {
        let mut engine = HashLifeEngine::default();
        let mut table =
            ProbeTable::try_with_capacity(ProbeMode::Scratch, 8).or_invariant("table allocation");
        let mut edges = Vec::new();
        let key = CanonicalJumpKey {
            structural: CanonicalStructKey::synthetic(2, [CanonicalShapeId::from_raw(0); 4]),
            step_exp: 0,
            symmetry_admitted: false,
        };
        let before = engine.future_state.admission.work_snapshot();
        assert!(deps::push_dependent(
            &mut engine,
            &mut table,
            &mut edges,
            key,
            0
        ));
        assert!(deps::push_dependent(
            &mut engine,
            &mut table,
            &mut edges,
            key,
            1
        ));
        let head = table.get(&key).or_invariant("registered dependency chain");
        assert_eq!(edges[head].task_id, 1);
        let first = edges[head].next;
        assert_eq!(edges[first].task_id, 0);
        assert_eq!(edges[first].next, NO_DEPENDENT);
        let after = engine.future_state.admission.work_snapshot();
        let phase = crate::hashlife::future::promotion::WorkPhaseV1::OrdinaryExecution;
        assert!(
            after
                .phase(phase)
                .scalar_equivalent_total()
                .or_invariant("work total fits")
                > before
                    .phase(phase)
                    .scalar_equivalent_total()
                    .or_invariant("work total fits")
        );
        assert!(!after.is_complete());
    }

    #[test]
    fn transient_scheduler_vector_growth_fails_before_mutation() {
        let mut engine = HashLifeEngine::default();
        let retained = super::super::memory::wide_allocated_bytes(engine.allocated_bytes());
        engine.begin_allocation_transaction(retained + std::mem::size_of::<u64>() as u128);
        let mut values = engine
            .try_transient_vec::<u64>(1)
            .or_invariant("one scheduler lane should fit");
        values.push(7);

        assert!(
            !engine.try_push_transient(&mut values, 9),
            "growth beyond the transaction budget unexpectedly succeeded"
        );
        assert_eq!(values, [7], "failed growth mutated scheduler state");
        assert!(
            matches!(
                engine.take_allocation_failure(),
                Some(EngineAllocationFailure::Allocation { .. })
            ),
            "failed scheduler growth did not report typed allocation failure"
        );
    }

    #[test]
    fn transient_scheduler_table_rehash_fails_before_insertion() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let mut table = engine
            .try_transient_probe_table::<CanonicalJumpKey, usize>(8)
            .or_invariant("scheduler table should allocate");
        let table_capacity = table.capacity();
        for index in 0..table_capacity {
            let index = u32::try_from(index).or_invariant("test table capacity should fit u32");
            let key = CanonicalJumpKey {
                structural: CanonicalStructKey::synthetic(
                    index + 2,
                    [CanonicalShapeId::from_raw(index); 4],
                ),
                step_exp: 0,
                symmetry_admitted: false,
            };
            assert!(engine.try_insert_transient_table(
                &mut table,
                key,
                usize::try_from(index).or_invariant("test index should fit usize")
            ));
        }
        engine.take_allocation_failure();
        let retained = super::super::memory::wide_allocated_bytes(engine.allocated_bytes());
        engine.begin_allocation_transaction(retained);
        let before = table.len();
        assert_eq!(before, table_capacity, "fixture must fill the table");
        let key = CanonicalJumpKey {
            structural: CanonicalStructKey::synthetic(99, [CanonicalShapeId::from_raw(99); 4]),
            step_exp: 0,
            symmetry_admitted: false,
        };

        assert!(!engine.try_insert_transient_table(&mut table, key, 99));
        assert_eq!(table.len(), before, "failed rehash inserted a task");
    }
}
