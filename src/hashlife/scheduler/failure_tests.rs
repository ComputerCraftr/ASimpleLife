use super::{
    DependentEdge, EngineAllocationFailure, HashLifeEngine, NO_DEPENDENT, PendingTask, ProbeKey,
    ProbeMode, ProbeTable, RecursiveSchedulerState, SimdProvisionalInputs, SimdProvisionalPayload,
    SimdProvisionalRecord, TaskRecord,
};
use crate::RequiredExt;
use crate::hashlife::Symmetry;

#[test]
fn mandatory_jump_publication_failure_does_not_notify_dependents() {
    let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(0, 0);
    let source = engine.empty(3);
    let probe = engine.canonical_jump_probe((source, 1));
    let provisional = SimdProvisionalRecord {
        physical_to_owner: Symmetry::Identity,
        cache_key: probe.key,
        level: probe.key.structural.level,
        inputs: SimdProvisionalInputs::Four {
            nodes: [source; 4],
            populations: [0; 4],
        },
        payload: SimdProvisionalPayload::PhaseTwo,
    };

    // Warm canonical phase-2 publication once so the later failure is the
    // active jump-table growth, not an unrelated canonicalization miss.
    let mut warm_candidates = vec![provisional];
    let mut warm_discover = Vec::new();
    let mut warm_task_index = ProbeTable::new(ProbeMode::Mutable);
    let mut warm_tasks = Vec::new();
    let mut warm_task_keys = Vec::new();
    let mut warm_dependents = ProbeTable::new(ProbeMode::Mutable);
    let mut warm_edges = Vec::new();
    let mut warm_ready = Vec::new();
    engine.begin_allocation_transaction(u128::MAX);
    engine.flush_recursive_kernel_candidates(
        true,
        &mut warm_candidates,
        &mut RecursiveSchedulerState {
            discover: &mut warm_discover,
            task_index: &mut warm_task_index,
            tasks: &mut warm_tasks,
            task_keys: &mut warm_task_keys,
            dependents: &mut warm_dependents,
            dependent_edges: &mut warm_edges,
            ready: &mut warm_ready,
        },
    );
    assert!(!engine.allocation_failed());
    assert_eq!(engine.take_allocation_failure(), None);
    engine.active_jump_results.release_storage();
    engine.result_caches.jump.release_storage();

    // Keep scheduler-side state usable without charging the engine transaction.
    let mut tasks = vec![Some(TaskRecord {
        physical_to_owner: Symmetry::Identity,
        remaining: 1,
        task: PendingTask::PhaseTwo {
            next_exp: 0,
            nw: source,
            ne: source,
            sw: source,
            se: source,
        },
    })];
    let mut task_index = ProbeTable::new(ProbeMode::Mutable);
    let mut task_keys = vec![Some(probe.key)];
    let mut dependents = ProbeTable::new(ProbeMode::Mutable);
    dependents.insert(probe.key, 0);
    let mut dependent_edges = vec![DependentEdge {
        task_id: 0,
        next: NO_DEPENDENT,
    }];
    let mut ready = Vec::with_capacity(1);
    let expected = engine.empty(provisional.level - 1);
    let mut discover = Vec::new();

    // Prewarming keeps canonical probing out of the failure being tested. The
    // active result table is then forced to grow, but no growth budget remains.
    let requested_bytes = engine
        .active_jump_results
        .reservation_bytes_for_insert_with_fingerprint(&probe.key, probe.key.fingerprint())
        .or_invariant("active result insertion should have a bounded reservation");
    assert!(requested_bytes > 0);
    let retained = super::super::memory::wide_allocated_bytes(engine.allocated_bytes());
    #[cfg(feature = "pressure-result-reclaim")]
    let limit = retained + requested_bytes
        - engine.canonical_caches.releasable_mapping_bytes()
        - engine.result_caches.allocated_bytes() as u128
        - 1;
    #[cfg(not(feature = "pressure-result-reclaim"))]
    let limit = retained + requested_bytes
        - engine.canonical_caches.releasable_mapping_bytes()
        - engine.result_caches.releasable_secondary_bytes()
        - 1;
    engine.begin_allocation_transaction(limit);

    let mut candidates = vec![provisional];
    engine.flush_recursive_kernel_candidates(
        true,
        &mut candidates,
        &mut RecursiveSchedulerState {
            discover: &mut discover,
            task_index: &mut task_index,
            tasks: &mut tasks,
            task_keys: &mut task_keys,
            dependents: &mut dependents,
            dependent_edges: &mut dependent_edges,
            ready: &mut ready,
        },
    );

    assert!(engine.allocation_failed());
    assert!(
        ready.is_empty(),
        "unpublished result notified its dependent"
    );
    assert_eq!(tasks[0].as_ref().map(|task| task.remaining), Some(1));
    assert_eq!(dependents.get(&probe.key), Some(0));
    assert_eq!(engine.active_jump_results.len(), 0);
    assert_eq!(engine.result_caches.jump.len(), 0);
    assert!(matches!(
        engine.take_allocation_failure(),
        Some(EngineAllocationFailure::Allocation { requested_bytes: bytes })
            if bytes == requested_bytes
    ));

    let mut retry_candidates = vec![provisional];
    engine.begin_allocation_transaction(u128::MAX);
    engine.flush_recursive_kernel_candidates(
        true,
        &mut retry_candidates,
        &mut RecursiveSchedulerState {
            discover: &mut discover,
            task_index: &mut task_index,
            tasks: &mut tasks,
            task_keys: &mut task_keys,
            dependents: &mut dependents,
            dependent_edges: &mut dependent_edges,
            ready: &mut ready,
        },
    );

    assert_eq!(engine.take_allocation_failure(), None);
    assert_eq!(ready, [0]);
    assert_eq!(tasks[0].as_ref().map(|task| task.remaining), Some(0));
    assert_eq!(dependents.get(&probe.key), None);
    assert_eq!(engine.active_jump_results.len(), 1);
    assert_eq!(engine.cached_jump_result((source, 1)), Some(expected));
}
