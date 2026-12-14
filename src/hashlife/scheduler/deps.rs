use super::{
    CanonicalJumpKey, DependentEdge, HashLifeEngine, NO_DEPENDENT, ProbeTable, Step0TaskRecord,
    TaskRecord,
};
use crate::hashlife::work::{PrimitiveWorkV1, WorkPhase};

const MEASURE_DEPENDENCY_WORK: bool = cfg!(any(test, feature = "experimental-future"));

fn take_dependents(
    engine: &mut HashLifeEngine,
    table: &mut ProbeTable<CanonicalJumpKey, usize>,
    key: &CanonicalJumpKey,
) -> Option<usize> {
    if !MEASURE_DEPENDENCY_WORK {
        return table.remove(key);
    }
    let (head, receipt) = table.remove_metered(key);
    engine
        .future_state
        .admission
        .record_probe_receipt(WorkPhase::OrdinaryExecution, receipt);
    head
}

fn record_dependency_visit(engine: &mut HashLifeEngine) {
    if MEASURE_DEPENDENCY_WORK {
        engine.future_state.admission.record_phase_work(
            WorkPhase::OrdinaryExecution,
            PrimitiveWorkV1 {
                logical_compare: 2,
                logical_scalar_arithmetic: 1,
                word_load_64: 2,
                word_store_64: 1,
                ..PrimitiveWorkV1::default()
            },
        );
    }
}

// The caller has detached this chain from the table and notified the waiter.
// Edge zero is a free-list header only in buffers initialized by push_dependent.
fn finish_edge(edges: &mut [DependentEdge], head: usize) -> usize {
    let next = edges[head].next;
    #[cfg(feature = "pressure-reuse-edges")]
    if edges[0].task_id == usize::MAX {
        edges[head].next = edges[0].next;
        edges[0].next = head;
    }
    next
}

pub(super) fn notify_dependents(
    engine: &mut HashLifeEngine,
    key: &CanonicalJumpKey,
    tasks: &mut [Option<TaskRecord>],
    dependents: &mut ProbeTable<CanonicalJumpKey, usize>,
    dependent_edges: &mut [DependentEdge],
    ready: &mut Vec<usize>,
) {
    if engine.allocation_failed() {
        return;
    }
    if let Some(mut head) = take_dependents(engine, dependents, key) {
        while head != NO_DEPENDENT {
            record_dependency_visit(engine);
            let waiter_id = dependent_edges[head].task_id;
            let Some(task) = tasks[waiter_id].as_mut() else {
                crate::invariant_failure!(
                    "dependent edge referenced missing recursive task waiter_id={waiter_id}"
                );
            };
            task.remaining -= 1;
            if task.remaining == 0 && !engine.try_push_transient(ready, waiter_id) {
                return;
            }
            head = finish_edge(dependent_edges, head);
        }
    }
}

pub(super) fn notify_step0_dependents(
    engine: &mut HashLifeEngine,
    key: CanonicalJumpKey,
    tasks: &mut [Option<Step0TaskRecord>],
    dependents: &mut ProbeTable<CanonicalJumpKey, usize>,
    dependent_edges: &mut [DependentEdge],
    ready: &mut Vec<usize>,
) {
    if engine.allocation_failed() {
        return;
    }
    if let Some(mut head) = take_dependents(engine, dependents, &key) {
        while head != NO_DEPENDENT {
            record_dependency_visit(engine);
            let waiter_id = dependent_edges[head].task_id;
            let Some(task) = tasks[waiter_id].as_mut() else {
                crate::invariant_failure!(
                    "dependent edge referenced missing step0 task waiter_id={waiter_id}"
                );
            };
            task.remaining -= 1;
            if task.remaining == 0 && !engine.try_push_transient(ready, waiter_id) {
                return;
            }
            head = finish_edge(dependent_edges, head);
        }
    }
}

pub(super) fn push_dependent(
    engine: &mut HashLifeEngine,
    dependents: &mut ProbeTable<CanonicalJumpKey, usize>,
    dependent_edges: &mut Vec<DependentEdge>,
    key: CanonicalJumpKey,
    task_id: usize,
) -> bool {
    let next = if MEASURE_DEPENDENCY_WORK {
        let (next, receipt) = dependents.get_metered(&key);
        engine
            .future_state
            .admission
            .record_probe_receipt(WorkPhase::OrdinaryExecution, receipt);
        next
    } else {
        dependents.get(&key)
    };
    let next = next.unwrap_or(NO_DEPENDENT);
    #[cfg(feature = "pressure-reuse-edges")]
    if dependent_edges.is_empty()
        && !engine.try_push_transient(
            dependent_edges,
            DependentEdge {
                task_id: usize::MAX,
                next: NO_DEPENDENT,
            },
        )
    {
        return false;
    }
    #[cfg(feature = "pressure-reuse-edges")]
    let free = dependent_edges
        .first()
        .filter(|edge| edge.task_id == usize::MAX)
        .map_or(NO_DEPENDENT, |edge| edge.next);
    #[cfg(not(feature = "pressure-reuse-edges"))]
    let free = NO_DEPENDENT;
    let head = if free != NO_DEPENDENT {
        dependent_edges[0].next = dependent_edges[free].next;
        dependent_edges[free] = DependentEdge { task_id, next };
        free
    } else {
        let head = dependent_edges.len();
        if !engine.try_push_transient(dependent_edges, DependentEdge { task_id, next }) {
            return false;
        }
        head
    };
    engine.try_insert_transient_table(dependents, key, head)
}

#[cfg(all(test, feature = "pressure-reuse-edges"))]
mod tests {
    use super::{HashLifeEngine, ProbeTable, TaskRecord, notify_dependents, push_dependent};
    use crate::hashlife::{PendingTask, ProbeMode};

    #[test]
    fn notified_edges_reuse_storage_without_losing_other_waiters() {
        let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(0, 0);
        let source = engine.empty(3);
        let first = engine.canonical_jump_probe((source, 1)).key;
        let second = engine.canonical_jump_probe((source, 2)).key;
        let mut table = ProbeTable::new(ProbeMode::Mutable);
        let mut edges = Vec::new();
        let mut ready = Vec::new();
        let task = || PendingTask::PhaseTwo {
            next_exp: 0,
            nw: source,
            ne: source,
            sw: source,
            se: source,
        };
        let mut tasks = vec![
            Some(TaskRecord {
                physical_to_owner: crate::hashlife::Symmetry::Identity,
                remaining: 2,
                task: task(),
            }),
            Some(TaskRecord {
                physical_to_owner: crate::hashlife::Symmetry::Identity,
                remaining: 1,
                task: task(),
            }),
        ];
        engine.begin_allocation_transaction(u128::MAX);
        assert!(push_dependent(
            &mut engine,
            &mut table,
            &mut edges,
            first,
            0
        ));
        assert!(push_dependent(
            &mut engine,
            &mut table,
            &mut edges,
            second,
            0
        ));
        let length = edges.len();
        notify_dependents(
            &mut engine,
            &first,
            &mut tasks,
            &mut table,
            &mut edges,
            &mut ready,
        );
        assert!(ready.is_empty());
        assert_eq!(tasks[0].as_ref().map(|t| t.remaining), Some(1));
        assert!(push_dependent(
            &mut engine,
            &mut table,
            &mut edges,
            first,
            1
        ));
        assert_eq!(edges.len(), length);
        notify_dependents(
            &mut engine,
            &second,
            &mut tasks,
            &mut table,
            &mut edges,
            &mut ready,
        );
        assert_eq!(ready, [0]);
        assert!(table.get(&first).is_some());
        notify_dependents(
            &mut engine,
            &first,
            &mut tasks,
            &mut table,
            &mut edges,
            &mut ready,
        );
        assert_eq!(ready, [0, 1]);
        assert_eq!(engine.take_allocation_failure(), None);
    }
}
