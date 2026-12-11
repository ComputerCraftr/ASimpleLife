use super::*;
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

pub(super) fn notify_dependents(
    engine: &mut HashLifeEngine,
    key: &CanonicalJumpKey,
    tasks: &mut [Option<TaskRecord>],
    dependents: &mut ProbeTable<CanonicalJumpKey, usize>,
    dependent_edges: &[DependentEdge],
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
            head = dependent_edges[head].next;
        }
    }
}

pub(super) fn notify_step0_dependents(
    engine: &mut HashLifeEngine,
    key: CanonicalJumpKey,
    tasks: &mut [Option<Step0TaskRecord>],
    dependents: &mut ProbeTable<CanonicalJumpKey, usize>,
    dependent_edges: &[DependentEdge],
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
            head = dependent_edges[head].next;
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
    let head = dependent_edges.len();
    if !engine.try_push_transient(dependent_edges, DependentEdge { task_id, next }) {
        return false;
    }
    engine.try_insert_transient_table(dependents, key, head)
}
