//! Request-local recursive task slots. Phase-one lanes retain their slots until
//! phase two finishes; only a fully drained phase-two slot enters the free list.
use super::{CanonicalJumpKey, HashLifeEngine, ProbeTable, TaskRecord};
#[cfg(feature = "pressure-reuse-tasks")]
use super::{NodeId, PendingTask};
#[cfg(feature = "pressure-reuse-tasks")]
use crate::RequiredExt;
#[cfg(feature = "pressure-reuse-tasks")]
use crate::hashlife::Symmetry;

#[cfg(feature = "pressure-reuse-tasks")]
const END: u32 = u32::MAX;

#[cfg(feature = "pressure-reuse-tasks")]
fn link(next: u32) -> TaskRecord {
    TaskRecord {
        physical_to_owner: Symmetry::Identity,
        remaining: u8::MAX,
        task: PendingTask::PhaseTwo {
            next_exp: next,
            nw: NodeId::ZERO,
            ne: NodeId::ZERO,
            sw: NodeId::ZERO,
            se: NodeId::ZERO,
        },
    }
}

#[cfg(feature = "pressure-reuse-tasks")]
fn next_link(record: Option<TaskRecord>) -> Option<u32> {
    match record {
        Some(TaskRecord {
            remaining: u8::MAX,
            task: PendingTask::PhaseTwo { next_exp, .. },
            ..
        }) => Some(next_exp),
        _ => None,
    }
}

impl HashLifeEngine {
    pub(super) fn claim_recursive_task_slot(
        &mut self,
        tasks: &mut Vec<Option<TaskRecord>>,
        keys: &mut Vec<Option<CanonicalJumpKey>>,
    ) -> Option<usize> {
        #[cfg(feature = "pressure-reuse-tasks")]
        {
            if tasks.is_empty()
                && (!self.try_push_transient(tasks, Some(link(END)))
                    || !self.try_push_transient(keys, None))
            {
                return None;
            }
            if let Some(head) = next_link(tasks[0])
                && head != END
            {
                let id = usize::try_from(head).or_invariant("task slot index");
                let next = next_link(tasks[id]).or_invariant("task free link");
                tasks[0] = Some(link(next));
                tasks[id] = None;
                self.record_task_reuse_work();
                return Some(id);
            }
        }
        let id = tasks.len();
        if !self.try_push_transient(tasks, None) || !self.try_push_transient(keys, None) {
            return None;
        }
        Some(id)
    }

    pub(super) fn install_recursive_task(
        &mut self,
        tasks: &mut Vec<Option<TaskRecord>>,
        keys: &mut Vec<Option<CanonicalJumpKey>>,
        index: &mut ProbeTable<CanonicalJumpKey, usize>,
        key: CanonicalJumpKey,
        record: TaskRecord,
    ) -> Option<usize> {
        #[cfg(feature = "pressure-reuse-tasks")]
        {
            let id = self.claim_recursive_task_slot(tasks, keys)?;
            if !self.try_insert_transient_table(index, key, id) {
                return None;
            }
            tasks[id] = Some(record);
            keys[id] = Some(key);
            Some(id)
        }
        #[cfg(not(feature = "pressure-reuse-tasks"))]
        {
            let id = tasks.len();
            if !self.try_insert_transient_table(index, key, id)
                || !self.try_push_transient(tasks, Some(record))
                || !self.try_push_transient(keys, Some(key))
            {
                return None;
            }
            Some(id)
        }
    }

    #[cfg(feature = "pressure-reuse-tasks")]
    fn record_task_reuse_work(&mut self) {
        #[cfg(any(test, feature = "experimental-future"))]
        self.future_state.admission.record_phase_work(
            crate::hashlife::work::WorkPhase::OrdinaryExecution,
            crate::hashlife::work::PrimitiveWorkV1 {
                logical_compare: 4,
                logical_scalar_arithmetic: 1,
                word_load_64: 2,
                word_store_64: 2,
                ..Default::default()
            },
        );
    }

    #[cfg(feature = "pressure-reuse-tasks")]
    pub(super) fn release_recursive_task_slot(
        &mut self,
        tasks: &mut [Option<TaskRecord>],
        id: usize,
    ) {
        let Some(head) = tasks.first().copied().and_then(next_link) else {
            return;
        };
        let Ok(id32) = u32::try_from(id) else {
            return;
        };
        if id32 == END || tasks[id].is_some() {
            return;
        }
        tasks[id] = Some(link(head));
        tasks[0] = Some(link(id32));
        self.record_task_reuse_work();
    }
}

#[cfg(all(test, feature = "pressure-reuse-tasks"))]
mod tests {
    use super::{HashLifeEngine, RequiredExt};

    #[test]
    fn only_released_slots_are_reused() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let mut tasks = Vec::new();
        let mut keys = Vec::new();
        let first = engine
            .claim_recursive_task_slot(&mut tasks, &mut keys)
            .or_invariant("task slot");
        let held = engine
            .claim_recursive_task_slot(&mut tasks, &mut keys)
            .or_invariant("task slot");
        assert_ne!(first, held);
        engine.release_recursive_task_slot(&mut tasks, first);
        // A stale duplicate release must not turn the list into a self-loop.
        engine.release_recursive_task_slot(&mut tasks, first);
        let replacement = engine
            .claim_recursive_task_slot(&mut tasks, &mut keys)
            .or_invariant("task slot");
        assert_eq!(replacement, first);
        assert_ne!(replacement, held);
        let next = engine
            .claim_recursive_task_slot(&mut tasks, &mut keys)
            .or_invariant("slot after duplicate release");
        assert_ne!(next, replacement);
        assert_ne!(next, held);
        assert_eq!(tasks.len(), 4);
        assert_eq!(tasks.len(), keys.len());
        assert_eq!(engine.take_allocation_failure(), None);
    }
}
