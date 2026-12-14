use super::{
    DiscoveredJumpTask, HashLifeEngine, NodeId, RecursiveSchedulerState, RequiredExt,
    Step0SchedulerState, push_dependent,
};

impl HashLifeEngine {
    pub(in crate::hashlife::scheduler) fn schedule_recursive_children(
        &mut self,
        child_keys: [DiscoveredJumpTask; 4],
        task_id: usize,
        state: &mut RecursiveSchedulerState<'_>,
    ) {
        let (compacted, unique_count) = self.compact_discovered_jump_tasks(child_keys);
        let chunk_child_states =
            self.build_chunk_child_states(compacted, unique_count, state.task_index);
        for child_state in &chunk_child_states[..unique_count] {
            if child_state.present {
                continue;
            }
            let compacted_child = child_state.compacted;
            let child_task = compacted_child.task;
            let child_key = child_task.key;
            for _ in 0..compacted_child.duplicate_count {
                if !push_dependent(
                    self,
                    state.dependents,
                    state.dependent_edges,
                    child_key,
                    task_id,
                ) {
                    return;
                }
                state.tasks[task_id]
                    .as_mut()
                    .or_invariant("required value")
                    .remaining += 1;
            }
            if !child_state.blocked && !self.try_push_transient(state.discover, child_task) {
                return;
            }
        }
    }

    pub(in crate::hashlife::scheduler) fn schedule_step0_children(
        &mut self,
        child_nodes: [NodeId; 4],
        task_id: usize,
        state: &mut Step0SchedulerState<'_>,
    ) {
        let child_keys = self.discovered_jump_tasks_from_nodes(child_nodes, 0);
        let (compacted, unique_count) = self.compact_discovered_jump_tasks(child_keys);
        let chunk_child_states =
            self.build_chunk_child_states(compacted, unique_count, state.task_index);
        for child_state in &chunk_child_states[..unique_count] {
            if child_state.present {
                continue;
            }
            let compacted_child = child_state.compacted;
            let child_task = compacted_child.task;
            let child_key = child_task.key;
            for _ in 0..compacted_child.duplicate_count {
                if !push_dependent(
                    self,
                    state.dependents,
                    state.dependent_edges,
                    child_key,
                    task_id,
                ) {
                    return;
                }
                state.tasks[task_id]
                    .as_mut()
                    .or_invariant("required value")
                    .remaining += 1;
            }
            if !child_state.blocked && !self.try_push_transient(state.discover, child_task) {
                return;
            }
        }
    }
}
