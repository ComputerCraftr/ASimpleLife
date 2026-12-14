use super::deps::{notify_dependents, notify_step0_dependents, push_dependent};
use super::{
    CanonicalJumpKey, DISCOVER_BATCH, DependentEdge, DiscoveredJumpTask, HashLifeEngine, NodeId,
    PendingTask, Phase1ReadyLane, Phase2ReadyLane, RecursiveParentBatchRecord,
    RecursiveParentChildRef, RecursiveSchedulerState, SIMD_BATCH_LANES, SimdProvisionalRecord,
    Step0SchedulerState, Step0TaskRecord, TaskRecord,
};
use super::{
    CanonicalNodeIdentity, CanonicalStructKey, ChunkChildState, CompactedDiscoveredTask, JumpQuery,
    PackedNodeKey, PackedSymmetryKey, ProbeKey, ProbeTable, SimdProvisionalPayload,
};
#[cfg(test)]
use super::{EngineAllocationFailure, ProbeMode};
use crate::RequiredExt;
use crate::hashlife::Symmetry;

mod arena;
#[cfg(any(test, feature = "experimental-future"))]
mod constraint_wave;
mod h2_empty;
mod owners;
#[cfg(any(test, feature = "experimental-future"))]
pub(super) mod packed;
mod schedule;
mod spatial;
#[cfg(test)]
std::thread_local! {
    pub(in crate::hashlife) static POISON_DEPENDENCY_EXPANSION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl HashLifeEngine {
    fn advance_power_of_two_recursive_in_scope<const SPATIAL: bool>(
        &mut self,
        root_node: NodeId,
        root_step_exp: u32,
    ) -> NodeId {
        let root_key = (root_node, root_step_exp);
        if let Some(result) = self.dispatch_packed_parent_h1(root_node, root_step_exp) {
            self.insert_jump_result(root_key, result);
            if !self.allocation_failed() {
                self.stats.scheduler.packed_parent_cold_joins += 1;
            }
            return result;
        }
        #[cfg(test)]
        POISON_DEPENDENCY_EXPANSION.with(|poison| {
            assert!(
                !poison.get() || self.node_columns.level(root_node) != 4 || root_step_exp != 1,
                "eligible dependency expansion was poisoned"
            );
        });
        let level = self.node_columns.level(root_node) as usize;
        let task_capacity = 1usize << level.saturating_sub(root_step_exp as usize + 1).min(10);
        let Some(mut discover) = self.try_transient_vec(task_capacity.max(8)) else {
            return self.dead_leaf;
        };
        let root_jump_probe = self.canonical_jump_probe((root_node, root_step_exp));
        if self.poll_advance_cancellation() {
            return self.dead_leaf;
        }
        discover.push(DiscoveredJumpTask {
            key: root_jump_probe.key,
            source_node: root_node,
            canonical_packed: Some(root_jump_probe.node.packed),
        });
        let Some(mut task_index) = self.try_transient_probe_table(task_capacity) else {
            return self.dead_leaf;
        };
        let Some(mut tasks) = self.try_transient_vec::<Option<TaskRecord>>(task_capacity) else {
            return self.dead_leaf;
        };
        let Some(mut task_keys) = self.try_transient_vec::<Option<CanonicalJumpKey>>(task_capacity)
        else {
            return self.dead_leaf;
        };
        let Some(mut dependents) = self.try_transient_probe_table(task_capacity) else {
            return self.dead_leaf;
        };
        let Some(mut dependent_edges) =
            self.try_transient_vec::<DependentEdge>(task_capacity.saturating_mul(4))
        else {
            return self.dead_leaf;
        };
        let Some(mut ready) = self.try_transient_vec::<usize>(task_capacity) else {
            return self.dead_leaf;
        };
        let mut batch = [DiscoveredJumpTask {
            key: CanonicalJumpKey::empty(),
            source_node: NodeId::ZERO,
            canonical_packed: None,
        }; DISCOVER_BATCH];
        let mut batch_keys = [CanonicalJumpKey::empty(); DISCOVER_BATCH];
        let mut action_owners = owners::ActionOwners::new();
        let Some(mut phase_one_candidates) =
            self.try_transient_vec::<SimdProvisionalRecord>(SIMD_BATCH_LANES)
        else {
            return self.dead_leaf;
        };
        let Some(mut phase_two_candidates) =
            self.try_transient_vec::<SimdProvisionalRecord>(SIMD_BATCH_LANES)
        else {
            return self.dead_leaf;
        };
        let mut phase1_ready = [Phase1ReadyLane {
            physical_to_owner: Symmetry::Identity,
            task_id: 0,
            key: CanonicalJumpKey::empty(),
            next_exp: 0,
            inputs: [NodeId::ZERO; 9],
        }; SIMD_BATCH_LANES];
        let mut phase1_pending = 0usize;
        let mut phase2_ready = [Phase2ReadyLane {
            physical_to_owner: Symmetry::Identity,
            key: CanonicalJumpKey::empty(),
            next_exp: 0,
            inputs: [NodeId::ZERO; 4],
        }; SIMD_BATCH_LANES];
        let mut phase2_pending = 0usize;
        let Some(mut parent_child_arena) =
            self.try_transient_vec::<RecursiveParentChildRef>(DISCOVER_BATCH * 9)
        else {
            return self.dead_leaf;
        };

        let Some(mut parent_records) =
            self.try_transient_vec::<RecursiveParentBatchRecord>(DISCOVER_BATCH)
        else {
            return self.dead_leaf;
        };
        #[cfg(all(
            any(test, feature = "experimental-future"),
            feature = "packed-leaf",
            feature = "authoritative-d4"
        ))]
        let mut miter_peer = None;
        loop {
            if self.poll_advance_cancellation() {
                return self.dead_leaf;
            }
            while !discover.is_empty() {
                if self.poll_advance_cancellation() {
                    return self.dead_leaf;
                }
                let batch_len =
                    Self::drain_discover_batch(&mut discover, &mut batch, &mut batch_keys);
                parent_records.clear();
                let mut base_tasks = [batch[0]; SIMD_BATCH_LANES];
                let mut base_nodes = [self.dead_leaf; SIMD_BATCH_LANES];
                let mut projected = [batch[0]; SIMD_BATCH_LANES];
                let mut projected_count = 0;
                let mut base_count = 0;
                let mut discovered_present =
                    self.probe_jump_cache_presence_batch(&batch_keys, batch_len);
                if self.future_state.h2_guard_enabled()
                    && !self.complete_h2_empty_wave(
                        &batch[..batch_len],
                        &mut discovered_present[..batch_len],
                        &task_index,
                    )
                {
                    return self.dead_leaf;
                }
                #[cfg(any(test, feature = "experimental-future"))]
                if (self.future_state.experimental.constraint_separator.enabled
                    || self
                        .future_state
                        .experimental
                        .constraint_separator
                        .miter_fullcrop)
                    && !self.complete_constraint_wave(
                        &batch[..batch_len],
                        &mut discovered_present[..batch_len],
                        &task_index,
                        &action_owners,
                        #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
                        miter_peer,
                        #[cfg(not(all(feature = "packed-leaf", feature = "authoritative-d4")))]
                        None,
                    )
                {
                    return self.dead_leaf;
                }
                #[cfg(any(test, feature = "experimental-future"))]
                let packed_handled = if self.packed_future_discovery_enabled()
                    && discovered_present[..batch_len]
                        .iter()
                        .any(|present| !present)
                {
                    let mut present = discovered_present;
                    for (lane, task) in batch[..batch_len].iter().enumerate() {
                        if action_owners.contains_consumer(task.key) {
                            present[lane] = true;
                        }
                    }
                    let mut handled = match self.probe_packed_discovery_wave(
                        &batch[..batch_len],
                        &present[..batch_len],
                        &mut RecursiveSchedulerState {
                            discover: &mut discover,
                            task_index: &mut task_index,
                            tasks: &mut tasks,
                            task_keys: &mut task_keys,
                            dependents: &mut dependents,
                            dependent_edges: &mut dependent_edges,
                            ready: &mut ready,
                        },
                    ) {
                        Some(handled) => handled,
                        None => return self.dead_leaf,
                    };
                    for lane in 0..batch_len {
                        handled[lane] |= present[lane] && !discovered_present[lane];
                    }
                    handled
                } else {
                    [false; DISCOVER_BATCH]
                };
                for (lane, discovered_task) in batch[..batch_len].iter().enumerate() {
                    #[cfg(any(test, feature = "experimental-future"))]
                    if packed_handled[lane] {
                        continue;
                    }
                    let discovered = *discovered_task;
                    let canonical_task = discovered.key;
                    let discovered_node = discovered.source_node;
                    let discovered_step_exp = canonical_task.step_exp;
                    if discovered_present[lane] {
                        self.stats.scheduler.simd_disabled_fast_exits += 1;
                        notify_dependents(
                            self,
                            &canonical_task,
                            &mut tasks,
                            &mut dependents,
                            &mut dependent_edges,
                            &mut ready,
                        );
                        if self.allocation_failed() || self.poll_advance_cancellation() {
                            return self.dead_leaf;
                        }
                        continue;
                    }
                    if task_index.contains_key(&canonical_task) {
                        continue;
                    }
                    if action_owners.claim(self, canonical_task) {
                        continue;
                    }

                    let discovered_level = self.node_columns.level(discovered_node);
                    #[cfg(test)]
                    POISON_DEPENDENCY_EXPANSION.with(|poison| {
                        assert!(
                            !poison.get() || discovered_level != 4 || discovered_step_exp != 1,
                            "eligible wave dependency expansion was poisoned"
                        );
                    });
                    #[cfg(test)]
                    crate::hashlife::future::POISON_DEEP_KEY.with(|poison| {
                        assert_ne!(
                            poison.get(),
                            Some(canonical_task),
                            "deep dependency expansion was poisoned"
                        )
                    });
                    let discovered_population = self.node_columns.population(discovered_node);
                    assert!(discovered_level >= 2);

                    if discovered_population == 0 {
                        self.stats.scheduler.simd_disabled_fast_exits += 1;
                        let result = self.empty(discovered_level - 1);
                        self.complete_recursive_fast_exit(
                            discovered,
                            result,
                            &mut tasks,
                            &mut dependents,
                            &mut dependent_edges,
                            &mut ready,
                        );
                        continue;
                    }

                    if discovered_level == 2 {
                        debug_assert_eq!(discovered_step_exp, 0);
                        base_tasks[base_count] = discovered;
                        base_nodes[base_count] = discovered_node;
                        base_count += 1;
                        continue;
                    }

                    if let Some(result) = self
                        .dispatch_packed_parent_h1(discovered_node, discovered_step_exp)
                        .or_else(|| {
                            self.spatial_four_tick(discovered_node, discovered_step_exp, level)
                        })
                    {
                        self.complete_recursive_fast_exit(
                            discovered,
                            result,
                            &mut tasks,
                            &mut dependents,
                            &mut dependent_edges,
                            &mut ready,
                        );
                        if !self.allocation_failed() {
                            self.stats.scheduler.packed_parent_cold_joins += 1;
                        }
                        continue;
                    }

                    if discovered_step_exp == 0 {
                        self.stats.scheduler.simd_disabled_fast_exits += 1;
                        let result = self.advance_one_generation_centered(discovered_node);
                        self.complete_recursive_fast_exit(
                            discovered,
                            result,
                            &mut tasks,
                            &mut dependents,
                            &mut dependent_edges,
                            &mut ready,
                        );
                        continue;
                    }

                    if SPATIAL && discovered_step_exp <= discovered_level - 3 {
                        if !projected[..projected_count]
                            .iter()
                            .any(|item| item.key == canonical_task)
                        {
                            projected[projected_count] = discovered;
                            projected_count += 1;
                        }
                        continue;
                    }
                    if !self.try_push_transient(
                        &mut parent_records,
                        RecursiveParentBatchRecord {
                            discovered,
                            next_exp: discovered_step_exp - 1,
                            overlaps: [NodeId::ZERO; 9],
                            child_arena_start: 0,
                            child_arena_len: 0,
                        },
                    ) {
                        return self.dead_leaf;
                    }
                }

                if projected_count != 0
                    && !self.schedule_spatial_batch(
                        &projected[..projected_count],
                        &mut phase_one_candidates,
                        &mut RecursiveSchedulerState {
                            discover: &mut discover,
                            task_index: &mut task_index,
                            tasks: &mut tasks,
                            task_keys: &mut task_keys,
                            dependents: &mut dependents,
                            dependent_edges: &mut dependent_edges,
                            ready: &mut ready,
                        },
                    )
                {
                    return self.dead_leaf;
                }
                if base_count != 0 {
                    #[cfg(any(test, feature = "experimental-future"))]
                    if self
                        .future_state
                        .experimental
                        .constraint_separator
                        .miter_fullcrop
                    {
                        let stats = &mut self.stats.scheduler.constraint_separator;
                        stats.miter_base_batches += 1;
                        stats.miter_max_base_batch = stats.miter_max_base_batch.max(base_count);
                    }
                    #[cfg(all(
                        any(test, feature = "experimental-future"),
                        feature = "packed-leaf",
                        feature = "authoritative-d4"
                    ))]
                    let (base_results, miter_aliases) = if self
                        .future_state
                        .experimental
                        .constraint_separator
                        .miter_fullcrop
                        && base_count > 1
                    {
                        let Some(result) =
                            self.miter_base_batch(&base_tasks, base_nodes, base_count)
                        else {
                            return self.dead_leaf;
                        };
                        result
                    } else {
                        (
                            self.base_transition_batch(base_nodes, base_count),
                            [None; SIMD_BATCH_LANES],
                        )
                    };
                    #[cfg(not(all(
                        any(test, feature = "experimental-future"),
                        feature = "packed-leaf",
                        feature = "authoritative-d4"
                    )))]
                    let base_results = self.base_transition_batch(base_nodes, base_count);
                    for lane in 0..base_count {
                        #[cfg(all(
                            any(test, feature = "experimental-future"),
                            feature = "packed-leaf",
                            feature = "authoritative-d4"
                        ))]
                        if let Some(physical) = miter_aliases[lane] {
                            if !self.publish_miter_action(base_tasks[lane], physical) {
                                return self.dead_leaf;
                            }
                            notify_dependents(
                                self,
                                &base_tasks[lane].key,
                                &mut tasks,
                                &mut dependents,
                                &mut dependent_edges,
                                &mut ready,
                            );
                            self.stats.scheduler.scheduler_ready_max =
                                self.stats.scheduler.scheduler_ready_max.max(ready.len());
                            if self.allocation_failed() || self.poll_advance_cancellation() {
                                return self.dead_leaf;
                            }
                            continue;
                        }
                        self.complete_recursive_fast_exit(
                            base_tasks[lane],
                            base_results[lane],
                            &mut tasks,
                            &mut dependents,
                            &mut dependent_edges,
                            &mut ready,
                        );
                        #[cfg(all(
                            any(test, feature = "experimental-future"),
                            feature = "packed-leaf",
                            feature = "authoritative-d4"
                        ))]
                        if self
                            .future_state
                            .experimental
                            .constraint_separator
                            .miter_fullcrop
                            && !self.allocation_failed()
                        {
                            miter_peer = Some(constraint_wave::MiterPeer::capture(
                                self,
                                base_tasks[lane],
                                base_results[lane],
                            ));
                            self.stats
                                .scheduler
                                .constraint_separator
                                .miter_peer_captures += 1;
                        }
                    }
                }

                if !parent_records.is_empty() {
                    self.stats.simd.recursive_overlap_batch_batches += 1;
                    self.stats.simd.recursive_overlap_batch_lanes += parent_records.len();
                    self.stats.scheduler.cache_probe_batches += 1;
                    self.stats.scheduler.scheduler_probe_batches += 1;
                    self.stats.simd.overlap_prep_batches += 1;
                    if !self.probe_and_attach_recursive_parent_overlaps(&mut parent_records) {
                        return self.dead_leaf;
                    }
                    const CHILD_CHUNK: usize = DISCOVER_BATCH * 9;
                    let (mut chunk_child_states, _) = self
                        .build_recursive_parent_chunk_child_states::<CHILD_CHUNK>(
                            &mut parent_records,
                            &task_index,
                            &mut parent_child_arena,
                        );
                    for record in &parent_records {
                        let canonical_task = record.discovered.key;
                        let [q00, q01, q02, q10, q11, q12, q20, q21, q22] = record.overlaps;
                        self.stats.scheduler.scheduler_tasks += 1;
                        let frame = self.step0_physical_to_owner(record.discovered);
                        let task_record = TaskRecord {
                            physical_to_owner: frame,
                            remaining: 0,
                            task: PendingTask::PhaseOne {
                                next_exp: record.next_exp,
                                a: q00,
                                b: q01,
                                c: q02,
                                d: q10,
                                e: q11,
                                f: q12,
                                g: q20,
                                h: q21,
                                i: q22,
                            },
                        };
                        let Some(task_id) = self.install_recursive_task(
                            &mut tasks,
                            &mut task_keys,
                            &mut task_index,
                            canonical_task,
                            task_record,
                        ) else {
                            return self.dead_leaf;
                        };
                        let task = tasks[task_id].as_mut().or_invariant("required value");
                        let child_range_start = usize::from(record.child_arena_start);
                        let child_range_end =
                            child_range_start + usize::from(record.child_arena_len);
                        for child_ref in &parent_child_arena[child_range_start..child_range_end] {
                            let chunk_index = usize::from(child_ref.query_index);
                            let child_task = chunk_child_states[chunk_index].compacted.task;
                            let child_key = child_task.key;
                            if chunk_child_states[chunk_index].present {
                                continue;
                            }
                            for _ in 0..child_ref.duplicate_count {
                                if !push_dependent(
                                    self,
                                    &mut dependents,
                                    &mut dependent_edges,
                                    child_key,
                                    task_id,
                                ) {
                                    return self.dead_leaf;
                                }
                                task.remaining += 1;
                            }
                            if !chunk_child_states[chunk_index].blocked
                                && !chunk_child_states[chunk_index].enqueued
                            {
                                if !self.try_push_transient(&mut discover, child_task) {
                                    return self.dead_leaf;
                                }
                                chunk_child_states[chunk_index].enqueued = true;
                            }
                        }
                        if task.remaining == 0 {
                            if !self.try_push_transient(&mut ready, task_id) {
                                return self.dead_leaf;
                            }
                            self.stats.scheduler.phase1_ready_max =
                                self.stats.scheduler.phase1_ready_max.max(ready.len());
                            self.stats.scheduler.scheduler_ready_max =
                                self.stats.scheduler.scheduler_ready_max.max(ready.len());
                        }
                    }
                }
            }

            if action_owners
                .resolve_recursive(
                    self,
                    &mut RecursiveSchedulerState {
                        discover: &mut discover,
                        task_index: &mut task_index,
                        tasks: &mut tasks,
                        task_keys: &mut task_keys,
                        dependents: &mut dependents,
                        dependent_edges: &mut dependent_edges,
                        ready: &mut ready,
                    },
                )
                .is_none()
            {
                return self.dead_leaf;
            }
            if let Some(result) = self.cached_jump_result(root_key) {
                if self.poll_advance_cancellation() {
                    return self.dead_leaf;
                }
                return result;
            }
            if self.poll_advance_cancellation() {
                return self.dead_leaf;
            }

            if ready.is_empty() {
                self.stats.scheduler.dependency_stalls += 1;
                crate::invariant_failure!(
                    "hashlife recursive dependency resolution stalled root={root_node:?} step_exp={root_step_exp} pending={} ready={} cache={}",
                    task_index.len(),
                    ready.len(),
                    self.result_caches.jump.len(),
                );
            }

            while let Some(task_id) = ready.pop() {
                let Some(task) = tasks[task_id].take() else {
                    crate::invariant_failure!(
                        "drained recursive task missing state for task_id={task_id}"
                    );
                };
                match task.task {
                    PendingTask::PhaseOne {
                        next_exp,
                        a: q00,
                        b: q01,
                        c: q02,
                        d: q10,
                        e: q11,
                        f: q12,
                        g: q20,
                        h: q21,
                        i: q22,
                    } => {
                        debug_assert_eq!(task.remaining, 0);
                        let parent_key = task_keys[task_id].take();
                        let task_key = parent_key.unwrap_or_else(|| {
                            crate::invariant_failure!(
                                "phase1 task missing key for task_id={task_id}"
                            )
                        });
                        task_index.remove(&task_key);
                        phase1_ready[phase1_pending] = Phase1ReadyLane {
                            physical_to_owner: task.physical_to_owner,
                            task_id,
                            key: task_key,
                            next_exp,
                            inputs: [q00, q01, q02, q10, q11, q12, q20, q21, q22],
                        };
                        phase1_pending += 1;
                        if phase1_pending == SIMD_BATCH_LANES {
                            self.build_phase1_provisional_records_batch(
                                &phase1_ready,
                                phase1_pending,
                                &mut phase_one_candidates,
                            );
                            phase1_pending = 0;
                            self.flush_recursive_kernel_candidates(
                                false,
                                &mut phase_one_candidates,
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
                        }
                    }
                    PendingTask::PhaseTwo {
                        next_exp,
                        nw,
                        ne,
                        sw,
                        se,
                    } => {
                        assert_eq!(task.remaining, 0);
                        let task_key = task_keys[task_id]
                            .or_invariant("phase2 task should always have a cached key");
                        task_keys[task_id] = None;
                        task_index.remove(&task_key);
                        phase2_ready[phase2_pending] = Phase2ReadyLane {
                            physical_to_owner: task.physical_to_owner,
                            key: task_key,
                            next_exp,
                            inputs: [nw, ne, sw, se],
                        };
                        phase2_pending += 1;
                        #[cfg(feature = "pressure-reuse-tasks")]
                        self.release_recursive_task_slot(&mut tasks, task_id);
                        if phase2_pending == SIMD_BATCH_LANES {
                            self.build_phase2_provisional_records_batch(
                                &phase2_ready,
                                phase2_pending,
                                &mut phase_two_candidates,
                            );
                            phase2_pending = 0;
                            self.flush_recursive_kernel_candidates(
                                true,
                                &mut phase_two_candidates,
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
                        }
                    }
                }
            }

            if phase1_pending != 0 {
                self.build_phase1_provisional_records_batch(
                    &phase1_ready,
                    phase1_pending,
                    &mut phase_one_candidates,
                );
                phase1_pending = 0;
            }
            if phase2_pending != 0 {
                self.build_phase2_provisional_records_batch(
                    &phase2_ready,
                    phase2_pending,
                    &mut phase_two_candidates,
                );
                phase2_pending = 0;
            }

            self.flush_recursive_kernel_candidates(
                false,
                &mut phase_one_candidates,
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
            self.flush_recursive_kernel_candidates(
                true,
                &mut phase_two_candidates,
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
        }
    }

    pub(in crate::hashlife::scheduler) fn advance_one_generation_centered_impl(
        &mut self,
        root_node: NodeId,
    ) -> NodeId {
        self.with_transient_allocation_scope(|engine| {
            engine.advance_one_generation_centered_in_scope(root_node)
        })
    }

    fn advance_one_generation_centered_in_scope(&mut self, root_node: NodeId) -> NodeId {
        let root_key = (root_node, 0);
        if let Some(result) = self.cached_jump_result(root_key) {
            if self.poll_advance_cancellation() {
                return self.dead_leaf;
            }
            return result;
        }
        if self.poll_advance_cancellation() {
            return self.dead_leaf;
        }

        if let Some(result) = self.dispatch_packed_parent_h1(root_node, 0) {
            self.insert_jump_result(root_key, result);
            if !self.allocation_failed() {
                self.stats.scheduler.packed_parent_cold_joins += 1;
            }
            return result;
        }

        let level = self.node_columns.level(root_node) as usize;
        let task_capacity = 1usize << level.saturating_sub(1).min(10);
        let Some(mut discover) = self.try_transient_vec(task_capacity.max(8)) else {
            return self.dead_leaf;
        };
        let root_jump_probe = self.canonical_jump_probe((root_node, 0));
        if self.poll_advance_cancellation() {
            return self.dead_leaf;
        }
        discover.push(DiscoveredJumpTask {
            key: root_jump_probe.key,
            source_node: root_node,
            canonical_packed: Some(root_jump_probe.node.packed),
        });
        let Some(mut task_index) = self.try_transient_probe_table(task_capacity) else {
            return self.dead_leaf;
        };
        let Some(mut tasks) = self.try_transient_vec::<Option<Step0TaskRecord>>(task_capacity)
        else {
            return self.dead_leaf;
        };
        let Some(mut task_keys) = self.try_transient_vec::<Option<CanonicalJumpKey>>(task_capacity)
        else {
            return self.dead_leaf;
        };
        let Some(mut dependents) = self.try_transient_probe_table(task_capacity) else {
            return self.dead_leaf;
        };
        let Some(mut dependent_edges) =
            self.try_transient_vec::<DependentEdge>(task_capacity.saturating_mul(4))
        else {
            return self.dead_leaf;
        };
        let Some(mut ready) = self.try_transient_vec::<usize>(task_capacity) else {
            return self.dead_leaf;
        };
        let mut batch = [DiscoveredJumpTask {
            key: CanonicalJumpKey::empty(),
            source_node: NodeId::ZERO,
            canonical_packed: None,
        }; DISCOVER_BATCH];
        let mut batch_keys = [CanonicalJumpKey::empty(); DISCOVER_BATCH];
        let mut action_owners = owners::ActionOwners::new();
        let Some(mut provisional_candidates) =
            self.try_transient_vec::<DiscoveredJumpTask>(SIMD_BATCH_LANES)
        else {
            return self.dead_leaf;
        };
        #[cfg(all(
            any(test, feature = "experimental-future"),
            feature = "packed-leaf",
            feature = "authoritative-d4"
        ))]
        let mut miter_peer = None;
        loop {
            if self.poll_advance_cancellation() {
                return self.dead_leaf;
            }
            while !discover.is_empty() {
                if self.poll_advance_cancellation() {
                    return self.dead_leaf;
                }
                let batch_len =
                    Self::drain_discover_batch(&mut discover, &mut batch, &mut batch_keys);
                let mut base_tasks = [batch[0]; SIMD_BATCH_LANES];
                let mut base_nodes = [self.dead_leaf; SIMD_BATCH_LANES];
                let mut base_count = 0;
                let discovered_present =
                    self.probe_jump_cache_presence_batch(&batch_keys, batch_len);
                #[cfg(any(test, feature = "experimental-future"))]
                let mut discovered_present = discovered_present;
                #[cfg(any(test, feature = "experimental-future"))]
                if self
                    .future_state
                    .experimental
                    .constraint_separator
                    .miter_fullcrop
                    && !self.complete_constraint_wave(
                        &batch[..batch_len],
                        &mut discovered_present[..batch_len],
                        &task_index,
                        &action_owners,
                        #[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
                        miter_peer,
                        #[cfg(not(all(feature = "packed-leaf", feature = "authoritative-d4")))]
                        None,
                    )
                {
                    return self.dead_leaf;
                }
                #[cfg(any(test, feature = "experimental-future"))]
                let packed_handled = if self.packed_future_discovery_enabled()
                    && discovered_present[..batch_len]
                        .iter()
                        .any(|present| !present)
                {
                    let mut present = discovered_present;
                    for (lane, task) in batch[..batch_len].iter().enumerate() {
                        if action_owners.contains_consumer(task.key) {
                            present[lane] = true;
                        }
                    }
                    let mut handled = match self.probe_packed_step0_discovery_wave(
                        &batch[..batch_len],
                        &present[..batch_len],
                        &mut Step0SchedulerState {
                            discover: &mut discover,
                            task_index: &mut task_index,
                            tasks: &mut tasks,
                            task_keys: &mut task_keys,
                            dependents: &mut dependents,
                            dependent_edges: &mut dependent_edges,
                            ready: &mut ready,
                        },
                    ) {
                        Some(handled) => handled,
                        None => return self.dead_leaf,
                    };
                    for lane in 0..batch_len {
                        handled[lane] |= present[lane] && !discovered_present[lane];
                    }
                    handled
                } else {
                    [false; DISCOVER_BATCH]
                };
                for (lane, discovered_task) in batch[..batch_len].iter().enumerate() {
                    let canonical_task = discovered_task.key;
                    #[cfg(any(test, feature = "experimental-future"))]
                    if packed_handled[lane] {
                        continue;
                    }
                    let discovered_node = discovered_task.source_node;
                    let discovered_population = self.node_columns.population(discovered_node);
                    if discovered_present[lane] {
                        self.stats.scheduler.simd_disabled_fast_exits += 1;
                        notify_step0_dependents(
                            self,
                            canonical_task,
                            &mut tasks,
                            &mut dependents,
                            &mut dependent_edges,
                            &mut ready,
                        );
                        if self.allocation_failed() || self.poll_advance_cancellation() {
                            return self.dead_leaf;
                        }
                        continue;
                    }
                    if task_index.contains_key(&canonical_task) {
                        continue;
                    }
                    if action_owners.claim(self, canonical_task) {
                        continue;
                    }

                    let discovered_level = self.node_columns.level(discovered_node);
                    assert!(discovered_level >= 2);

                    if discovered_population == 0 {
                        self.stats.scheduler.simd_disabled_fast_exits += 1;
                        let result = self.empty(discovered_level - 1);
                        self.insert_jump_result((discovered_node, canonical_task.step_exp), result);
                        if self.allocation_failed() {
                            return self.dead_leaf;
                        }
                        notify_step0_dependents(
                            self,
                            canonical_task,
                            &mut tasks,
                            &mut dependents,
                            &mut dependent_edges,
                            &mut ready,
                        );
                        self.stats.scheduler.scheduler_ready_max =
                            self.stats.scheduler.scheduler_ready_max.max(ready.len());
                        continue;
                    }

                    if discovered_level == 2 {
                        base_tasks[base_count] = *discovered_task;
                        base_nodes[base_count] = discovered_node;
                        base_count += 1;
                        continue;
                    }

                    if let Some(result) =
                        self.dispatch_packed_parent_h1(discovered_node, canonical_task.step_exp)
                    {
                        self.insert_jump_result((discovered_node, canonical_task.step_exp), result);
                        if self.allocation_failed() {
                            return self.dead_leaf;
                        }
                        self.stats.scheduler.packed_parent_cold_joins += 1;
                        notify_step0_dependents(
                            self,
                            canonical_task,
                            &mut tasks,
                            &mut dependents,
                            &mut dependent_edges,
                            &mut ready,
                        );
                        continue;
                    }

                    if !self.try_push_transient(&mut provisional_candidates, *discovered_task) {
                        return self.dead_leaf;
                    }
                    if provisional_candidates.len() == SIMD_BATCH_LANES {
                        self.flush_step0_kernel_candidates(
                            &mut provisional_candidates,
                            &mut Step0SchedulerState {
                                discover: &mut discover,
                                task_index: &mut task_index,
                                tasks: &mut tasks,
                                task_keys: &mut task_keys,
                                dependents: &mut dependents,
                                dependent_edges: &mut dependent_edges,
                                ready: &mut ready,
                            },
                        );
                    }
                }
                if base_count != 0 {
                    #[cfg(any(test, feature = "experimental-future"))]
                    if self
                        .future_state
                        .experimental
                        .constraint_separator
                        .miter_fullcrop
                    {
                        let stats = &mut self.stats.scheduler.constraint_separator;
                        stats.miter_base_batches += 1;
                        stats.miter_max_base_batch = stats.miter_max_base_batch.max(base_count);
                    }
                    #[cfg(all(
                        any(test, feature = "experimental-future"),
                        feature = "packed-leaf",
                        feature = "authoritative-d4"
                    ))]
                    let (base_results, miter_aliases) = if self
                        .future_state
                        .experimental
                        .constraint_separator
                        .miter_fullcrop
                        && base_count > 1
                    {
                        let Some(result) =
                            self.miter_base_batch(&base_tasks, base_nodes, base_count)
                        else {
                            return self.dead_leaf;
                        };
                        result
                    } else {
                        (
                            self.base_transition_batch(base_nodes, base_count),
                            [None; SIMD_BATCH_LANES],
                        )
                    };
                    #[cfg(not(all(
                        any(test, feature = "experimental-future"),
                        feature = "packed-leaf",
                        feature = "authoritative-d4"
                    )))]
                    let base_results = self.base_transition_batch(base_nodes, base_count);
                    for lane in 0..base_count {
                        let discovered_task = base_tasks[lane];
                        #[cfg(all(
                            any(test, feature = "experimental-future"),
                            feature = "packed-leaf",
                            feature = "authoritative-d4"
                        ))]
                        if let Some(physical) = miter_aliases[lane] {
                            if !self.publish_miter_action(discovered_task, physical) {
                                return self.dead_leaf;
                            }
                            notify_step0_dependents(
                                self,
                                discovered_task.key,
                                &mut tasks,
                                &mut dependents,
                                &mut dependent_edges,
                                &mut ready,
                            );
                            self.stats.scheduler.scheduler_ready_max =
                                self.stats.scheduler.scheduler_ready_max.max(ready.len());
                            if self.allocation_failed() || self.poll_advance_cancellation() {
                                return self.dead_leaf;
                            }
                            continue;
                        }
                        self.insert_jump_result(
                            (discovered_task.source_node, discovered_task.key.step_exp),
                            base_results[lane],
                        );
                        if self.allocation_failed() {
                            return self.dead_leaf;
                        }
                        #[cfg(all(
                            any(test, feature = "experimental-future"),
                            feature = "packed-leaf",
                            feature = "authoritative-d4"
                        ))]
                        if self
                            .future_state
                            .experimental
                            .constraint_separator
                            .miter_fullcrop
                        {
                            miter_peer = Some(constraint_wave::MiterPeer::capture(
                                self,
                                discovered_task,
                                base_results[lane],
                            ));
                            self.stats
                                .scheduler
                                .constraint_separator
                                .miter_peer_captures += 1;
                        }
                        notify_step0_dependents(
                            self,
                            discovered_task.key,
                            &mut tasks,
                            &mut dependents,
                            &mut dependent_edges,
                            &mut ready,
                        );
                        self.stats.scheduler.scheduler_ready_max =
                            self.stats.scheduler.scheduler_ready_max.max(ready.len());
                    }
                }
                self.flush_step0_kernel_candidates(
                    &mut provisional_candidates,
                    &mut Step0SchedulerState {
                        discover: &mut discover,
                        task_index: &mut task_index,
                        tasks: &mut tasks,
                        task_keys: &mut task_keys,
                        dependents: &mut dependents,
                        dependent_edges: &mut dependent_edges,
                        ready: &mut ready,
                    },
                );
            }

            if action_owners
                .resolve_step0(
                    self,
                    &mut Step0SchedulerState {
                        discover: &mut discover,
                        task_index: &mut task_index,
                        tasks: &mut tasks,
                        task_keys: &mut task_keys,
                        dependents: &mut dependents,
                        dependent_edges: &mut dependent_edges,
                        ready: &mut ready,
                    },
                )
                .is_none()
            {
                return self.dead_leaf;
            }
            if let Some(result) = self.cached_jump_result(root_key) {
                if self.poll_advance_cancellation() {
                    return self.dead_leaf;
                }
                return result;
            }
            if self.poll_advance_cancellation() {
                return self.dead_leaf;
            }

            let Some(task_id) = ready.pop() else {
                let sample = task_keys
                    .iter()
                    .enumerate()
                    .find_map(|(task_id, pending_key)| {
                        pending_key.map(|pending_key| {
                            let task = tasks[task_id].or_invariant("required value");
                            (
                                pending_key.structural,
                                pending_key.step_exp,
                                task.remaining,
                                task.children,
                            )
                        })
                    });
                self.stats.scheduler.dependency_stalls += 1;
                crate::invariant_failure!(
                    "hashlife step-0 dependency resolution stalled root_node={root_node:?} pending={} ready={} cache={} sample={sample:?}",
                    task_index.len(),
                    ready.len(),
                    self.result_caches.jump.len(),
                );
            };
            let Some(task_key) = task_keys[task_id].take() else {
                crate::invariant_failure!("step0 task missing key for task_id={task_id}");
            };
            task_index.remove(&task_key);
            let task = tasks[task_id].take().or_invariant("required value");
            debug_assert_eq!(task.remaining, 0);
            let [nw, ne, sw, se] = task.children;
            let q00 = self.jump_result((nw, 0));
            let q01 = self.jump_result((ne, 0));
            let q10 = self.jump_result((sw, 0));
            let q11 = self.jump_result((se, 0));
            if self.allocation_failed() {
                return self.dead_leaf;
            }
            let result = self.join(q00, q01, q10, q11);
            self.publish_step0_task(task_key, result, task.physical_to_owner);
            if self.allocation_failed() {
                return self.dead_leaf;
            }
            notify_step0_dependents(
                self,
                task_key,
                &mut tasks,
                &mut dependents,
                &mut dependent_edges,
                &mut ready,
            );
            if ready.len() > self.stats.scheduler.scheduler_ready_max {
                self.stats.scheduler.scheduler_ready_max = ready.len();
            }
        }
    }
}
