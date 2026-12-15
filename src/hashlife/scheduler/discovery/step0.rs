//! One-generation discovery and publication through the shared scheduler.
#[cfg(all(
    any(test, feature = "experimental-future"),
    feature = "packed-leaf",
    feature = "authoritative-d4"
))]
use super::constraint_wave;
use super::{
    CanonicalJumpKey, DISCOVER_BATCH, DependentEdge, DiscoveredJumpTask, HashLifeEngine, NodeId,
    RequiredExt, SIMD_BATCH_LANES, Step0SchedulerState, Step0TaskRecord, notify_step0_dependents,
    owners,
};

impl HashLifeEngine {
    pub(in crate::hashlife::scheduler) fn advance_one_generation_centered_impl(
        &mut self,
        root_node: NodeId,
    ) -> NodeId {
        self.with_transient_allocation_scope(|engine| {
            engine.advance_one_generation_centered_in_scope(root_node)
        })
    }

    fn advance_one_generation_centered_in_scope(&mut self, root_node: NodeId) -> NodeId {
        #[cfg(all(
            feature = "experimental-future",
            feature = "packed-leaf",
            feature = "authoritative-d4",
            not(feature = "pressure-short-prefix")
        ))]
        if let Some(result) = self.try_level_five_answer(root_node) {
            return result;
        }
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
                #[cfg(all(
                    feature = "experimental-future",
                    feature = "packed-leaf",
                    feature = "authoritative-d4"
                ))]
                let mut parent_peer = None;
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

                    #[cfg(all(
                        feature = "experimental-future",
                        feature = "packed-leaf",
                        feature = "authoritative-d4",
                        not(feature = "pressure-short-prefix")
                    ))]
                    if discovered_level == 5
                        && discovered_population != 0
                        && discovered_node != root_node
                        && self.try_level_five_answer(discovered_node).is_some()
                    {
                        if self.poll_advance_cancellation() {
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
                        continue;
                    }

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

                    #[cfg(all(
                        feature = "experimental-future",
                        feature = "packed-leaf",
                        feature = "authoritative-d4"
                    ))]
                    if discovered_level == 3
                        && self
                            .future_state
                            .experimental
                            .constraint_separator
                            .miter_parent
                        && let Some(peer) = parent_peer
                        && let Some((physical, correlated)) =
                            self.try_parent_miter(*discovered_task, peer)
                    {
                        if !self.publish_miter_action(*discovered_task, physical, true) {
                            return self.dead_leaf;
                        }
                        self.stats.miter.parent.correlated_hits += usize::from(correlated);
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
                    #[cfg(all(
                        feature = "experimental-future",
                        feature = "packed-leaf",
                        feature = "authoritative-d4"
                    ))]
                    if self
                        .future_state
                        .experimental
                        .constraint_separator
                        .miter_parent
                        && self.poll_advance_cancellation()
                    {
                        return self.dead_leaf;
                    }

                    if let Some(result) =
                        self.dispatch_packed_parent_h1(discovered_node, canonical_task.step_exp)
                    {
                        self.insert_jump_result((discovered_node, canonical_task.step_exp), result);
                        if self.allocation_failed() {
                            return self.dead_leaf;
                        }
                        #[cfg(all(
                            feature = "experimental-future",
                            feature = "packed-leaf",
                            feature = "authoritative-d4"
                        ))]
                        if discovered_level == 3
                            && self
                                .future_state
                                .experimental
                                .constraint_separator
                                .miter_parent
                        {
                            parent_peer = super::parent_miter::ParentPeer::capture_if_next(
                                self,
                                *discovered_task,
                                result,
                                batch[..batch_len].get(lane + 1),
                                discovered_present.get(lane + 1).copied().unwrap_or(true),
                            );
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
                        let stats = &mut self.stats.miter;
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
                            if !self.publish_miter_action(discovered_task, physical, false) {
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
                            self.stats.miter.miter_peer_captures += 1;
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
