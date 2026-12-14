use super::{
    CanonicalJumpKey, CanonicalNodeIdentity, CanonicalStructKey, ChunkChildState,
    CompactedDiscoveredTask, DISCOVER_BATCH, DependentEdge, DiscoveredJumpTask, HashLifeEngine,
    JumpQuery, NodeId, PackedNodeKey, ProbeKey, ProbeTable, RecursiveParentBatchRecord,
    RecursiveParentChildRef, RequiredExt, TaskRecord, notify_dependents,
};
use crate::hashlife::Symmetry;

impl HashLifeEngine {
    pub(super) fn drain_discover_batch<const N: usize>(
        discover: &mut Vec<DiscoveredJumpTask>,
        batch: &mut [DiscoveredJumpTask; N],
        batch_keys: &mut [CanonicalJumpKey; N],
    ) -> usize {
        let mut batch_len = 0;
        while batch_len < N {
            let Some(entry) = discover.pop() else {
                break;
            };
            batch[batch_len] = entry;
            batch_keys[batch_len] = entry.key;
            batch_len += 1;
        }
        batch_len
    }

    pub(super) fn build_chunk_child_states<const N: usize>(
        &mut self,
        compacted: [CompactedDiscoveredTask; N],
        unique_count: usize,
        task_index: &ProbeTable<CanonicalJumpKey, usize>,
    ) -> [ChunkChildState; N] {
        let mut keys = [CanonicalJumpKey::empty(); N];
        for lane in 0..unique_count {
            keys[lane] = compacted[lane].task.key;
        }
        let present = self.probe_jump_cache_presence_batch(&keys, unique_count);
        let mut states = [ChunkChildState {
            compacted: CompactedDiscoveredTask {
                task: DiscoveredJumpTask {
                    key: CanonicalJumpKey::empty(),
                    source_node: NodeId::ZERO,
                    canonical_packed: None,
                },
                duplicate_count: 0,
            },
            present: false,
            blocked: false,
            enqueued: false,
        }; N];
        for index in 0..unique_count {
            let compacted_task = compacted[index];
            let blocked = present[index] || task_index.contains_key(&compacted_task.task.key);
            states[index] = ChunkChildState {
                compacted: compacted_task,
                present: present[index],
                blocked,
                enqueued: false,
            };
        }
        states
    }

    pub(super) fn finalize_chunk_child_states<const N: usize>(
        &mut self,
        states: &mut [ChunkChildState; N],
        unique_count: usize,
        task_index: &ProbeTable<CanonicalJumpKey, usize>,
    ) {
        let mut keys = [CanonicalJumpKey::empty(); N];
        for lane in 0..unique_count {
            keys[lane] = states[lane].compacted.task.key;
        }
        let present = self.probe_jump_cache_presence_batch(&keys, unique_count);
        for lane in 0..unique_count {
            let child_key = states[lane].compacted.task.key;
            states[lane].present = present[lane];
            states[lane].blocked = present[lane] || task_index.contains_key(&child_key);
        }
    }

    pub(super) fn complete_recursive_fast_exit(
        &mut self,
        discovered: DiscoveredJumpTask,
        result: NodeId,
        tasks: &mut [Option<TaskRecord>],
        dependents: &mut ProbeTable<CanonicalJumpKey, usize>,
        dependent_edges: &mut [DependentEdge],
        ready: &mut Vec<usize>,
    ) {
        self.insert_jump_result((discovered.source_node, discovered.key.step_exp), result);
        if self.allocation_failed() {
            return;
        }
        notify_dependents(
            self,
            &discovered.key,
            tasks,
            dependents,
            dependent_edges,
            ready,
        );
        self.stats.scheduler.scheduler_ready_max =
            self.stats.scheduler.scheduler_ready_max.max(ready.len());
    }

    pub(super) fn compact_discovered_jump_tasks<const N: usize>(
        &mut self,
        child_tasks: [DiscoveredJumpTask; N],
    ) -> ([CompactedDiscoveredTask; N], usize) {
        let mut compacted = [CompactedDiscoveredTask {
            task: DiscoveredJumpTask {
                key: CanonicalJumpKey::empty(),
                source_node: NodeId::ZERO,
                canonical_packed: None,
            },
            duplicate_count: 0,
        }; N];
        let mut unique_count = 0;

        for child_key in child_tasks {
            if let Some(index) = compacted[..unique_count]
                .iter()
                .position(|existing| existing.task.key == child_key.key)
            {
                compacted[index].duplicate_count += 1;
            } else {
                compacted[unique_count] = CompactedDiscoveredTask {
                    task: child_key,
                    duplicate_count: 1,
                };
                unique_count += 1;
            }
        }
        (compacted, unique_count)
    }

    pub(super) fn probe_and_attach_recursive_parent_overlaps(
        &mut self,
        parent_records: &mut [RecursiveParentBatchRecord],
    ) -> bool {
        let parent_count = parent_records.len();
        let mut identities = [CanonicalNodeIdentity {
            packed: PackedNodeKey::new(0, [NodeId::ZERO; 4]),
            structural: CanonicalStructKey::leaf(false),
            symmetry: Symmetry::Identity,
        }; DISCOVER_BATCH];
        let mut fingerprints = [0_u64; DISCOVER_BATCH];
        for lane in 0..parent_count {
            #[cfg(feature = "future-memory-audit")]
            if self.step0_physical_to_owner(parent_records[lane].discovered) != Symmetry::Identity {
                self.stats.scheduler.frames.recursive_nonidentity_lanes += 1;
            }
            let Some(identity) = self.physical_discovered_identity(parent_records[lane].discovered)
            else {
                return false;
            };
            identities[lane] = identity;
            fingerprints[lane] = identity.structural.fingerprint();
        }
        let Some(overlaps) = self.probe_and_build_canonical_overlaps_staged(
            &identities,
            &fingerprints,
            parent_count,
        ) else {
            return false;
        };
        for lane in 0..parent_count {
            parent_records[lane].overlaps = overlaps[lane];
        }
        true
    }

    pub(super) fn build_recursive_parent_chunk_child_states<const C: usize>(
        &mut self,
        parent_records: &mut [RecursiveParentBatchRecord],
        task_index: &ProbeTable<CanonicalJumpKey, usize>,
        child_arena: &mut Vec<RecursiveParentChildRef>,
    ) -> ([ChunkChildState; C], usize) {
        let parent_count = parent_records.len();
        let mut chunk_child_states = [ChunkChildState {
            compacted: CompactedDiscoveredTask {
                task: DiscoveredJumpTask {
                    key: CanonicalJumpKey::empty(),
                    source_node: NodeId::ZERO,
                    canonical_packed: None,
                },
                duplicate_count: 0,
            },
            present: false,
            blocked: false,
            enqueued: false,
        }; C];
        let mut chunk_queries = [JumpQuery {
            node: NodeId::ZERO,
            step_exp: 0,
        }; C];
        let mut chunk_unique_count = 0usize;
        child_arena.clear();
        const REVERSED_OVERLAP_INDEX: [usize; 9] = [8, 7, 6, 5, 4, 3, 2, 1, 0];

        for parent_record in &mut parent_records[..parent_count] {
            let parent_child_start = child_arena.len();
            let next_exp = parent_record.next_exp;
            let mut parent_query_indices = [u16::MAX; 9];
            let mut parent_arena_offsets = [u8::MAX; 9];
            let mut parent_unique_count = 0usize;

            for overlap_index in REVERSED_OVERLAP_INDEX {
                let child = parent_record.overlaps[overlap_index];
                let query = JumpQuery {
                    node: child,
                    step_exp: next_exp,
                };

                let query_index = u16::try_from(
                    if let Some(existing) = chunk_queries[..chunk_unique_count]
                        .iter()
                        .position(|existing| *existing == query)
                    {
                        existing
                    } else {
                        chunk_queries[chunk_unique_count] = query;
                        let inserted = chunk_unique_count;
                        chunk_unique_count += 1;
                        inserted
                    },
                )
                .or_invariant("recursive query chunk exceeded u16 capacity");

                if let Some(local_index) = parent_query_indices[..parent_unique_count]
                    .iter()
                    .position(|&existing| existing == query_index)
                {
                    let arena_index =
                        parent_child_start + usize::from(parent_arena_offsets[local_index]);
                    child_arena[arena_index].duplicate_count =
                        child_arena[arena_index].duplicate_count.saturating_add(1);
                } else {
                    parent_query_indices[parent_unique_count] = query_index;
                    parent_arena_offsets[parent_unique_count] = u8::try_from(parent_unique_count)
                        .or_invariant("recursive parent exceeded u8 child capacity");
                    parent_unique_count += 1;
                    if !self.try_push_transient(
                        child_arena,
                        RecursiveParentChildRef {
                            query_index,
                            duplicate_count: 1,
                        },
                    ) {
                        return (chunk_child_states, 0);
                    }
                }
            }

            parent_record.child_arena_start = u16::try_from(parent_child_start)
                .or_invariant("recursive child arena exceeded u16 capacity");
            parent_record.child_arena_len = u8::try_from(child_arena.len() - parent_child_start)
                .or_invariant("recursive parent exceeded u8 child capacity");
        }

        for chunk_index in 0..chunk_unique_count {
            let discovered = self.discover_jump_task(
                chunk_queries[chunk_index].node,
                chunk_queries[chunk_index].step_exp,
            );
            chunk_child_states[chunk_index] = ChunkChildState {
                compacted: CompactedDiscoveredTask {
                    task: discovered,
                    duplicate_count: 1,
                },
                present: false,
                blocked: false,
                enqueued: false,
            };
        }

        self.finalize_chunk_child_states(&mut chunk_child_states, chunk_unique_count, task_index);
        (chunk_child_states, chunk_unique_count)
    }

    /// Key-only discovery is sufficient for cache presence and duplicate
    /// checks. A physical owner-frame tree is realized only if expansion needs it.
    fn discover_jump_task(&mut self, source_node: NodeId, step_exp: u32) -> DiscoveredJumpTask {
        #[cfg(feature = "authoritative-d4")]
        if self.should_symmetry_canonicalize_jump_node(source_node) {
            self.record_symmetry_gate_decision(source_node);
            let occurrence = self.node_columns.identity_ref(source_node);
            return DiscoveredJumpTask {
                key: CanonicalJumpKey {
                    structural: self.canonical_caches.shapes[occurrence.index()].key,
                    step_exp,
                    symmetry_admitted: true,
                },
                source_node,
                canonical_packed: None,
            };
        }
        let probe = self.canonical_jump_probe((source_node, step_exp));
        DiscoveredJumpTask {
            key: probe.key,
            source_node,
            canonical_packed: Some(probe.node.packed),
        }
    }

    pub(in crate::hashlife) fn physical_discovered_identity(
        &mut self,
        task: DiscoveredJumpTask,
    ) -> Option<CanonicalNodeIdentity> {
        if self.poll_advance_cancellation() {
            return None;
        }
        #[cfg(feature = "authoritative-d4")]
        if task.key.symmetry_admitted {
            let occurrence = self.node_columns.identity_ref(task.source_node);
            let packed = self.node_columns.packed_key(task.source_node);
            // The physical children are already interned in exactly the
            // orientation required for the nine overlaps. Reuse their
            // labelled identities instead of transforming owner children.
            let structural = if occurrence.frame() == Symmetry::Identity || packed.level == 0 {
                self.oriented_shape_key(occurrence)
            } else {
                #[cfg(any(test, feature = "future-memory-audit"))]
                {
                    self.stats.scheduler.frames.physical_child_labels += 1;
                }
                self.canonical_parent_key(
                    packed.level,
                    packed
                        .children
                        .map(|child| self.node_columns.identity_ref(child)),
                )
            };
            return Some(CanonicalNodeIdentity {
                packed,
                structural,
                symmetry: Symmetry::Identity,
            });
        }
        Some(CanonicalNodeIdentity {
            packed: self.realize_discovered_packed(task)?,
            structural: task.key.structural,
            symmetry: Symmetry::Identity,
        })
    }

    pub(in crate::hashlife) fn realize_discovered_packed(
        &mut self,
        task: DiscoveredJumpTask,
    ) -> Option<PackedNodeKey> {
        if let Some(packed) = task.canonical_packed {
            return Some(packed);
        }
        if self.poll_advance_cancellation() {
            return None;
        }
        let probe = self.canonicalize_packed_node(task.source_node);
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return None;
        }
        if probe.node.structural != task.key.structural {
            crate::invariant_failure!("discovered D4 owner changed before realization");
        }
        Some(probe.node.packed)
    }

    pub(in crate::hashlife) fn discovered_jump_tasks_from_nodes<const N: usize>(
        &mut self,
        child_nodes: [NodeId; N],
        step_exp: u32,
    ) -> [DiscoveredJumpTask; N] {
        let mut child_keys = [DiscoveredJumpTask {
            key: CanonicalJumpKey::empty(),
            source_node: NodeId::ZERO,
            canonical_packed: None,
        }; N];
        for lane in 0..N {
            let child = child_nodes[lane];
            if let Some(previous_lane) = child_nodes[..lane]
                .iter()
                .position(|previous| *previous == child)
            {
                child_keys[lane] = child_keys[previous_lane];
                continue;
            }
            child_keys[lane] = self.discover_jump_task(child, step_exp);
        }
        child_keys
    }

    pub(super) fn probe_jump_cache_presence_batch<const N: usize>(
        &mut self,
        keys: &[CanonicalJumpKey; N],
        active_lanes: usize,
    ) -> [bool; N] {
        let mut present = [false; N];
        if active_lanes == 0 {
            return present;
        }

        let mut fingerprints = [0_u64; N];
        self.stats.canonical_fallback.jump_presence_probe_batches += 1;
        self.stats.canonical_fallback.jump_presence_probe_lanes += active_lanes;
        self.stats.scheduler.scheduler_probe_batches += 1;
        for lane in 0..active_lanes {
            fingerprints[lane] = keys[lane].fingerprint();
        }
        let (cached, probe_accounting) =
            Self::probe_table_many(&self.result_caches.jump, keys, &fingerprints, active_lanes);
        self.record_kernel_accounting(probe_accounting);
        let mut hit_count = 0usize;
        for lane in 0..active_lanes {
            #[cfg(feature = "pressure-result-reclaim")]
            if self.poll_advance_cancellation() {
                return present;
            }
            #[cfg(feature = "pressure-result-reclaim")]
            {
                let active = self
                    .active_jump_results
                    .get_with_fingerprint(&keys[lane], fingerprints[lane])
                    .is_some();
                present[lane] = if let Some(entry) = cached[lane] {
                    active || self.record_active_jump_result(keys[lane], fingerprints[lane], entry)
                } else {
                    active
                };
            }
            #[cfg(not(feature = "pressure-result-reclaim"))]
            {
                present[lane] = cached[lane].is_some()
                    || self
                        .active_jump_results
                        .get_with_fingerprint(&keys[lane], fingerprints[lane])
                        .is_some();
            }
            // A certified future result is a completed dependency even when
            // this structural key has never been published. Pin the exact
            // entry in the mandatory active table before skipping discovery.
            if !present[lane]
                && let Some(entry) = self.lookup_known_future_jump_result(keys[lane])
            {
                present[lane] =
                    self.record_active_jump_result(keys[lane], fingerprints[lane], entry);
                if present[lane] {
                    self.stats.scheduler.certified.completed_hits += 1;
                }
            }
            hit_count += usize::from(present[lane]);
            #[cfg(feature = "future-memory-audit")]
            {
                let level = (keys[lane].structural.level as usize).min(31);
                let stats = &mut self.stats.result_cache;
                stats.presence_requests_by_level[level] =
                    stats.presence_requests_by_level[level].saturating_add(1);
                stats.presence_hits_by_level[level] =
                    stats.presence_hits_by_level[level].saturating_add(usize::from(present[lane]));
            }
        }
        self.stats.canonical_fallback.jump_presence_probe_hits += hit_count;
        present
    }
}

impl HashLifeEngine {
    pub(in crate::hashlife::scheduler) fn advance_power_of_two_recursive_impl(
        &mut self,
        root_node: NodeId,
        root_step_exp: u32,
    ) -> NodeId {
        self.with_transient_allocation_scope(|engine| {
            if engine.future_state.h2_guard_enabled()
                && let Some(result) = engine.try_h2_empty_crop(root_node, root_step_exp)
            {
                return result;
            }
            if let Some(result) = engine.cached_jump_result((root_node, root_step_exp)) {
                if engine.poll_advance_cancellation() {
                    return engine.dead_leaf;
                }
                return result;
            }
            if engine.poll_advance_cancellation() {
                return engine.dead_leaf;
            }
            #[cfg(all(feature = "authoritative-d4", feature = "packed-leaf"))]
            if let Some(result) = engine.try_periodic_dense_empty(root_node, root_step_exp) {
                return result;
            }
            if cfg!(feature = "spatial-jump") && engine.node_columns.level(root_node) >= 16 {
                engine.advance_power_of_two_recursive_in_scope::<true>(root_node, root_step_exp)
            } else {
                engine.advance_power_of_two_recursive_in_scope::<false>(root_node, root_step_exp)
            }
        })
    }
}
