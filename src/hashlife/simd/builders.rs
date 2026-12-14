use super::{
    AlignedU64LaneWords9, AlignedU64WordBatch9, CanonicalJumpKey, CanonicalJumpProbe,
    CanonicalNodeIdentity, CanonicalStructKey, DiscoveredJumpTask, HashLifeEngine, JoinIntent,
    JumpQuery, NodeId, PackedNodeKey, PackedSymmetryKey, Phase1ReadyLane, Phase2ReadyLane,
    ProbeKey, SIMD_BATCH_LANES, SimdLaneResult, SimdProvisionalInputs, SimdProvisionalPayload,
    SimdProvisionalRecord, Step0LaneDispatch, UniqueJumpQueryRecord, UniqueOrientedResultRecord,
};
use crate::hashlife::Symmetry;

impl HashLifeEngine {
    pub(super) fn write_population_lane<const N: usize>(
        populations: &mut AlignedU64WordBatch9,
        lane: usize,
        input_populations: [u64; N],
    ) {
        for (index, population) in input_populations.into_iter().enumerate() {
            populations.0[index][lane] = population;
        }
    }

    pub(in crate::hashlife) fn build_step0_provisional_records_staged(
        &mut self,
        discovered_tasks: &[DiscoveredJumpTask],
    ) -> Option<[SimdProvisionalRecord; SIMD_BATCH_LANES]> {
        if discovered_tasks.is_empty() {
            return None;
        }
        debug_assert!(discovered_tasks.len() <= SIMD_BATCH_LANES);
        let mut identities = [CanonicalNodeIdentity {
            packed: PackedNodeKey::new(0, [NodeId::ZERO; 4]),
            structural: CanonicalStructKey::leaf(false),
            symmetry: Symmetry::Identity,
        }; SIMD_BATCH_LANES];
        let mut fingerprints = [0_u64; SIMD_BATCH_LANES];
        for (lane, discovered_task) in discovered_tasks.iter().enumerate() {
            identities[lane] = self.physical_discovered_identity(*discovered_task)?;
            fingerprints[lane] = identities[lane].structural.fingerprint();
        }
        self.stats.scheduler.cache_probe_batches += 1;
        self.stats.scheduler.scheduler_probe_batches += 1;
        self.stats.simd.overlap_prep_batches += 1;
        self.stats.transform.packed_overlap_outputs_produced += discovered_tasks.len();
        let overlaps = self.probe_and_build_canonical_overlaps_staged(
            &identities,
            &fingerprints,
            discovered_tasks.len(),
        )?;
        let (centered_lanes, population_lanes) =
            self.build_centered_population_lanes_9xn(&overlaps, discovered_tasks.len());
        if self.allocation_failed() {
            return None;
        }
        let mut provisional_candidates = [SimdProvisionalRecord {
            physical_to_owner: Symmetry::Identity,
            cache_key: CanonicalJumpKey::empty(),
            level: 0,
            inputs: SimdProvisionalInputs::Nine {
                nodes: [NodeId::ZERO; 9],
                populations: [0; 9],
            },
            payload: SimdProvisionalPayload::Step0 {
                dispatch: Step0LaneDispatch::SimdChild,
            },
        }; SIMD_BATCH_LANES];
        for (lane, discovered_task) in discovered_tasks.iter().enumerate() {
            let cache_key = discovered_task.key;
            let input_nodes = centered_lanes[lane];
            let input_populations = population_lanes[lane];
            self.stats.simd.step0_provisional_records += 1;
            provisional_candidates[lane] = SimdProvisionalRecord {
                physical_to_owner: Symmetry::Identity,
                cache_key,
                level: cache_key.structural.level,
                inputs: SimdProvisionalInputs::Nine {
                    nodes: input_nodes,
                    populations: input_populations,
                },
                payload: SimdProvisionalPayload::Step0 {
                    dispatch: Step0LaneDispatch::SimdChild,
                },
            };
        }
        Some(provisional_candidates)
    }

    #[cfg(feature = "authoritative-d4")]
    fn allow_grouped_owner_probe(&self, node: NodeId) -> bool {
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.exhaustive_orientations {
            return false;
        }
        self.should_symmetry_canonicalize_jump_node(node)
    }

    fn fallback_grouped_owner_query(
        &mut self,
        query: JumpQuery,
    ) -> Option<(CanonicalJumpProbe, Option<PackedSymmetryKey>)> {
        #[cfg(any(test, feature = "future-memory-audit"))]
        {
            self.stats.scheduler.frames.grouped_owned_fallbacks += 1;
        }
        let probe = self.canonical_jump_probe((query.node, query.step_exp));
        if self.allocation_failed() {
            return None;
        }
        self.record_fingerprint_probe(probe.used_cached_fingerprint, 1);
        let (resident, work) = self
            .result_caches
            .jump
            .get_with_fingerprint_metered(&probe.key, probe.fingerprint);
        self.future_state
            .admission
            .record_probe_receipt(crate::hashlife::work::WorkPhase::AdmissionProbing, work);
        let entry = if resident.is_some() {
            resident
        } else {
            let (active, work) = self
                .active_jump_results
                .get_with_fingerprint_metered(&probe.key, probe.fingerprint);
            self.future_state
                .admission
                .record_probe_receipt(crate::hashlife::work::WorkPhase::AdmissionProbing, work);
            active
        };
        Some((probe, entry))
    }

    pub(in crate::hashlife) fn build_centered_population_lanes_9xn(
        &mut self,
        overlap_lanes: &[[NodeId; 9]; SIMD_BATCH_LANES],
        active_lanes: usize,
    ) -> (
        [[NodeId; 9]; SIMD_BATCH_LANES],
        [[u64; 9]; SIMD_BATCH_LANES],
    ) {
        debug_assert!(active_lanes <= SIMD_BATCH_LANES);
        let mut centered_lanes = [[NodeId::ZERO; 9]; SIMD_BATCH_LANES];
        let mut population_lanes = AlignedU64LaneWords9::default();
        for index in 0..9 {
            let mut overlap_word = [NodeId::ZERO; SIMD_BATCH_LANES];
            for lane in 0..active_lanes {
                overlap_word[lane] = overlap_lanes[lane][index];
            }
            let centered = self.centered_subnode_batch(overlap_word, active_lanes);
            for (lane, &node) in centered.iter().take(active_lanes).enumerate() {
                centered_lanes[lane][index] = node;
                population_lanes.0[lane][index] =
                    u64::from(self.node_columns.population(node) != 0);
            }
        }
        (centered_lanes, population_lanes.0)
    }

    pub(in crate::hashlife) fn build_step0_combined_children(
        &mut self,
        provisional: &SimdProvisionalRecord,
        lane_result: SimdLaneResult,
    ) -> [NodeId; 4] {
        let level = provisional.level;
        debug_assert!(level >= 3);
        let empty_child = self.empty(level - 1);
        let centered = match provisional.inputs {
            SimdProvisionalInputs::Nine { nodes, .. } => nodes,
            SimdProvisionalInputs::Four { .. } => {
                crate::invariant_failure!("step0 provisional records must carry 9-node inputs")
            }
        };
        let join_level = level - 1;
        let intents = [
            ((lane_result.output_nonzero_mask & 1) != 0).then_some(JoinIntent {
                level: join_level,
                children: [centered[0], centered[1], centered[3], centered[4]],
            }),
            ((lane_result.output_nonzero_mask & 2) != 0).then_some(JoinIntent {
                level: join_level,
                children: [centered[1], centered[2], centered[4], centered[5]],
            }),
            ((lane_result.output_nonzero_mask & 4) != 0).then_some(JoinIntent {
                level: join_level,
                children: [centered[3], centered[4], centered[6], centered[7]],
            }),
            ((lane_result.output_nonzero_mask & 8) != 0).then_some(JoinIntent {
                level: join_level,
                children: [centered[4], centered[5], centered[7], centered[8]],
            }),
        ];
        let resolved = self.resolve_join_intents_staged(intents);
        [
            resolved[0].unwrap_or(empty_child),
            resolved[1].unwrap_or(empty_child),
            resolved[2].unwrap_or(empty_child),
            resolved[3].unwrap_or(empty_child),
        ]
    }

    fn jump_result_query_batch<const N: usize>(
        &mut self,
        queries: [JumpQuery; N],
        active_lanes: usize,
    ) -> [NodeId; N] {
        self.with_transient_allocation_scope(|engine| {
            engine.resolve_jump_result_query_batch(queries, active_lanes)
        })
    }

    fn resolve_jump_result_query_batch<const N: usize>(
        &mut self,
        queries: [JumpQuery; N],
        active_lanes: usize,
    ) -> [NodeId; N] {
        debug_assert!(active_lanes <= N);
        let mut results = [NodeId::ZERO; N];
        if active_lanes == 0 || self.allocation_failed() {
            return results;
        }
        let mut unique_queries = [UniqueJumpQueryRecord {
            query: JumpQuery {
                node: NodeId::ZERO,
                step_exp: 0,
            },
            cache_key: CanonicalJumpKey::empty(),
            inverse_symmetry: Symmetry::Identity,
            fingerprint: 0,
        }; N];
        let mut unique_count = 0;
        #[cfg(feature = "authoritative-d4")]
        let mut owned_queries = [false; N];
        #[cfg(not(feature = "authoritative-d4"))]
        let owned_queries = [false; N];
        let mut lane_to_unique = [usize::MAX; N];
        let Some(mut unique_lookup) = self.try_transient_probe_table::<JumpQuery, usize>(N.max(4))
        else {
            return results;
        };
        for lane in 0..active_lanes {
            let query = queries[lane];
            if let Some(index) = unique_lookup.get(&query) {
                self.stats.canonical_fallback.jump_batch_reused_queries += 1;
                lane_to_unique[lane] = index;
            } else {
                #[cfg(feature = "authoritative-d4")]
                let owned = if self.allow_grouped_owner_probe(query.node) {
                    self.record_symmetry_gate_decision(query.node);
                    let occurrence = self.node_columns.identity_ref(query.node);
                    let symmetry = self.owned_representative_action(occurrence);
                    let key = CanonicalJumpKey {
                        structural: self.canonical_caches.shapes[occurrence.index()].key,
                        step_exp: query.step_exp,
                        symmetry_admitted: true,
                    };
                    self.record_fingerprint_probe(symmetry == Symmetry::Identity, 1);
                    owned_queries[unique_count] = true;
                    #[cfg(any(test, feature = "future-memory-audit"))]
                    {
                        self.stats.scheduler.frames.grouped_owned_probes += 1;
                    }
                    Some((key, symmetry.inverse(), key.fingerprint()))
                } else {
                    None
                };
                #[cfg(not(feature = "authoritative-d4"))]
                let owned: Option<(CanonicalJumpKey, Symmetry, u64)> = None;
                let (cache_key, inverse_symmetry, fingerprint) = if let Some(owned) = owned {
                    owned
                } else {
                    let jump_probe = self.canonical_jump_probe((query.node, query.step_exp));
                    if self.allocation_failed() {
                        return results;
                    }
                    self.record_fingerprint_probe(jump_probe.used_cached_fingerprint, 1);
                    (
                        jump_probe.key,
                        jump_probe.node.symmetry.inverse(),
                        jump_probe.fingerprint,
                    )
                };
                lane_to_unique[lane] = unique_count;
                unique_queries[unique_count] = UniqueJumpQueryRecord {
                    query,
                    cache_key,
                    inverse_symmetry,
                    fingerprint,
                };
                if !self.try_insert_transient_table(&mut unique_lookup, query, unique_count) {
                    return results;
                }
                unique_count += 1;
                self.stats.canonical_fallback.jump_batch_unique_queries += 1;
            }
        }

        self.stats.scheduler.cache_probe_batches += 1;
        let mut unique_cache_keys = [CanonicalJumpKey::empty(); N];
        let mut unique_fingerprints = [0_u64; N];
        for (index, record) in unique_queries[..unique_count].iter().enumerate() {
            unique_cache_keys[index] = record.cache_key;
            unique_fingerprints[index] = record.fingerprint;
        }
        let (mut cached, probe_accounting) = Self::probe_table_many(
            &self.result_caches.jump,
            &unique_cache_keys,
            &unique_fingerprints,
            unique_count,
        );
        self.record_kernel_accounting(probe_accounting);
        for index in 0..unique_count {
            if cached[index].is_none() {
                cached[index] = self
                    .active_jump_results
                    .get_with_fingerprint(&unique_cache_keys[index], unique_fingerprints[index]);
            }
        }
        // The direct owner probe is only authoritative on a hit. Preserve the
        // existing canonical probe and missing-entry behavior on every miss.
        for index in 0..unique_count {
            if cached[index].is_none() && owned_queries[index] {
                let Some((probe, entry)) =
                    self.fallback_grouped_owner_query(unique_queries[index].query)
                else {
                    return results;
                };
                unique_queries[index].cache_key = probe.key;
                unique_queries[index].fingerprint = probe.fingerprint;
                unique_queries[index].inverse_symmetry = probe.node.symmetry.inverse();
                cached[index] = entry;
            }
        }
        self.stats.result_cache.jump_result_cache_lookups += unique_count;
        let mut unique_to_oriented = [usize::MAX; N];
        let mut oriented_results = [UniqueOrientedResultRecord {
            packed: PackedNodeKey::new(0, [NodeId::ZERO; 4]),
            symmetry: Symmetry::Identity,
            node: NodeId::ZERO,
        }; N];
        let mut oriented_count = 0;
        let Some(mut oriented_lookup) =
            self.try_transient_probe_table::<PackedSymmetryKey, usize>(unique_count.max(4))
        else {
            return results;
        };
        for index in 0..unique_count {
            let Some(cached_entry) = cached[index] else {
                self.stats.result_cache.jump_result_cache_misses += 1;
                crate::invariant_failure!(
                    "missing HashLife jump result for grouped batch node={:?} step_exp={}",
                    unique_queries[index].query.node,
                    unique_queries[index].query.step_exp,
                );
            };
            self.stats.result_cache.jump_result_cache_hits += 1;
            let output_symmetry = unique_queries[index].inverse_symmetry;
            let combined = cached_entry.symmetry.inverse().then(output_symmetry);
            if combined != Symmetry::Identity {
                self.stats.result_cache.symmetric_jump_result_cache_hits += 1;
            }
            let oriented_key = PackedSymmetryKey {
                packed: cached_entry.packed,
                symmetry: combined,
            };
            unique_to_oriented[index] = if let Some(oriented) = oriented_lookup.get(&oriented_key) {
                oriented
            } else {
                let oriented = oriented_count;
                oriented_results[oriented] = UniqueOrientedResultRecord {
                    packed: cached_entry.packed,
                    symmetry: combined,
                    node: NodeId::ZERO,
                };
                if !self.try_insert_transient_table(&mut oriented_lookup, oriented_key, oriented) {
                    return results;
                }
                oriented_count += 1;
                oriented
            };
        }
        for oriented in &mut oriented_results[..oriented_count] {
            oriented.node = self.materialize_oriented_packed_result(
                oriented.packed,
                Symmetry::Identity,
                oriented.symmetry,
            );
            if self.allocation_failed() {
                return results;
            }
        }
        for lane in 0..active_lanes {
            results[lane] = oriented_results[unique_to_oriented[lane_to_unique[lane]]].node;
        }
        results
    }

    pub(in crate::hashlife) fn build_phase1_provisional_records_batch(
        &mut self,
        ready_lanes: &[Phase1ReadyLane; SIMD_BATCH_LANES],
        active_lanes: usize,
        out: &mut Vec<SimdProvisionalRecord>,
    ) {
        if active_lanes == 0 || self.allocation_failed() {
            return;
        }
        let mut queries = [JumpQuery {
            node: NodeId::ZERO,
            step_exp: 0,
        }; SIMD_BATCH_LANES * 9];
        for (lane, ready) in ready_lanes[..active_lanes].iter().enumerate() {
            let lane_base = lane * 9;
            let inputs = ready.inputs;
            let next_exp = ready.next_exp;
            queries[lane_base] = JumpQuery {
                node: inputs[0],
                step_exp: next_exp,
            };
            queries[lane_base + 1] = JumpQuery {
                node: inputs[1],
                step_exp: next_exp,
            };
            queries[lane_base + 2] = JumpQuery {
                node: inputs[2],
                step_exp: next_exp,
            };
            queries[lane_base + 3] = JumpQuery {
                node: inputs[3],
                step_exp: next_exp,
            };
            queries[lane_base + 4] = JumpQuery {
                node: inputs[4],
                step_exp: next_exp,
            };
            queries[lane_base + 5] = JumpQuery {
                node: inputs[5],
                step_exp: next_exp,
            };
            queries[lane_base + 6] = JumpQuery {
                node: inputs[6],
                step_exp: next_exp,
            };
            queries[lane_base + 7] = JumpQuery {
                node: inputs[7],
                step_exp: next_exp,
            };
            queries[lane_base + 8] = JumpQuery {
                node: inputs[8],
                step_exp: next_exp,
            };
        }
        let query_results = self.jump_result_query_batch(queries, active_lanes * 9);
        if self.allocation_failed() {
            return;
        }
        for (lane, ready) in ready_lanes[..active_lanes].iter().enumerate() {
            let base = lane * 9;
            let input_nodes = [
                query_results[base],
                query_results[base + 1],
                query_results[base + 2],
                query_results[base + 3],
                query_results[base + 4],
                query_results[base + 5],
                query_results[base + 6],
                query_results[base + 7],
                query_results[base + 8],
            ];
            let input_populations =
                input_nodes.map(|node| u64::from(self.node_columns.population(node) != 0));
            self.stats.simd.phase1_provisional_records += 1;
            out.push(SimdProvisionalRecord {
                physical_to_owner: ready.physical_to_owner,
                cache_key: ready.key,
                level: ready.key.structural.level,
                inputs: SimdProvisionalInputs::Nine {
                    nodes: input_nodes,
                    populations: input_populations,
                },
                payload: SimdProvisionalPayload::PhaseOne {
                    next_exp: ready.next_exp,
                    source_task_id: ready.task_id,
                },
            });
        }
    }

    pub(in crate::hashlife) fn build_phase2_provisional_records_batch(
        &mut self,
        ready_lanes: &[Phase2ReadyLane; SIMD_BATCH_LANES],
        active_lanes: usize,
        out: &mut Vec<SimdProvisionalRecord>,
    ) {
        if active_lanes == 0 || self.allocation_failed() {
            return;
        }
        let mut queries = [JumpQuery {
            node: NodeId::ZERO,
            step_exp: 0,
        }; SIMD_BATCH_LANES * 4];
        for (lane, ready) in ready_lanes[..active_lanes].iter().enumerate() {
            let lane_base = lane * 4;
            let inputs = ready.inputs;
            let next_exp = ready.next_exp;
            queries[lane_base] = JumpQuery {
                node: inputs[0],
                step_exp: next_exp,
            };
            queries[lane_base + 1] = JumpQuery {
                node: inputs[1],
                step_exp: next_exp,
            };
            queries[lane_base + 2] = JumpQuery {
                node: inputs[2],
                step_exp: next_exp,
            };
            queries[lane_base + 3] = JumpQuery {
                node: inputs[3],
                step_exp: next_exp,
            };
        }
        let query_results = self.jump_result_query_batch(queries, active_lanes * 4);
        if self.allocation_failed() {
            return;
        }
        for (lane, ready) in ready_lanes[..active_lanes].iter().enumerate() {
            let base = lane * 4;
            let input_nodes = [
                query_results[base],
                query_results[base + 1],
                query_results[base + 2],
                query_results[base + 3],
            ];
            let input_populations =
                input_nodes.map(|node| u64::from(self.node_columns.population(node) != 0));
            self.stats.simd.phase2_provisional_records += 1;
            out.push(SimdProvisionalRecord {
                physical_to_owner: ready.physical_to_owner,
                cache_key: ready.key,
                level: ready.key.structural.level,
                inputs: SimdProvisionalInputs::Four {
                    nodes: input_nodes,
                    populations: input_populations,
                },
                payload: SimdProvisionalPayload::PhaseTwo,
            });
        }
    }
}

#[cfg(test)]
impl HashLifeEngine {
    pub(in crate::hashlife) fn jump_result_batch<const N: usize>(
        &mut self,
        nodes: [NodeId; N],
        step_exp: u32,
    ) -> [NodeId; N] {
        self.jump_result_query_batch(nodes.map(|node| JumpQuery { node, step_exp }), N)
    }
}

#[cfg(test)]
mod failure_tests {
    #[cfg(feature = "authoritative-d4")]
    use super::JumpQuery;
    use super::{HashLifeEngine, NodeId, Phase1ReadyLane, Phase2ReadyLane, SIMD_BATCH_LANES};
    #[cfg(feature = "authoritative-d4")]
    use crate::RequiredExt;
    use crate::hashlife::Symmetry;

    #[test]
    #[cfg(feature = "authoritative-d4")]
    fn grouped_owner_miss_rechecks_legacy_path_without_fabricating_result() {
        let mut engine = HashLifeEngine::default();
        let source = engine.empty(3);
        let query = JumpQuery {
            node: source,
            step_exp: 0,
        };
        let (_, absent) = engine
            .fallback_grouped_owner_query(query)
            .or_invariant("fallback probe");
        assert!(absent.is_none());
        assert_eq!(engine.stats.scheduler.frames.grouped_owned_fallbacks, 1);
        let result = engine.empty(2);
        engine.insert_jump_result((source, 0), result);
        let (_, present) = engine
            .fallback_grouped_owner_query(query)
            .or_invariant("fallback retry");
        assert!(present.is_some());
        assert_eq!(engine.stats.scheduler.frames.grouped_owned_fallbacks, 2);
    }

    #[test]
    fn failed_dependency_does_not_probe_unpublished_grouped_results() {
        let mut engine = HashLifeEngine::default();
        let source = engine.empty(3);
        let probe = engine.canonical_jump_probe((source, 1));
        engine.begin_allocation_transaction(u128::MAX);
        // A mandatory child allocation failed before it could publish a result.
        // Smaller scratch allocations would still fit while the batch unwinds.
        assert!(!engine.reserve_transient_bytes(u128::MAX));
        let failure = engine.allocation_failure;
        let before = engine.stats.result_cache.jump_result_cache_lookups;
        let ready = Phase2ReadyLane {
            physical_to_owner: Symmetry::Identity,
            key: probe.key,
            next_exp: 1,
            inputs: [source; 4],
        };
        let mut output = Vec::with_capacity(SIMD_BATCH_LANES);
        engine.build_phase2_provisional_records_batch(&[ready; SIMD_BATCH_LANES], 1, &mut output);
        let phase_one = Phase1ReadyLane {
            physical_to_owner: Symmetry::Identity,
            task_id: 0,
            key: probe.key,
            next_exp: 1,
            inputs: [source; 9],
        };
        engine.build_phase1_provisional_records_batch(
            &[phase_one; SIMD_BATCH_LANES],
            1,
            &mut output,
        );
        assert!(
            output.is_empty(),
            "unpublished dependency values became ready work"
        );
        assert_eq!(engine.stats.result_cache.jump_result_cache_lookups, before);
        assert_eq!(engine.jump_result_batch([source; 4], 1), [NodeId::ZERO; 4]);
        let entries = engine.active_jump_results.len();
        engine.insert_jump_result((source, 1), engine.dead_leaf);
        assert_eq!(engine.active_jump_results.len(), entries);
        assert_eq!(engine.take_allocation_failure(), failure);

        // Clearing only the failed transaction allows exact work to be retried.
        engine.begin_allocation_transaction(u128::MAX);
        let expected = engine.empty(2);
        engine.insert_jump_result((source, 1), expected);
        assert_eq!(engine.jump_result_batch([source; 4], 1), [expected; 4]);
        assert_eq!(engine.take_allocation_failure(), None);
    }
}
