#[cfg(feature = "authoritative-d4")]
use crate::RequiredExt;
use crate::hashlife::work::{PrimitiveWorkV1, WorkPhase};
use crate::hashlife::{
    CanonicalJumpKey, CanonicalNodeProbe, CanonicalNodeRef, CanonicalShapeId, HashLifeEngine,
    NodeId, PackedNodeKey, PackedSymmetryKey, Phase2CommitLane, ProbeKey, Symmetry,
};

#[derive(Clone, Copy)]
struct PackedCanonicalInputRecord {
    input: PackedSymmetryKey,
    input_children: [CanonicalNodeRef; 4],
    canonical_entry: PackedSymmetryKey,
}

impl HashLifeEngine {
    pub(in crate::hashlife) fn record_and_publish_jump_entry(
        &mut self,
        key: CanonicalJumpKey,
        fingerprint: u64,
        entry: PackedSymmetryKey,
    ) {
        if self.allocation_failed() {
            return;
        }
        if !self.record_active_jump_result(key, fingerprint, entry) {
            return;
        }
        self.publish_future_jump_entry(key, entry);
        #[cfg(any(test, feature = "experimental-future"))]
        self.publish_parametric_jump_entry(key, entry);
        if !self.should_publish_resident_jump(key) {
            return;
        }
        self.publish_optional_cache(
            |engine| &engine.result_caches.jump,
            |engine| &mut engine.result_caches.jump,
            key,
            fingerprint,
            entry,
        );
    }

    #[inline]
    pub(in crate::hashlife) fn oriented_packed_result(
        &mut self,
        packed: PackedNodeKey,
        cached_result_symmetry: Symmetry,
        output_symmetry: Symmetry,
    ) -> PackedNodeKey {
        let combined = cached_result_symmetry.inverse().then(output_symmetry);
        self.future_state.admission.record_phase_work(
            WorkPhase::Adaptation,
            PrimitiveWorkV1 {
                logical_compare: 1,
                word_load_64: 2,
                ..PrimitiveWorkV1::default()
            },
        );
        if combined == Symmetry::Identity {
            packed
        } else {
            // A live authoritative occurrence carries an exact stabilizer in
            // its physical frame. A fixing action needs no realized transform.
            #[cfg(all(feature = "authoritative-d4", not(feature = "compact-node-index")))]
            if let Some(node) = self.find_node(&packed) {
                let occurrence = self.node_columns.identity_ref(node);
                if self.shape_stabilizer(occurrence) & (1 << (combined as u8)) != 0 {
                    return packed;
                }
            }
            let cache_key = PackedSymmetryKey {
                packed,
                symmetry: combined,
            };
            self.stats.result_cache.oriented_result_cache_lookups += 1;
            let (cached, receipt) = self.result_caches.oriented.get_metered(&cache_key);
            self.future_state
                .admission
                .record_probe_receipt(WorkPhase::Adaptation, receipt);
            if let Some(oriented_packed) = cached {
                self.stats.result_cache.oriented_result_cache_hits += 1;
                oriented_packed
            } else {
                self.stats.result_cache.oriented_result_cache_misses += 1;
                #[cfg(all(feature = "authoritative-d4", feature = "compact-node-index"))]
                {
                    let (cached_node, cached_receipt) =
                        self.result_caches.materialized_packed.get_metered(&packed);
                    self.future_state
                        .admission
                        .record_probe_receipt(WorkPhase::Adaptation, cached_receipt);
                    if let Some(node) = cached_node.or_else(|| self.find_node(&packed)) {
                        let occurrence = self.node_columns.identity_ref(node);
                        if self.shape_stabilizer(occurrence) & (1 << (combined as u8)) != 0 {
                            return packed;
                        }
                    }
                }
                self.stats.transform.packed_inverse_transform_hits += 1;
                self.stats
                    .canonical_fallback
                    .oriented_transform_root_reconstructions += 1;
                let transformed = self.transform_packed_node_key(packed, combined);
                if self.allocation_failed() {
                    return packed;
                }
                let oriented_packed = self.packed_root_from_transform_id(transformed);
                self.publish_optional_cache(
                    |engine| &engine.result_caches.oriented,
                    |engine| &mut engine.result_caches.oriented,
                    cache_key,
                    cache_key.fingerprint(),
                    oriented_packed,
                );
                oriented_packed
            }
        }
    }

    #[inline]
    pub(in crate::hashlife) fn materialize_oriented_packed_result(
        &mut self,
        packed: PackedNodeKey,
        cached_result_symmetry: Symmetry,
        output_symmetry: Symmetry,
    ) -> NodeId {
        // Empty is fixed by every output frame. The exact four child
        // handles suffice, so a resident answer needs no interner probe.
        #[cfg(all(
            feature = "experimental-future",
            feature = "authoritative-d4",
            feature = "packed-leaf",
            not(feature = "pressure-short-prefix")
        ))]
        if packed.level == 4
            && self
                .future_state
                .experimental
                .constraint_separator
                .miter_parent
            && let Some([child, result]) = self.empty_by_level.get(3..5)
            && packed.children == [*child; 4]
            && !self.allocation_failed()
        {
            return *result;
        }
        let oriented_packed =
            self.oriented_packed_result(packed, cached_result_symmetry, output_symmetry);
        if self.allocation_failed() {
            return self.dead_leaf;
        }
        self.materialize_packed_node_key(oriented_packed)
    }

    fn canonicalize_result_under_input_symmetry(
        &mut self,
        result: NodeId,
        input_symmetry: Symmetry,
        symmetry_admitted: bool,
    ) -> CanonicalNodeProbe {
        if !symmetry_admitted {
            return self.canonicalize_blocked_jump_node(result);
        }
        let result_packed = self.node_columns.packed_key(result);
        self.canonicalize_packed_result_input(PackedSymmetryKey {
            packed: result_packed,
            symmetry: input_symmetry,
        })
    }

    #[inline]
    fn canonicalize_packed_result_input(&mut self, input: PackedSymmetryKey) -> CanonicalNodeProbe {
        if input.symmetry == Symmetry::Identity {
            self.canonicalize_packed_identity(input.packed)
        } else {
            self.stats
                .canonical_cache
                .symmetry_aware_result_canonicalization_lookups += 1;
            self.stats.result_cache.canonical_result_insert_bypasses += 1;
            self.canonicalize_packed_under_symmetry(input.packed, input.symmetry)
        }
    }

    #[inline]
    fn canonical_packed_result_entry(&mut self, input: PackedSymmetryKey) -> PackedSymmetryKey {
        let canonical = self.canonicalize_packed_result_input(input);
        PackedSymmetryKey {
            packed: canonical.node.packed,
            symmetry: canonical.node.symmetry,
        }
    }

    fn canonical_packed_result_entries_for_unique_inputs(
        &mut self,
        unique_inputs: &mut [PackedCanonicalInputRecord],
    ) {
        if unique_inputs.is_empty() {
            return;
        }

        for record in unique_inputs {
            let snapshot = *record;
            let input = snapshot.input;
            if input.packed.level == 0 {
                record.canonical_entry = self.canonical_packed_result_entry(input);
                continue;
            }

            if let Some(cached) = self.lookup_direct_parent_identity(
                input.packed.level,
                input.symmetry,
                snapshot.input_children,
            ) {
                self.stats.canonical_cache.direct_parent_cached_result_hits += 1;
                if input.symmetry == Symmetry::Identity {
                    self.cache_canonical_packed_identity(input.packed, cached);
                } else {
                    self.cache_canonical_oriented_identity(input, cached);
                }
                record.canonical_entry = PackedSymmetryKey {
                    packed: cached.packed,
                    symmetry: cached.symmetry,
                };
                continue;
            }

            if input.symmetry == Symmetry::Identity {
                if let Some(cached) = self.lookup_canonical_packed_identity(input.packed) {
                    self.backfill_direct_parent_identity(
                        input.packed,
                        input.symmetry,
                        snapshot.input_children,
                        cached,
                    );
                    record.canonical_entry = PackedSymmetryKey {
                        packed: cached.packed,
                        symmetry: cached.symmetry,
                    };
                    continue;
                }
            } else if let Some(cached) = self.lookup_canonical_oriented_identity(input) {
                self.backfill_direct_parent_identity(
                    input.packed,
                    input.symmetry,
                    snapshot.input_children,
                    cached,
                );
                record.canonical_entry = PackedSymmetryKey {
                    packed: cached.packed,
                    symmetry: cached.symmetry,
                };
                continue;
            }

            self.stats
                .canonical_fallback
                .canonical_result_unique_parent_shapes += 1;
            self.stats
                .canonical_fallback
                .canonical_result_batch_fallbacks += 1;
            let canonical = self.canonicalize_packed_direct_known_children(
                input.packed,
                input.symmetry,
                snapshot.input_children,
                input.symmetry == Symmetry::Identity,
            );
            let entry = PackedSymmetryKey {
                packed: canonical.node.packed,
                symmetry: canonical.node.symmetry,
            };
            if input.symmetry == Symmetry::Identity {
                self.cache_canonical_packed_identity(input.packed, canonical.node);
            } else {
                self.cache_canonical_oriented_identity(input, canonical.node);
            }
            record.canonical_entry = entry;
        }
    }

    pub(in crate::hashlife) fn canonicalize_phase2_commit_lanes(
        &mut self,
        lanes: &mut [Phase2CommitLane],
    ) {
        if lanes.is_empty() {
            return;
        }
        if lanes.len() > crate::simd_layout::SIMD_BATCH_LANES {
            crate::invariant_failure!("phase-2 canonicalization exceeded SIMD lane workspace");
        }
        let empty_entry = PackedSymmetryKey {
            packed: PackedNodeKey::new(0, [NodeId::ZERO; 4]),
            symmetry: Symmetry::Identity,
        };
        let empty_record = PackedCanonicalInputRecord {
            input: empty_entry,
            input_children: [CanonicalShapeId::DEAD; 4],
            canonical_entry: empty_entry,
        };
        let mut unique_inputs = [empty_record; crate::simd_layout::SIMD_BATCH_LANES];
        let mut unique_count = 0;
        for lane in lanes.iter_mut() {
            let packed_input = lane.packed_input;
            // Keep the physical result and its exact owner-frame tag in the
            // existing cache; a consumer applies the relative frame.
            #[cfg(feature = "authoritative-d4")]
            if packed_input.symmetry == Symmetry::Identity || lane.key.symmetry_admitted {
                lane.unique_input_index = usize::MAX;
                lane.canonical_entry = packed_input;
                continue;
            }
            if !lane.key.symmetry_admitted {
                lane.unique_input_index = usize::MAX;
                lane.canonical_entry = packed_input;
                continue;
            }
            if let Some(index) = unique_inputs[..unique_count]
                .iter()
                .position(|record| record.input == packed_input)
            {
                lane.unique_input_index = index;
                self.stats
                    .canonical_fallback
                    .canonical_result_batch_local_reuses += 1;
            } else {
                lane.unique_input_index = unique_count;
                unique_inputs[unique_count] = PackedCanonicalInputRecord {
                    input: packed_input,
                    input_children: if packed_input.packed.level == 0 {
                        [CanonicalShapeId::DEAD; 4]
                    } else {
                        self.direct_parent_input_children(
                            packed_input.packed,
                            packed_input.symmetry,
                        )
                    },
                    canonical_entry: empty_entry,
                };
                unique_count += 1;
            }
        }
        self.stats.canonical_fallback.canonical_result_unique_inputs += unique_count;

        let phase2_fallbacks_before = self
            .stats
            .canonical_fallback
            .canonical_result_batch_fallbacks;
        self.canonical_packed_result_entries_for_unique_inputs(&mut unique_inputs[..unique_count]);
        self.stats.canonical_fallback.canonical_phase2_fallbacks += self
            .stats
            .canonical_fallback
            .canonical_result_batch_fallbacks
            - phase2_fallbacks_before;
        for lane in lanes.iter_mut() {
            if lane.unique_input_index != usize::MAX {
                lane.canonical_entry = unique_inputs[lane.unique_input_index].canonical_entry;
            }
        }
    }

    #[cfg(feature = "authoritative-d4")]
    pub(in crate::hashlife) fn owned_representative_action(
        &self,
        occurrence: CanonicalNodeRef,
    ) -> Symmetry {
        let frame = occurrence.frame();
        if frame == Symmetry::Identity {
            return Symmetry::Identity;
        }
        let stabilizer = self.canonical_caches.shapes[occurrence.index()].stabilizer;
        let inverse = frame.inverse();
        if stabilizer == 1 {
            return inverse;
        }
        Symmetry::ALL
            .into_iter()
            .filter(|action| stabilizer & (1 << action.fingerprint_code()) != 0)
            .map(|fixed| inverse.then(fixed))
            .min()
            .or_invariant("stabilizer contains identity")
    }

    /// The authoritative occurrence already identifies the exact Morton
    /// representative. Only bypass canonicalization when an exact entry is
    /// present; misses continue through ordinary admission and cache backfill.
    #[cfg(feature = "authoritative-d4")]
    pub(in crate::hashlife) fn try_owned_exact_jump_hit(
        &mut self,
        request: (NodeId, u32),
    ) -> Option<Option<NodeId>> {
        if !self.should_symmetry_canonicalize_jump_node(request.0) {
            return None;
        }
        let occurrence = self.node_columns.identity_ref(request.0);
        let structural = self.canonical_caches.shapes[occurrence.index()].key;
        let key = CanonicalJumpKey {
            structural,
            step_exp: request.1,
            symmetry_admitted: true,
        };
        let fingerprint = key.fingerprint();
        let (retained, retained_work) = self
            .result_caches
            .jump
            .get_with_fingerprint_metered(&key, fingerprint);
        self.future_state
            .admission
            .record_probe_receipt(WorkPhase::AdmissionProbing, retained_work);
        let result = if let Some(found) = retained {
            Some(found)
        } else {
            let (active, active_work) = self
                .active_jump_results
                .get_with_fingerprint_metered(&key, fingerprint);
            self.future_state
                .admission
                .record_probe_receipt(WorkPhase::AdmissionProbing, active_work);
            active
        }?;
        let symmetry = self.owned_representative_action(occurrence);
        self.record_symmetry_gate_decision(request.0);
        self.record_fingerprint_probe(symmetry == Symmetry::Identity, 1);
        self.stats.result_cache.jump_result_cache_lookups += 1;
        if retained.is_some() {
            self.stats.result_cache.jump_result_cache_hits += 1;
        }
        if symmetry != Symmetry::Identity {
            self.stats.result_cache.symmetric_jump_result_cache_hits += 1;
        }
        let materialized = self.materialize_oriented_packed_result(
            result.packed,
            result.symmetry,
            symmetry.inverse(),
        );
        #[cfg(any(test, feature = "experimental-future"))]
        if !self.future_state.experimental.exact_warm_hit {
            self.finish_parametric_adapter(key, !self.allocation_failed());
        }
        Some((!self.allocation_failed()).then_some(materialized))
    }

    pub(in crate::hashlife) fn cached_jump_result(&mut self, key: (NodeId, u32)) -> Option<NodeId> {
        if self.allocation_failed() {
            return None;
        }
        #[cfg(feature = "authoritative-d4")]
        if let Some(result) = self.try_owned_exact_jump_hit(key) {
            return result;
        }
        let jump_probe = self.canonical_jump_probe(key);
        if self.allocation_failed() {
            return None;
        }
        #[cfg(feature = "parent-miss-kernel")]
        if self.future_state.parent_miss_watch == Some(key.0) && key.1 == 0 {
            self.future_state.parent_miss_probe = Some((jump_probe.key, jump_probe.fingerprint));
        }
        self.record_fingerprint_probe(jump_probe.used_cached_fingerprint, 1);
        let inverse = jump_probe.node.symmetry.inverse();
        self.stats.result_cache.jump_result_cache_lookups += 1;
        let (retained_result, receipt) = self
            .result_caches
            .jump
            .get_with_fingerprint_metered(&jump_probe.key, jump_probe.fingerprint);
        self.future_state
            .admission
            .record_probe_receipt(WorkPhase::AdmissionProbing, receipt);
        let exact_result = if retained_result.is_some() {
            retained_result
        } else {
            let (active, receipt) = self
                .active_jump_results
                .get_with_fingerprint_metered(&jump_probe.key, jump_probe.fingerprint);
            self.future_state
                .admission
                .record_probe_receipt(WorkPhase::AdmissionProbing, receipt);
            active
        };
        #[cfg(any(test, feature = "experimental-future"))]
        if exact_result.is_none()
            && key.1 == 3
            && self.node_columns.level(key.0) == 5
            && let Some(result) = self.try_through_eight_parent(key.0)
        {
            self.insert_jump_result(key, result);
            if !self.allocation_failed() {
                self.stats.scheduler.packed_parent_cold_joins += 1;
            }
            return Some(result);
        }
        #[cfg(any(test, feature = "experimental-future"))]
        if exact_result.is_none()
            && self.future_state.experimental.constraint_separator.enabled
            && key.1 == 1
            && self.node_columns.level(key.0) == 4
            && let Some(result) = self.try_constraint_separator_parent(key.0)
        {
            self.insert_jump_result(key, result);
            if !self.allocation_failed() {
                self.stats.scheduler.packed_parent_cold_joins += 1;
            }
            return Some(result);
        }
        #[cfg(any(test, feature = "experimental-future"))]
        if exact_result.is_none()
            && self.future_state.experimental.constraint_separator.enabled
            && key.1 == 2
            && self.node_columns.level(key.0) == 5
            && let Some(result) = self.try_deep_constraint_parent(key.0)
        {
            self.insert_jump_result(key, result);
            if !self.allocation_failed() {
                self.stats.scheduler.packed_parent_cold_joins += 1;
            }
            return Some(result);
        }
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.exact_warm_hit
            && let Some(result) = exact_result
        {
            if retained_result.is_some() {
                self.stats.result_cache.jump_result_cache_hits += 1;
            }
            if jump_probe.node.symmetry != Symmetry::Identity {
                self.stats.result_cache.symmetric_jump_result_cache_hits += 1;
            }
            let materialized =
                self.materialize_oriented_packed_result(result.packed, result.symmetry, inverse);
            return (!self.allocation_failed()).then_some(materialized);
        }
        let future_hit = exact_result.is_none();
        let result = if let Some(result) = exact_result {
            result
        } else {
            #[cfg(any(test, feature = "experimental-future"))]
            let packed_eligible = self.packed_future_supports(jump_probe.key);
            #[cfg(not(any(test, feature = "experimental-future")))]
            let packed_eligible = false;
            let result =
                self.lookup_future_jump_result_with_admission(jump_probe.key, !packed_eligible);
            #[cfg(any(test, feature = "experimental-future"))]
            let result = result.or_else(|| {
                packed_eligible
                    .then(|| self.lookup_parametric_jump_result(jump_probe.key))
                    .flatten()
            });
            result?
        };
        if retained_result.is_some() {
            self.stats.result_cache.jump_result_cache_hits += 1;
        }
        if jump_probe.node.symmetry != Symmetry::Identity {
            self.stats.result_cache.symmetric_jump_result_cache_hits += 1;
        }
        let adapter_before = (
            self.node_count(),
            self.stats.transform.packed_recursive_transform_hits,
            self.stats.transform.packed_recursive_transform_misses,
        );
        let materialized = {
            let _adaptation_phase = future_hit.then(|| {
                self.future_state
                    .admission
                    .work_phase_scope(WorkPhase::Adaptation)
            });
            self.materialize_oriented_packed_result(result.packed, result.symmetry, inverse)
        };
        #[cfg(any(test, feature = "experimental-future"))]
        self.finish_parametric_adapter(jump_probe.key, !self.allocation_failed());
        if future_hit {
            let adapter_work = 1
                + self.node_count().saturating_sub(adapter_before.0)
                + self
                    .stats
                    .transform
                    .packed_recursive_transform_hits
                    .saturating_sub(adapter_before.1)
                + self
                    .stats
                    .transform
                    .packed_recursive_transform_misses
                    .saturating_sub(adapter_before.2);
            self.stats.future.economics.adapter_work += adapter_work;
            self.finish_future_adapter(jump_probe.key, adapter_work, !self.allocation_failed());
        }
        if self.allocation_failed() {
            if future_hit {
                self.stats.future.economics.adapter_failures += 1;
            }
            return None;
        }
        if future_hit {
            self.stats.future.saved_jump_lookups += 1;
        }
        Some(materialized)
    }

    pub(in crate::hashlife) fn insert_jump_result(&mut self, key: (NodeId, u32), result: NodeId) {
        if self.allocation_failed() {
            return;
        }
        let jump_probe = self.canonical_jump_probe(key);
        if self.allocation_failed() {
            return;
        }
        self.record_fingerprint_probe(jump_probe.used_cached_fingerprint, 1);
        let canonical_result = self.canonicalize_result_under_input_symmetry(
            result,
            jump_probe.node.symmetry,
            jump_probe.key.symmetry_admitted,
        );
        self.record_and_publish_jump_entry(
            jump_probe.key,
            jump_probe.fingerprint,
            PackedSymmetryKey {
                packed: canonical_result.node.packed,
                symmetry: canonical_result.node.symmetry,
            },
        );
    }

    pub(in crate::hashlife) fn insert_canonical_jump_result(
        &mut self,
        key: CanonicalJumpKey,
        result: NodeId,
    ) {
        if self.allocation_failed() {
            return;
        }
        let packed = self.node_columns.packed_key(result);
        // This result was computed for the canonical task itself. Its physical
        // orientation already is the task frame; keep it and record identity
        // instead of realizing a second canonical result subtree.
        #[cfg(feature = "authoritative-d4")]
        let entry = PackedSymmetryKey {
            packed,
            symmetry: Symmetry::Identity,
        };
        #[cfg(not(feature = "authoritative-d4"))]
        let entry = if key.symmetry_admitted {
            self.canonical_packed_result_entry(PackedSymmetryKey {
                packed,
                symmetry: Symmetry::Identity,
            })
        } else {
            PackedSymmetryKey {
                packed,
                symmetry: Symmetry::Identity,
            }
        };
        let fingerprint = key.fingerprint();
        self.record_and_publish_jump_entry(key, fingerprint, entry);
    }

    pub(in crate::hashlife) fn jump_result(&mut self, key: (NodeId, u32)) -> NodeId {
        match self.cached_jump_result(key) {
            Some(result) => result,
            None if self.allocation_failed() => self.dead_leaf,
            None => crate::invariant_failure!("missing HashLife jump result"),
        }
    }
}

#[cfg(test)]
impl HashLifeEngine {
    pub(in crate::hashlife) fn cached_root_result(&mut self, key: (NodeId, u32)) -> Option<NodeId> {
        let jump_probe = self.canonical_jump_probe(key);
        self.record_fingerprint_probe(jump_probe.used_cached_fingerprint, 1);
        self.stats.result_cache.root_result_cache_lookups += 1;
        let result = if let Some(result) = self
            .result_caches
            .root
            .get_with_fingerprint(&jump_probe.key, jump_probe.fingerprint)
        {
            result
        } else {
            self.stats.result_cache.root_result_cache_misses += 1;
            return None;
        };
        self.stats.result_cache.root_result_cache_hits += 1;
        Some(self.materialize_oriented_packed_result(
            result.packed,
            result.symmetry,
            jump_probe.node.symmetry.inverse(),
        ))
    }

    pub(in crate::hashlife) fn insert_root_result(&mut self, key: (NodeId, u32), result: NodeId) {
        let jump_probe = self.canonical_jump_probe(key);
        self.record_fingerprint_probe(jump_probe.used_cached_fingerprint, 1);
        let canonical_result = self.canonicalize_result_under_input_symmetry(
            result,
            jump_probe.node.symmetry,
            jump_probe.key.symmetry_admitted,
        );
        self.publish_optional_cache(
            |engine| &engine.result_caches.root,
            |engine| &mut engine.result_caches.root,
            jump_probe.key,
            jump_probe.fingerprint,
            PackedSymmetryKey {
                packed: canonical_result.node.packed,
                symmetry: canonical_result.node.symmetry,
            },
        );
    }
}

#[cfg(test)]
mod tests;
