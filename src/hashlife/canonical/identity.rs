use crate::hashlife::{
    CanonicalNodeIdentity, CanonicalNodeProbe, CanonicalNodeRef, CanonicalStructKey,
    HashLifeEngine, JUMP_SYMMETRY_MAX_LEVEL, JUMP_SYMMETRY_MAX_POPULATION, NodeId, PackedNodeKey,
    PackedSymmetryKey, ProbeKey, Symmetry,
};

impl HashLifeEngine {
    pub(in crate::hashlife) fn canonicalize_packed_direct(
        &mut self,
        packed: PackedNodeKey,
        base_symmetry: Symmetry,
        count_fallback: bool,
    ) -> CanonicalNodeProbe {
        let input_children = self.direct_parent_input_children(packed, base_symmetry);
        self.canonicalize_packed_direct_known_children(
            packed,
            base_symmetry,
            input_children,
            count_fallback,
        )
    }

    pub(super) fn canonicalize_packed_direct_known_children(
        &mut self,
        packed: PackedNodeKey,
        base_symmetry: Symmetry,
        input_children: [CanonicalNodeRef; 4],
        count_fallback: bool,
    ) -> CanonicalNodeProbe {
        if let Some(canonical) =
            self.lookup_direct_parent_identity(packed.level, base_symmetry, input_children)
        {
            self.stats.canonical_cache.direct_parent_cached_result_hits += 1;
            let used_cached_fingerprint =
                base_symmetry == Symmetry::Identity && canonical.symmetry == Symmetry::Identity;
            return CanonicalNodeProbe {
                node: canonical,
                fingerprint: if used_cached_fingerprint {
                    packed.fingerprint()
                } else {
                    canonical.packed.fingerprint()
                },
                used_cached_fingerprint,
            };
        }

        self.stats.canonical_cache.direct_parent_winner_fallbacks += 1;
        let scan = |engine: &mut Self| {
            engine.stats.canonical_fallback.symmetry_scan_fallbacks += 1;
            let (packed, symmetry, structural) =
                engine.canonical_transform_winner_fallback(packed, base_symmetry, count_fallback);
            CanonicalNodeIdentity {
                packed,
                structural,
                symmetry,
            }
        };
        #[cfg(feature = "authoritative-d4")]
        let canonical = self
            .reuse_d4_owner(packed, base_symmetry, input_children, count_fallback)
            .unwrap_or_else(|| scan(self));
        #[cfg(not(feature = "authoritative-d4"))]
        let canonical = scan(self);
        let used_cached_fingerprint =
            base_symmetry == Symmetry::Identity && canonical.symmetry == Symmetry::Identity;
        CanonicalNodeProbe {
            node: canonical,
            fingerprint: if used_cached_fingerprint {
                packed.fingerprint()
            } else {
                canonical.packed.fingerprint()
            },
            used_cached_fingerprint,
        }
    }

    #[cfg(feature = "authoritative-d4")]
    fn reuse_d4_owner(
        &mut self,
        packed: PackedNodeKey,
        base_symmetry: Symmetry,
        input_children: [CanonicalNodeRef; 4],
        record_miss: bool,
    ) -> Option<CanonicalNodeIdentity> {
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.exhaustive_orientations {
            return None;
        }
        if packed.level == 0 || self.allocation_failed() {
            return None;
        }
        let occurrence = self.node_columns.identity_ref(self.find_node(&packed)?);
        let owner = self.canonical_caches.shapes[occurrence.index()];
        let physical_to_owner = occurrence.frame().inverse();
        let base_to_owner = base_symmetry.inverse().then(physical_to_owner);
        // Normalize in the owner's frame to select the lowest equivalent action.
        let winner = if owner.stabilizer == 1 {
            base_to_owner
        } else {
            super::d4_occurrence::Occurrence::new(occurrence.raw(), base_to_owner)?
                .normalized(owner.stabilizer)?
                .frame()
        };
        if record_miss {
            self.stats.transform.packed_d4_canonicalization_misses += 1;
        }
        self.stats.transform.d4_semantic_prefix_cache_bypasses += 1;
        let winner_packed = if physical_to_owner == Symmetry::Identity {
            packed
        } else {
            self.stats
                .canonical_fallback
                .canonical_transform_root_reconstructions += 1;
            let transformed = self.transform_packed_node_key(packed, base_symmetry.then(winner));
            if self.allocation_failed() {
                return Some(CanonicalNodeIdentity {
                    packed,
                    structural: owner.key,
                    symmetry: Symmetry::Identity,
                });
            }
            self.packed_root_from_transform_id(transformed)
        };
        let result = CanonicalNodeIdentity {
            packed: winner_packed,
            structural: owner.key,
            symmetry: winner,
        };
        if !self.allocation_failed() {
            self.backfill_direct_parent_identity(packed, base_symmetry, input_children, result);
        }
        Some(result)
    }

    pub(in crate::hashlife) fn canonicalize_packed_identity(
        &mut self,
        packed: PackedNodeKey,
    ) -> CanonicalNodeProbe {
        if packed.level == 0 {
            let structural = CanonicalStructKey::leaf(packed.children[0] != NodeId::ZERO);
            return CanonicalNodeProbe {
                node: CanonicalNodeIdentity {
                    packed,
                    structural,
                    symmetry: Symmetry::Identity,
                },
                fingerprint: packed.fingerprint(),
                used_cached_fingerprint: true,
            };
        }
        if let Some(cached) = self.lookup_canonical_packed_identity(packed) {
            return CanonicalNodeProbe {
                node: cached,
                fingerprint: if cached.symmetry == Symmetry::Identity {
                    packed.fingerprint()
                } else {
                    cached.packed.fingerprint()
                },
                used_cached_fingerprint: cached.symmetry == Symmetry::Identity,
            };
        }
        let canonical = self.canonicalize_packed_direct(packed, Symmetry::Identity, true);
        self.cache_canonical_packed_identity(packed, canonical.node);
        canonical
    }

    pub(in crate::hashlife) fn canonicalize_packed_under_symmetry(
        &mut self,
        packed: PackedNodeKey,
        base_symmetry: Symmetry,
    ) -> CanonicalNodeProbe {
        if base_symmetry == Symmetry::Identity {
            return self.canonicalize_packed_identity(packed);
        }
        if packed.level == 0 {
            let structural = CanonicalStructKey::leaf(packed.children[0] != NodeId::ZERO);
            return CanonicalNodeProbe {
                node: CanonicalNodeIdentity {
                    packed,
                    structural,
                    symmetry: Symmetry::Identity,
                },
                fingerprint: packed.fingerprint(),
                used_cached_fingerprint: false,
            };
        }
        let cache_key = PackedSymmetryKey {
            packed,
            symmetry: base_symmetry,
        };
        if let Some(cached) = self.lookup_canonical_oriented_identity(cache_key) {
            return CanonicalNodeProbe {
                node: cached,
                fingerprint: cached.packed.fingerprint(),
                used_cached_fingerprint: false,
            };
        }
        let canonical = self.canonicalize_packed_direct(packed, base_symmetry, false);
        self.cache_canonical_oriented_identity(cache_key, canonical.node);
        canonical
    }

    pub(in crate::hashlife) fn canonicalize_packed_nodes_batch<const N: usize>(
        &mut self,
        nodes: &[NodeId; N],
        active_lanes: usize,
    ) -> [CanonicalNodeProbe; N] {
        self.canonicalize_packed_nodes_batch_impl::<N, true>(nodes, active_lanes)
    }

    // Jump probes use the structural-key fingerprint, not this packed fingerprint.
    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) fn canonicalize_jump_node_without_packed_fingerprint(
        &mut self,
        node: NodeId,
    ) -> CanonicalNodeProbe {
        self.canonicalize_packed_nodes_batch_impl::<1, false>(&[node], 1)[0]
    }

    fn canonicalize_packed_nodes_batch_impl<const N: usize, const PACKED_FINGERPRINT: bool>(
        &mut self,
        nodes: &[NodeId; N],
        active_lanes: usize,
    ) -> [CanonicalNodeProbe; N] {
        let mut canonical = [CanonicalNodeProbe {
            node: CanonicalNodeIdentity {
                packed: PackedNodeKey::new(0, [NodeId::ZERO; 4]),
                structural: CanonicalStructKey::leaf(false),
                symmetry: Symmetry::Identity,
            },
            fingerprint: 0,
            used_cached_fingerprint: true,
        }; N];
        let mut miss_indices = [usize::MAX; N];
        let mut duplicate_source = [usize::MAX; N];
        let mut miss_count = 0;

        self.stats.simd.canonical_batch_lanes += active_lanes;
        self.stats.simd.canonical_batch_batches += usize::from(active_lanes != 0);

        for lane in 0..active_lanes {
            let node = nodes[lane];
            if self.node_columns.level(node) == 0 {
                let (packed, fingerprint) = self.node_columns.packed_key_and_fingerprint(node);
                canonical[lane] = CanonicalNodeProbe {
                    node: CanonicalNodeIdentity {
                        packed,
                        structural: CanonicalStructKey::leaf(packed.children[0] != NodeId::ZERO),
                        symmetry: Symmetry::Identity,
                    },
                    fingerprint,
                    used_cached_fingerprint: true,
                };
                continue;
            }
            if let Some(cached) = self.canonical_caches.node.get(&node) {
                self.stats.canonical_cache.canonical_node_cache_hits += 1;
                let used_cached_fingerprint = cached.symmetry == Symmetry::Identity;
                canonical[lane] = CanonicalNodeProbe {
                    node: cached,
                    fingerprint: if !PACKED_FINGERPRINT {
                        0
                    } else if used_cached_fingerprint {
                        self.node_columns.fingerprint(node)
                    } else {
                        cached.packed.fingerprint()
                    },
                    used_cached_fingerprint,
                };
                continue;
            }
            self.stats.canonical_cache.canonical_node_cache_misses += 1;
            if let Some(&source_lane) = miss_indices[..miss_count]
                .iter()
                .find(|&&source_lane| nodes[source_lane] == node)
            {
                duplicate_source[lane] = source_lane;
                continue;
            }
            miss_indices[miss_count] = lane;
            miss_count += 1;
        }

        if miss_count != 0 {
            for &lane in &miss_indices[..miss_count] {
                canonical[lane] =
                    self.canonicalize_packed_identity(self.node_columns.packed_key(nodes[lane]));
                let node = nodes[lane];
                // During authoritative scheduler work the packed identity map
                // already records this exact node's key. Avoid a second optional
                // mapping for the same query; a miss can always use that map.
                if !cfg!(feature = "authoritative-d4") || !self.scheduler_active {
                    self.publish_optional_cache(
                        |engine| &engine.canonical_caches.node,
                        |engine| &mut engine.canonical_caches.node,
                        node,
                        ProbeKey::fingerprint(&node),
                        canonical[lane].node,
                    );
                }
            }
            for lane in 0..active_lanes {
                let source_lane = duplicate_source[lane];
                if source_lane != usize::MAX {
                    canonical[lane] = canonical[source_lane];
                }
            }
        }

        canonical
    }

    pub(super) fn materialize_packed_node_key_internal(&mut self, packed: PackedNodeKey) -> NodeId {
        self.future_state.admission.record_phase_work(
            crate::hashlife::work::WorkPhase::Adaptation,
            crate::hashlife::work::PrimitiveWorkV1 {
                logical_compare: 1 + u128::from(packed.level == 0),
                word_load_64: 1,
                ..crate::hashlife::work::PrimitiveWorkV1::default()
            },
        );
        if packed.level == 0 {
            return if packed.children[0] == NodeId::ZERO {
                self.dead_leaf
            } else {
                self.live_leaf
            };
        }
        self.join(
            packed.children[0],
            packed.children[1],
            packed.children[2],
            packed.children[3],
        )
    }

    pub(in crate::hashlife) fn materialize_packed_node_key(
        &mut self,
        packed: PackedNodeKey,
    ) -> NodeId {
        let (cached, receipt) = self.result_caches.materialized_packed.get_metered(&packed);
        self.future_state
            .admission
            .record_probe_receipt(crate::hashlife::work::WorkPhase::Adaptation, receipt);
        if let Some(node) = cached {
            return node;
        }
        self.stats.transform.packed_cache_result_materializations += 1;
        let node = self.materialize_packed_node_key_internal(packed);
        self.publish_optional_cache(
            |engine| &engine.result_caches.materialized_packed,
            |engine| &mut engine.result_caches.materialized_packed,
            packed,
            packed.fingerprint(),
            node,
        );
        node
    }

    pub(in crate::hashlife) fn canonicalize_packed_node(
        &mut self,
        node: NodeId,
    ) -> CanonicalNodeProbe {
        self.canonicalize_packed_nodes_batch(&[node], 1)[0]
    }

    pub(in crate::hashlife) fn should_symmetry_canonicalize_jump_node(&self, node: NodeId) -> bool {
        #[cfg(test)]
        if let Some((max_level, max_population)) = self.symmetry_gate_override {
            return self.node_columns.level(node) <= max_level
                && self.node_columns.population(node) <= u128::from(max_population);
        }
        self.node_columns.level(node) <= JUMP_SYMMETRY_MAX_LEVEL
            && self.node_columns.population(node) <= u128::from(JUMP_SYMMETRY_MAX_POPULATION)
    }
}
