use super::*;
use crate::hashlife::cache_lifecycle::clear_reclamation_table;
use crate::hashlife::gc::GC_SLICE_UNITS;
use crate::hashlife::work::WorkPhase;

#[cfg(feature = "authoritative-d4")]
fn pullback_packed_morton_prefix(mut word: u64, level: u32, frame: Symmetry) -> u64 {
    // The same permutation acts independently on each two-bit Morton digit.
    let digit_masks = [
        (1, 0x1111_1111_1111_1111_u64),
        (4, 0x000f_000f_000f_000f),
        (16, 0x0000_0000_0000_ffff),
    ];
    let permutation = frame.quadrant_perm();
    let digits = usize::try_from(level).or_invariant("packed Morton depth fits");
    for &(span, mask) in &digit_masks[..digits] {
        let mut reordered = 0;
        for (output, input) in permutation.into_iter().enumerate() {
            let bits = (word >> ((3 - input) * span)) & mask;
            reordered |= bits << ((3 - output) * span);
        }
        word = reordered;
    }
    word
}

impl HashLifeEngine {
    pub(in crate::hashlife) fn canonical_parent_key(
        &self,
        level: u32,
        children: [CanonicalNodeRef; 4],
    ) -> CanonicalStructKey {
        #[cfg(feature = "authoritative-d4")]
        let fingerprint = {
            debug_assert!(
                children
                    .iter()
                    .all(|child| child.index() < self.canonical_caches.shapes.len())
            );
            crate::hashing::labelled_node_fingerprint(level, children.map(u64::from))
        };
        #[cfg(not(feature = "authoritative-d4"))]
        let fingerprint = structural_node_fingerprint(
            level,
            children.map(|child| self.canonical_caches.shapes[child.index()].key.fingerprint),
        );
        CanonicalStructKey {
            level,
            children,
            fingerprint,
        }
    }

    #[cfg(not(feature = "authoritative-d4"))]
    pub(in crate::hashlife) fn canonical_prefix(&self, shape: CanonicalNodeRef) -> SemanticPrefix {
        self.canonical_caches.shapes[shape.index()].prefix
    }

    #[cfg(not(feature = "authoritative-d4"))]
    pub(super) fn canonical_key_prefix(&self, key: CanonicalStructKey) -> SemanticPrefix {
        if key.level == 0 {
            SemanticPrefix::leaf(key.children[0] != CanonicalShapeId::DEAD)
        } else {
            SemanticPrefix::parent(key.children.map(|child| self.canonical_prefix(child)))
        }
    }

    #[cfg(feature = "authoritative-d4")]
    pub(in crate::hashlife) fn canonical_prefix(
        &self,
        mut shape: CanonicalNodeRef,
    ) -> SemanticPrefix {
        loop {
            let meta = self.canonical_caches.shapes[shape.index()];
            let frame = shape.frame();
            #[cfg(not(feature = "pressure-short-prefix"))]
            if frame == Symmetry::Identity || meta.key.level == 0 {
                return meta.prefix;
            }
            if meta.key.level <= 3 {
                #[cfg(feature = "pressure-short-prefix")]
                let word = meta.prefix;
                #[cfg(not(feature = "pressure-short-prefix"))]
                let word = meta.prefix.words[0];
                let physical = if frame == Symmetry::Identity {
                    word
                } else {
                    pullback_packed_morton_prefix(word, meta.key.level, frame)
                };
                return SemanticPrefix {
                    words: [physical, 0],
                    bit_len: 1 << (2 * meta.key.level),
                    complete: true,
                };
            }
            if meta.key.level == 4 {
                return self.physical_parent_prefix(4, self.oriented_shape_children(shape));
            }
            // At deeper levels the first 128 bits all come from the leading child.
            let leading = meta.key.children[frame.quadrant_perm()[0]];
            shape = self.apply_shape_frame(leading, frame);
        }
    }

    #[cfg(feature = "authoritative-d4")]
    pub(super) fn canonical_key_prefix(&self, key: CanonicalStructKey) -> SemanticPrefix {
        if key.level == 0 {
            return SemanticPrefix::leaf(key.children[0] != CanonicalShapeId::DEAD);
        }
        self.physical_parent_prefix(key.level, key.children)
    }

    #[cfg(feature = "authoritative-d4")]
    fn physical_parent_prefix(
        &self,
        level: u32,
        children: [CanonicalNodeRef; 4],
    ) -> SemanticPrefix {
        match level {
            1..=3 => SemanticPrefix::parent(children.map(|child| self.canonical_prefix(child))),
            4 => {
                let left = self.canonical_prefix(children[0]);
                let right = self.canonical_prefix(children[1]);
                SemanticPrefix {
                    words: [left.words[0], right.words[0]],
                    bit_len: 128,
                    complete: false,
                }
            }
            _ => SemanticPrefix {
                complete: false,
                ..self.canonical_prefix(children[0])
            },
        }
    }

    #[cfg(not(feature = "authoritative-d4"))]
    fn compare_canonical_shapes(
        &self,
        mut left: CanonicalNodeRef,
        mut right: CanonicalNodeRef,
    ) -> std::cmp::Ordering {
        use std::cmp::Ordering;

        while left != right {
            let left_meta = self.canonical_caches.shapes[left.index()];
            let right_meta = self.canonical_caches.shapes[right.index()];
            let ordering = left_meta.key.level.cmp(&right_meta.key.level);
            if ordering != Ordering::Equal {
                return ordering;
            }
            let ordering = left_meta.prefix.words.cmp(&right_meta.prefix.words);
            if ordering != Ordering::Equal {
                return ordering;
            }
            // Interning gives equal oriented contents the same handle in
            // this epoch. The first unequal quadrant decides the whole
            // Morton order, so there are no remaining siblings to revisit.
            let Some((left_child, right_child)) = left_meta
                .key
                .children
                .into_iter()
                .zip(right_meta.key.children)
                .find(|(a, b)| a != b)
            else {
                return Ordering::Equal;
            };
            (left, right) = (left_child, right_child);
        }
        Ordering::Equal
    }

    #[cfg(feature = "authoritative-d4")]
    fn compare_canonical_shapes(
        &self,
        mut left: CanonicalNodeRef,
        mut right: CanonicalNodeRef,
    ) -> std::cmp::Ordering {
        while left != right {
            let a = self.oriented_shape_key(left);
            let b = self.oriented_shape_key(right);
            let level_order = a.level.cmp(&b.level);
            if level_order != std::cmp::Ordering::Equal {
                return level_order;
            }
            if a.level == 0 {
                return a.children[0].raw().cmp(&b.children[0].raw());
            }
            let Some((next_left, next_right)) =
                a.children.into_iter().zip(b.children).find(|(x, y)| x != y)
            else {
                return std::cmp::Ordering::Equal;
            };
            left = next_left;
            right = next_right;
        }
        std::cmp::Ordering::Equal
    }

    pub(in crate::hashlife) fn compare_canonical_keys(
        &self,
        left: CanonicalStructKey,
        right: CanonicalStructKey,
    ) -> std::cmp::Ordering {
        let level_ordering = left.level.cmp(&right.level);
        if level_ordering != std::cmp::Ordering::Equal {
            return level_ordering;
        }
        if left.level == 0 {
            return left.children[0].raw().cmp(&right.children[0].raw());
        }
        for index in 0..4 {
            let ordering =
                self.compare_canonical_shapes(left.children[index], right.children[index]);
            if ordering != std::cmp::Ordering::Equal {
                return ordering;
            }
        }
        std::cmp::Ordering::Equal
    }

    #[cfg(not(feature = "authoritative-d4"))]
    pub(in crate::hashlife) fn lookup_owned_shape(
        &mut self,
        key: CanonicalStructKey,
    ) -> Option<CanonicalNodeRef> {
        self.find_canonical_shape(&key)
    }

    pub(in crate::hashlife) fn intern_canonical_shape(
        &mut self,
        structural: CanonicalStructKey,
    ) -> CanonicalNodeRef {
        if let Some(existing) = self.find_canonical_shape(&structural) {
            return existing;
        }
        #[cfg(feature = "authoritative-d4")]
        if (1..=3).contains(&structural.level) {
            // Complete child prefixes encode the cells without opening the DAG.
            use crate::hashlife::kernels::d4_tile::{TileMinimum, expand_shallow_morton};
            let source = self.canonical_key_prefix(structural);
            debug_assert!(source.complete);
            let word = expand_shallow_morton(source.words[0], structural.level);
            let mut minima = [TileMinimum::default(); 1];
            crate::hashlife::kernels::KernelSet::selected()
                .normalize_d4_tiles(&[word], &mut minima);
            return self.intern_d4_packed_minimum(structural, minima[0]);
        }
        #[cfg(feature = "authoritative-d4")]
        if structural.level != 0 {
            let mut budget = GC_SLICE_UNITS;
            let mut started = std::time::Instant::now();
            return self.intern_d4_shape(structural, false, &mut budget, &mut started);
        }
        #[cfg(feature = "resumable-gc")]
        let has_free = self.canonical_caches.free_shape_head.is_some();
        #[cfg(not(feature = "resumable-gc"))]
        let has_free = false;
        if !has_free && self.canonical_caches.shapes.len() >= self.id_capacity.canonical_count {
            self.reject_canonical_reference_exhaustion();
            return CanonicalShapeId::DEAD;
        }
        if !self.prepare_mandatory_shape_growth() {
            return CanonicalShapeId::DEAD;
        }
        let prefix = self.canonical_key_prefix(structural);
        let h2_empty = self.h2_shape_fact(structural, prefix);
        self.insert_owned_shape(CanonicalShapeMeta {
            key: structural,
            prefix: prefix.stored(),
            stabilizer: if structural.level == 0 { u8::MAX } else { 1 },
            h2_empty,
        })
        .unwrap_or(CanonicalShapeId::DEAD)
    }

    pub(in crate::hashlife) fn insert_owned_shape(
        &mut self,
        meta: CanonicalShapeMeta,
    ) -> Option<CanonicalNodeRef> {
        #[cfg(feature = "resumable-gc")]
        self.invalidate_incremental_mark_authority();
        #[cfg(feature = "resumable-gc")]
        if let Some(id) = self.canonical_caches.free_shape_head {
            if self
                .claim_free_shape(meta, id, |engine, key, id| {
                    engine.insert_shape_index(key, id)
                })
                .is_err()
            {
                if !self.poll_advance_cancellation() {
                    self.reject_allocation(u128::MAX);
                }
                return None;
            }
            return Some(id);
        }
        let Ok(id) = CanonicalNodeRef::try_from(self.canonical_caches.shapes.len()) else {
            self.reject_canonical_reference_exhaustion();
            return None;
        };
        self.canonical_caches.shapes.push(meta);
        if self.insert_shape_index(meta.key, id).is_err() {
            self.canonical_caches.shapes.pop();
            if !self.poll_advance_cancellation() {
                self.reject_allocation(u128::MAX);
            }
            return None;
        }
        Some(id)
    }

    pub(in crate::hashlife) fn rebuild_canonical_shapes_sliced(&mut self) {
        self.prepare_future_for_shape_rebuild();
        let next_epoch = self
            .canonical_caches
            .shape_epoch
            .checked_add(1)
            .or_invariant("canonical shape registry epoch overflow");
        let slices = self.clear_shape_index();
        self.stats.gc.record_cache_slices(slices);
        self.canonical_caches.shapes.clear();
        #[cfg(feature = "resumable-gc")]
        {
            self.canonical_caches.free_shape_head = None;
            self.canonical_caches.free_shape_count = 0;
        }
        let slices = clear_reclamation_table(&mut self.canonical_caches.symmetry_refs);
        self.stats.gc.record_cache_slices(slices);
        let mut budget = GC_SLICE_UNITS;
        let mut started = std::time::Instant::now();
        let dead_shape =
            self.rebuild_shape(CanonicalStructKey::leaf(false), &mut budget, &mut started);
        let live_shape =
            self.rebuild_shape(CanonicalStructKey::leaf(true), &mut budget, &mut started);
        debug_assert_eq!(
            (dead_shape, live_shape),
            (CanonicalShapeId::DEAD, CanonicalShapeId::LIVE)
        );
        // Charge the additional fixed guard work only when acquisition is enabled.
        // The allowance covers eight mask checks or four child fact reads.
        let node_work = if self.future_state.h2_guard_enabled() {
            96
        } else {
            32
        };
        for index in 0..self.node_columns.len() {
            if budget < node_work {
                self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
                self.stats.gc.record_slice_elapsed(started);
                std::thread::yield_now();
                budget = GC_SLICE_UNITS;
                started = std::time::Instant::now();
            }
            budget -= node_work;
            let node =
                NodeId::try_from(index).or_invariant("HashLife node arena exceeded u32 capacity");
            let level = self.node_columns.level(node);
            let identity_ref = if level == 0 {
                if self.node_columns.population(node) == 0 {
                    dead_shape
                } else {
                    live_shape
                }
            } else {
                let children = self
                    .node_columns
                    .quadrants(node)
                    .map(|child| self.node_columns.identity_ref(child));
                self.rebuild_shape(
                    self.canonical_parent_key(level, children),
                    &mut budget,
                    &mut started,
                )
            };
            self.node_columns.set_identity_ref(node, identity_ref);
        }
        self.record_gc_engine_slice(GC_SLICE_UNITS, budget);
        self.stats.gc.record_slice_elapsed(started);
        self.canonical_caches.shape_epoch = next_epoch;
    }

    fn rebuild_shape(
        &mut self,
        key: CanonicalStructKey,
        budget: &mut usize,
        started: &mut std::time::Instant,
    ) -> CanonicalNodeRef {
        #[cfg(feature = "authoritative-d4")]
        if key.level != 0 {
            return self.intern_d4_shape(key, true, budget, started);
        }
        let candidate = CanonicalNodeRef::try_from(self.canonical_caches.shapes.len())
            .or_invariant("prevalidated canonical reference capacity");
        #[cfg(feature = "compact-shape-index")]
        let stage_row = self.canonical_caches.shapes.len()
            < self.canonical_caches.shapes.capacity()
            && self.canonical_caches.shapes.len() < self.id_capacity.canonical_count;
        #[cfg(not(feature = "compact-shape-index"))]
        let stage_row = true;
        #[cfg(feature = "compact-shape-index")]
        if stage_row {
            if *budget < 32 {
                self.record_gc_engine_slice(GC_SLICE_UNITS, *budget);
                self.stats.gc.record_slice_elapsed(*started);
                std::thread::yield_now();
                *budget = GC_SLICE_UNITS;
                *started = std::time::Instant::now();
            }
            *budget -= 32;
            let prefix = self.canonical_key_prefix(key);
            let h2_empty = self.h2_shape_fact(key, prefix);
            self.canonical_caches.shapes.push(CanonicalShapeMeta {
                key,
                prefix: prefix.stored(),
                stabilizer: if key.level == 0 { u8::MAX } else { 1 },
                h2_empty,
            });
        }
        let insertion_result = self.begin_shape_index_slice(key, candidate, stage_row);
        #[cfg(feature = "compact-shape-index")]
        if stage_row && insertion_result.is_err() {
            self.canonical_caches.shapes.pop();
        }
        let mut insertion = insertion_result.or_invariant("prevalidated shape table has storage");
        let existing = loop {
            let result = self.shape_index_slice(key, &mut insertion, budget);
            #[cfg(feature = "compact-shape-index")]
            if stage_row && result.is_err() {
                self.canonical_caches.shapes.pop();
            }
            if let Some(existing) = result.or_invariant("prevalidated shape table has capacity") {
                break existing;
            }
            self.record_gc_engine_slice(GC_SLICE_UNITS, *budget);
            self.stats.gc.record_slice_elapsed(*started);
            std::thread::yield_now();
            *budget = GC_SLICE_UNITS;
            *started = std::time::Instant::now();
        };
        self.future_state
            .admission
            .record_probe_receipt(WorkPhase::Reclamation, insertion.take_receipt());
        if let Some(existing) = existing {
            #[cfg(feature = "compact-shape-index")]
            if stage_row {
                self.canonical_caches.shapes.pop();
            }
            return existing;
        }
        #[cfg(feature = "compact-shape-index")]
        assert!(
            stage_row,
            "novel shape exceeds prevalidated metadata capacity"
        );
        #[cfg(not(feature = "compact-shape-index"))]
        {
            assert!(
                self.canonical_caches.shapes.len() < self.canonical_caches.shapes.capacity()
                    && self.canonical_caches.shapes.len() < self.id_capacity.canonical_count,
                "prevalidated shape metadata capacity changed during rebuilding"
            );
            let prefix = self.canonical_key_prefix(key);
            let h2_empty = self.h2_shape_fact(key, prefix);
            self.canonical_caches.shapes.push(CanonicalShapeMeta {
                key,
                prefix: prefix.stored(),
                stabilizer: if key.level == 0 { u8::MAX } else { 1 },
                h2_empty,
            });
        }
        candidate
    }

    pub(in crate::hashlife) fn build_node_identity_ref(
        &mut self,
        level: u32,
        children: [NodeId; 4],
        population: u128,
    ) -> CanonicalNodeRef {
        if level == 0 {
            return if population != 0 {
                CanonicalShapeId::LIVE
            } else {
                CanonicalShapeId::DEAD
            };
        }
        let order_children = children.map(|child| self.node_columns.identity_ref(child));
        let structural = self.canonical_parent_key(level, order_children);
        self.intern_canonical_shape(structural)
    }

    pub(super) fn symmetry_canonical_ref(
        &mut self,
        node: NodeId,
        symmetry: Symmetry,
    ) -> CanonicalNodeRef {
        let shape = self.node_columns.identity_ref(node);
        self.resolve_shape_orientations(shape, 1 << (symmetry as u8))
            .map(|record| record.reference(symmetry))
            .unwrap_or(CanonicalShapeId::DEAD)
    }

    pub(in crate::hashlife) fn symmetry_entry(
        &mut self,
        node: NodeId,
        symmetry: Symmetry,
    ) -> PackedTransformOrderEntry {
        let level = self.node_columns.level(node);
        if level == 0 {
            return PackedTransformOrderEntry {
                structural: CanonicalStructKey::leaf(self.node_columns.population(node) != 0),
                aliases: u8::MAX,
                stabilizer: u8::MAX,
            };
        }
        let children = self.node_columns.quadrants(node);
        let permutation = symmetry.quadrant_perm();
        let order_children = permutation
            .map(|child_index| self.symmetry_canonical_ref(children[child_index], symmetry));
        PackedTransformOrderEntry {
            structural: self.canonical_parent_key(level, order_children),
            aliases: 1 << (symmetry as u8),
            stabilizer: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "compact-shape-index")]
    #[test]
    fn compact_shape_index_checks_full_metadata_under_fingerprint_collision() {
        let mut engine = HashLifeEngine::default();
        let fingerprint = CanonicalStructKey::leaf(false).fingerprint;
        let mut keys = Vec::new();
        for n in 0..40_u32 {
            let key = CanonicalStructKey {
                level: 1,
                children: [
                    CanonicalNodeRef::from_raw(n + 2),
                    CanonicalNodeRef::DEAD,
                    CanonicalNodeRef::DEAD,
                    CanonicalNodeRef::DEAD,
                ],
                fingerprint,
            };
            let id = CanonicalNodeRef::try_from(engine.canonical_caches.shapes.len())
                .or_invariant("test id");
            engine.canonical_caches.shapes.push(CanonicalShapeMeta {
                key,
                prefix: SemanticPrefix::default().stored(),
                stabilizer: 1,
                h2_empty: false,
            });
            engine
                .insert_shape_index(key, id)
                .or_invariant("index insertion");
            keys.push((key, id));
        }
        #[cfg(feature = "authoritative-d4")]
        for frame in Symmetry::ALL {
            let key = CanonicalStructKey {
                level: 1,
                children: [
                    CanonicalNodeRef::from_raw(1234).with_frame(frame),
                    CanonicalNodeRef::DEAD,
                    CanonicalNodeRef::DEAD,
                    CanonicalNodeRef::DEAD,
                ],
                fingerprint,
            };
            let id = CanonicalNodeRef::try_from(engine.canonical_caches.shapes.len())
                .or_invariant("test id");
            engine.canonical_caches.shapes.push(CanonicalShapeMeta {
                key,
                prefix: SemanticPrefix::default().stored(),
                stabilizer: 1,
                h2_empty: false,
            });
            engine
                .insert_shape_index(key, id)
                .or_invariant("framed index insertion");
            keys.push((key, id));
        }
        for (key, id) in keys {
            assert_eq!(engine.find_canonical_shape(&key), Some(id));
        }
        let missing = CanonicalStructKey {
            level: 1,
            children: [
                CanonicalNodeRef::from_raw(999),
                CanonicalNodeRef::DEAD,
                CanonicalNodeRef::DEAD,
                CanonicalNodeRef::DEAD,
            ],
            fingerprint,
        };
        assert_eq!(engine.find_canonical_shape(&missing), None);
    }

    #[cfg(feature = "authoritative-d4")]
    #[test]
    fn packed_morton_prefix_pullbacks_match_scalar_coordinates() {
        let morton = |x, y, depth| {
            (0..depth).fold(0, |bits, digit| {
                bits | ((x >> digit) & 1) << (2 * digit) | ((y >> digit) & 1) << (2 * digit + 1)
            })
        };
        for depth in 1..=3 {
            let side = 1_usize << depth;
            for frame in Symmetry::ALL {
                for y in 0..side {
                    for x in 0..side {
                        let (ox, oy) = frame.inverse().transform_coords(x, y, side - 1);
                        let input = 1_u64 << (63 - morton(x, y, depth));
                        let expected = 1_u64 << (63 - morton(ox, oy, depth));
                        assert_eq!(pullback_packed_morton_prefix(input, depth, frame), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn structural_key_equality_does_not_use_fingerprints() {
        let dead = CanonicalStructKey::leaf(false);
        let live = CanonicalStructKey::leaf(true);
        let changed_hint = CanonicalStructKey {
            fingerprint: live.fingerprint,
            ..dead
        };
        assert_eq!(dead, changed_hint);
        assert!(dead.equality_receipt(&changed_hint).equal);
        assert_ne!(live, changed_hint);
        assert!(!live.equality_receipt(&changed_hint).equal);
    }

    #[test]
    fn stale_orientation_record_cannot_alias_reused_shape_id() {
        let mut engine = HashLifeEngine::default();
        let old_key = level_one_shapes(&mut engine)[8];
        let old_shape = engine.intern_canonical_shape(old_key);
        let stale = engine
            .resolve_shape_orientations(old_shape, u8::MAX)
            .or_invariant("old orientation orbit must resolve");
        let epoch = engine.canonical_caches.shape_epoch;

        engine.rebuild_canonical_shapes_sliced();
        assert_eq!(engine.canonical_caches.shape_epoch, epoch + 1);
        assert_eq!(engine.canonical_caches.symmetry_refs.len(), 0);
        assert_eq!(
            engine.canonical_caches.shapes.len(),
            2,
            "cached orientation results must not keep orphan shapes alive"
        );
        let new_key = level_one_shapes(&mut engine)[12];
        let new_shape = engine.intern_canonical_shape(new_key);
        assert_eq!(old_shape, new_shape, "fixture must reuse the exact old ID");

        // Deliberately simulate a missed cache invalidation. Neither the key
        // nor any result handle in this record belongs to the current registry.
        engine
            .canonical_caches
            .symmetry_refs
            .try_insert(new_shape, stale)
            .or_invariant("inject retained stale cache record");
        let hits = engine.stats.transform.orientation_cache_hits;
        let actual = engine
            .resolve_shape_orientations(new_shape, u8::MAX)
            .or_invariant("stale cache data must not prevent exact resolution");
        assert_eq!(engine.stats.transform.orientation_cache_hits, hits);

        let mut independent = HashLifeEngine::default();
        let key = level_one_shapes(&mut independent)[12];
        let shape = independent.intern_canonical_shape(key);
        let expected = independent
            .resolve_shape_orientations(shape, u8::MAX)
            .or_invariant("independent orientation orbit");
        for transform in Symmetry::ALL {
            assert_eq!(
                engine.canonical_prefix(actual.reference(transform)),
                independent.canonical_prefix(expected.reference(transform)),
                "stale epoch changed the literal 2x2 state for {transform:?}"
            );
        }
    }

    fn level_one_shapes(engine: &mut HashLifeEngine) -> Vec<CanonicalStructKey> {
        let mut shapes = Vec::with_capacity(16);
        for bits in 0..16_u8 {
            let children: [CanonicalNodeRef; 4] = std::array::from_fn(|index| {
                if bits & (1 << (3 - index)) == 0 {
                    CanonicalShapeId::DEAD
                } else {
                    CanonicalShapeId::LIVE
                }
            });
            shapes.push(engine.canonical_parent_key(1, children));
        }
        shapes
    }

    #[test]
    fn literal_prefix_order_agrees_with_exact_order_for_small_dags() {
        let mut engine = HashLifeEngine::default();
        let shapes = level_one_shapes(&mut engine);
        for &left in &shapes {
            for &right in &shapes {
                let left_prefix = engine.canonical_key_prefix(left);
                let right_prefix = engine.canonical_key_prefix(right);
                let exact = engine.compare_canonical_keys(left, right);
                let prefix = left_prefix.words.cmp(&right_prefix.words);
                assert_eq!(
                    prefix, exact,
                    "literal leaf-order prefix disagreed with exact structural order: left={left:?} right={right:?}"
                );
                assert!(left_prefix.complete && right_prefix.complete);
            }
        }
    }

    #[test]
    fn equal_incomplete_prefixes_require_exact_suffix_comparison() {
        let mut engine = HashLifeEngine::default();
        let dead = CanonicalShapeId::DEAD;
        let live = CanonicalShapeId::LIVE;
        let level1_dead = engine.intern_canonical_shape(engine.canonical_parent_key(1, [dead; 4]));
        let level1_live = engine.intern_canonical_shape(engine.canonical_parent_key(1, [live; 4]));
        let level2_dead =
            engine.intern_canonical_shape(engine.canonical_parent_key(2, [level1_dead; 4]));
        let level2_live =
            engine.intern_canonical_shape(engine.canonical_parent_key(2, [level1_live; 4]));
        let level3_dead =
            engine.intern_canonical_shape(engine.canonical_parent_key(3, [level2_dead; 4]));
        let level3_live =
            engine.intern_canonical_shape(engine.canonical_parent_key(3, [level2_live; 4]));

        let left =
            engine.canonical_parent_key(4, [level3_dead, level3_dead, level3_dead, level3_dead]);
        let right =
            engine.canonical_parent_key(4, [level3_dead, level3_dead, level3_live, level3_dead]);
        let left_prefix = engine.canonical_key_prefix(left);
        let right_prefix = engine.canonical_key_prefix(right);

        assert_eq!(left_prefix.words, right_prefix.words);
        assert!(!left_prefix.complete && !right_prefix.complete);
        assert_eq!(
            engine.compare_canonical_keys(left, right),
            std::cmp::Ordering::Less,
            "equal fixed prefixes must fall back to suffix-aware exact comparison"
        );
    }

    #[test]
    fn fingerprint_numeric_order_never_defines_structural_order() {
        let mut engine = HashLifeEngine::default();
        let shapes = level_one_shapes(&mut engine);
        let opposed = shapes.iter().copied().find_map(|left| {
            shapes
                .iter()
                .copied()
                .find(|&right| {
                    engine.compare_canonical_keys(left, right) == std::cmp::Ordering::Less
                        && left.fingerprint.words() > right.fingerprint.words()
                })
                .map(|right| (left, right))
        });
        let (left, right) = opposed.or_invariant(
            "adversarial small-DAG corpus should oppose fingerprint and structural order",
        );
        assert_ne!(left.fingerprint, right.fingerprint);
        assert_eq!(
            engine.compare_canonical_keys(left, right),
            std::cmp::Ordering::Less,
            "fingerprint magnitude must not influence canonical winner ordering"
        );
    }

    #[test]
    #[cfg(not(any(feature = "authoritative-d4", feature = "compact-shape-index")))]
    fn canonical_shape_ids_follow_metadata_length_after_intern_tombstones() {
        let mut engine = HashLifeEngine::default();
        let dead = CanonicalShapeId::DEAD;
        let live = CanonicalShapeId::LIVE;
        let removed_key = engine.canonical_parent_key(1, [live, dead, dead, dead]);
        let retained_key = engine.canonical_parent_key(1, [dead, live, dead, dead]);
        let removed = engine.intern_canonical_shape(removed_key);
        let retained = engine.intern_canonical_shape(retained_key);
        let metadata_len = engine.canonical_caches.shapes.len();

        engine
            .canonical_caches
            .shape_intern
            .retain_for_gc_observed(|_, value| value != removed);
        assert!(engine.find_canonical_shape(&removed_key).is_none());
        assert_eq!(
            engine.canonical_caches.shapes[removed.index()].key,
            removed_key
        );

        let appended_key = engine.canonical_parent_key(1, [dead, dead, live, dead]);
        let appended = engine.intern_canonical_shape(appended_key);

        assert_eq!(appended.index(), metadata_len);
        assert_ne!(appended, retained);
        assert_eq!(
            engine.canonical_caches.shapes[retained.index()].key,
            retained_key
        );
        assert_eq!(
            engine.canonical_caches.shapes[appended.index()].key,
            appended_key
        );
    }

    #[test]
    fn fully_symmetric_parent_reports_all_aliases_and_automorphisms() {
        let mut engine = HashLifeEngine::default();
        let root = engine.join(
            engine.live_leaf,
            engine.live_leaf,
            engine.live_leaf,
            engine.live_leaf,
        );
        let packed = engine.node_columns.packed_key(root);
        let (winner, entry, _) =
            engine.scan_canonical_transform_winner(packed, Symmetry::Identity, false);
        assert_eq!(winner, Symmetry::Identity);
        assert_eq!(entry.aliases, u8::MAX);
        assert_eq!(entry.stabilizer, u8::MAX);
    }

    #[test]
    fn d4_winner_uses_exact_order_and_lowest_symmetry_for_every_level_one_shape() {
        let mut engine = HashLifeEngine::default();
        for bits in 0..16_u8 {
            let children: [NodeId; 4] = std::array::from_fn(|index| {
                if bits & (1 << (3 - index)) == 0 {
                    engine.dead_leaf
                } else {
                    engine.live_leaf
                }
            });
            let root = engine.join(children[0], children[1], children[2], children[3]);
            let packed = engine.node_columns.packed_key(root);
            for base in Symmetry::ALL {
                let entries = Symmetry::ALL
                    .map(|symmetry| engine.symmetry_entry(root, base.then(symmetry)).structural);
                let expected_index = (1..Symmetry::ALL.len()).fold(0, |winner, candidate| {
                    if engine.compare_canonical_keys(entries[candidate], entries[winner])
                        == std::cmp::Ordering::Less
                    {
                        candidate
                    } else {
                        winner
                    }
                });
                let expected_aliases =
                    entries.iter().enumerate().fold(0_u8, |mask, (index, key)| {
                        if engine.compare_canonical_keys(*key, entries[expected_index])
                            == std::cmp::Ordering::Equal
                        {
                            mask | (1 << index)
                        } else {
                            mask
                        }
                    });

                let (winner, entry, _) =
                    engine.scan_canonical_transform_winner(packed, base, false);
                let expected_stabilizer =
                    Symmetry::ALL
                        .iter()
                        .enumerate()
                        .fold(0_u8, |mask, (index, symmetry)| {
                            // Level-one children are leaves. Apply the group action
                            // directly to the winner, independently of alias composition.
                            let winner_children = entries[expected_index].children;
                            let transformed =
                                symmetry.quadrant_perm().map(|child| winner_children[child]);
                            if transformed == winner_children {
                                mask | (1 << index)
                            } else {
                                mask
                            }
                        });
                assert_eq!(
                    winner,
                    Symmetry::ALL[expected_index],
                    "bits={bits:04b} base={base:?}"
                );
                assert_eq!(
                    entry.aliases, expected_aliases,
                    "bits={bits:04b} base={base:?}"
                );
                assert_eq!(
                    entry.stabilizer, expected_stabilizer,
                    "bits={bits:04b} base={base:?}"
                );
                assert_eq!(
                    winner as usize,
                    expected_aliases.trailing_zeros() as usize,
                    "an exact tie must choose the lowest D4 symmetry"
                );
            }
        }
    }

    #[test]
    fn exact_automorphism_reuses_original_packed_shape_without_transform_growth() {
        let mut engine = HashLifeEngine::default();
        let root = engine.join(
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.live_leaf,
        );
        let packed = engine.node_columns.packed_key(root);
        let transform_nodes_before = engine.transform_state.nodes.len();

        let canonical =
            engine.canonicalize_packed_direct(packed, Symmetry::MirrorXRotate270, false);

        assert_eq!(canonical.node.packed, packed);
        assert_eq!(canonical.node.symmetry, Symmetry::Identity);
        assert_eq!(
            engine.transform_state.nodes.len(),
            transform_nodes_before,
            "an exact non-identity automorphism must not build a transform DAG"
        );
    }

    #[test]
    fn known_stabilizer_reuses_identity_ref_without_symmetry_cache_growth() {
        let mut engine = HashLifeEngine::default();
        let root = engine.join(
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.live_leaf,
        );
        let packed = engine.node_columns.packed_key(root);
        let identity_ref = engine.node_columns.identity_ref(root);
        let _ = engine.scan_canonical_transform_winner(packed, Symmetry::Identity, false);
        let entries_before = engine.canonical_caches.symmetry_refs.len();

        let transformed_ref = engine.symmetry_canonical_ref(root, Symmetry::MirrorXRotate270);

        assert_eq!(transformed_ref, identity_ref);
        assert_eq!(
            engine.canonical_caches.symmetry_refs.len(),
            entries_before,
            "an exact known automorphism must not allocate a symmetry-ref cache entry"
        );
    }

    #[test]
    fn non_alias_winner_builds_transform_only_once() {
        let mut engine = HashLifeEngine::default();
        let root = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        let packed = engine.node_columns.packed_key(root);
        let misses_before = engine.stats.transform.packed_recursive_transform_misses;
        let hits_before = engine.stats.transform.packed_recursive_transform_hits;

        let canonical = engine.canonicalize_packed_direct(packed, Symmetry::Identity, false);

        assert_eq!(canonical.node.symmetry, Symmetry::Rotate180);
        assert_eq!(
            canonical.node.packed.children,
            [
                engine.dead_leaf,
                engine.dead_leaf,
                engine.dead_leaf,
                engine.live_leaf,
            ]
        );
        assert_eq!(
            engine.stats.transform.packed_recursive_transform_misses - misses_before,
            1
        );
        assert_eq!(
            engine.stats.transform.packed_recursive_transform_hits - hits_before,
            0,
            "winner discovery must not rebuild the same transform through a cache hit"
        );
    }
}
