use crate::hashlife::cache_lifecycle::clear_reclamation_table;
use crate::hashlife::gc::GC_SLICE_UNITS;
use crate::hashlife::work::WorkPhase;
use crate::hashlife::{
    CanonicalNodeRef, CanonicalShapeId, CanonicalShapeMeta, CanonicalStructKey, HashLifeEngine,
    NodeId, PackedTransformOrderEntry, RequiredExt, SemanticPrefix, Symmetry,
};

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
        let fingerprint = crate::hashlife::structural_node_fingerprint(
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
            let a = self.canonical_caches.shapes[left.index()].key;
            let b = self.canonical_caches.shapes[right.index()].key;
            let level_order = a.level.cmp(&b.level);
            if level_order != std::cmp::Ordering::Equal {
                return level_order;
            }
            if a.level == 0 {
                return a.children[0].raw().cmp(&b.children[0].raw());
            }
            let left_frame = left.frame();
            let right_frame = right.frame();
            let left_slots = left_frame.quadrant_perm();
            let right_slots = right_frame.quadrant_perm();
            let Some((next_left, next_right)) = (0..4)
                .map(|slot| {
                    (
                        self.apply_shape_frame(a.children[left_slots[slot]], left_frame),
                        self.apply_shape_frame(b.children[right_slots[slot]], right_frame),
                    )
                })
                .find(|(x, y)| x != y)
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
        self.compare_canonical_parent_parts(left.level, left.children, right.level, right.children)
    }

    pub(in crate::hashlife) fn compare_canonical_parent_parts(
        &self,
        left_level: u32,
        left_children: [CanonicalNodeRef; 4],
        right_level: u32,
        right_children: [CanonicalNodeRef; 4],
    ) -> std::cmp::Ordering {
        let level_ordering = left_level.cmp(&right_level);
        if level_ordering != std::cmp::Ordering::Equal {
            return level_ordering;
        }
        if left_level == 0 {
            return left_children[0].raw().cmp(&right_children[0].raw());
        }
        for index in 0..4 {
            let ordering =
                self.compare_canonical_shapes(left_children[index], right_children[index]);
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
mod tests;
