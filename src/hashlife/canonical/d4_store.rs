//! Engine-backed authoritative D4 orbit insertion.
use super::d4_compare::{CompareError, CompareVisit, Expanded};
use super::d4_intern::{Children, OrbitStore, ParentCursor};
use super::d4_occurrence::Occurrence;
use crate::hashlife::gc::GC_SLICE_UNITS;
use crate::hashlife::work::WorkPhase;
use crate::hashlife::{
    CanonicalNodeRef, CanonicalShapeMeta, CanonicalStructKey, HashLifeEngine, RequiredExt,
    SemanticPrefix, ShapeInsertCursor, Symmetry,
};

fn to_occurrence(shape: CanonicalNodeRef) -> Occurrence {
    Occurrence::new(shape.raw(), shape.frame().inverse()).or_invariant("valid shape")
}
fn from_occurrence(shape: Occurrence) -> CanonicalNodeRef {
    CanonicalNodeRef::from_raw(shape.orbit()).with_frame(shape.frame().inverse())
}

impl HashLifeEngine {
    fn d4_metadata(&mut self, key: CanonicalStructKey, stabilizer: u8) -> CanonicalShapeMeta {
        // Above 8×8, H2 composes the four child facts. Exact ordering uses
        // labelled children. Only a prefix request needs the leading path.
        let prefix = if cfg!(feature = "pressure-short-prefix") && key.level > 3 {
            SemanticPrefix::default()
        } else {
            self.canonical_key_prefix(key)
        };
        CanonicalShapeMeta {
            key,
            prefix: prefix.stored(),
            stabilizer,
            h2_empty: self.h2_shape_fact(key, prefix),
        }
    }
}

struct EngineStore<'a> {
    engine: &'a mut HashLifeEngine,
    level: u32,
    reclaim: bool,
    lookup_only: bool,
}

impl OrbitStore for EngineStore<'_> {
    type Probe = ShapeInsertCursor;
    type Error = ();

    fn expand(&self, occurrence: Occurrence) -> Option<Expanded<Occurrence>> {
        let shape = from_occurrence(occurrence);
        let meta = self.engine.canonical_caches.shapes.get(shape.index())?;
        if meta.key.level == 0 {
            return Some(Expanded::Leaf(shape.raw() != CanonicalNodeRef::DEAD.raw()));
        }
        Some(Expanded::Children(
            self.engine
                .oriented_shape_key(shape)
                .children
                .map(to_occurrence),
        ))
    }

    fn compare_visit(
        &self,
        left: Occurrence,
        right: Occurrence,
    ) -> Result<CompareVisit<Occurrence>, CompareError> {
        let left = from_occurrence(left);
        let right = from_occurrence(right);
        let a = self
            .engine
            .canonical_caches
            .shapes
            .get(left.index())
            .ok_or(CompareError::InvalidOccurrence)?
            .key;
        let b = self
            .engine
            .canonical_caches
            .shapes
            .get(right.index())
            .ok_or(CompareError::InvalidOccurrence)?
            .key;
        if a.level != b.level {
            return Ok(CompareVisit::MismatchedLevel);
        }
        if a.level == 0 {
            return Ok(CompareVisit::Leaves(
                left.raw() != CanonicalNodeRef::DEAD.raw(),
                right.raw() != CanonicalNodeRef::DEAD.raw(),
            ));
        }
        let left_frame = left.frame();
        let right_frame = right.frame();
        let left_perm = left_frame.quadrant_perm();
        let right_perm = right_frame.quadrant_perm();
        for slot in 0..4 {
            let x = self
                .engine
                .apply_shape_frame(a.children[left_perm[slot]], left_frame);
            let y = self
                .engine
                .apply_shape_frame(b.children[right_perm[slot]], right_frame);
            if x != y {
                return Ok(CompareVisit::FirstDifference(
                    to_occurrence(x),
                    to_occurrence(y),
                ));
            }
        }
        Ok(CompareVisit::EqualChildren)
    }

    fn transform(&self, occurrence: Occurrence, action: Symmetry) -> Option<Occurrence> {
        let meta = self
            .engine
            .canonical_caches
            .shapes
            .get(occurrence.orbit() as usize)?;
        if action == Symmetry::Identity {
            return Some(occurrence);
        }
        occurrence.transform(action, meta.stabilizer)
    }

    fn supports_complete_comparison(&self) -> bool {
        self.level <= 3
    }

    fn compare_complete(&self, left: Occurrence, right: Occurrence) -> Option<std::cmp::Ordering> {
        let left = from_occurrence(left);
        let right = from_occurrence(right);
        let left_meta = self.engine.canonical_caches.shapes.get(left.index())?;
        let right_meta = self.engine.canonical_caches.shapes.get(right.index())?;
        if left_meta.key.level != right_meta.key.level || left_meta.key.level > 2 {
            return None;
        }
        let a = self.engine.canonical_prefix(left);
        let b = self.engine.canonical_prefix(right);
        if !a.complete || !b.complete {
            return None;
        }
        Some(a.words.cmp(&b.words))
    }

    fn intern_step(
        &mut self,
        children: Children,
        stabilizer: u8,
        _: u64,
        probe: &mut Option<Self::Probe>,
        budget: &mut usize,
    ) -> Result<Option<u32>, ()> {
        let key = self
            .engine
            .canonical_parent_key(self.level, children.map(from_occurrence));
        if self.lookup_only {
            *budget -= 1;
            return self
                .engine
                .find_canonical_shape(&key)
                .map(|found| Some(found.raw()))
                .ok_or(());
        }
        if !self.reclaim {
            *budget -= 1;
            if let Some(existing) = self.engine.find_canonical_shape(&key) {
                return Ok(Some(existing.raw()));
            }
            #[cfg(feature = "resumable-gc")]
            let has_free = self.engine.canonical_caches.free_shape_head.is_some();
            #[cfg(not(feature = "resumable-gc"))]
            let has_free = false;
            if !has_free
                && self.engine.canonical_caches.shapes.len()
                    >= self.engine.id_capacity.canonical_count
            {
                self.engine.reject_canonical_reference_exhaustion();
                return Err(());
            }
            if !self.engine.prepare_mandatory_shape_growth() {
                return Err(());
            }
            let meta = self.engine.d4_metadata(key, stabilizer);
            let id = self.engine.insert_owned_shape(meta).ok_or(())?;
            return Ok(Some(id.raw()));
        }
        #[cfg(feature = "compact-shape-index")]
        let probe_units = crate::probe_table::INDIRECT_GROUP_UNITS;
        #[cfg(not(feature = "compact-shape-index"))]
        let probe_units = 16;
        if *budget < probe_units {
            *budget = 0;
            return Ok(None);
        }
        if probe.is_none() {
            let id = CanonicalNodeRef::try_from(self.engine.canonical_caches.shapes.len())
                .map_err(|_| ())?;
            #[cfg(feature = "compact-shape-index")]
            let stage_row = self.engine.canonical_caches.shapes.len()
                < self.engine.canonical_caches.shapes.capacity()
                && self.engine.canonical_caches.shapes.len()
                    < self.engine.id_capacity.canonical_count;
            #[cfg(not(feature = "compact-shape-index"))]
            let stage_row = true;
            #[cfg(feature = "compact-shape-index")]
            if stage_row {
                let work = 64_usize.saturating_add(
                    32_usize.saturating_mul(usize::try_from(key.level).map_err(|_| ())?),
                );
                if work > GC_SLICE_UNITS {
                    return Err(());
                }
                if *budget < work {
                    *budget = 0;
                    return Ok(None);
                }
                *budget -= work;
                let meta = self.engine.d4_metadata(key, stabilizer);
                self.engine.canonical_caches.shapes.push(meta);
            }
            let start = self.engine.begin_shape_index_slice(key, id, stage_row);
            #[cfg(feature = "compact-shape-index")]
            if stage_row && start.is_err() {
                self.engine.canonical_caches.shapes.pop();
            }
            *probe = Some(start.map_err(|_| ())?);
        }
        let cursor = probe.as_mut().or_invariant("active orbit insertion");
        #[cfg(feature = "compact-shape-index")]
        let read_only = cursor.is_read_only();
        let result = self.engine.shape_index_slice(key, cursor, budget);
        #[cfg(feature = "compact-shape-index")]
        if !read_only && result.is_err() {
            self.engine.canonical_caches.shapes.pop();
        }
        let result = result.map_err(|_| ())?;
        self.engine
            .future_state
            .admission
            .record_probe_receipt(WorkPhase::Reclamation, cursor.take_receipt());
        match result {
            None => Ok(None),
            Some(Some(existing)) => {
                #[cfg(feature = "compact-shape-index")]
                if !read_only {
                    self.engine.canonical_caches.shapes.pop();
                }
                Ok(Some(existing.raw()))
            }
            Some(None) => {
                #[cfg(feature = "compact-shape-index")]
                {
                    if read_only {
                        return Err(());
                    }
                    Ok(Some(
                        u32::try_from(self.engine.canonical_caches.shapes.len() - 1)
                            .map_err(|_| ())?,
                    ))
                }
                #[cfg(not(feature = "compact-shape-index"))]
                {
                    let id = CanonicalNodeRef::try_from(self.engine.canonical_caches.shapes.len())
                        .map_err(|_| ())?;
                    assert!(
                        self.engine.canonical_caches.shapes.len()
                            < self.engine.canonical_caches.shapes.capacity()
                    );
                    let meta = self.engine.d4_metadata(key, stabilizer);
                    self.engine.canonical_caches.shapes.push(meta);
                    Ok(Some(id.raw()))
                }
            }
        }
    }
}

impl HashLifeEngine {
    /// Consume a minimum computed directly from the caller's packed 8×8 input.
    /// Children still own all physical nodes; this only selects the orbit key.
    pub(in crate::hashlife) fn intern_d4_packed_tile(
        &mut self,
        key: CanonicalStructKey,
        source: u64,
        minimum: crate::hashlife::kernels::d4_tile::TileMinimum,
    ) -> CanonicalNodeRef {
        debug_assert_eq!(key.level, 3);
        debug_assert_eq!(self.canonical_key_prefix(key).words[0], source);
        if let Some(existing) = self.find_canonical_shape(&key) {
            return existing;
        }
        self.intern_d4_packed_minimum(key, minimum)
    }

    pub(super) fn intern_d4_packed_minimum(
        &mut self,
        key: CanonicalStructKey,
        minimum: crate::hashlife::kernels::d4_tile::TileMinimum,
    ) -> CanonicalNodeRef {
        let index = usize::try_from(minimum.ties.trailing_zeros()).or_invariant("nonempty D4 ties");
        let winner = Symmetry::ALL[index].inverse();
        let mut stabilizer = 0_u8;
        for (i, action) in Symmetry::ALL.into_iter().enumerate() {
            if minimum.ties & (1 << i) != 0 {
                let fixed = action.inverse().then(winner.inverse());
                stabilizer |= 1 << fixed.fingerprint_code();
            }
        }
        let level = key.level;
        let input = key.children.map(to_occurrence);
        let perm = winner.inverse().quadrant_perm();
        let mut store = EngineStore {
            engine: self,
            level,
            reclaim: false,
            lookup_only: false,
        };
        let mut children = input;
        for i in 0..4 {
            children[i] = store
                .transform(input[perm[i]], winner)
                .or_invariant("valid tile child");
        }
        debug_assert_eq!(
            crate::hashlife::kernels::d4_tile::expand_shallow_morton(
                store
                    .engine
                    .canonical_key_prefix(
                        store
                            .engine
                            .canonical_parent_key(level, children.map(from_occurrence)),
                    )
                    .words[0],
                level,
            ),
            minimum.word,
            "packed minimum must match the selected physical child order"
        );
        let mut probe = None;
        let mut budget = GC_SLICE_UNITS;
        let result = store.intern_step(children, stabilizer, 0, &mut probe, &mut budget);
        match result {
            Ok(Some(orbit)) => Occurrence::new(orbit, winner.inverse())
                .and_then(|value| value.normalized(stabilizer))
                .map(from_occurrence)
                .or_invariant("valid tile orbit"),
            _ => CanonicalNodeRef::DEAD,
        }
    }

    pub(in crate::hashlife) fn lookup_owned_shape(
        &mut self,
        key: CanonicalStructKey,
    ) -> Option<CanonicalNodeRef> {
        if let Some(found) = self.find_canonical_shape(&key) {
            return Some(found);
        }
        if key.level == 0 {
            return None;
        }
        let mut cursor = ParentCursor::new(key.children.map(to_occurrence));
        // Keep all eight comparisons available for a shallow physical key
        // after charging each expansion pair. Deep speculative lookups
        // retain their smaller admission bound.
        let mut budget = if key.level <= 4 { 512 } else { 256 };
        let mut store = EngineStore {
            engine: self,
            level: key.level,
            reclaim: false,
            lookup_only: true,
        };
        cursor
            .step(&mut store, &mut budget)
            .ok()
            .flatten()
            .map(from_occurrence)
    }

    pub(super) fn intern_d4_shape(
        &mut self,
        key: CanonicalStructKey,
        reclaim: bool,
        budget: &mut usize,
        started: &mut std::time::Instant,
    ) -> CanonicalNodeRef {
        // A parent made of four identical physical children has exactly the
        // child's orbit and stabilizer.  Form its owner from the existing
        // child representative without scanning eight parent images.
        if !reclaim && *budget > 0 && key.children.iter().all(|child| *child == key.children[0]) {
            let child = key.children[0];
            let stabilizer = self.canonical_caches.shapes[child.index()].stabilizer;
            let representative = child.with_frame(Symmetry::Identity);
            let children = [to_occurrence(representative); 4];
            let mut store = EngineStore {
                engine: self,
                level: key.level,
                reclaim: false,
                lookup_only: false,
            };
            let mut probe = None;
            let result = store.intern_step(children, stabilizer, 0, &mut probe, budget);
            if let Ok(Some(orbit)) = result {
                #[cfg(any(test, feature = "future-memory-audit"))]
                {
                    store.engine.stats.scheduler.frames.uniform_parent_owners += 1;
                }
                return Occurrence::new(orbit, to_occurrence(child).frame())
                    .and_then(|value| value.normalized(stabilizer))
                    .map(from_occurrence)
                    .or_invariant("valid uniform parent orbit");
            }
            if !store.engine.allocation_failed() {
                store.engine.reject_allocation(u128::MAX);
            }
            return CanonicalNodeRef::DEAD;
        }
        let mut cursor = ParentCursor::new(key.children.map(to_occurrence));
        let metadata_reserve = if reclaim && !cfg!(feature = "compact-shape-index") {
            64_usize.saturating_add(
                32_usize.saturating_mul(usize::try_from(key.level).or_invariant("level")),
            )
        } else {
            0
        };
        assert!(
            metadata_reserve + 16 <= GC_SLICE_UNITS,
            "D4 metadata work exceeds slice"
        );
        loop {
            if reclaim && *budget < metadata_reserve + 16 {
                self.record_gc_engine_slice(GC_SLICE_UNITS, *budget);
                self.stats.gc.record_slice_elapsed(*started);
                std::thread::yield_now();
                *budget = GC_SLICE_UNITS;
                *started = std::time::Instant::now();
            }
            let mut usable = *budget - metadata_reserve;
            let initial = usable;
            let mut store = EngineStore {
                engine: self,
                level: key.level,
                reclaim,
                lookup_only: false,
            };
            let outcome = cursor.step(&mut store, &mut usable);
            *budget -= initial - usable;
            match outcome {
                Ok(Some(result)) => {
                    *budget -= metadata_reserve;
                    return from_occurrence(result);
                }
                Ok(None) => {
                    if reclaim {
                        self.record_gc_engine_slice(GC_SLICE_UNITS, *budget);
                        self.stats.gc.record_slice_elapsed(*started);
                    }
                    std::thread::yield_now();
                    *budget = GC_SLICE_UNITS;
                    *started = std::time::Instant::now();
                }
                Err(_) => {
                    assert!(!reclaim, "prevalidated D4 rebuild failed");
                    if !self.allocation_failed() {
                        self.reject_allocation(u128::MAX);
                    }
                    return CanonicalNodeRef::DEAD;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CompareVisit, EngineStore, Expanded, GC_SLICE_UNITS, OrbitStore, ParentCursor,
        from_occurrence, to_occurrence,
    };
    use crate::hashlife::{
        CanonicalNodeRef, EngineAllocationFailure, EngineIdCapacity, HashLifeEngine, RequiredExt,
        Symmetry,
    };

    #[test]
    fn uniform_parent_fast_path_matches_complete_orbit_and_frame() {
        use crate::hashlife::scheduler::packed_parent::tile_node;
        let mut engine = HashLifeEngine::default();
        let mut exercised = 0;
        for bits in [0x92a1_6e80_34f2_9105, 0x1818_0000_0018_1800, u64::MAX, 0] {
            let base = tile_node(&mut engine, bits, 8);
            for action in Symmetry::ALL {
                let physical = engine.transform_node(base, action);
                let child = engine.node_columns.identity_ref(physical);
                let key = engine.canonical_parent_key(4, [child; 4]);
                let mut budget = GC_SLICE_UNITS;
                let mut started = std::time::Instant::now();
                let before = engine.stats.scheduler.frames.uniform_parent_owners;
                let fast = engine.intern_d4_shape(key, false, &mut budget, &mut started);
                assert!(!engine.allocation_failed());
                assert_eq!(
                    engine.stats.scheduler.frames.uniform_parent_owners,
                    before + 1
                );
                let expected = {
                    let mut cursor = ParentCursor::new(key.children.map(to_occurrence));
                    let mut store = EngineStore {
                        engine: &mut engine,
                        level: key.level,
                        reclaim: false,
                        lookup_only: false,
                    };
                    let mut remaining = GC_SLICE_UNITS;
                    cursor
                        .step(&mut store, &mut remaining)
                        .or_invariant("generic parent scan")
                        .or_invariant("parent scan completed")
                };
                assert_eq!(
                    fast,
                    from_occurrence(expected),
                    "bits={bits:x} action={action:?}"
                );
                assert_eq!(
                    engine.canonical_caches.shapes[fast.index()].stabilizer,
                    engine.canonical_caches.shapes[child.index()].stabilizer
                );
                let joined = engine.join(physical, physical, physical, physical);
                assert_eq!(engine.node_columns.identity_ref(joined), fast);
                exercised += 1;
            }
        }
        assert_eq!(exercised, 32);
    }

    #[test]
    fn paired_visit_matches_full_physical_expansion_for_all_two_by_two_frames() {
        let mut engine = HashLifeEngine::default();
        let mut shapes = Vec::new();
        for mask in 0_u8..16 {
            let children = std::array::from_fn(|slot| {
                if mask & (1 << slot) == 0 {
                    CanonicalNodeRef::DEAD
                } else {
                    CanonicalNodeRef::LIVE
                }
            });
            let key = engine.canonical_parent_key(1, children);
            let shape = engine.intern_canonical_shape(key);
            for frame in Symmetry::ALL {
                shapes.push(to_occurrence(engine.apply_shape_frame(shape, frame)));
            }
        }
        let store = EngineStore {
            engine: &mut engine,
            level: 2,
            reclaim: false,
            lookup_only: false,
        };
        for &left in &shapes {
            for &right in &shapes {
                let expected = match (store.expand(left), store.expand(right)) {
                    (Some(Expanded::Children(a)), Some(Expanded::Children(b))) => {
                        match a.into_iter().zip(b).find(|(x, y)| x != y) {
                            Some((x, y)) => CompareVisit::FirstDifference(x, y),
                            None => CompareVisit::EqualChildren,
                        }
                    }
                    _ => crate::invariant_failure!("expected equal-level parents"),
                };
                assert_eq!(store.compare_visit(left, right), Ok(expected));
            }
        }
    }

    #[cfg(feature = "compact-shape-index")]
    #[test]
    fn full_metadata_capacity_allows_duplicate_orbit_but_not_a_novel_orbit() {
        let mut engine = HashLifeEngine::default();
        let node = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        let original = engine.node_columns.identity_ref(node);
        let key = engine.canonical_caches.shapes[original.index()].key;
        let filler = engine.canonical_caches.shapes[original.index()];
        while engine.canonical_caches.shapes.len() < engine.canonical_caches.shapes.capacity() {
            engine.canonical_caches.shapes.push(filler);
        }
        assert_eq!(
            engine.canonical_caches.shapes.len(),
            engine.canonical_caches.shapes.capacity()
        );
        let rows = engine.canonical_caches.shapes.len();
        let entries = engine.canonical_caches.shape_intern.len();
        let mut budget = GC_SLICE_UNITS;
        let mut started = std::time::Instant::now();
        let duplicate = engine.intern_d4_shape(key, true, &mut budget, &mut started);
        assert_eq!(duplicate.raw(), original.raw());
        assert_eq!(engine.canonical_caches.shapes.len(), rows);
        assert_eq!(engine.canonical_caches.shape_intern.len(), entries);

        let missing = engine.canonical_parent_key(1, [CanonicalNodeRef::LIVE; 4]);
        assert!(engine.find_canonical_shape(&missing).is_none());
        let mut store = EngineStore {
            engine: &mut engine,
            level: 1,
            reclaim: true,
            lookup_only: false,
        };
        let mut probe = None;
        let mut budget = GC_SLICE_UNITS;
        assert!(
            store
                .intern_step(
                    missing.children.map(to_occurrence),
                    u8::MAX,
                    0,
                    &mut probe,
                    &mut budget
                )
                .is_err()
        );
        assert_eq!(store.engine.canonical_caches.shapes.len(), rows);
        assert_eq!(store.engine.canonical_caches.shape_intern.len(), entries);
        assert!(store.engine.find_canonical_shape(&missing).is_none());
    }

    #[test]
    fn owned_lookup_restores_frames_without_allocating() {
        let mut engine = HashLifeEngine::default();
        let dead = CanonicalNodeRef::DEAD;
        let live = CanonicalNodeRef::LIVE;
        let key = engine.canonical_parent_key(1, [live, dead, dead, dead]);
        let shape = engine.intern_canonical_shape(key);
        let records = engine.canonical_caches.shapes.len();
        let allocated = engine.allocated_bytes();
        engine.begin_allocation_transaction(u128::try_from(allocated).or_invariant("size"));
        for action in Symmetry::ALL {
            let physical = engine.apply_shape_frame(shape, action);
            let key = engine.oriented_shape_key(physical);
            assert_eq!(engine.lookup_owned_shape(key), Some(physical));
        }
        let missing = engine.canonical_parent_key(1, [live, live, dead, dead]);
        assert_eq!(engine.lookup_owned_shape(missing), None);
        assert_eq!(engine.canonical_caches.shapes.len(), records);
        assert_eq!(engine.allocated_bytes(), allocated);
        assert_eq!(engine.take_allocation_failure(), None);
    }

    #[test]
    fn exhausted_orbit_capacity_does_not_publish_and_retry_succeeds() {
        let mut engine = HashLifeEngine::default();
        let key = engine.canonical_parent_key(
            1,
            [
                CanonicalNodeRef::LIVE,
                CanonicalNodeRef::DEAD,
                CanonicalNodeRef::DEAD,
                CanonicalNodeRef::DEAD,
            ],
        );
        let old_len = engine.canonical_caches.shapes.len();
        let old_table_len = engine.canonical_caches.shape_intern.len();
        engine.id_capacity.canonical_count = old_len;
        engine.begin_allocation_transaction(u128::MAX);
        assert_eq!(engine.intern_canonical_shape(key), CanonicalNodeRef::DEAD);
        assert_eq!(
            engine.take_allocation_failure(),
            Some(EngineAllocationFailure::CanonicalReferenceExhausted)
        );
        assert_eq!(engine.canonical_caches.shapes.len(), old_len);
        assert_eq!(engine.canonical_caches.shape_intern.len(), old_table_len);
        engine.id_capacity = EngineIdCapacity::FULL;
        let actual = engine.intern_canonical_shape(key);
        assert_eq!(engine.take_allocation_failure(), None);
        assert_ne!(actual, CanonicalNodeRef::DEAD);
        assert_eq!(engine.oriented_shape_key(actual), key);
    }
}
