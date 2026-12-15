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

const LABEL_SELECTION_WORK: usize = 12;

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
        if key.level >= 4 {
            self.lookup_owned_shape_cursor::<true>(key)
        } else {
            self.lookup_owned_shape_cursor::<false>(key)
        }
    }

    #[inline(never)]
    fn lookup_owned_shape_cursor<const LABEL_ORDER: bool>(
        &mut self,
        key: CanonicalStructKey,
    ) -> Option<CanonicalNodeRef> {
        let mut cursor = ParentCursor::<_, LABEL_ORDER>::new(key.children.map(to_occurrence));
        let mut budget = if key.level <= 4 { 512 } else { 256 };
        if LABEL_ORDER {
            budget -= LABEL_SELECTION_WORK;
            cursor.use_parent_label_order();
        }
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

    /// Each rotation brings a different source corner to NW. Its reflected
    /// partner transposes that same corner. Compare just the first 64 bits,
    /// so equal prefixes (including incomplete keys) retain every possible tie.
    #[cfg(test)]
    fn corner_minima(&self, key: CanonicalStructKey) -> u8 {
        use crate::hashlife::kernels::d4_tile::{framed_corner, transpose};
        let mut minimum = u64::MAX;
        let mut ties = 0_u8;
        for index in 0..4 {
            let pullback = Symmetry::ALL[index].inverse();
            let mut child = key.children[pullback.quadrant_perm()[0]];
            let mut frame = child.frame().then(pullback);
            for _ in 4..key.level {
                let data = &self.canonical_caches.shapes[child.index()];
                child = data.key.children[frame.quadrant_perm()[0]];
                frame = child.frame().then(frame);
            }
            let meta = &self.canonical_caches.shapes[child.index()];
            debug_assert_eq!(meta.key.level, 3);
            #[cfg(feature = "pressure-short-prefix")]
            let word = meta.prefix;
            #[cfg(not(feature = "pressure-short-prefix"))]
            let word = meta.prefix.words[0];
            let a = framed_corner(word, frame);
            let b = transpose(a);
            let value = a.min(b);
            // Forward rotation indices 0,1,2,3 pair with 7,6,5,4.
            if value <= minimum {
                if value < minimum {
                    minimum = value;
                    ties = 0;
                }
                ties |= (u8::from(a <= b) << index) | (u8::from(b <= a) << (7 - index));
            }
        }
        ties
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
        self.intern_d4_shape_general(key, reclaim, budget, started)
    }

    #[inline(never)]
    fn intern_d4_shape_general(
        &mut self,
        key: CanonicalStructKey,
        reclaim: bool,
        budget: &mut usize,
        started: &mut std::time::Instant,
    ) -> CanonicalNodeRef {
        if key.level >= 4 {
            self.intern_d4_shape_cursor::<true>(key, reclaim, budget, started)
        } else {
            self.intern_d4_shape_cursor::<false>(key, reclaim, budget, started)
        }
    }

    #[inline(never)]
    fn intern_d4_shape_cursor<const LABEL_ORDER: bool>(
        &mut self,
        key: CanonicalStructKey,
        reclaim: bool,
        budget: &mut usize,
        started: &mut std::time::Instant,
    ) -> CanonicalNodeRef {
        let mut cursor = ParentCursor::<_, LABEL_ORDER>::new(key.children.map(to_occurrence));
        if LABEL_ORDER {
            if *budget < LABEL_SELECTION_WORK {
                if reclaim {
                    self.record_gc_engine_slice(GC_SLICE_UNITS, *budget);
                    self.stats.gc.record_slice_elapsed(*started);
                }
                std::thread::yield_now();
                *budget = GC_SLICE_UNITS;
                *started = std::time::Instant::now();
            }
            *budget -= LABEL_SELECTION_WORK;
            cursor.use_parent_label_order();
        }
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
    fn parent_order_lookup_and_rebuild_preserve_physical_frames() {
        use crate::hashlife::scheduler::packed_parent::tile_node;
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let tiles = [
            0x1908_2642_1102_8041,
            0x8040_2010_0804_0201,
            0x1818_0000_0018_1800,
            0x0040_2008_0000_0003,
        ]
        .map(|bits| tile_node(&mut engine, bits, 8));
        let root = engine.join(tiles[0], tiles[1], tiles[2], tiles[3]);
        let variants = Symmetry::ALL.map(|action| engine.transform_node(root, action));
        let physical = variants.map(|node| {
            (0..16_i64)
                .flat_map(|y| (0..16_i64).map(move |x| (x, y)))
                .map(|(x, y)| engine.node_cell_alive(node, 0, 0, x, y))
                .collect::<Vec<_>>()
        });
        let check = |engine: &mut HashLifeEngine| {
            let first = engine.node_columns.identity_ref(variants[0]);
            for (index, node) in variants.into_iter().enumerate() {
                let identity = engine.node_columns.identity_ref(node);
                assert_eq!(identity.index(), first.index(), "orbit action {index}");
                let key = engine.oriented_shape_key(identity);
                assert_eq!(
                    engine.lookup_owned_shape(key),
                    Some(identity),
                    "lookup action {index}"
                );
                let actual: Vec<_> = (0..16_i64)
                    .flat_map(|y| (0..16_i64).map(move |x| (x, y)))
                    .map(|(x, y)| engine.node_cell_alive(node, 0, 0, x, y))
                    .collect();
                assert_eq!(actual, physical[index], "physical action {index}");
            }
        };
        check(&mut engine);
        let epoch = engine.canonical_caches.shape_epoch;
        engine.rebuild_canonical_shapes_sliced();
        assert!(engine.canonical_caches.shape_epoch > epoch);
        check(&mut engine);
    }

    #[test]
    fn corner_screen_preserves_full_winner_and_stabilizer() {
        use crate::hashlife::scheduler::packed_parent::tile_node;
        let mut engine = HashLifeEngine::default();
        let mut seed = 0x57ed_48ab_d30d_d598_u64;
        let mut unique = 0;
        let mut tied = 0;
        for trial in 0..96 {
            let mut children = std::array::from_fn(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let bits = match trial % 4 {
                    0 => seed,
                    1 => seed & 0x8040_2010_0804_0201,
                    2 => 0x1818_0000_0018_1800,
                    _ => 1 << (seed & 63),
                };
                let node = tile_node(&mut engine, bits, 8);
                engine.node_columns.identity_ref(node)
            });
            for level in 4..=8 {
                let mut images = [CanonicalNodeRef::DEAD; 8];
                for (index, frame) in Symmetry::ALL.into_iter().enumerate() {
                    let physical = frame
                        .quadrant_perm()
                        .map(|slot| engine.apply_shape_frame(children[slot], frame));
                    let key = engine.canonical_parent_key(level, physical);
                    let mask = engine.corner_minima(key);
                    let mut expected = 0_u8;
                    let mut minimum = u64::MAX;
                    for (i, action) in Symmetry::ALL.into_iter().enumerate() {
                        let inverse = action.inverse();
                        let nw =
                            engine.apply_shape_frame(physical[inverse.quadrant_perm()[0]], inverse);
                        let prefix = engine.canonical_prefix(nw).words[0];
                        if prefix < minimum {
                            minimum = prefix;
                            expected = 0;
                        }
                        if prefix == minimum {
                            expected |= 1 << i;
                        }
                    }
                    assert_eq!(
                        mask, expected,
                        "trial {trial}, level {level}, frame {frame:?}"
                    );
                    unique += usize::from(mask.count_ones() == 1);
                    tied += usize::from(mask.count_ones() > 1);
                    let mut cursor = ParentCursor::<_, false>::new(physical.map(to_occurrence));
                    let mut budget = GC_SLICE_UNITS;
                    let exact = cursor
                        .step(
                            &mut EngineStore {
                                engine: &mut engine,
                                level,
                                reclaim: false,
                                lookup_only: false,
                            },
                            &mut budget,
                        )
                        .or_invariant("exact cursor")
                        .or_invariant("full slice");
                    let mut screened = ParentCursor::<_, false>::new(physical.map(to_occurrence));
                    screened.retain_minima(mask);
                    let mut budget = GC_SLICE_UNITS;
                    let result = screened
                        .step(
                            &mut EngineStore {
                                engine: &mut engine,
                                level,
                                reclaim: false,
                                lookup_only: false,
                            },
                            &mut budget,
                        )
                        .or_invariant("screened cursor")
                        .or_invariant("full slice");
                    assert_eq!(result, exact);
                    assert_eq!(cursor.selection(), screened.selection());
                    images[index] = from_occurrence(result);
                }
                children = [images[1], images[3], images[5], images[6]];
            }
        }
        assert!(unique > 0 && tied > 0);
    }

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
                    let mut cursor = ParentCursor::<_, false>::new(key.children.map(to_occurrence));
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
