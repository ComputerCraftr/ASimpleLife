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

#[cfg(feature = "reserved-gc-step")]
struct StrictShapeProbe {
    preflight: super::shape_preflight::ShapePreflight,
    result: Option<super::shape_preflight::ShapePreflightPoll>,
}

/// The strict store never grows an index or performs an unsliced lookup.
#[cfg(feature = "reserved-gc-step")]
struct StrictStore<'a> {
    inner: EngineStore<'a>,
}

#[cfg(feature = "reserved-gc-step")]
impl OrbitStore for StrictStore<'_> {
    type Probe = StrictShapeProbe;
    type Error = u8;

    fn expand(&self, value: Occurrence) -> Option<Expanded<Occurrence>> {
        self.inner.expand(value)
    }
    fn transform(&self, value: Occurrence, action: Symmetry) -> Option<Occurrence> {
        self.inner.transform(value, action)
    }
    fn compare_visit(
        &self,
        left: Occurrence,
        right: Occurrence,
    ) -> Result<CompareVisit<Occurrence>, CompareError> {
        self.inner.compare_visit(left, right)
    }
    fn supports_complete_comparison(&self) -> bool {
        self.inner.supports_complete_comparison()
    }
    fn compare_complete(&self, left: Occurrence, right: Occurrence) -> Option<std::cmp::Ordering> {
        self.inner.compare_complete(left, right)
    }
    fn intern_step(
        &mut self,
        children: Children,
        stabilizer: u8,
        _: u64,
        probe: &mut Option<Self::Probe>,
        budget: &mut usize,
    ) -> Result<Option<u32>, u8> {
        use super::shape_preflight::{ShapePreflight, ShapePreflightPoll};

        let key = self
            .inner
            .engine
            .canonical_parent_key(self.inner.level, children.map(from_occurrence));
        let probe = probe.get_or_insert_with(|| StrictShapeProbe {
            preflight: ShapePreflight::new(self.inner.engine, key),
            result: None,
        });
        if probe.result.is_none() {
            let before = *budget;
            match probe.preflight.poll(self.inner.engine, budget) {
                ShapePreflightPoll::Pending => {
                    if *budget == before {
                        *budget = 0;
                    }
                    return Ok(None);
                }
                result => probe.result = Some(result),
            }
        }
        if !probe.preflight.is_current(self.inner.engine) {
            return Err(2);
        }
        match probe.result.ok_or(8)? {
            ShapePreflightPoll::Found(shape) => Ok(Some(shape.raw())),
            ShapePreflightPoll::Vacant(vacancy) => {
                let cost =
                    64_usize.saturating_add(32_usize.saturating_mul(self.inner.level as usize));
                if *budget < cost {
                    *budget = 0;
                    return Ok(None);
                }
                *budget -= cost;
                let meta = self.inner.engine.d4_metadata(key, stabilizer);
                self.inner
                    .engine
                    .publish_prepared_shape_meta(meta, vacancy)
                    .map(|shape| Some(shape.raw()))
                    .ok_or(4)
            }
            ShapePreflightPoll::Pending => Err(8),
            ShapePreflightPoll::Unavailable => Err(3),
            ShapePreflightPoll::Invalidated => Err(2),
        }
    }
}

#[cfg(feature = "reserved-gc-step")]
pub(in crate::hashlife) struct StrictD4Parent {
    level: u32,
    cursor: StrictCursor,
}

// Use the same order as ordinary lookup and insertion for every owner epoch.
#[cfg(feature = "reserved-gc-step")]
enum StrictCursor {
    Morton(ParentCursor<StrictShapeProbe, false>),
    Labels(ParentCursor<StrictShapeProbe, true>),
}

#[cfg(feature = "reserved-gc-step")]
impl StrictD4Parent {
    pub(in crate::hashlife) fn new(key: CanonicalStructKey) -> Self {
        Self {
            level: key.level,
            cursor: if key.level >= 4 {
                StrictCursor::Labels(ParentCursor::new(key.children.map(to_occurrence)))
            } else {
                StrictCursor::Morton(ParentCursor::new(key.children.map(to_occurrence)))
            },
        }
    }

    pub(in crate::hashlife) fn poll(
        &mut self,
        engine: &mut HashLifeEngine,
        budget: &mut usize,
    ) -> Result<Option<CanonicalNodeRef>, u8> {
        let mut store = StrictStore {
            inner: EngineStore {
                engine,
                level: self.level,
                reclaim: false,
                lookup_only: false,
            },
        };
        match &mut self.cursor {
            StrictCursor::Morton(cursor) => cursor.step(&mut store, budget),
            StrictCursor::Labels(cursor) => cursor.step(&mut store, budget),
        }
        .map(|value| value.map(from_occurrence))
        .map_err(|error| match error {
            super::d4_intern::NormalizeError::Store(code) => code,
            super::d4_intern::NormalizeError::InvalidOccurrence => 5,
            super::d4_intern::NormalizeError::Compare(_) => 6,
            super::d4_intern::NormalizeError::NoProgress => 7,
        })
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
mod tests;
