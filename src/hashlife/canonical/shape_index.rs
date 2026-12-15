#[cfg(feature = "resumable-gc")]
use crate::hashlife::CanonicalShapeMeta;
use crate::hashlife::{
    CanonicalNodeRef, CanonicalStructKey, HashLifeEngine, ProbeKey, ShapeInsertCursor,
};
#[cfg(feature = "compact-shape-index")]
use crate::hashlife::{ProbeKeyEqualityReceipt, RequiredExt, fixed_key_equality};

#[cfg(feature = "compact-shape-index")]
fn indirect_key_equality(
    stored: CanonicalStructKey,
    query: &CanonicalStructKey,
) -> ProbeKeyEqualityReceipt {
    let mut receipt = stored.equality_receipt(query);
    // The compact slot loads its handle and then the level and four child
    // references from the metadata row for an exact match.
    receipt.primitives.word_load_64 += 6;
    receipt.primitives.logical_compare += 1;
    receipt.primitives.logical_scalar_arithmetic += 1;
    receipt
}

impl HashLifeEngine {
    #[cfg(feature = "resumable-gc")]
    pub(super) fn claim_free_shape(
        &mut self,
        meta: CanonicalShapeMeta,
        id: CanonicalNodeRef,
        publish: impl FnOnce(
            &mut Self,
            CanonicalStructKey,
            CanonicalNodeRef,
        ) -> Result<(), crate::probe_table::ProbeReserveError>,
    ) -> Result<(), crate::probe_table::ProbeReserveError> {
        let old = self.canonical_caches.shapes[id.index()];
        let next = old.key.children[0];
        self.canonical_caches.shapes[id.index()] = meta;
        if let Err(error) = publish(self, meta.key, id) {
            self.canonical_caches.shapes[id.index()] = old;
            return Err(error);
        }
        self.canonical_caches.free_shape_head = (next != CanonicalNodeRef::DEAD).then_some(next);
        self.canonical_caches.free_shape_count -= 1;
        self.canonical_caches.shape_reuse_revision =
            self.canonical_caches.shape_reuse_revision.saturating_add(1);
        Ok(())
    }

    pub(in crate::hashlife) fn find_canonical_shape_metered(
        &self,
        key: &CanonicalStructKey,
    ) -> (
        Option<CanonicalNodeRef>,
        crate::probe_table::ProbeWorkReceipt,
    ) {
        #[cfg(not(feature = "compact-shape-index"))]
        {
            self.canonical_caches.shape_intern.get_metered(key)
        }
        #[cfg(feature = "compact-shape-index")]
        {
            let (found, receipt) = self
                .canonical_caches
                .shape_intern
                .get_matching_fingerprint_metered(key.fingerprint(), |id| {
                    let stored = self
                        .canonical_caches
                        .shapes
                        .get(id as usize)
                        .or_invariant("shape index references a missing row")
                        .key;
                    indirect_key_equality(stored, key)
                });
            (found.map(CanonicalNodeRef::from_raw), receipt)
        }
    }
    pub(in crate::hashlife) fn find_canonical_shape(
        &self,
        key: &CanonicalStructKey,
    ) -> Option<CanonicalNodeRef> {
        #[cfg(not(feature = "compact-shape-index"))]
        {
            self.canonical_caches.shape_intern.get(key)
        }
        #[cfg(feature = "compact-shape-index")]
        {
            self.canonical_caches
                .shape_intern
                .get_matching_fingerprint(key.fingerprint(), |id| {
                    self.canonical_caches
                        .shapes
                        .get(id as usize)
                        .or_invariant("shape index references a missing row")
                        .key
                        == *key
                })
                .map(CanonicalNodeRef::from_raw)
        }
    }

    pub(in crate::hashlife) fn insert_shape_index(
        &mut self,
        key: CanonicalStructKey,
        id: CanonicalNodeRef,
    ) -> Result<(), crate::probe_table::ProbeReserveError> {
        #[cfg(not(feature = "compact-shape-index"))]
        {
            self.canonical_caches
                .shape_intern
                .try_insert(key, id)
                .map(|_| ())
        }
        #[cfg(feature = "compact-shape-index")]
        {
            self.reserve_shape_index(1)?;
            self.canonical_caches
                .shape_intern
                .insert_reserved(id.raw(), key.fingerprint())
        }
    }

    pub(in crate::hashlife) fn begin_shape_index_slice(
        &self,
        key: CanonicalStructKey,
        id: CanonicalNodeRef,
        stage_row: bool,
    ) -> Result<ShapeInsertCursor, crate::probe_table::ProbeReserveError> {
        #[cfg(not(feature = "compact-shape-index"))]
        {
            let _ = stage_row;
            self.canonical_caches
                .shape_intern
                .begin_insert_slice(key, key.fingerprint(), id)
        }
        #[cfg(feature = "compact-shape-index")]
        {
            let mut cursor = self
                .canonical_caches
                .shape_intern
                .begin_insert_slice(key.fingerprint(), id.raw())?;
            if !stage_row {
                cursor.set_read_only();
            }
            Ok(cursor)
        }
    }

    pub(in crate::hashlife) fn shape_index_slice(
        &mut self,
        key: CanonicalStructKey,
        cursor: &mut ShapeInsertCursor,
        budget: &mut usize,
    ) -> Result<Option<Option<CanonicalNodeRef>>, crate::probe_table::ProbeReserveError> {
        #[cfg(not(feature = "compact-shape-index"))]
        {
            let _ = key;
            self.canonical_caches
                .shape_intern
                .insert_slice(cursor, budget)
        }
        #[cfg(feature = "compact-shape-index")]
        {
            let shapes = &self.canonical_caches.shapes;
            let invalid = std::cell::Cell::new(false);
            let result =
                self.canonical_caches
                    .shape_intern
                    .insert_slice_matching(cursor, budget, |id| match shapes.get(id as usize) {
                        Some(meta) => indirect_key_equality(meta.key, &key),
                        None => {
                            invalid.set(true);
                            fixed_key_equality(true, 1)
                        }
                    });
            if invalid.get() {
                Err(crate::probe_table::ProbeReserveError::Full)
            } else {
                result.map(|value| value.map(|entry| entry.map(CanonicalNodeRef::from_raw)))
            }
        }
    }

    pub(in crate::hashlife) fn reserve_shape_index(
        &mut self,
        additional: usize,
    ) -> Result<(), crate::probe_table::ProbeReserveError> {
        #[cfg(not(feature = "compact-shape-index"))]
        {
            self.canonical_caches.shape_intern.try_reserve(additional)
        }
        #[cfg(feature = "reserved-gc-step")]
        {
            self.reserve_compact_index_bounded(
                crate::hashlife::memory::CompactIndexKind::Shape,
                additional,
            )
        }
        #[cfg(all(feature = "compact-shape-index", not(feature = "reserved-gc-step")))]
        {
            if self.poll_advance_cancellation() {
                return Err(crate::probe_table::ProbeReserveError::Full);
            }
            let shapes = &self.canonical_caches.shapes;
            let cancellation = &self.advance_cancellation;
            let mut seen = 0_usize;
            let mut interrupted = false;
            let result = self
                .canonical_caches
                .shape_intern
                .try_reserve_with(additional, |raw| {
                    if seen.is_multiple_of(64)
                        && cancellation.as_ref().is_some_and(|tokens| {
                            tokens
                                .iter()
                                .any(|token| token.load(std::sync::atomic::Ordering::Relaxed))
                        })
                    {
                        interrupted = true;
                        return None;
                    }
                    seen += 1;
                    shapes.get(raw as usize).map(|meta| meta.key.fingerprint())
                });
            if interrupted {
                self.poll_advance_cancellation();
            }
            result
        }
    }

    pub(in crate::hashlife) fn clear_shape_index(&mut self) -> crate::probe_table::SliceReport {
        #[cfg(not(feature = "compact-shape-index"))]
        {
            super::super::cache_lifecycle::clear_reclamation_table(
                &mut self.canonical_caches.shape_intern,
            )
        }
        #[cfg(feature = "compact-shape-index")]
        {
            let mut cursor = 0;
            let mut report = crate::probe_table::SliceReport::default();
            loop {
                let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
                let start = std::time::Instant::now();
                let done = self
                    .canonical_caches
                    .shape_intern
                    .clear_slice(&mut cursor, &mut budget);
                report.observe(
                    crate::hashlife::gc::GC_SLICE_UNITS - budget,
                    start.elapsed().as_nanos(),
                );
                if done {
                    break;
                }
                std::thread::yield_now();
            }
            report
        }
    }
}

#[cfg(all(test, feature = "compact-shape-index", feature = "resumable-gc"))]
mod tests {
    use crate::hashlife::{
        CanonicalNodeRef, CanonicalShapeMeta, CanonicalStructKey, EngineAllocationFailure,
        HashLifeEngine, RequiredExt, SemanticPrefix,
    };

    #[test]
    fn failed_publication_restores_the_free_row_and_head() {
        let mut engine = HashLifeEngine::default();
        let id =
            CanonicalNodeRef::try_from(engine.canonical_caches.shapes.len()).or_invariant("id");
        let old = CanonicalShapeMeta {
            key: CanonicalStructKey::leaf(false),
            prefix: SemanticPrefix::default().stored(),
            stabilizer: 0,
            h2_empty: false,
        };
        engine.canonical_caches.shapes.push(old);
        engine.canonical_caches.free_shape_head = Some(id);
        engine.canonical_caches.free_shape_count = 1;
        let replacement = CanonicalShapeMeta {
            key: CanonicalStructKey::leaf(true),
            prefix: SemanticPrefix::default().stored(),
            stabilizer: 1,
            h2_empty: true,
        };
        let revision = engine.canonical_caches.shape_reuse_revision;
        let result = engine.claim_free_shape(replacement, id, |owner, key, row| {
            assert_eq!(owner.canonical_caches.shapes[row.index()], replacement);
            assert_eq!(key, replacement.key);
            Err(crate::probe_table::ProbeReserveError::Full)
        });
        assert_eq!(result, Err(crate::probe_table::ProbeReserveError::Full));
        assert_eq!(engine.canonical_caches.shapes[id.index()], old);
        assert_eq!(engine.canonical_caches.free_shape_head, Some(id));
        assert_eq!(engine.canonical_caches.free_shape_count, 1);
        assert_eq!(engine.canonical_caches.shape_reuse_revision, revision);
    }

    #[test]
    fn cancellation_before_index_growth_preserves_the_table_and_classification() {
        let mut engine = HashLifeEngine::default();
        let key = CanonicalStructKey::leaf(false);
        let expected = engine.find_canonical_shape(&key);
        let entries = engine.canonical_caches.shape_intern.len();
        let bytes = engine.canonical_caches.shape_intern.allocated_bytes();
        engine.advance_cancellation = Some([
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        ]);
        assert!(engine.reserve_shape_index(1024).is_err());
        assert_eq!(
            engine.allocation_failure,
            Some(EngineAllocationFailure::Cancelled)
        );
        assert_eq!(engine.canonical_caches.shape_intern.len(), entries);
        assert_eq!(
            engine.canonical_caches.shape_intern.allocated_bytes(),
            bytes
        );
        assert_eq!(engine.find_canonical_shape(&key), expected);
    }
}
