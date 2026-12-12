use super::*;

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
            self.canonical_caches
                .shape_intern
                .get_matching_fingerprint_metered(key.fingerprint(), |id| {
                    let stored = self
                        .canonical_caches
                        .shapes
                        .get(id.index())
                        .or_invariant("shape index references a missing row")
                        .key;
                    indirect_key_equality(stored, key)
                })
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
                        .get(id.index())
                        .or_invariant("shape index references a missing row")
                        .key
                        == *key
                })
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
            self.canonical_caches
                .shape_intern
                .try_insert_unique_fingerprint((), id, key.fingerprint())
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
            let mut cursor =
                self.canonical_caches
                    .shape_intern
                    .begin_insert_slice((), key.fingerprint(), id)?;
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
            let result = self.canonical_caches.shape_intern.insert_slice_matching(
                cursor,
                budget,
                |_, id| match shapes.get(id.index()) {
                    Some(meta) => indirect_key_equality(meta.key, &key),
                    None => {
                        invalid.set(true);
                        fixed_key_equality(true, 1)
                    }
                },
            );
            if invalid.get() {
                Err(crate::probe_table::ProbeReserveError::Full)
            } else {
                result
            }
        }
    }
}

#[cfg(all(test, feature = "compact-shape-index", feature = "resumable-gc"))]
mod tests {
    use super::*;

    #[test]
    fn failed_publication_restores_the_free_row_and_head() {
        let mut engine = HashLifeEngine::default();
        let id =
            CanonicalNodeRef::try_from(engine.canonical_caches.shapes.len()).or_invariant("id");
        let old = CanonicalShapeMeta {
            key: CanonicalStructKey::leaf(false),
            prefix: SemanticPrefix::default(),
            stabilizer: 0,
            h2_empty: false,
        };
        engine.canonical_caches.shapes.push(old);
        engine.canonical_caches.free_shape_head = Some(id);
        engine.canonical_caches.free_shape_count = 1;
        let replacement = CanonicalShapeMeta {
            key: CanonicalStructKey::leaf(true),
            prefix: SemanticPrefix::default(),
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
}
