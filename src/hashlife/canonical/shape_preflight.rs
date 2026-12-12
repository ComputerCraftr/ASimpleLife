//! Read-only, versioned shape-index preflight for an exclusive join.
use super::*;
use crate::probe_table::{PreparedLookup, PreparedVacancy, ShapeHandleCursor};

const VALIDATION_UNITS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) enum ShapePreflightPoll {
    Pending,
    Found(CanonicalNodeRef),
    Vacant(PreparedVacancy),
    Unavailable,
    Invalidated,
}

pub(in crate::hashlife) struct ShapePreflight {
    key: CanonicalStructKey,
    cursor: Option<ShapeHandleCursor>,
    epoch: u64,
    reuse_revision: u64,
    rows: usize,
    index_revision: Option<u64>,
}

impl ShapePreflight {
    pub(in crate::hashlife) fn new(engine: &HashLifeEngine, key: CanonicalStructKey) -> Self {
        Self {
            key,
            cursor: None,
            epoch: engine.canonical_caches.shape_epoch,
            reuse_revision: engine.canonical_caches.shape_reuse_revision,
            rows: engine.canonical_caches.shapes.len(),
            index_revision: engine.canonical_caches.shape_intern.revision(),
        }
    }

    pub(in crate::hashlife) fn poll(
        &mut self,
        engine: &HashLifeEngine,
        budget: &mut usize,
    ) -> ShapePreflightPoll {
        if *budget < VALIDATION_UNITS {
            return ShapePreflightPoll::Pending;
        }
        *budget -= VALIDATION_UNITS;
        if !engine.scheduler_active
            || self.epoch != engine.canonical_caches.shape_epoch
            || self.reuse_revision != engine.canonical_caches.shape_reuse_revision
            || self.rows != engine.canonical_caches.shapes.len()
            || self.index_revision != engine.canonical_caches.shape_intern.revision()
        {
            return ShapePreflightPoll::Invalidated;
        }
        if self.index_revision.is_none() {
            return ShapePreflightPoll::Unavailable;
        }
        if self.cursor.is_none() {
            let Ok(cursor) = engine
                .canonical_caches
                .shape_intern
                .begin_insert_slice(self.key.fingerprint(), 0)
            else {
                return ShapePreflightPoll::Unavailable;
            };
            self.cursor = Some(cursor);
        }
        let invalid = std::cell::Cell::new(false);
        let result = engine.canonical_caches.shape_intern.prepare_slot_slice(
            self.cursor.as_mut().or_invariant("shape cursor"),
            budget,
            |raw| {
                let Some(meta) = engine.canonical_caches.shapes.get(raw as usize) else {
                    invalid.set(true);
                    return fixed_key_equality(false, 1);
                };
                let mut receipt = meta.key.equality_receipt(&self.key);
                receipt.primitives.word_load_64 += 6;
                receipt.primitives.logical_compare += 1;
                receipt.primitives.logical_scalar_arithmetic += 1;
                receipt
            },
        );
        if invalid.get() {
            return ShapePreflightPoll::Invalidated;
        }
        match result {
            Ok(None) => ShapePreflightPoll::Pending,
            Ok(Some(PreparedLookup::Found(raw))) => {
                ShapePreflightPoll::Found(CanonicalNodeRef::from_raw(raw))
            }
            Ok(Some(PreparedLookup::Vacant(slot))) => ShapePreflightPoll::Vacant(slot),
            Err(_) => ShapePreflightPoll::Unavailable,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "authoritative-d4"))]
    #[test]
    fn existing_shape_lookup_resumes_without_mutation() {
        let mut engine = HashLifeEngine::default();
        let child = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.live_leaf,
        );
        let shape = engine.node_columns.identity_ref(child);
        let key = engine.canonical_caches.shapes[shape.index()].key;
        engine.scheduler_active = true;
        let mut cursor = ShapePreflight::new(&engine, key);
        let mut budget = VALIDATION_UNITS;
        assert_eq!(
            cursor.poll(&engine, &mut budget),
            ShapePreflightPoll::Pending
        );
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        assert_eq!(
            cursor.poll(&engine, &mut budget),
            ShapePreflightPoll::Found(shape)
        );
        engine.scheduler_active = false;
    }
}
