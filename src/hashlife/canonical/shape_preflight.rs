//! Read-only, versioned shape-index preflight for an exclusive join.
use crate::RequiredExt;
use crate::hashlife::{
    CanonicalNodeRef, CanonicalShapeMeta, CanonicalStructKey, HashLifeEngine, ProbeKey,
    fixed_key_equality,
};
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

    pub(in crate::hashlife) fn is_current(&self, engine: &HashLifeEngine) -> bool {
        engine.scheduler_active
            && self.epoch == engine.canonical_caches.shape_epoch
            && self.reuse_revision == engine.canonical_caches.shape_reuse_revision
            && self.rows == engine.canonical_caches.shapes.len()
            && self.index_revision == engine.canonical_caches.shape_intern.revision()
    }

    #[cfg(not(feature = "authoritative-d4"))]
    pub(in crate::hashlife) fn key(&self) -> CanonicalStructKey {
        self.key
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
        if !self.is_current(engine) {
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

impl HashLifeEngine {
    /// Publish a previously proved vacant shape slot into already-owned rows.
    /// The caller has exclusive ownership and has completed mandatory preflight.
    #[cfg(not(feature = "authoritative-d4"))]
    pub(in crate::hashlife) fn publish_prepared_shape(
        &mut self,
        key: CanonicalStructKey,
        vacancy: PreparedVacancy,
    ) -> Option<CanonicalNodeRef> {
        if !self
            .canonical_caches
            .shape_intern
            .prepared_is_current(vacancy)
        {
            return None;
        }
        let prefix = self.canonical_key_prefix(key);
        let meta = CanonicalShapeMeta {
            key,
            prefix,
            stabilizer: if key.level == 0 { u8::MAX } else { 1 },
            h2_empty: self.h2_shape_fact(key, prefix),
        };
        self.publish_prepared_shape_meta(meta, vacancy)
    }

    /// Publish supplied metadata without changing its stabilizer. The caller
    /// authenticates the key and holds exclusive ownership through publication.
    pub(in crate::hashlife) fn publish_prepared_shape_meta(
        &mut self,
        meta: CanonicalShapeMeta,
        vacancy: PreparedVacancy,
    ) -> Option<CanonicalNodeRef> {
        if !self
            .canonical_caches
            .shape_intern
            .prepared_is_current(vacancy)
        {
            return None;
        }
        if let Some(id) = self.canonical_caches.free_shape_head {
            self.claim_free_shape(meta, id, |engine, _, id| {
                engine
                    .canonical_caches
                    .shape_intern
                    .commit_prepared(vacancy, id.raw())
            })
            .or_invariant("prepared recycled shape publication");
            return Some(id);
        }
        if self.canonical_caches.shapes.len() >= self.canonical_caches.shapes.capacity()
            || self.canonical_caches.shapes.len() >= self.id_capacity.canonical_count
        {
            return None;
        }
        let id = CanonicalNodeRef::try_from(self.canonical_caches.shapes.len()).ok()?;
        self.canonical_caches.shapes.push(meta);
        self.canonical_caches
            .shape_intern
            .commit_prepared(vacancy, id.raw())
            .or_invariant("prepared shape publication");
        Some(id)
    }
}

#[cfg(test)]
mod tests {
    use super::{ShapePreflight, ShapePreflightPoll, VALIDATION_UNITS};
    use crate::hashlife::HashLifeEngine;
    #[cfg(not(feature = "authoritative-d4"))]
    use crate::hashlife::RequiredExt;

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
    #[cfg(not(feature = "authoritative-d4"))]
    #[test]
    fn novel_shape_is_published_only_after_vacancy_is_complete() {
        let mut engine = HashLifeEngine::default();
        assert!(engine.prepare_mandatory_node_batch_growth(1));
        let refs = [
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
        ]
        .map(|child| engine.node_columns.identity_ref(child));
        let key = engine.canonical_parent_key(1, refs);
        assert!(engine.find_canonical_shape(&key).is_none());
        engine.scheduler_active = true;
        let before = engine.canonical_caches.shapes.len();
        let mut cursor = ShapePreflight::new(&engine, key);
        let mut short = VALIDATION_UNITS;
        assert_eq!(
            cursor.poll(&engine, &mut short),
            ShapePreflightPoll::Pending
        );
        assert_eq!(engine.canonical_caches.shapes.len(), before);
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        let ShapePreflightPoll::Vacant(vacancy) = cursor.poll(&engine, &mut budget) else {
            crate::invariant_failure!("expected vacant shape index");
        };
        let shape = engine
            .publish_prepared_shape(key, vacancy)
            .or_invariant("shape publication");
        assert_eq!(engine.find_canonical_shape(&key), Some(shape));
        engine.scheduler_active = false;
    }

    #[cfg(not(feature = "authoritative-d4"))]
    #[test]
    fn prepared_publication_preserves_supplied_stabilizer() {
        let mut engine = HashLifeEngine::default();
        assert!(engine.prepare_mandatory_node_batch_growth(1));
        let leaf = engine.node_columns.identity_ref(engine.live_leaf);
        let key = engine.canonical_parent_key(1, [leaf; 4]);
        assert!(engine.find_canonical_shape(&key).is_none());
        engine.scheduler_active = true;
        let mut cursor = ShapePreflight::new(&engine, key);
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        let ShapePreflightPoll::Vacant(vacancy) = cursor.poll(&engine, &mut budget) else {
            crate::invariant_failure!("expected vacant shape index");
        };
        let prefix = engine.canonical_key_prefix(key);
        let meta = super::CanonicalShapeMeta {
            key,
            prefix,
            stabilizer: u8::MAX,
            h2_empty: engine.h2_shape_fact(key, prefix),
        };
        let shape = engine
            .publish_prepared_shape_meta(meta, vacancy)
            .or_invariant("reserved shape publication");
        assert_eq!(
            engine.canonical_caches.shapes[shape.index()].stabilizer,
            u8::MAX
        );
        assert_eq!(engine.find_canonical_shape(&key), Some(shape));
        engine.scheduler_active = false;
    }
    #[test]
    fn suspended_shape_lookup_rejects_index_mutation() {
        let mut engine = HashLifeEngine::default();
        let refs = [
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
        ]
        .map(|child| engine.node_columns.identity_ref(child));
        let key = engine.canonical_parent_key(1, refs);
        engine.scheduler_active = true;
        let mut cursor = ShapePreflight::new(&engine, key);
        let mut short = VALIDATION_UNITS;
        assert_eq!(
            cursor.poll(&engine, &mut short),
            ShapePreflightPoll::Pending
        );
        engine.join(
            engine.live_leaf,
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        assert_eq!(
            cursor.poll(&engine, &mut budget),
            ShapePreflightPoll::Invalidated
        );
        engine.scheduler_active = false;
    }

    #[test]
    fn completed_vacancy_is_rejected_after_index_mutation() {
        let mut engine = HashLifeEngine::default();
        assert!(engine.prepare_mandatory_node_batch_growth(16));
        let refs = [
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
        ]
        .map(|child| engine.node_columns.identity_ref(child));
        let key = engine.canonical_parent_key(1, refs);
        engine.scheduler_active = true;
        let mut cursor = ShapePreflight::new(&engine, key);
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        let ShapePreflightPoll::Vacant(vacancy) = cursor.poll(&engine, &mut budget) else {
            crate::invariant_failure!("expected vacant shape index");
        };
        let meta = engine.canonical_caches.shapes[refs[0].index()];
        engine.join(
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.live_leaf,
        );
        assert!(!cursor.is_current(&engine));
        assert!(engine.publish_prepared_shape_meta(meta, vacancy).is_none());
        engine.scheduler_active = false;
    }
}
