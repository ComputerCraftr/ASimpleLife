//! Transactional preparation of both compact intern indexes.
use super::index_prepare::{CompactIndexKind, CompactIndexPreparation};
use crate::hashlife::HashLifeEngine;
use crate::probe_table::ProbeReserveError;

pub(super) struct CompactIndexPair {
    shape: Option<CompactIndexPreparation>,
    node: Option<CompactIndexPreparation>,
    shape_ready: bool,
    node_ready: bool,
}

impl HashLifeEngine {
    pub(super) fn begin_compact_index_pair(
        &mut self,
        additional: usize,
    ) -> Result<CompactIndexPair, ProbeReserveError> {
        let shape = self.begin_compact_index_preparation(CompactIndexKind::Shape, additional)?;
        let node = match self.begin_compact_index_preparation(CompactIndexKind::Node, additional) {
            Ok(node) => node,
            Err(error) => {
                if let Some(shape) = shape {
                    let bytes = shape.bytes;
                    drop(shape.cursor);
                    self.release_compact_index_preparation(bytes);
                }
                return Err(error);
            }
        };
        Ok(CompactIndexPair {
            shape_ready: shape.is_none(),
            node_ready: node.is_none(),
            shape,
            node,
        })
    }

    pub(super) fn poll_compact_index_pair(
        &mut self,
        pair: &mut CompactIndexPair,
        budget: &mut usize,
    ) -> Result<bool, ProbeReserveError> {
        if !pair.shape_ready {
            pair.shape_ready = self.poll_compact_index_preparation(
                pair.shape.as_mut().ok_or(ProbeReserveError::Full)?,
                budget,
            )?;
        }
        if pair.shape_ready && !pair.node_ready {
            pair.node_ready = self.poll_compact_index_preparation(
                pair.node.as_mut().ok_or(ProbeReserveError::Full)?,
                budget,
            )?;
        }
        Ok(pair.shape_ready && pair.node_ready)
    }

    pub(super) fn abort_compact_index_pair(&mut self, pair: CompactIndexPair) {
        for item in [pair.shape, pair.node].into_iter().flatten() {
            let bytes = item.bytes;
            drop(item.cursor);
            self.release_compact_index_preparation(bytes);
        }
    }

    pub(super) fn can_publish_compact_index_pair(&self, pair: &CompactIndexPair) -> bool {
        pair.shape_ready
            && pair.node_ready
            && pair.shape.as_ref().is_none_or(|item| {
                self.canonical_caches
                    .shape_intern
                    .can_commit_rehash(&item.cursor)
            })
            && pair
                .node
                .as_ref()
                .is_none_or(|item| self.intern.can_commit_rehash(&item.cursor))
    }

    /// Caller holds exclusive ownership and has validated both indexes.
    pub(super) fn publish_compact_index_pair(&mut self, pair: CompactIndexPair) {
        if let Some(shape) = pair.shape {
            let bytes = shape.bytes;
            self.canonical_caches
                .shape_intern
                .publish_rehash_ready(shape.cursor);
            self.release_compact_index_preparation(bytes);
        }
        if let Some(node) = pair.node {
            let bytes = node.bytes;
            self.intern.publish_rehash_ready(node.cursor);
            self.release_compact_index_preparation(bytes);
        }
    }

    fn commit_compact_index_pair(
        &mut self,
        pair: CompactIndexPair,
    ) -> Result<(), ProbeReserveError> {
        if !pair.shape_ready
            || !pair.node_ready
            || pair.shape.as_ref().is_some_and(|item| {
                !self
                    .canonical_caches
                    .shape_intern
                    .can_commit_rehash(&item.cursor)
            })
            || pair
                .node
                .as_ref()
                .is_some_and(|item| !self.intern.can_commit_rehash(&item.cursor))
        {
            self.abort_compact_index_pair(pair);
            return Err(ProbeReserveError::WorkLimitExceeded);
        }
        // Both indexes are exclusively borrowed by this engine; after both
        // revisions are checked, neither commit mutates the other index.
        if let Some(shape) = pair.shape {
            let bytes = shape.bytes;
            let result = self
                .canonical_caches
                .shape_intern
                .commit_rehash(shape.cursor);
            self.release_compact_index_preparation(bytes);
            if let Err(error) = result {
                if let Some(node) = pair.node {
                    let bytes = node.bytes;
                    drop(node.cursor);
                    self.release_compact_index_preparation(bytes);
                }
                return Err(error);
            }
        }
        if let Some(node) = pair.node {
            let bytes = node.bytes;
            let result = self.intern.commit_rehash(node.cursor);
            self.release_compact_index_preparation(bytes);
            result?;
        }
        Ok(())
    }

    pub(super) fn reserve_compact_index_pair_bounded(
        &mut self,
        additional: usize,
    ) -> Result<(), ProbeReserveError> {
        if self.poll_advance_cancellation() {
            return Err(ProbeReserveError::Full);
        }
        let mut pair = self.begin_compact_index_pair(additional)?;
        loop {
            let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
            match self.poll_compact_index_pair(&mut pair, &mut budget) {
                Ok(false) => {}
                Ok(true) => return self.commit_compact_index_pair(pair),
                Err(error) => {
                    self.abort_compact_index_pair(pair);
                    return Err(error);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::RequiredExt;
    use crate::hashlife::{CanonicalStructKey, HashLifeEngine};
    use crate::probe_table::ProbeKey;

    #[test]
    fn pair_is_charged_until_atomic_commit_and_can_be_aborted() {
        let mut engine = HashLifeEngine::default();
        let shape_key = CanonicalStructKey::leaf(false);
        let node_key = HashLifeEngine::packed_leaf_key(false);
        let shape_before = engine.find_canonical_shape(&shape_key);
        let node_before = engine.find_node_with_fingerprint(&node_key, node_key.fingerprint());
        let old_shape_bytes = engine.canonical_caches.shape_intern.allocated_bytes();
        let old_node_bytes = engine.intern.allocated_bytes();
        let additional = engine
            .canonical_caches
            .shape_intern
            .capacity()
            .max(engine.intern.capacity());
        let shape_bytes = engine
            .canonical_caches
            .shape_intern
            .reservation_bytes(additional)
            .or_invariant("shape forecast");
        let node_bytes = engine
            .intern
            .reservation_bytes(additional)
            .or_invariant("node forecast");
        assert!(shape_bytes > 0 && node_bytes > 0);
        let original = engine.allocated_bytes() as u128;
        engine.allocation_hard_limit = original + shape_bytes + node_bytes;
        let mut pair = engine
            .begin_compact_index_pair(additional)
            .or_invariant("begin pair");
        assert_eq!(
            engine.allocation_transient_reserved,
            shape_bytes + node_bytes
        );
        let mut budget = 1;
        assert!(
            !engine
                .poll_compact_index_pair(&mut pair, &mut budget)
                .or_invariant("poll")
        );
        assert_eq!(budget, 0);
        engine.abort_compact_index_pair(pair);
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(
            engine.canonical_caches.shape_intern.allocated_bytes(),
            old_shape_bytes
        );
        assert_eq!(engine.intern.allocated_bytes(), old_node_bytes);
        assert_eq!(engine.find_canonical_shape(&shape_key), shape_before);
        assert_eq!(
            engine.find_node_with_fingerprint(&node_key, node_key.fingerprint()),
            node_before
        );
        let mut pair = engine
            .begin_compact_index_pair(additional)
            .or_invariant("retry pair");
        loop {
            let mut budget = 4096;
            let ready = engine
                .poll_compact_index_pair(&mut pair, &mut budget)
                .or_invariant("poll");
            assert!(budget <= 4096);
            assert_eq!(
                engine.canonical_caches.shape_intern.allocated_bytes(),
                old_shape_bytes
            );
            assert_eq!(engine.intern.allocated_bytes(), old_node_bytes);
            if ready {
                break;
            }
        }
        engine
            .commit_compact_index_pair(pair)
            .or_invariant("commit");
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(engine.allocation_lifetime.scoped_transient_bytes, 0);
        assert!(engine.allocated_bytes() as u128 <= engine.allocation_hard_limit);
        assert_eq!(engine.find_canonical_shape(&shape_key), shape_before);
        assert_eq!(
            engine.find_node_with_fingerprint(&node_key, node_key.fingerprint()),
            node_before
        );
    }

    #[test]
    fn stale_node_revision_refuses_both_publications() {
        let mut engine = HashLifeEngine::default();
        let key = CanonicalStructKey::leaf(false);
        let expected = engine.find_canonical_shape(&key);
        let old_shape = engine.canonical_caches.shape_intern.allocated_bytes();
        let additional = engine
            .canonical_caches
            .shape_intern
            .capacity()
            .max(engine.intern.capacity());
        let mut pair = engine
            .begin_compact_index_pair(additional)
            .or_invariant("begin");
        loop {
            if engine
                .poll_compact_index_pair(&mut pair, &mut 4096)
                .or_invariant("poll")
            {
                break;
            }
        }
        let node = HashLifeEngine::packed_leaf_key(false);
        engine
            .intern
            .insert_reserved(0, node.fingerprint())
            .or_invariant("intervening mutation");
        assert!(engine.commit_compact_index_pair(pair).is_err());
        assert_eq!(
            engine.canonical_caches.shape_intern.allocated_bytes(),
            old_shape
        );
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(engine.allocation_lifetime.scoped_transient_bytes, 0);
        assert_eq!(engine.find_canonical_shape(&key), expected);
    }

    #[test]
    fn second_reservation_denial_discards_the_first_replacement() {
        let mut engine = HashLifeEngine::default();
        let old_shape = engine.canonical_caches.shape_intern.allocated_bytes();
        let old_node = engine.intern.allocated_bytes();
        let additional = engine
            .canonical_caches
            .shape_intern
            .capacity()
            .max(engine.intern.capacity());
        let shape_bytes = engine
            .canonical_caches
            .shape_intern
            .reservation_bytes(additional)
            .or_invariant("shape forecast");
        let node_bytes = engine
            .intern
            .reservation_bytes(additional)
            .or_invariant("node forecast");
        assert!(shape_bytes > 0 && node_bytes > 0);
        engine.allocation_hard_limit = engine.allocated_bytes() as u128 + shape_bytes;
        assert!(engine.begin_compact_index_pair(additional).is_err());
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(engine.allocation_lifetime.scoped_transient_bytes, 0);
        assert_eq!(
            engine.canonical_caches.shape_intern.allocated_bytes(),
            old_shape
        );
        assert_eq!(engine.intern.allocated_bytes(), old_node);
    }
}
