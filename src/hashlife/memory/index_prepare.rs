//! Cap-accounted staging for compact canonical and physical indexes.
use crate::RequiredExt;
use crate::hashlife::{HashLifeEngine, NodeId};
use crate::probe_table::{ProbeKey, ProbeReserveError, ShapeHandleRehash};
use std::sync::atomic::Ordering;

#[derive(Clone, Copy)]
pub(in crate::hashlife) enum CompactIndexKind {
    Shape,
    Node,
}

pub(super) struct CompactIndexPreparation {
    pub(super) kind: CompactIndexKind,
    pub(super) cursor: ShapeHandleRehash,
    pub(super) bytes: u128,
}

impl HashLifeEngine {
    /// The caller owns this preparation exclusively: no transaction may reset
    /// its transient charge while the replacement is alive.
    pub(super) fn begin_compact_index_preparation(
        &mut self,
        kind: CompactIndexKind,
        additional: usize,
    ) -> Result<Option<CompactIndexPreparation>, ProbeReserveError> {
        let bytes = match kind {
            CompactIndexKind::Shape => self
                .canonical_caches
                .shape_intern
                .reservation_bytes(additional)?,
            CompactIndexKind::Node => self.intern.reservation_bytes(additional)?,
        };
        if bytes == 0 {
            return Ok(None);
        }
        if !self.reserve_transient_bytes(bytes) {
            return Err(ProbeReserveError::Allocation);
        }
        self.record_transient_replacement(0, bytes);
        let cursor = match kind {
            CompactIndexKind::Shape => self.canonical_caches.shape_intern.begin_rehash(additional),
            CompactIndexKind::Node => self.intern.begin_rehash(additional),
        };
        match cursor {
            Ok(Some(cursor)) => Ok(Some(CompactIndexPreparation {
                kind,
                cursor,
                bytes,
            })),
            Ok(None) => {
                self.release_compact_index_preparation(bytes);
                Err(ProbeReserveError::WorkLimitExceeded)
            }
            Err(error) => {
                self.release_compact_index_preparation(bytes);
                Err(error)
            }
        }
    }

    pub(in crate::hashlife) fn release_compact_index_preparation(&mut self, bytes: u128) {
        self.allocation_transient_reserved = self
            .allocation_transient_reserved
            .checked_sub(bytes)
            .or_invariant("compact index preparation charge");
        self.allocation_lifetime.scoped_transient_bytes = self
            .allocation_lifetime
            .scoped_transient_bytes
            .saturating_sub(bytes);
        self.sample_allocation_lifetime();
    }

    pub(super) fn poll_compact_index_preparation(
        &mut self,
        preparation: &mut CompactIndexPreparation,
        budget: &mut usize,
    ) -> Result<bool, ProbeReserveError> {
        if self.poll_advance_cancellation() {
            return Err(ProbeReserveError::Full);
        }
        let cancellation = &self.advance_cancellation;
        let mut seen = 0_usize;
        let mut interrupted = false;
        let mut cancelled = || {
            let stop = seen.is_multiple_of(64)
                && cancellation
                    .as_ref()
                    .is_some_and(|tokens| tokens.iter().any(|token| token.load(Ordering::Relaxed)));
            seen += 1;
            interrupted |= stop;
            stop
        };
        let result = match preparation.kind {
            CompactIndexKind::Shape => {
                let shapes = &self.canonical_caches.shapes;
                self.canonical_caches.shape_intern.poll_rehash(
                    &mut preparation.cursor,
                    budget,
                    &mut |raw| {
                        if cancelled() {
                            return None;
                        }
                        shapes.get(raw as usize).map(|meta| meta.key.fingerprint())
                    },
                )
            }
            CompactIndexKind::Node => {
                let columns = &self.node_columns;
                self.intern
                    .poll_rehash(&mut preparation.cursor, budget, &mut |raw| {
                        if cancelled() {
                            return None;
                        }
                        let node = NodeId::try_from(raw as usize).ok()?;
                        (node.index() < columns.len()).then(|| columns.fingerprint(node))
                    })
            }
        };
        if interrupted {
            self.poll_advance_cancellation();
        }
        result
    }

    /// Synchronous adapter; a scheduler owner must retain the preparation and
    /// charge between calls rather than drain this loop.
    pub(in crate::hashlife) fn reserve_compact_index_bounded(
        &mut self,
        kind: CompactIndexKind,
        additional: usize,
    ) -> Result<(), ProbeReserveError> {
        if self.poll_advance_cancellation() {
            return Err(ProbeReserveError::Full);
        }
        let Some(mut preparation) = self.begin_compact_index_preparation(kind, additional)? else {
            return Ok(());
        };
        let result = loop {
            let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
            match self.poll_compact_index_preparation(&mut preparation, &mut budget) {
                Ok(false) => {}
                Ok(true) => {
                    break match kind {
                        CompactIndexKind::Shape => self
                            .canonical_caches
                            .shape_intern
                            .commit_rehash(preparation.cursor),
                        CompactIndexKind::Node => self.intern.commit_rehash(preparation.cursor),
                    };
                }
                Err(error) => {
                    drop(preparation.cursor);
                    break Err(error);
                }
            }
        };
        self.release_compact_index_preparation(preparation.bytes);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::CompactIndexKind;
    use crate::RequiredExt;
    use crate::hashlife::{CanonicalStructKey, HashLifeEngine};
    use crate::probe_table::ProbeKey;

    #[test]
    fn successful_reservation_commits_and_clears_the_charge_at_the_same_cap() {
        let mut engine = HashLifeEngine::default();
        let key = CanonicalStructKey::leaf(false);
        let expected = engine.find_canonical_shape(&key);
        let old_bytes = engine.canonical_caches.shape_intern.allocated_bytes();
        let additional = engine.canonical_caches.shape_intern.capacity();
        let replacement = engine
            .canonical_caches
            .shape_intern
            .reservation_bytes(additional)
            .or_invariant("replacement size");
        assert!(replacement > 0);
        let cap = engine.allocated_bytes() as u128 + replacement;
        engine.allocation_hard_limit = cap;
        engine
            .reserve_shape_index(additional)
            .or_invariant("reserve at cap");
        assert!(engine.canonical_caches.shape_intern.allocated_bytes() > old_bytes);
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(engine.allocation_lifetime.scoped_transient_bytes, 0);
        assert!(engine.allocated_bytes() as u128 <= cap);
        assert_eq!(engine.find_canonical_shape(&key), expected);
    }

    #[test]
    fn physical_index_reservation_preserves_lookup_and_clears_charge() {
        let mut engine = HashLifeEngine::default();
        let key = HashLifeEngine::packed_leaf_key(false);
        let expected = engine.find_node_with_fingerprint(&key, key.fingerprint());
        let old_bytes = engine.intern.allocated_bytes();
        let additional = engine.intern.capacity();
        let replacement = engine
            .intern
            .reservation_bytes(additional)
            .or_invariant("replacement size");
        assert!(replacement > 0);
        let cap = engine.allocated_bytes() as u128 + replacement;
        engine.allocation_hard_limit = cap;
        engine
            .reserve_node_index(additional)
            .or_invariant("reserve at cap");
        assert!(engine.intern.allocated_bytes() > old_bytes);
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(engine.allocation_lifetime.scoped_transient_bytes, 0);
        assert!(engine.allocated_bytes() as u128 <= cap);
        assert_eq!(
            engine.find_node_with_fingerprint(&key, key.fingerprint()),
            expected
        );
    }

    #[test]
    fn charge_and_abort_preserve_the_published_shape_index() {
        let mut engine = HashLifeEngine::default();
        let key = CanonicalStructKey::leaf(false);
        let expected = engine.find_canonical_shape(&key);
        let old_bytes = engine.canonical_caches.shape_intern.allocated_bytes();
        let additional = engine.canonical_caches.shape_intern.capacity();
        let before = engine.allocated_bytes() as u128;
        let mut state = engine
            .begin_compact_index_preparation(CompactIndexKind::Shape, additional)
            .or_invariant("reservation")
            .or_invariant("growth");
        assert!(state.bytes > 0);
        assert_eq!(engine.allocation_transient_reserved, state.bytes);
        assert!(before + state.bytes <= engine.allocation_hard_limit);
        let mut budget = 1;
        assert!(
            !engine
                .poll_compact_index_preparation(&mut state, &mut budget)
                .or_invariant("poll")
        );
        assert_eq!(budget, 0);
        assert_eq!(
            engine.canonical_caches.shape_intern.allocated_bytes(),
            old_bytes
        );
        let bytes = state.bytes;
        drop(state.cursor);
        engine.release_compact_index_preparation(bytes);
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(engine.find_canonical_shape(&key), expected);
        engine.allocation_hard_limit = engine.allocated_bytes() as u128;
        assert!(
            engine
                .begin_compact_index_preparation(CompactIndexKind::Shape, additional)
                .is_err()
        );
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(
            engine.canonical_caches.shape_intern.allocated_bytes(),
            old_bytes
        );
        assert_eq!(engine.find_canonical_shape(&key), expected);
    }
}
