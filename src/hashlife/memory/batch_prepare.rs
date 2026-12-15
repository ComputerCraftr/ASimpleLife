//! Staged reservation of compact indexes, canonical rows, and arena segments.
use super::index_pair::CompactIndexPair;
use crate::RequiredExt;
use crate::hashlife::arena::{NodeAllocationReceipt, PreparedNodeColumns};
use crate::hashlife::shape_rows::PreparedRows;
use crate::hashlife::{CanonicalShapeMeta, HashLifeEngine};
use crate::probe_table::ProbeReserveError;

struct BatchPreparation {
    indexes: CompactIndexPair,
    rows: Option<PreparedRows<CanonicalShapeMeta>>,
    arena: Option<PreparedNodeColumns>,
    receipt: NodeAllocationReceipt,
    storage_bytes: u128,
    arena_bytes: u128,
    indexes_ready: bool,
    rows_ready: bool,
    arena_ready: bool,
}

/// The exclusive engine borrow prevents any mutation between validation and
/// publication. `publish` performs no allocation or cancellation check.
struct ReadyBatch<'a> {
    engine: &'a mut HashLifeEngine,
    batch: Option<BatchPreparation>,
}

impl ReadyBatch<'_> {
    fn publish(mut self) {
        let engine = &mut *self.engine;
        let mut batch = self.batch.take().or_invariant("ready batch exists");
        if let Some(rows) = &mut batch.rows {
            rows.publish_ready(&mut engine.canonical_caches.shapes);
        }
        if let Some(arena) = &mut batch.arena {
            arena.publish_ready(&mut engine.node_columns);
        }
        let BatchPreparation {
            indexes,
            rows,
            arena,
            receipt,
            storage_bytes,
            ..
        } = batch;
        drop(rows);
        drop(arena);
        engine.record_node_allocation_receipt(receipt);
        engine.release_compact_index_preparation(storage_bytes);
        engine.publish_compact_index_pair(indexes);
    }
}

impl Drop for ReadyBatch<'_> {
    fn drop(&mut self) {
        if let Some(batch) = self.batch.take() {
            self.engine.abort_atomic_node_batch(batch);
        }
    }
}

impl HashLifeEngine {
    /// Return None if this layout is outside the bounded staging contract.
    fn begin_atomic_node_batch(
        &mut self,
        additional: usize,
        arena_additional: usize,
        metadata_extra: usize,
    ) -> Result<Option<BatchPreparation>, ProbeReserveError> {
        if !PreparedRows::supported(&self.canonical_caches.shapes, metadata_extra)
            || !PreparedNodeColumns::supported(&self.node_columns, arena_additional)
        {
            return Ok(None);
        }
        let rows_bytes = self
            .canonical_caches
            .shapes
            .growth_reservation_bytes(metadata_extra)
            .ok_or(ProbeReserveError::CapacityOverflow)?;
        let arena_bytes = self
            .node_columns
            .growth_reservation_bytes_for(arena_additional);
        let bytes = rows_bytes
            .checked_add(arena_bytes)
            .ok_or(ProbeReserveError::CapacityOverflow)?;
        let indexes = self.begin_compact_index_pair(additional)?;
        if bytes != 0 && !self.reserve_transient_bytes(bytes) {
            self.abort_compact_index_pair(indexes);
            return Err(ProbeReserveError::Allocation);
        }
        self.record_transient_replacement(0, bytes);
        let mut receipt = NodeAllocationReceipt::default();
        let rows = match PreparedRows::begin(&self.canonical_caches.shapes, metadata_extra) {
            Ok(rows) => rows,
            Err(()) => {
                self.abort_compact_index_pair(indexes);
                self.release_compact_index_preparation(bytes);
                return Err(ProbeReserveError::Allocation);
            }
        };
        let arena =
            match PreparedNodeColumns::begin(&self.node_columns, arena_additional, &mut receipt) {
                Ok(arena) => arena,
                Err(()) => {
                    drop(rows);
                    self.record_node_allocation_receipt(receipt);
                    self.abort_compact_index_pair(indexes);
                    self.release_compact_index_preparation(bytes);
                    return Err(ProbeReserveError::Allocation);
                }
            };
        Ok(Some(BatchPreparation {
            indexes,
            rows_ready: rows.is_none(),
            arena_ready: arena.is_none(),
            rows,
            arena,
            receipt,
            storage_bytes: bytes,
            arena_bytes,
            indexes_ready: false,
        }))
    }

    fn abort_atomic_node_batch(&mut self, batch: BatchPreparation) {
        let BatchPreparation {
            indexes,
            rows,
            arena,
            receipt,
            storage_bytes,
            ..
        } = batch;
        drop(rows);
        drop(arena);
        self.record_node_allocation_receipt(receipt);
        self.abort_compact_index_pair(indexes);
        self.release_compact_index_preparation(storage_bytes);
    }

    fn poll_atomic_node_batch(
        &mut self,
        batch: &mut BatchPreparation,
        budget: &mut usize,
    ) -> Result<bool, ProbeReserveError> {
        if self.poll_advance_cancellation() {
            return Err(ProbeReserveError::Full);
        }
        if !batch.indexes_ready {
            batch.indexes_ready = self.poll_compact_index_pair(&mut batch.indexes, budget)?;
        }
        if batch.indexes_ready && !batch.rows_ready {
            batch.rows_ready = batch
                .rows
                .as_mut()
                .ok_or(ProbeReserveError::Full)?
                .poll(&self.canonical_caches.shapes, budget)
                .map_err(|()| ProbeReserveError::Allocation)?;
        }
        if batch.indexes_ready && batch.rows_ready && !batch.arena_ready {
            let result = batch.arena.as_mut().ok_or(ProbeReserveError::Full)?.poll(
                &mut self.node_columns,
                budget,
                &mut batch.receipt,
            );
            let other = self
                .allocation_transient_reserved
                .saturating_sub(batch.arena_bytes);
            let peak = (self.allocated_bytes() as u128)
                .saturating_add(other)
                .saturating_add(batch.receipt.peak_extra_bytes);
            self.allocation_lifetime.replacement_bound_peak_bytes = self
                .allocation_lifetime
                .replacement_bound_peak_bytes
                .max(peak);
            if peak > self.allocation_hard_limit {
                self.reject_allocation(batch.receipt.peak_extra_bytes);
                return Err(ProbeReserveError::Allocation);
            }
            batch.arena_ready = result.map_err(|()| ProbeReserveError::Allocation)?;
        }
        Ok(batch.indexes_ready && batch.rows_ready && batch.arena_ready)
    }

    fn validate_atomic_node_batch(&mut self, batch: &BatchPreparation, budget: &mut usize) -> bool {
        let valid = !self.poll_advance_cancellation()
            && batch.indexes_ready
            && batch.rows_ready
            && batch.arena_ready
            && self.can_publish_compact_index_pair(&batch.indexes)
            && batch
                .rows
                .as_ref()
                .is_none_or(|rows| rows.can_publish(&self.canonical_caches.shapes))
            && batch
                .arena
                .as_ref()
                .is_none_or(|arena| arena.can_publish(&self.node_columns));
        let cost = 16_usize
            .saturating_add(batch.rows.as_ref().map_or(0, PreparedRows::publish_cost))
            .saturating_add(
                batch
                    .arena
                    .as_ref()
                    .map_or(0, PreparedNodeColumns::publish_cost),
            );
        if !valid || cost > *budget {
            return false;
        }
        *budget -= cost;
        true
    }

    pub(super) fn try_atomic_node_batch(
        &mut self,
        additional: usize,
        arena_additional: usize,
        metadata_extra: usize,
    ) -> Option<bool> {
        let mut batch =
            match self.begin_atomic_node_batch(additional, arena_additional, metadata_extra) {
                Ok(Some(batch)) => batch,
                Ok(None) => return None,
                Err(_) => return Some(false),
            };
        loop {
            let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
            match self.poll_atomic_node_batch(&mut batch, &mut budget) {
                Ok(false) => {}
                Err(_) => {
                    self.abort_atomic_node_batch(batch);
                    return Some(false);
                }
                Ok(true) => break,
            }
        }
        let mut budget = crate::hashlife::gc::GC_SLICE_UNITS;
        if !self.validate_atomic_node_batch(&batch, &mut budget) {
            self.abort_atomic_node_batch(batch);
            return if self.poll_advance_cancellation() {
                Some(false)
            } else {
                None
            };
        }
        ReadyBatch {
            engine: self,
            batch: Some(batch),
        }
        .publish();
        Some(true)
    }
}

#[cfg(test)]
mod tests {
    use crate::RequiredExt;
    use crate::hashlife::{CanonicalStructKey, HashLifeEngine};
    use crate::probe_table::ProbeKey;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    fn ready(engine: &mut HashLifeEngine) -> super::BatchPreparation {
        let mut batch = engine
            .begin_atomic_node_batch(4096, 4096, 4096)
            .or_invariant("begin")
            .or_invariant("supported");
        loop {
            let mut budget = 4096;
            if engine
                .poll_atomic_node_batch(&mut batch, &mut budget)
                .or_invariant("poll")
            {
                break;
            }
            assert!(budget <= 4096);
        }
        batch
    }

    #[test]
    fn ready_batch_drop_rolls_back_all_private_storage() {
        let mut engine = HashLifeEngine::default();
        let old = engine.allocated_bytes();
        let key = CanonicalStructKey::leaf(false);
        let expected = engine.find_canonical_shape(&key);
        let batch = ready(&mut engine);
        assert!(engine.allocation_transient_reserved > 0);
        assert_eq!(engine.allocated_bytes(), old);
        assert!(engine.validate_atomic_node_batch(&batch, &mut 4096));
        let state = super::ReadyBatch {
            engine: &mut engine,
            batch: Some(batch),
        };
        drop(state);
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(engine.allocated_bytes(), old);
        assert_eq!(engine.find_canonical_shape(&key), expected);
    }

    #[test]
    fn prepared_batch_publishes_all_at_unchanged_cap() {
        let mut engine = HashLifeEngine::default();
        let key = CanonicalStructKey::leaf(false);
        let expected = engine.find_canonical_shape(&key);
        let node = HashLifeEngine::packed_leaf_key(false);
        let expected_node = engine.find_node_with_fingerprint(&node, node.fingerprint());
        let batch = ready(&mut engine);
        let cap = engine.allocated_bytes() as u128 + engine.allocation_transient_reserved;
        engine.allocation_hard_limit = cap;
        assert!(engine.validate_atomic_node_batch(&batch, &mut 4096));
        let state = super::ReadyBatch {
            engine: &mut engine,
            batch: Some(batch),
        };
        state.publish();
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(engine.allocation_lifetime.scoped_transient_bytes, 0);
        assert!(engine.allocated_bytes() as u128 <= cap);
        assert_eq!(engine.find_canonical_shape(&key), expected);
        assert_eq!(
            engine.find_node_with_fingerprint(&node, node.fingerprint()),
            expected_node
        );
    }

    #[test]
    fn cancellation_before_publication_drops_every_staged_owner() {
        let mut engine = HashLifeEngine::default();
        let old = engine.allocated_bytes();
        let pause = Arc::new(AtomicBool::new(false));
        engine.advance_cancellation = Some([Arc::clone(&pause), Arc::new(AtomicBool::new(false))]);
        let batch = ready(&mut engine);
        pause.store(true, Ordering::Relaxed);
        assert!(!engine.validate_atomic_node_batch(&batch, &mut 4096));
        engine.abort_atomic_node_batch(batch);
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(engine.allocated_bytes(), old);
    }

    #[test]
    fn cancellation_after_ready_completes_capacity_publication_without_changing_roots() {
        let mut engine = HashLifeEngine::default();
        let key = CanonicalStructKey::leaf(false);
        let expected = engine.find_canonical_shape(&key);
        let pause = Arc::new(AtomicBool::new(false));
        engine.advance_cancellation = Some([Arc::clone(&pause), Arc::new(AtomicBool::new(false))]);
        let batch = ready(&mut engine);
        assert!(engine.validate_atomic_node_batch(&batch, &mut 4096));
        let state = super::ReadyBatch {
            engine: &mut engine,
            batch: Some(batch),
        };
        pause.store(true, Ordering::Relaxed);
        state.publish();
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(engine.find_canonical_shape(&key), expected);
        assert!(engine.poll_advance_cancellation());
    }

    #[test]
    fn denied_second_index_discards_all_staging() {
        let mut engine = HashLifeEngine::default();
        let old = engine.allocated_bytes();
        let shape_bytes = engine
            .canonical_caches
            .shape_intern
            .reservation_bytes(4096)
            .or_invariant("shape forecast");
        let node_bytes = engine
            .intern
            .reservation_bytes(4096)
            .or_invariant("node forecast");
        assert!(shape_bytes > 0 && node_bytes > 0);
        engine.allocation_hard_limit = old as u128 + shape_bytes;
        assert!(engine.begin_atomic_node_batch(4096, 4096, 4096).is_err());
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(engine.allocation_lifetime.scoped_transient_bytes, 0);
        assert_eq!(engine.allocated_bytes(), old);
    }

    #[test]
    fn stale_index_rejects_the_entire_batch_before_publication() {
        let mut engine = HashLifeEngine::default();
        let old_shape = engine.canonical_caches.shape_intern.allocated_bytes();
        let old_rows = engine.canonical_shape_rows_allocated_bytes();
        let old_arena = engine.node_columns.allocated_bytes();
        let batch = ready(&mut engine);
        let node = HashLifeEngine::packed_leaf_key(false);
        engine
            .intern
            .insert_reserved(0, node.fingerprint())
            .or_invariant("intervening mutation");
        assert!(!engine.validate_atomic_node_batch(&batch, &mut 4096));
        engine.abort_atomic_node_batch(batch);
        assert_eq!(engine.allocation_transient_reserved, 0);
        assert_eq!(
            engine.canonical_caches.shape_intern.allocated_bytes(),
            old_shape
        );
        assert_eq!(engine.canonical_shape_rows_allocated_bytes(), old_rows);
        assert_eq!(engine.node_columns.allocated_bytes(), old_arena);
    }
}
