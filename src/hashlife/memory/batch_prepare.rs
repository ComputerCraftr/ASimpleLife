//! Staged reservation of compact indexes, canonical rows, and arena segments.
use super::index_pair::CompactIndexPair;
use crate::RequiredExt;
use crate::hashlife::arena::{NodeAllocationReceipt, PreparedNodeColumns};
use crate::hashlife::gc::shape_mark::ShapeMarkCursor;
use crate::hashlife::node::join_preflight::JoinWorkspace;
use crate::hashlife::shape_rows::PreparedRows;
use crate::hashlife::{CanonicalShapeMeta, HashLifeEngine};
use crate::probe_table::ProbeReserveError;

pub(in crate::hashlife) struct BatchPreparation {
    indexes: CompactIndexPair,
    rows: Option<PreparedRows<CanonicalShapeMeta>>,
    arena: Option<PreparedNodeColumns>,
    receipt: NodeAllocationReceipt,
    storage_bytes: u128,
    arena_bytes: u128,
    staged_shape: Option<ShapeMarkCursor>,
    staged_join: Option<Vec<JoinWorkspace>>,
    workspace_bytes: u128,
    provision_charged: bool,
    provision_rows_ready: bool,
    provision_arena_ready: bool,
    indexes_ready: bool,
    rows_ready: bool,
    arena_ready: bool,
}

impl BatchPreparation {
    #[cfg(feature = "future-memory-audit")]
    pub(in crate::hashlife) fn audit_preparation_stage(&self) -> usize {
        if !self.indexes_ready {
            3
        } else if !self.rows_ready {
            4
        } else if !self.arena_ready {
            5
        } else {
            6
        }
    }

    /// The caller has charged these private allocations to the active transaction.
    pub(in crate::hashlife) fn attach_workspaces(
        &mut self,
        shape: Option<ShapeMarkCursor>,
        join: Option<Vec<JoinWorkspace>>,
        bytes: u128,
    ) {
        self.staged_shape = shape;
        self.staged_join = join;
        self.workspace_bytes = bytes;
    }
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
            staged_shape,
            staged_join,
            workspace_bytes,
            ..
        } = batch;
        drop(rows);
        drop(arena);
        engine.record_node_allocation_receipt(receipt);
        engine.release_compact_index_preparation(storage_bytes);
        engine.publish_compact_index_pair(indexes);
        if let Some(shape) = staged_shape {
            engine.publish_staged_shape_mark(shape);
        }
        if let Some(join) = staged_join {
            engine.node_columns.join_workspace = join;
        }
        engine.release_compact_index_preparation(workspace_bytes);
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
    pub(in crate::hashlife) fn begin_atomic_node_batch(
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
            .staged_growth_reservation_bytes(metadata_extra)
            .ok_or(ProbeReserveError::CapacityOverflow)?;
        let mut arena_bytes = self
            .node_columns
            .staged_growth_reservation_bytes(arena_additional)
            .ok_or(ProbeReserveError::CapacityOverflow)?;
        let mut bytes = rows_bytes
            .checked_add(arena_bytes)
            .ok_or(ProbeReserveError::CapacityOverflow)?;
        let indexes = {
            #[cfg(feature = "future-memory-audit")]
            let _site = super::enter_allocation_audit_site(3);
            self.begin_compact_index_pair(additional)?
        };
        if bytes != 0 && !self.reserve_transient_bytes(bytes) {
            self.abort_compact_index_pair(indexes);
            return Err(ProbeReserveError::Allocation);
        }
        // Slack is optional: do not evict or reject an otherwise valid exact
        // reservation merely to avoid a future directory replacement.
        let extra = self
            .node_columns
            .optional_directory_slack_bytes(arena_additional)
            .ok_or(ProbeReserveError::CapacityOverflow)?;
        let allow_slack = extra != 0
            && (self.allocated_bytes() as u128)
                .checked_add(self.allocation_transient_reserved)
                .and_then(|used| used.checked_add(extra))
                .is_some_and(|used| used <= self.allocation_hard_limit);
        if allow_slack {
            if !self.reserve_transient_bytes(extra) {
                self.abort_compact_index_pair(indexes);
                self.release_compact_index_preparation(bytes);
                return Err(ProbeReserveError::Allocation);
            }
            bytes = bytes
                .checked_add(extra)
                .ok_or(ProbeReserveError::CapacityOverflow)?;
            arena_bytes = arena_bytes
                .checked_add(extra)
                .ok_or(ProbeReserveError::CapacityOverflow)?;
        }
        self.record_transient_replacement(0, bytes);
        let mut receipt = NodeAllocationReceipt::default();
        let mut rows_extra = 0;
        let rows_result = {
            #[cfg(feature = "future-memory-audit")]
            let _site = super::enter_allocation_audit_site(4);
            PreparedRows::begin_for_batch(
                &self.canonical_caches.shapes,
                metadata_extra,
                &mut rows_extra,
            )
        };
        if rows_extra != 0 {
            self.record_reservation_bound(rows_extra);
        }
        let rows = match rows_result {
            Ok(rows) => rows,
            Err(()) => {
                self.abort_compact_index_pair(indexes);
                self.release_compact_index_preparation(bytes);
                return Err(ProbeReserveError::Allocation);
            }
        };
        let arena_result = {
            #[cfg(feature = "future-memory-audit")]
            let _site = super::enter_allocation_audit_site(5);
            PreparedNodeColumns::begin_with_slack(
                &self.node_columns,
                arena_additional,
                &mut receipt,
                allow_slack,
            )
        };
        let arena = match arena_result {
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
            staged_shape: None,
            staged_join: None,
            workspace_bytes: 0,
            provision_charged: false,
            provision_rows_ready: false,
            provision_arena_ready: false,
            indexes_ready: false,
        }))
    }

    pub(in crate::hashlife) fn abort_atomic_node_batch(&mut self, batch: BatchPreparation) {
        let BatchPreparation {
            indexes,
            rows,
            arena,
            receipt,
            storage_bytes,
            staged_shape,
            staged_join,
            workspace_bytes,
            ..
        } = batch;
        drop(rows);
        drop(arena);
        if let Some(shape) = staged_shape {
            self.discard_shape_mark_cursor(shape);
        }
        drop(staged_join);
        self.release_compact_index_preparation(workspace_bytes);
        self.record_node_allocation_receipt(receipt);
        self.abort_compact_index_pair(indexes);
        self.release_compact_index_preparation(storage_bytes);
    }

    /// Reserve empty pages and columns during separately measured acquisition.
    /// Initialization, index rebuilding and publication remain pending.
    pub(in crate::hashlife) fn poll_batch_provision(
        &mut self,
        batch: &mut BatchPreparation,
        budget: &mut usize,
    ) -> Result<bool, ProbeReserveError> {
        if self.poll_advance_cancellation() {
            return Err(ProbeReserveError::Full);
        }
        if !batch.provision_charged {
            if *budget == 0 {
                return Ok(false);
            }
            *budget -= 1;
            let bytes = batch
                .arena
                .as_ref()
                .map_or(Some(0), PreparedNodeColumns::provision_pool_bytes)
                .ok_or(ProbeReserveError::CapacityOverflow)?;
            if bytes != 0 && !self.reserve_transient_bytes(bytes) {
                return Err(ProbeReserveError::Allocation);
            }
            self.record_transient_replacement(0, bytes);
            batch.storage_bytes = batch
                .storage_bytes
                .checked_add(bytes)
                .ok_or(ProbeReserveError::CapacityOverflow)?;
            batch.arena_bytes = batch
                .arena_bytes
                .checked_add(bytes)
                .ok_or(ProbeReserveError::CapacityOverflow)?;
            batch.provision_charged = true;
            return Ok(false);
        }
        if !batch.provision_rows_ready {
            #[cfg(feature = "future-memory-audit")]
            let _site = super::enter_allocation_audit_site(6);
            let (result, extra) = match &mut batch.rows {
                Some(rows) => {
                    let result = rows.poll_provision(&self.canonical_caches.shapes, budget);
                    (result, rows.unexpected_extra_bytes())
                }
                None => (Ok(true), 0),
            };
            if extra != 0 {
                self.record_reservation_bound(extra);
            }
            batch.provision_rows_ready = result.map_err(|()| ProbeReserveError::Allocation)?;
            return Ok(false);
        }
        if !batch.provision_arena_ready {
            #[cfg(feature = "future-memory-audit")]
            let _site = super::enter_allocation_audit_site(7);
            let result = match &mut batch.arena {
                Some(arena) => arena.poll_provision(budget, &mut batch.receipt),
                None => Ok(true),
            };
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
            batch.provision_arena_ready = result.map_err(|()| ProbeReserveError::Allocation)?;
            return Ok(false);
        }
        Ok(true)
    }

    pub(in crate::hashlife) fn poll_atomic_node_batch(
        &mut self,
        batch: &mut BatchPreparation,
        budget: &mut usize,
    ) -> Result<bool, ProbeReserveError> {
        if self.poll_advance_cancellation() {
            return Err(ProbeReserveError::Full);
        }
        if !batch.indexes_ready {
            batch.indexes_ready = self.poll_compact_index_pair(&mut batch.indexes, budget)?;
            return Ok(false);
        }
        if !batch.rows_ready {
            #[cfg(feature = "future-memory-audit")]
            let _site = super::enter_allocation_audit_site(6);
            let rows = batch.rows.as_mut().ok_or(ProbeReserveError::Full)?;
            let result = rows.poll(&self.canonical_caches.shapes, budget);
            let extra = rows.unexpected_extra_bytes();
            if extra != 0 {
                self.record_reservation_bound(extra);
            }
            batch.rows_ready = result.map_err(|()| ProbeReserveError::Allocation)?;
            return Ok(false);
        }
        if !batch.arena_ready {
            #[cfg(feature = "future-memory-audit")]
            let _site = super::enter_allocation_audit_site(7);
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
            return Ok(false);
        }
        Ok(true)
    }

    pub(in crate::hashlife) fn validate_atomic_node_batch(
        &mut self,
        batch: &BatchPreparation,
        budget: &mut usize,
    ) -> bool {
        let valid = !self.poll_advance_cancellation()
            && batch.indexes_ready
            && batch.rows_ready
            && batch.arena_ready
            && self.can_publish_compact_index_pair(&batch.indexes)
            && batch
                .staged_shape
                .as_ref()
                .is_none_or(|shape| self.staged_shape_mark_is_current(shape))
            && (batch.staged_join.is_none() || self.node_columns.join_workspace.capacity() == 0)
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

    /// Publish the complete validated batch under one exclusive borrow.
    pub(in crate::hashlife) fn publish_atomic_node_batch(
        &mut self,
        batch: &mut Option<BatchPreparation>,
        budget: &mut usize,
    ) -> bool {
        if !batch
            .as_ref()
            .is_some_and(|batch| self.validate_atomic_node_batch(batch, budget))
        {
            return false;
        }
        ReadyBatch {
            engine: self,
            batch: batch.take(),
        }
        .publish();
        true
    }

    /// Use the same exact mandatory forecasts as ordinary node growth.
    pub(in crate::hashlife) fn begin_step_node_batch(
        &mut self,
        additional: usize,
    ) -> Result<Option<BatchPreparation>, ProbeReserveError> {
        if self
            .node_columns
            .len()
            .checked_add(additional)
            .is_none_or(|required| required > self.id_capacity.node_count)
        {
            return Err(ProbeReserveError::CapacityOverflow);
        }
        let shape = self
            .mandatory_shape_batch_reservation(additional)
            .ok_or(ProbeReserveError::CapacityOverflow)?;
        let intern = self.intern.reservation_bytes(additional)?;
        let arena = self.node_columns.growth_reservation_bytes_for(additional);
        let candidate = shape
            .bytes
            .checked_add(intern)
            .and_then(|v| v.checked_add(arena))
            .ok_or(ProbeReserveError::CapacityOverflow)?;
        if !self.ensure_mandatory_reservation(candidate) {
            return Err(ProbeReserveError::Allocation);
        }
        self.record_reservation_bound(candidate);
        self.begin_atomic_node_batch(additional, additional, shape.metadata_extra)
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
