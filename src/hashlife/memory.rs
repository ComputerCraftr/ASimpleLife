use std::mem::size_of;

use super::{CanonicalNodeRef, HashLifeEngine, NodeId, PackedTransformId};
use crate::probe_table::{ProbeKey, ProbeMode, ProbeTable};

mod lifetime;
pub(crate) use lifetime::EngineAllocationLifetime;
#[cfg(feature = "future-memory-audit")]
pub(crate) use lifetime::EngineOwnedAttribution;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EngineAllocationFailure {
    Cancelled,
    Allocation { requested_bytes: u128 },
    NodeIdExhausted,
    CanonicalReferenceExhausted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EngineIdCapacity {
    pub(super) node_count: usize,
    pub(super) canonical_count: usize,
}

impl EngineIdCapacity {
    pub(super) const FULL: Self = Self {
        // The maximum value remains reserved as the arena remap sentinel.
        node_count: NodeId::MAX_COUNT,
        canonical_count: CanonicalNodeRef::MAX_COUNT,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MandatoryShapeBatchReservation {
    metadata_extra: usize,
    bytes: u128,
}

impl HashLifeEngine {
    pub(super) fn poll_advance_cancellation(&mut self) -> bool {
        if self.advance_cancellation.as_ref().is_some_and(|tokens| {
            tokens
                .iter()
                .any(|token| token.load(std::sync::atomic::Ordering::Relaxed))
        }) {
            self.allocation_failure = Some(EngineAllocationFailure::Cancelled);
        }
        self.allocation_failed()
    }
    pub(super) fn with_transient_allocation_scope<T>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let enclosing_reserved = self.allocation_transient_reserved;
        let enclosing_transient = self.allocation_lifetime.scoped_transient_bytes;
        let result = operation(self);
        self.allocation_transient_reserved = enclosing_reserved;
        self.allocation_lifetime.scoped_transient_bytes = enclosing_transient;
        self.sample_allocation_lifetime();
        result
    }

    pub(super) fn begin_allocation_transaction(&mut self, hard_limit: u128) {
        #[cfg(feature = "resumable-gc")]
        self.invalidate_incremental_mark_authority();
        debug_assert!(
            !self.allocation_transaction_active,
            "HashLife allocation transactions must not overlap"
        );
        self.allocation_hard_limit = hard_limit;
        self.allocation_transient_reserved = 0;
        self.allocation_lifetime.scoped_transient_bytes = 0;
        self.sample_allocation_lifetime();
        self.allocation_failure = None;
        self.allocation_transaction_active = true;
    }

    pub(super) fn take_allocation_failure(&mut self) -> Option<EngineAllocationFailure> {
        self.allocation_transaction_active = false;
        self.allocation_transient_reserved = 0;
        self.allocation_lifetime.scoped_transient_bytes = 0;
        self.sample_allocation_lifetime();
        self.allocation_failure.take()
    }

    pub(super) fn at_gc_safepoint(&self) -> bool {
        !self.scheduler_active && !self.allocation_transaction_active
    }

    pub(super) fn allocation_failed(&self) -> bool {
        self.allocation_failure.is_some()
    }

    /// Reserve retained empty-root storage before any push can grow the Vec.
    pub(super) fn reserve_empty_level_slot(&mut self) -> bool {
        if self.allocation_failed() {
            return false;
        }
        let len = self.empty_by_level.len();
        let old_capacity = self.empty_by_level.capacity();
        if len < old_capacity {
            return true;
        }
        let Some(required) = len.checked_add(1) else {
            return self.reject_allocation(u128::MAX);
        };
        let target = required.max(old_capacity.saturating_mul(2)).max(4);
        let Some(candidate) = validated_vec_capacity_bytes::<NodeId>(target) else {
            return self.reject_allocation(u128::MAX);
        };
        let before = wide_allocated_bytes(self.allocated_bytes());
        if before
            .checked_add(self.allocation_transient_reserved)
            .and_then(|used| used.checked_add(candidate))
            .is_none_or(|projected| projected > self.allocation_hard_limit)
        {
            return self.reject_allocation(candidate);
        }
        self.record_reservation_bound(candidate);
        self.record_known_allocator_attempt(candidate);
        let result = self.empty_by_level.try_reserve_exact(target - len);
        let old = (old_capacity as u128) * size_of::<NodeId>() as u128;
        let new = (self.empty_by_level.capacity() as u128) * size_of::<NodeId>() as u128;
        self.record_retained_replacement(before, old, new);
        if result.is_err() {
            return self.reject_allocation(candidate);
        }
        true
    }

    pub(super) fn reserve_transient_bytes(&mut self, bytes: u128) -> bool {
        if self.allocation_failed() {
            return false;
        }
        let retained = wide_allocated_bytes(self.allocated_bytes());
        let Some(projected) = retained
            .checked_add(self.allocation_transient_reserved)
            .and_then(|used| used.checked_add(bytes))
        else {
            return self.reject_allocation(u128::MAX);
        };
        if projected > self.allocation_hard_limit {
            return self.reject_allocation(bytes);
        }
        self.record_reservation_bound(bytes);
        self.allocation_transient_reserved += bytes;
        true
    }

    pub(super) fn reserve_optional_transient_bytes(&mut self, bytes: u128) -> bool {
        if self.allocation_failed() {
            return false;
        }
        let retained = wide_allocated_bytes(self.allocated_bytes());
        let Some(projected) = retained
            .checked_add(self.allocation_transient_reserved)
            .and_then(|used| used.checked_add(bytes))
        else {
            return false;
        };
        if projected > self.allocation_hard_limit {
            return false;
        }
        self.record_reservation_bound(bytes);
        self.allocation_transient_reserved += bytes;
        true
    }

    pub(super) fn try_transient_vec<T>(&mut self, capacity: usize) -> Option<Vec<T>> {
        let Some(bytes) = (capacity as u128).checked_mul(size_of::<T>() as u128) else {
            self.reject_allocation(u128::MAX);
            return None;
        };
        if !self.reserve_transient_bytes(bytes) {
            return None;
        }
        let mut values = Vec::new();
        if let Some(requested) = validated_vec_capacity_bytes::<T>(capacity) {
            self.record_known_allocator_attempt(requested);
        }
        let result = values.try_reserve_exact(capacity);
        if result.is_err() {
            self.allocation_transient_reserved -= bytes;
            self.reject_allocation(bytes);
            return None;
        }
        self.record_transient_replacement(
            0,
            (values.capacity() as u128).saturating_mul(size_of::<T>() as u128),
        );
        Some(values)
    }

    fn try_reserve_transient_vec<T>(&mut self, values: &mut Vec<T>, additional: usize) -> bool {
        let Some(required) = values.len().checked_add(additional) else {
            return self.reject_allocation(u128::MAX);
        };
        if required <= values.capacity() {
            return true;
        }
        let target = required.max(values.capacity().saturating_mul(2)).max(8);
        let old_bytes = (values.capacity() as u128).saturating_mul(size_of::<T>() as u128);
        let Some(bytes) = (target as u128).checked_mul(size_of::<T>() as u128) else {
            return self.reject_allocation(u128::MAX);
        };
        if !self.reserve_transient_bytes(bytes) {
            return false;
        }
        if let Some(requested) = validated_vec_capacity_bytes::<T>(target) {
            self.record_known_allocator_attempt(requested);
        }
        let result = values.try_reserve_exact(target - values.len());
        if result.is_err() {
            self.allocation_transient_reserved -= bytes;
            return self.reject_allocation(bytes);
        }
        // A reserve may extend in place or reallocate; without allocator-level
        // hooks neither the attempt count nor copied words are observable here.
        self.allocation_transient_reserved -= old_bytes;
        let actual_bytes = (values.capacity() as u128).saturating_mul(size_of::<T>() as u128);
        self.record_transient_replacement(old_bytes, actual_bytes);
        true
    }

    pub(super) fn try_push_transient<T>(&mut self, values: &mut Vec<T>, value: T) -> bool {
        if self.allocation_failed() {
            return false;
        }
        if !self.try_reserve_transient_vec(values, 1) {
            return false;
        }
        values.push(value);
        true
    }

    pub(super) fn try_transient_probe_table<K: ProbeKey, V: Copy>(
        &mut self,
        capacity: usize,
    ) -> Option<ProbeTable<K, V>> {
        let bytes = match ProbeTable::<K, V>::allocation_bytes_for_capacity(capacity) {
            Ok(bytes) => bytes,
            Err(_) => {
                self.reject_allocation(u128::MAX);
                return None;
            }
        };
        if !self.reserve_transient_bytes(bytes) {
            return None;
        }
        let (table, receipt) = ProbeTable::try_with_capacity_metered(ProbeMode::Scratch, capacity);
        self.record_probe_table_receipt(receipt);
        match table {
            Ok(table) => {
                self.record_transient_replacement(0, wide_allocated_bytes(table.allocated_bytes()));
                Some(table)
            }
            Err(_) => {
                self.allocation_transient_reserved -= bytes;
                self.reject_allocation(bytes);
                None
            }
        }
    }

    pub(super) fn try_insert_transient_table<K: ProbeKey, V: Copy>(
        &mut self,
        table: &mut ProbeTable<K, V>,
        key: K,
        value: V,
    ) -> bool {
        if self.allocation_failed() {
            return false;
        }
        let fingerprint = key.fingerprint();
        let bytes = match table.reservation_bytes_for_insert_with_fingerprint(&key, fingerprint) {
            Ok(bytes) => bytes,
            Err(_) => return self.reject_allocation(u128::MAX),
        };
        if bytes != 0 && !self.reserve_transient_bytes(bytes) {
            return false;
        }
        let old_bytes = wide_allocated_bytes(table.allocated_bytes());
        if bytes != 0 {
            let (reserved, receipt) = table.try_reserve_metered(1);
            self.record_probe_table_receipt(receipt);
            if reserved.is_err() {
                self.allocation_transient_reserved -= bytes;
                return self.reject_allocation(bytes.max(1));
            }
        }
        let result = if cfg!(any(test, feature = "experimental-future")) {
            let (result, receipt) =
                table.try_insert_with_fingerprint_metered(key, fingerprint, value);
            self.record_probe_table_receipt(receipt);
            result
        } else {
            table.try_insert_with_fingerprint(key, fingerprint, value)
        };
        if bytes != 0 {
            self.allocation_transient_reserved -= bytes + old_bytes;
            self.allocation_transient_reserved += wide_allocated_bytes(table.allocated_bytes());
            self.record_transient_replacement(
                old_bytes,
                wide_allocated_bytes(table.allocated_bytes()),
            );
        }
        if result.is_err() {
            return self.reject_allocation(bytes.max(1));
        }
        true
    }

    pub(super) fn publish_optional_cache<K: Copy + Eq, V: Copy>(
        &mut self,
        table: fn(&Self) -> &ProbeTable<K, V>,
        table_mut: fn(&mut Self) -> &mut ProbeTable<K, V>,
        key: K,
        fingerprint: u64,
        value: V,
    ) -> bool {
        // A failed dependency may have returned a sentinel while the transaction
        // unwinds. Such values must never become persistent acceleration data.
        if self.allocation_failed() {
            return false;
        }
        let required_bytes =
            match table(self).reservation_bytes_for_insert_with_fingerprint(&key, fingerprint) {
                Ok(bytes) => bytes,
                Err(_) => return false,
            };
        if required_bytes != 0 {
            let retained = wide_allocated_bytes(self.allocated_bytes());
            let permitted = retained
                .checked_add(self.allocation_transient_reserved)
                .and_then(|used| used.checked_add(required_bytes))
                .is_some_and(|projected| projected <= self.allocation_hard_limit);
            if !permitted {
                return false;
            }
            self.record_reservation_bound(required_bytes);
            let before = wide_allocated_bytes(self.allocated_bytes());
            let old = wide_allocated_bytes(table(self).allocated_bytes());
            let (reserved, receipt) = table_mut(self).try_reserve_metered(1);
            self.record_probe_table_receipt(receipt);
            let new = wide_allocated_bytes(table(self).allocated_bytes());
            self.record_retained_replacement(before, old, new);
            if reserved.is_err() {
                return false;
            }
        }
        let result = table_mut(self).try_insert_with_fingerprint(key, fingerprint, value);
        let inserted = result.is_ok();
        if !inserted {
            return false;
        }
        if required_bytes != 0
            && wide_allocated_bytes(self.allocated_bytes()) > self.allocation_hard_limit
        {
            table_mut(self).release_storage();
            self.sample_allocation_lifetime();
            return false;
        }
        true
    }

    pub(super) fn record_active_jump_result(
        &mut self,
        key: super::CanonicalJumpKey,
        fingerprint: u64,
        value: super::PackedSymmetryKey,
    ) -> bool {
        if self.allocation_failed() {
            return false;
        }
        let required_bytes = match self
            .active_jump_results
            .reservation_bytes_for_insert_with_fingerprint(&key, fingerprint)
        {
            Ok(bytes) => bytes,
            Err(_) => return self.reject_allocation(u128::MAX),
        };
        if required_bytes != 0 {
            let retained = wide_allocated_bytes(self.allocated_bytes());
            let permitted = retained
                .checked_add(self.allocation_transient_reserved)
                .and_then(|used| used.checked_add(required_bytes))
                .is_some_and(|projected| projected <= self.allocation_hard_limit);
            if !permitted {
                return self.reject_allocation(required_bytes);
            }
            self.record_reservation_bound(required_bytes);
            let before = wide_allocated_bytes(self.allocated_bytes());
            let old = wide_allocated_bytes(self.active_jump_results.allocated_bytes());
            let (reserved, receipt) = self.active_jump_results.try_reserve_metered(1);
            self.record_probe_table_receipt(receipt);
            let new = wide_allocated_bytes(self.active_jump_results.allocated_bytes());
            self.record_retained_replacement(before, old, new);
            if reserved.is_err() {
                return self.reject_allocation(required_bytes.max(1));
            }
        }
        let result = self
            .active_jump_results
            .try_insert_with_fingerprint(key, fingerprint, value);
        if result.is_err() {
            return self.reject_allocation(required_bytes.max(1));
        }
        true
    }

    pub(super) fn prepare_mandatory_node_growth(&mut self) -> bool {
        self.prepare_mandatory_node_batch_growth(1)
    }

    pub(super) fn prepare_mandatory_node_batch_growth(&mut self, additional: usize) -> bool {
        self.prepare_mandatory_node_growth_inner(additional, false)
    }

    pub(super) fn prepare_mandatory_node_for_children(
        &mut self,
        children: [NodeId; 4],
    ) -> Result<Option<NodeId>, ()> {
        let reusable = self.select_reusable_parent_slot(children);
        self.prepare_mandatory_node_growth_inner(1, reusable.is_some())
            .then_some(reusable)
            .ok_or(())
    }

    fn prepare_mandatory_node_growth_inner(&mut self, additional: usize, reusable: bool) -> bool {
        if self.allocation_failure.is_some() {
            return false;
        }
        if !reusable
            && self
                .node_columns
                .len()
                .checked_add(additional)
                .is_none_or(|required| required > self.id_capacity.node_count)
        {
            return self.reject_node_id_exhaustion();
        }
        let shape = match self.mandatory_shape_batch_reservation(additional) {
            Some(reservation) => reservation,
            None => return false,
        };
        let arena_additional = if reusable { 0 } else { additional };
        let arena_bytes = self
            .node_columns
            .growth_reservation_bytes_for(arena_additional);
        let intern_bytes = match self.intern.reservation_bytes(additional) {
            Ok(bytes) => bytes,
            Err(_) => return self.reject_allocation(u128::MAX),
        };
        let candidate = match shape
            .bytes
            .checked_add(arena_bytes)
            .and_then(|bytes| bytes.checked_add(intern_bytes))
        {
            Some(bytes) => bytes,
            None => return self.reject_allocation(u128::MAX),
        };
        // Quiescent GC may rebuild all mandatory indexes inside retained storage
        // even when a subsequently lowered limit is below that storage.
        if candidate == 0 {
            return true;
        }
        let retained = wide_allocated_bytes(self.allocated_bytes());
        if retained
            .checked_add(self.allocation_transient_reserved)
            .and_then(|used| used.checked_add(candidate))
            .is_none_or(|projected| projected > self.allocation_hard_limit)
        {
            return self.reject_allocation(candidate);
        }
        self.record_reservation_bound(candidate);
        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = wide_allocated_bytes(self.canonical_caches.shape_intern.allocated_bytes());
        let shape_intern_result = self.canonical_caches.shape_intern.try_reserve(additional);
        let new = wide_allocated_bytes(self.canonical_caches.shape_intern.allocated_bytes());
        self.record_retained_replacement(before, old, new);
        if shape_intern_result.is_err() {
            return self.reject_allocation(candidate);
        }

        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = (self.canonical_caches.shapes.capacity() as u128)
            * size_of::<super::CanonicalShapeMeta>() as u128;
        let metadata_result = if shape.metadata_extra == 0 {
            Ok(())
        } else {
            self.canonical_caches
                .shapes
                .try_reserve_exact(shape.metadata_extra)
        };
        let new = (self.canonical_caches.shapes.capacity() as u128)
            * size_of::<super::CanonicalShapeMeta>() as u128;
        self.record_retained_replacement(before, old, new);
        if metadata_result.is_err() {
            return self.reject_allocation(candidate);
        }

        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = wide_allocated_bytes(self.intern.allocated_bytes());
        let intern_result = self.intern.try_reserve(additional);
        let new = wide_allocated_bytes(self.intern.allocated_bytes());
        self.record_retained_replacement(before, old, new);
        if intern_result.is_err() {
            return self.reject_allocation(candidate);
        }

        let arena_start = wide_allocated_bytes(self.allocated_bytes())
            .saturating_add(self.allocation_lifetime.scoped_transient_bytes);
        let (arena_result, receipt) = self
            .node_columns
            .try_reserve_nodes_with_receipt(arena_additional);
        self.allocation_lifetime.replacement_bound_peak_bytes = self
            .allocation_lifetime
            .replacement_bound_peak_bytes
            .max(arena_start.saturating_add(receipt.peak_extra_bytes));
        self.record_node_allocation_receipt(receipt);
        self.sample_allocation_lifetime();
        if arena_result.is_err() {
            return self.reject_allocation(candidate);
        }
        true
    }

    pub(super) fn prepare_mandatory_shape_growth(&mut self) -> bool {
        self.prepare_mandatory_shape_batch_growth(1)
    }

    fn prepare_mandatory_shape_batch_growth(&mut self, additional: usize) -> bool {
        let reservation = match self.mandatory_shape_batch_reservation(additional) {
            Some(reservation) => reservation,
            None => return false,
        };
        // Quiescent GC must rebuild inside already-owned capacity even when a
        // lowered limit is below retained storage. No allocation occurs here.
        if reservation.bytes == 0 {
            return true;
        }
        if !self.mandatory_shape_reservation_fits(reservation.bytes) {
            // The optional mappings can be rediscovered. Mandatory shapes,
            // the live transform workspace and published results keep their IDs.
            self.canonical_caches.apply_lifecycle(
                super::cache_lifecycle::CacheStorageLifecycle::ReleaseStorage,
                false,
            );
            if !self.mandatory_shape_reservation_fits(reservation.bytes) {
                return self.reject_allocation(reservation.bytes);
            }
        }
        self.record_reservation_bound(reservation.bytes);
        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = wide_allocated_bytes(self.canonical_caches.shape_intern.allocated_bytes());
        let table_result = self.canonical_caches.shape_intern.try_reserve(additional);
        let new = wide_allocated_bytes(self.canonical_caches.shape_intern.allocated_bytes());
        self.record_retained_replacement(before, old, new);
        if table_result.is_err() {
            return self.reject_allocation(reservation.bytes);
        }
        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = (self.canonical_caches.shapes.capacity() as u128)
            * size_of::<super::CanonicalShapeMeta>() as u128;
        let metadata_result = if reservation.metadata_extra == 0 {
            Ok(())
        } else {
            self.canonical_caches
                .shapes
                .try_reserve_exact(reservation.metadata_extra)
        };
        let new = (self.canonical_caches.shapes.capacity() as u128)
            * size_of::<super::CanonicalShapeMeta>() as u128;
        self.record_retained_replacement(before, old, new);
        if metadata_result.is_err() {
            return self.reject_allocation(reservation.bytes);
        }
        true
    }

    fn mandatory_shape_reservation_fits(&self, bytes: u128) -> bool {
        wide_allocated_bytes(self.allocated_bytes())
            .checked_add(self.allocation_transient_reserved)
            .and_then(|used| used.checked_add(bytes))
            .is_some_and(|projected| projected <= self.allocation_hard_limit)
    }

    fn mandatory_shape_batch_reservation(
        &mut self,
        additional: usize,
    ) -> Option<MandatoryShapeBatchReservation> {
        if self.allocation_failure.is_some() {
            return None;
        }
        if self
            .canonical_caches
            .shapes
            .len()
            .checked_add(additional)
            .is_none_or(|required| required > self.id_capacity.canonical_count)
        {
            self.reject_canonical_reference_exhaustion();
            return None;
        }
        let table_bytes = match self
            .canonical_caches
            .shape_intern
            .reservation_bytes(additional)
        {
            Ok(bytes) => bytes,
            Err(_) => {
                self.reject_allocation(u128::MAX);
                return None;
            }
        };
        let (metadata_extra, metadata_bytes) = match vector_growth::<super::CanonicalShapeMeta>(
            self.canonical_caches.shapes.len(),
            self.canonical_caches.shapes.capacity(),
            additional,
        ) {
            Some(growth) => growth,
            None => {
                self.reject_allocation(u128::MAX);
                return None;
            }
        };
        let Some(candidate) = table_bytes.checked_add(metadata_bytes) else {
            self.reject_allocation(u128::MAX);
            return None;
        };
        Some(MandatoryShapeBatchReservation {
            metadata_extra,
            bytes: candidate,
        })
    }

    pub(super) fn prepare_mandatory_transform_growth(&mut self, additional: usize) -> bool {
        if self.allocation_failure.is_some() {
            return false;
        }
        if self
            .transform_state
            .nodes
            .len()
            .checked_add(additional)
            .is_none_or(|len| len >= PackedTransformId::MAX_COUNT)
        {
            return self.reject_allocation(u128::MAX);
        }
        let nodes = match vector_growth::<super::PackedTransformNode>(
            self.transform_state.nodes.len(),
            self.transform_state.nodes.capacity(),
            additional,
        ) {
            Some(growth) => growth,
            None => return self.reject_allocation(u128::MAX),
        };
        let materialized = match vector_growth::<Option<NodeId>>(
            self.transform_state.materialized.len(),
            self.transform_state.materialized.capacity(),
            additional,
        ) {
            Some(growth) => growth,
            None => return self.reject_allocation(u128::MAX),
        };
        let packed_roots = match vector_growth::<Option<super::PackedNodeKey>>(
            self.transform_state.packed_roots.len(),
            self.transform_state.packed_roots.capacity(),
            additional,
        ) {
            Some(growth) => growth,
            None => return self.reject_allocation(u128::MAX),
        };
        let intern = match self.transform_state.intern.reservation_bytes(additional) {
            Ok(bytes) => bytes,
            Err(_) => return self.reject_allocation(u128::MAX),
        };
        let candidate = match nodes
            .1
            .checked_add(materialized.1)
            .and_then(|bytes| bytes.checked_add(packed_roots.1))
            .and_then(|bytes| bytes.checked_add(intern))
        {
            Some(bytes) => bytes,
            None => return self.reject_allocation(u128::MAX),
        };
        let retained = wide_allocated_bytes(self.allocated_bytes());
        if retained
            .checked_add(self.allocation_transient_reserved)
            .and_then(|used| used.checked_add(candidate))
            .is_none_or(|projected| projected > self.allocation_hard_limit)
        {
            return self.reject_allocation(candidate);
        }
        self.record_reservation_bound(candidate);
        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = (self.transform_state.nodes.capacity() as u128)
            * size_of::<super::PackedTransformNode>() as u128;
        let nodes_result = self.transform_state.nodes.try_reserve_exact(nodes.0);
        let new = (self.transform_state.nodes.capacity() as u128)
            * size_of::<super::PackedTransformNode>() as u128;
        self.record_retained_replacement(before, old, new);
        if nodes_result.is_err() {
            return self.reject_allocation(candidate);
        }
        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = (self.transform_state.materialized.capacity() as u128)
            * size_of::<Option<NodeId>>() as u128;
        let materialized_result = self
            .transform_state
            .materialized
            .try_reserve_exact(materialized.0);
        let new = (self.transform_state.materialized.capacity() as u128)
            * size_of::<Option<NodeId>>() as u128;
        self.record_retained_replacement(before, old, new);
        if materialized_result.is_err() {
            return self.reject_allocation(candidate);
        }
        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = (self.transform_state.packed_roots.capacity() as u128)
            * size_of::<Option<super::PackedNodeKey>>() as u128;
        let roots_result = self
            .transform_state
            .packed_roots
            .try_reserve_exact(packed_roots.0);
        let new = (self.transform_state.packed_roots.capacity() as u128)
            * size_of::<Option<super::PackedNodeKey>>() as u128;
        self.record_retained_replacement(before, old, new);
        if roots_result.is_err() {
            return self.reject_allocation(candidate);
        }
        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = wide_allocated_bytes(self.transform_state.intern.allocated_bytes());
        let intern_result = self.transform_state.intern.try_reserve(additional);
        let new = wide_allocated_bytes(self.transform_state.intern.allocated_bytes());
        self.record_retained_replacement(before, old, new);
        if intern_result.is_err() {
            return self.reject_allocation(candidate);
        }
        true
    }

    pub(super) fn reject_allocation(&mut self, requested_bytes: u128) -> bool {
        self.allocation_failure = Some(EngineAllocationFailure::Allocation { requested_bytes });
        false
    }

    fn reject_node_id_exhaustion(&mut self) -> bool {
        self.allocation_failure = Some(EngineAllocationFailure::NodeIdExhausted);
        false
    }

    pub(super) fn reject_canonical_reference_exhaustion(&mut self) -> bool {
        self.allocation_failure = Some(EngineAllocationFailure::CanonicalReferenceExhausted);
        false
    }
}

fn validated_vec_capacity_bytes<T>(elements: usize) -> Option<u128> {
    if size_of::<T>() == 0 || elements == 0 {
        return None;
    }
    let bytes = (elements as u128).checked_mul(size_of::<T>() as u128)?;
    (bytes <= isize::MAX as u128).then_some(bytes)
}

fn vector_growth<T>(len: usize, capacity: usize, additional: usize) -> Option<(usize, u128)> {
    let required = len.checked_add(additional)?;
    if required <= capacity {
        return Some((0, 0));
    }
    let target = required.max(capacity.checked_mul(2)?).max(8);
    // Vec reservation is relative to length, not capacity. The old allocation
    // remains charged while the complete replacement is allocated.
    let additional_from_len = target.checked_sub(len)?;
    let bytes = (target as u128).checked_mul(size_of::<T>() as u128)?;
    Some((additional_from_len, bytes))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AllocationBoundaryError {
    ByteCountOverflow,
    CapacityOverflow,
    BudgetExceeded { requested: u128, available: u128 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashLifeAllocationClass {
    Embed,
    Materialize,
    SnapshotImport,
    SnapshotExport,
    ArenaGrowth,
    CachePublication,
    Scheduler,
    GarbageCollection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HashLifeAllocationFailure {
    pub class: HashLifeAllocationClass,
    pub ordinal: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AllocationGate {
    failure: Option<HashLifeAllocationFailure>,
    observed: u64,
}

impl AllocationGate {
    pub(crate) fn configure(&mut self, failure: Option<HashLifeAllocationFailure>) {
        self.failure = failure;
        self.observed = 0;
    }

    pub(crate) fn check(
        &mut self,
        class: HashLifeAllocationClass,
        requested_bytes: u128,
    ) -> Result<(), AllocationBoundaryError> {
        let Some(failure) = self.failure else {
            return Ok(());
        };
        if failure.class != class {
            return Ok(());
        }
        self.observed = self.observed.saturating_add(1);
        if self.observed == failure.ordinal {
            return Err(AllocationBoundaryError::BudgetExceeded {
                requested: requested_bytes,
                available: 0,
            });
        }
        Ok(())
    }
}

#[doc = "source-policy: checked-narrowing-boundary"]
pub(crate) fn checked_alloc_bytes(bytes: u128) -> Result<usize, AllocationBoundaryError> {
    usize::try_from(bytes).map_err(|_| AllocationBoundaryError::ByteCountOverflow)
}

#[doc = "source-policy: checked-narrowing-boundary"]
pub(crate) fn checked_capacity<T>(elements: u128) -> Result<usize, AllocationBoundaryError> {
    let element_bytes = size_of::<T>() as u128;
    let bytes = elements
        .checked_mul(element_bytes)
        .ok_or(AllocationBoundaryError::CapacityOverflow)?;
    checked_alloc_bytes(bytes)?;
    usize::try_from(elements).map_err(|_| AllocationBoundaryError::CapacityOverflow)
}

pub(crate) fn wide_allocated_bytes(bytes: usize) -> u128 {
    bytes as u128
}

pub(crate) fn split_u128(value: u128) -> (u64, u64) {
    let [
        b0,
        b1,
        b2,
        b3,
        b4,
        b5,
        b6,
        b7,
        b8,
        b9,
        b10,
        b11,
        b12,
        b13,
        b14,
        b15,
    ] = value.to_le_bytes();
    (
        u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]),
        u64::from_le_bytes([b8, b9, b10, b11, b12, b13, b14, b15]),
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HashLifeMemoryBudget {
    retained: u128,
    transient: u128,
    reserved: u128,
    peak: u128,
    retained_peak: u128,
    hard_limit: u128,
}

impl HashLifeMemoryBudget {
    pub(crate) const fn new(hard_limit: u128) -> Self {
        Self {
            retained: 0,
            transient: 0,
            reserved: 0,
            peak: 0,
            retained_peak: 0,
            hard_limit,
        }
    }

    pub(crate) fn sync_retained(&mut self, retained: u128) {
        self.retained = retained;
        self.retained_peak = self.retained_peak.max(retained);
        self.record_peak();
    }

    pub(crate) fn set_hard_limit(&mut self, hard_limit: u128) {
        self.hard_limit = hard_limit;
    }

    pub(crate) fn reserve_candidate(
        &mut self,
        candidate: u128,
    ) -> Result<(), AllocationBoundaryError> {
        let used = self
            .retained
            .checked_add(self.transient)
            .and_then(|value| value.checked_add(self.reserved))
            .ok_or(AllocationBoundaryError::ByteCountOverflow)?;
        let projected = used
            .checked_add(candidate)
            .ok_or(AllocationBoundaryError::ByteCountOverflow)?;
        if projected > self.hard_limit {
            return Err(AllocationBoundaryError::BudgetExceeded {
                requested: candidate,
                available: self.hard_limit.saturating_sub(used),
            });
        }
        self.reserved += candidate;
        self.record_peak();
        Ok(())
    }

    pub(crate) fn release_candidate(&mut self, candidate: u128) {
        self.reserved = self.reserved.saturating_sub(candidate);
    }

    pub(crate) fn commit_replacement(&mut self, old: u128, new: u128, reservation: u128) {
        self.reserved = self.reserved.saturating_sub(reservation);
        self.retained = self.retained.saturating_sub(old).saturating_add(new);
        self.retained_peak = self.retained_peak.max(self.retained);
        self.record_peak();
    }

    pub(crate) const fn accounting(self) -> HashLifeMemoryAccounting {
        HashLifeMemoryAccounting {
            sampled_retained_bytes: self.retained,
            sampled_retained_peak_bytes: self.retained_peak,
            reservation_bound_peak_bytes: self.peak,
            lifetime_coverage_complete: false,
        }
    }

    #[cfg(test)]
    pub(crate) const fn retained(self) -> u128 {
        self.retained
    }

    #[cfg(test)]
    pub(crate) const fn peak(self) -> u128 {
        self.peak
    }

    fn record_peak(&mut self) {
        let total = self
            .retained
            .saturating_add(self.transient)
            .saturating_add(self.reserved);
        self.peak = self.peak.max(total);
    }
}

/// Session-level samples and budget estimates, not allocator or RSS measurements.
/// Reservation bounds may include estimates and are not observed live capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HashLifeMemoryAccounting {
    pub(crate) sampled_retained_bytes: u128,
    pub(crate) sampled_retained_peak_bytes: u128,
    pub(crate) reservation_bound_peak_bytes: u128,
    pub(crate) lifetime_coverage_complete: bool,
}

#[cfg(test)]
#[path = "memory_tests.rs"]
mod allocation_tests;

#[cfg(test)]
mod tests;
