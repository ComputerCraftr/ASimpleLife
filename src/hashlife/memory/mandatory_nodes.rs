//! Mandatory physical-node and canonical-row growth.
use super::{HashLifeEngine, wide_allocated_bytes};

impl HashLifeEngine {
    pub(in crate::hashlife) fn prepare_mandatory_node_growth_inner(
        &mut self,
        additional: usize,
        reusable: bool,
    ) -> bool {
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
        if !self.ensure_mandatory_reservation(candidate) {
            self.note_budget_denial();
            return false;
        }
        self.record_reservation_bound(candidate);
        #[cfg(feature = "reserved-gc-step")]
        if let Some(prepared) =
            self.try_atomic_node_batch(additional, arena_additional, shape.metadata_extra)
        {
            if prepared {
                return true;
            }
            if self.poll_advance_cancellation() {
                return false;
            }
            return self.reject_allocation(candidate);
        }
        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = wide_allocated_bytes(self.canonical_caches.shape_intern.allocated_bytes());
        #[cfg(feature = "reserved-gc-step")]
        let shape_intern_result = self.reserve_compact_index_pair_bounded(additional);
        #[cfg(not(feature = "reserved-gc-step"))]
        let shape_intern_result = self.reserve_shape_index(additional);
        let new = wide_allocated_bytes(self.canonical_caches.shape_intern.allocated_bytes());
        self.record_retained_replacement(before, old, new);
        if shape_intern_result.is_err() {
            if self.poll_advance_cancellation() {
                return false;
            }
            return self.reject_allocation(candidate);
        }

        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = self.canonical_shape_rows_allocated_bytes() as u128;
        let metadata_result = if shape.metadata_extra == 0 {
            Ok(())
        } else {
            self.canonical_caches
                .shapes
                .try_reserve_exact(shape.metadata_extra)
        };
        let new = self.canonical_shape_rows_allocated_bytes() as u128;
        #[cfg(not(feature = "compact-shape-index"))]
        self.record_retained_replacement(before, old, new);
        #[cfg(feature = "compact-shape-index")]
        {
            let _ = (before, old, new);
            self.sample_allocation_lifetime();
        }
        if metadata_result.is_err() {
            return self.reject_allocation(candidate);
        }

        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = wide_allocated_bytes(self.intern.allocated_bytes());
        let intern_result = self.reserve_node_index(additional);
        let new = wide_allocated_bytes(self.intern.allocated_bytes());
        self.record_retained_replacement(before, old, new);
        if intern_result.is_err() {
            if self.poll_advance_cancellation() {
                return false;
            }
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
}
