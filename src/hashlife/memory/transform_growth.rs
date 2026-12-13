#[cfg(not(feature = "segmented-transform-storage"))]
use super::vector_growth;
use super::{HashLifeEngine, PackedTransformId, wide_allocated_bytes};
#[cfg(not(feature = "segmented-transform-storage"))]
use crate::hashlife::{PackedTransformNode, TransformRootSlot};
#[cfg(not(feature = "segmented-transform-storage"))]
use std::mem::size_of;

#[derive(Clone, Copy)]
pub(super) struct TransformGrowth {
    pub(super) nodes: (usize, u128),
    #[cfg(not(feature = "resumable-gc"))]
    materialized: (usize, u128),
    pub(super) packed_roots: (usize, u128),
    pub(super) bytes: u128,
}

#[derive(Clone, Copy)]
pub(super) enum GrowthMode {
    Geometric,
    #[cfg(feature = "resumable-gc")]
    Fractional,
    #[cfg(feature = "resumable-gc")]
    Exact,
}

#[cfg(all(
    not(feature = "resumable-gc"),
    not(feature = "segmented-transform-storage")
))]
fn growth<T>(
    len: usize,
    capacity: usize,
    additional: usize,
    _mode: GrowthMode,
) -> Option<(usize, u128)> {
    vector_growth::<T>(len, capacity, additional)
}

#[cfg(all(feature = "resumable-gc", not(feature = "segmented-transform-storage")))]
fn growth<T>(
    len: usize,
    capacity: usize,
    additional: usize,
    mode: GrowthMode,
) -> Option<(usize, u128)> {
    let required = len.checked_add(additional)?;
    if required <= capacity {
        return Some((0, 0));
    }
    let target = match mode {
        GrowthMode::Geometric => return vector_growth::<T>(len, capacity, additional),
        #[cfg(feature = "resumable-gc")]
        GrowthMode::Fractional => required.max(capacity.checked_add((capacity / 32).max(1))?),
        #[cfg(feature = "resumable-gc")]
        GrowthMode::Exact => required,
    };
    // Account the complete replacement while its old allocation remains live.
    Some((
        target.checked_sub(len)?,
        (target as u128).checked_mul(size_of::<T>() as u128)?,
    ))
}

impl HashLifeEngine {
    pub(super) fn transform_growth(
        &self,
        additional: usize,
        mode: GrowthMode,
    ) -> Option<TransformGrowth> {
        let state = &self.transform_state;
        #[cfg(not(feature = "segmented-transform-storage"))]
        let nodes = growth::<PackedTransformNode>(
            state.nodes.len(),
            state.nodes.capacity(),
            additional,
            mode,
        )?;
        #[cfg(not(feature = "segmented-transform-storage"))]
        let packed_roots = growth::<TransformRootSlot>(
            state.packed_roots.len(),
            state.packed_roots.capacity(),
            additional,
            mode,
        )?;
        #[cfg(feature = "segmented-transform-storage")]
        let (nodes, packed_roots) = {
            let _ = mode;
            (
                (
                    additional,
                    state.nodes.growth_reservation_bytes(additional)?,
                ),
                (
                    additional,
                    state.packed_roots.growth_reservation_bytes(additional)?,
                ),
            )
        };
        let intern = state.intern.reservation_bytes(additional).ok()?;
        #[cfg(not(feature = "resumable-gc"))]
        let materialized = vector_growth::<Option<crate::hashlife::NodeId>>(
            state.materialized.len(),
            state.materialized.capacity(),
            additional,
        )?;
        #[cfg(not(feature = "resumable-gc"))]
        let bytes = nodes
            .1
            .checked_add(materialized.1)?
            .checked_add(packed_roots.1)?
            .checked_add(intern)?;
        #[cfg(feature = "resumable-gc")]
        let bytes = {
            // Each old column is released before the next replacement begins.
            // Keep the old allocation charged in the starting retained total,
            // then add each completed column's actual target delta to later peaks.
            #[cfg(not(feature = "segmented-transform-storage"))]
            let node_old = (state.nodes.capacity() as u128)
                .checked_mul(size_of::<PackedTransformNode>() as u128)?;
            #[cfg(not(feature = "segmented-transform-storage"))]
            let packed_old = (state.packed_roots.capacity() as u128)
                .checked_mul(size_of::<TransformRootSlot>() as u128)?;
            #[cfg(not(feature = "segmented-transform-storage"))]
            let node_delta = if nodes.1 == 0 {
                0
            } else {
                nodes.1.checked_sub(node_old)?
            };
            #[cfg(not(feature = "segmented-transform-storage"))]
            let packed_delta = if packed_roots.1 == 0 {
                0
            } else {
                packed_roots.1.checked_sub(packed_old)?
            };
            #[cfg(feature = "segmented-transform-storage")]
            let (node_delta, packed_delta) = (nodes.1, packed_roots.1);
            let after_packed = node_delta.checked_add(packed_delta)?;
            nodes
                .1
                .max(node_delta.checked_add(packed_roots.1)?)
                .max(after_packed.checked_add(intern)?)
        };
        Some(TransformGrowth {
            nodes,
            #[cfg(not(feature = "resumable-gc"))]
            materialized,
            packed_roots,
            bytes,
        })
    }

    pub(in crate::hashlife) fn prepare_mandatory_transform_growth(
        &mut self,
        additional: usize,
    ) -> bool {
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
        let Some(growth) = self.transform_growth(additional, GrowthMode::Geometric) else {
            return self.reject_allocation(u128::MAX);
        };
        let retained = wide_allocated_bytes(self.allocated_bytes());
        let fits = |bytes: u128| {
            retained
                .checked_add(self.allocation_transient_reserved)
                .and_then(|used| used.checked_add(bytes))
                .is_some_and(|projected| projected <= self.allocation_hard_limit)
        };
        #[cfg(feature = "resumable-gc")]
        let growth = if fits(growth.bytes) {
            growth
        } else {
            let Some(fractional) = self.transform_growth(additional, GrowthMode::Fractional) else {
                return self.reject_allocation(u128::MAX);
            };
            let Some(exact) = self.transform_growth(additional, GrowthMode::Exact) else {
                return self.reject_allocation(u128::MAX);
            };
            let releasable = self.canonical_caches.releasable_mapping_bytes();
            let after_release = retained.checked_sub(releasable);
            let fits_after_release = |bytes: u128| {
                after_release
                    .and_then(|used| used.checked_add(self.allocation_transient_reserved))
                    .and_then(|used| used.checked_add(bytes))
                    .is_some_and(|projected| projected <= self.allocation_hard_limit)
            };
            if fits(fractional.bytes) {
                fractional
            } else if fits(exact.bytes) {
                exact
            } else if releasable != 0 && fits_after_release(fractional.bytes) {
                fractional
            } else {
                exact
            }
        };
        #[cfg(feature = "resumable-gc")]
        if !self.ensure_mandatory_reservation(growth.bytes) {
            #[cfg(feature = "pressure-jump-backoff")]
            {
                self.allocation_lifetime.pressure_denied = true;
            }
            return false;
        }
        #[cfg(not(feature = "resumable-gc"))]
        if !fits(growth.bytes) && !self.ensure_mandatory_reservation(growth.bytes) {
            self.note_budget_denial();
            return false;
        }
        let candidate = growth.bytes;
        let nodes = growth.nodes;
        let packed_roots = growth.packed_roots;
        self.record_reservation_bound(candidate);
        let before = wide_allocated_bytes(self.allocated_bytes());
        #[cfg(not(feature = "segmented-transform-storage"))]
        let old = (self.transform_state.nodes.capacity() as u128)
            * size_of::<PackedTransformNode>() as u128;
        #[cfg(feature = "segmented-transform-storage")]
        let old = self.transform_state.nodes.allocated_bytes() as u128;
        let nodes_result = self.transform_state.nodes.try_reserve_exact(nodes.0);
        #[cfg(not(feature = "segmented-transform-storage"))]
        let new = (self.transform_state.nodes.capacity() as u128)
            * size_of::<PackedTransformNode>() as u128;
        #[cfg(feature = "segmented-transform-storage")]
        let new = self.transform_state.nodes.allocated_bytes() as u128;
        #[cfg(not(feature = "segmented-transform-storage"))]
        self.record_retained_replacement(before, old, new);
        #[cfg(feature = "segmented-transform-storage")]
        {
            let _ = (before, old, new);
            self.sample_allocation_lifetime();
        }
        if nodes_result.is_err() {
            return self.reject_allocation(candidate);
        }
        #[cfg(not(feature = "resumable-gc"))]
        {
            let before = wide_allocated_bytes(self.allocated_bytes());
            let width = size_of::<Option<crate::hashlife::NodeId>>() as u128;
            let old = self.transform_state.materialized.capacity() as u128 * width;
            let result = self
                .transform_state
                .materialized
                .try_reserve_exact(growth.materialized.0);
            let new = self.transform_state.materialized.capacity() as u128 * width;
            self.record_retained_replacement(before, old, new);
            if result.is_err() {
                return self.reject_allocation(candidate);
            }
        }
        let before = wide_allocated_bytes(self.allocated_bytes());
        #[cfg(not(feature = "segmented-transform-storage"))]
        let old = (self.transform_state.packed_roots.capacity() as u128)
            * size_of::<TransformRootSlot>() as u128;
        #[cfg(feature = "segmented-transform-storage")]
        let old = self.transform_state.packed_roots.allocated_bytes() as u128;
        let roots_result = self
            .transform_state
            .packed_roots
            .try_reserve_exact(packed_roots.0);
        #[cfg(not(feature = "segmented-transform-storage"))]
        let new = (self.transform_state.packed_roots.capacity() as u128)
            * size_of::<TransformRootSlot>() as u128;
        #[cfg(feature = "segmented-transform-storage")]
        let new = self.transform_state.packed_roots.allocated_bytes() as u128;
        #[cfg(not(feature = "segmented-transform-storage"))]
        self.record_retained_replacement(before, old, new);
        #[cfg(feature = "segmented-transform-storage")]
        {
            let _ = (before, old, new);
            self.sample_allocation_lifetime();
        }
        if roots_result.is_err() {
            return self.reject_allocation(candidate);
        }
        let before = wide_allocated_bytes(self.allocated_bytes());
        let old = wide_allocated_bytes(self.transform_state.intern.allocated_bytes());
        let intern_result = self.reserve_transform_index(additional);
        let new = wide_allocated_bytes(self.transform_state.intern.allocated_bytes());
        self.record_retained_replacement(before, old, new);
        if intern_result.is_err() {
            if self.poll_advance_cancellation() {
                return false;
            }
            return self.reject_allocation(candidate);
        }
        true
    }
}
