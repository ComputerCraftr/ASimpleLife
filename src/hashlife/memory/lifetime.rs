use super::{HashLifeEngine, wide_allocated_bytes};
use crate::hashlife::arena::NodeAllocationReceipt;
use crate::hashlife::work::{PrimitiveWorkV1, WorkPhase};
use crate::probe_table::ProbeWorkReceipt;

const TRACK_ENGINE_LIFETIMES: bool = cfg!(any(test, feature = "experimental-future"));

/// Logical accounting for instrumented engine paths, not allocator/RSS telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EngineAllocationLifetime {
    #[cfg(feature = "pressure-jump-backoff")]
    pub(crate) pressure_denied: bool,
    #[cfg(feature = "pressure-jump-backoff")]
    pub(crate) pressure_retries: u64,
    #[cfg(feature = "future-memory-audit")]
    pub(crate) last_denial: Option<(&'static str, u32, u128, u128, u128)>,
    #[cfg(feature = "future-memory-audit")]
    pub(crate) strict_d4_failure: Option<u8>,
    /// Fixed counters for eligible hits and exhausted searches; no allocation.
    #[cfg(feature = "future-memory-audit")]
    pub(crate) slot_eligibility: [u64; 6],
    /// Canonical mappings, non-jump secondary caches, and resident jump bytes
    /// at the precise denial site, before rollback or later cleanup.
    #[cfg(feature = "future-memory-audit")]
    pub(crate) last_denial_reclaimable: Option<(u128, u128, u128)>,
    pub(crate) sampled_owned_bytes: u128,
    pub(crate) sampled_owned_peak_bytes: u128,
    /// Capacity acquired through scratch helpers and held until their enclosing scope ends.
    pub(crate) scoped_transient_bytes: u128,
    #[cfg(feature = "future-memory-audit")]
    pub(crate) scoped_transient_peak_bytes: u128,
    pub(crate) scoped_total_peak_bytes: u128,
    /// Old and new capacities assumed simultaneous on successful replacement.
    pub(crate) replacement_bound_peak_bytes: u128,
    /// Successful budget preflights, including estimated reservations.
    pub(crate) reservation_bound_peak_bytes: u128,
    pub(crate) lifetime_coverage_complete: bool,
    #[cfg(feature = "future-memory-audit")]
    pub(crate) scoped_peak_attribution: Option<EngineOwnedAttribution>,
}

#[cfg(feature = "future-memory-audit")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EngineOwnedAttribution {
    node_arena: u128,
    node_index: u128,
    canonical_records: u128,
    canonical_index: u128,
    orientation_and_transform_caches: u128,
    result_and_active_caches: u128,
    future_state: u128,
    other_engine: u128,
    scoped_transient: u128,
}

impl HashLifeEngine {
    pub(super) fn note_budget_denial(&mut self) {
        #[cfg(feature = "pressure-jump-backoff")]
        {
            self.allocation_lifetime.pressure_denied = true;
        }
    }

    pub(in crate::hashlife) fn sample_allocation_lifetime(&mut self) -> &EngineAllocationLifetime {
        if !TRACK_ENGINE_LIFETIMES {
            return &self.allocation_lifetime;
        }
        let owned = wide_allocated_bytes(self.allocated_bytes());
        let accounting = &mut self.allocation_lifetime;
        accounting.sampled_owned_bytes = owned;
        accounting.sampled_owned_peak_bytes = accounting.sampled_owned_peak_bytes.max(owned);
        let scoped_transient = accounting.scoped_transient_bytes;
        #[cfg(feature = "future-memory-audit")]
        {
            accounting.scoped_transient_peak_bytes =
                accounting.scoped_transient_peak_bytes.max(scoped_transient);
        }
        let scoped_total = owned.saturating_add(scoped_transient);
        if scoped_total > accounting.scoped_total_peak_bytes {
            accounting.scoped_total_peak_bytes = scoped_total;
            #[cfg(feature = "future-memory-audit")]
            {
                self.allocation_lifetime.scoped_peak_attribution =
                    Some(self.engine_owned_attribution(owned, scoped_transient));
            }
        }
        &self.allocation_lifetime
    }

    #[cfg(feature = "future-memory-audit")]
    fn engine_owned_attribution(
        &self,
        owned: u128,
        scoped_transient: u128,
    ) -> EngineOwnedAttribution {
        let node_arena = self.node_columns.allocated_bytes() as u128;
        let node_index = self.intern.allocated_bytes() as u128;
        let canonical_records = self.canonical_shape_rows_allocated_bytes() as u128;
        let canonical_index = self.canonical_caches.shape_intern.allocated_bytes() as u128;
        let canonical_total = self.canonical_caches.allocated_bytes() as u128;
        let transform_caches = self.transform_state.allocated_bytes() as u128;
        let result_and_active_caches = self.result_caches.allocated_bytes() as u128
            + self.active_jump_results.allocated_bytes() as u128;
        let future_state = self.future_state.allocated_bytes() as u128;
        let classified = node_arena
            + node_index
            + canonical_total
            + transform_caches
            + result_and_active_caches
            + future_state;
        EngineOwnedAttribution {
            node_arena,
            node_index,
            canonical_records,
            canonical_index,
            orientation_and_transform_caches: canonical_total - canonical_records - canonical_index
                + transform_caches,
            result_and_active_caches,
            future_state,
            other_engine: owned - classified,
            scoped_transient,
        }
    }

    pub(in crate::hashlife) fn record_reservation_bound(&mut self, candidate: u128) {
        if !TRACK_ENGINE_LIFETIMES {
            return;
        }
        let owned = wide_allocated_bytes(self.allocated_bytes());
        let projected = owned
            .saturating_add(self.allocation_transient_reserved)
            .saturating_add(candidate);
        self.allocation_lifetime.reservation_bound_peak_bytes = self
            .allocation_lifetime
            .reservation_bound_peak_bytes
            .max(projected);
    }

    pub(in crate::hashlife) fn record_transient_replacement(&mut self, old: u128, new: u128) {
        if !TRACK_ENGINE_LIFETIMES {
            return;
        }
        self.sample_allocation_lifetime();
        let accounting = &mut self.allocation_lifetime;
        let before = accounting
            .sampled_owned_bytes
            .saturating_add(accounting.scoped_transient_bytes);
        accounting.replacement_bound_peak_bytes = accounting
            .replacement_bound_peak_bytes
            .max(before.saturating_add(new));
        accounting.scoped_transient_bytes = accounting
            .scoped_transient_bytes
            .saturating_sub(old)
            .saturating_add(new);
        self.sample_allocation_lifetime();
    }

    pub(super) fn record_retained_replacement(&mut self, before: u128, old: u128, new: u128) {
        if !TRACK_ENGINE_LIFETIMES {
            return;
        }
        if old != new {
            self.allocation_lifetime.replacement_bound_peak_bytes =
                self.allocation_lifetime.replacement_bound_peak_bytes.max(
                    before
                        .saturating_add(self.allocation_lifetime.scoped_transient_bytes)
                        .saturating_add(new),
                );
        }
        self.sample_allocation_lifetime();
    }

    pub(in crate::hashlife) fn record_known_allocator_attempt(&mut self, bytes: u128) {
        // This records a logical Vec allocator API call, not a physical malloc.
        self.future_state
            .admission
            .record_phase_allocation(WorkPhase::OrdinaryExecution, 1, bytes);
    }

    pub(super) fn record_node_allocation_receipt(&mut self, receipt: NodeAllocationReceipt) {
        if receipt.attempts != 0 {
            self.future_state.admission.record_phase_allocation(
                WorkPhase::OrdinaryExecution,
                receipt.attempts,
                receipt.bytes,
            );
        }
        if receipt.initialized_words != 0 {
            self.future_state.admission.record_phase_work(
                WorkPhase::OrdinaryExecution,
                PrimitiveWorkV1 {
                    init_word: receipt.initialized_words,
                    ..PrimitiveWorkV1::default()
                },
            );
        }
    }

    pub(super) fn record_probe_table_receipt(&mut self, receipt: ProbeWorkReceipt) {
        self.future_state
            .admission
            .record_probe_receipt(WorkPhase::OrdinaryExecution, receipt);
    }
}
