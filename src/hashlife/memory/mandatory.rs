use super::{HashLifeEngine, wide_allocated_bytes};
use crate::hashlife::cache_lifecycle::CacheStorageLifecycle;

impl HashLifeEngine {
    /// Both mandatory boundaries use the same preflight. Only release optional
    /// mappings when their exact accounted storage makes the full original
    /// reservation fit; mandatory identity and active work are untouched.
    #[cfg_attr(
        all(feature = "future-memory-audit", feature = "resumable-gc"),
        track_caller
    )]
    pub(in crate::hashlife) fn ensure_mandatory_reservation(&mut self, bytes: u128) -> bool {
        let retained = wide_allocated_bytes(self.allocated_bytes());
        let transient = self.allocation_transient_reserved;
        let limit = self.allocation_hard_limit;
        let fits = |retained: u128| {
            retained
                .checked_add(transient)
                .and_then(|used| used.checked_add(bytes))
                .is_some_and(|projected| projected <= limit)
        };
        if fits(retained) {
            return true;
        }
        let releasable = self.canonical_caches.releasable_mapping_bytes();
        let canonical_sufficient =
            releasable != 0 && retained.checked_sub(releasable).is_some_and(fits);
        let secondary = self.result_caches.releasable_secondary_bytes();
        let secondary_sufficient = secondary != 0
            && retained
                .checked_sub(releasable)
                .and_then(|after| after.checked_sub(secondary))
                .is_some_and(fits);
        #[cfg(feature = "pressure-result-reclaim")]
        let result_sufficient = {
            let result_bytes = self.result_caches.allocated_bytes() as u128;
            result_bytes != 0
                && retained
                    .checked_sub(releasable)
                    .and_then(|after| after.checked_sub(result_bytes))
                    .is_some_and(fits)
        };
        #[cfg(not(feature = "pressure-result-reclaim"))]
        let result_sufficient = false;
        if !canonical_sufficient && !secondary_sufficient && !result_sufficient {
            return self.reject_allocation(bytes);
        }
        if releasable != 0 {
            self.canonical_caches
                .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage, false);
        }
        if !canonical_sufficient && secondary_sufficient {
            self.result_caches.release_secondary_storage();
        }
        #[cfg(feature = "pressure-result-reclaim")]
        if !canonical_sufficient && !secondary_sufficient {
            self.result_caches
                .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage);
            if self.scheduler_active {
                self.result_caches.suppress_resident_jump_cache = true;
            }
        }
        if !fits(wide_allocated_bytes(self.allocated_bytes())) {
            return self.reject_allocation(bytes);
        }
        true
    }
}
