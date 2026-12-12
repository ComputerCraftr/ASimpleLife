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
    pub(super) fn ensure_mandatory_reservation(&mut self, bytes: u128) -> bool {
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
        if releasable == 0
            || retained
                .checked_sub(releasable)
                .is_none_or(|after| !fits(after))
        {
            return self.reject_allocation(bytes);
        }
        self.canonical_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage, false);
        if !fits(wide_allocated_bytes(self.allocated_bytes())) {
            return self.reject_allocation(bytes);
        }
        true
    }
}
