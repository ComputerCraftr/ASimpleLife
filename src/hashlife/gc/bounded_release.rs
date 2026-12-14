//! Exclusive weak-owner invalidation followed by bounded segmented-page release.
use super::{CacheStorageLifecycle, HashLifeEngine};

impl HashLifeEngine {
    /// Release at most one bounded slice of drained active-answer storage.
    /// Return whether the slice consumed work, even if it freed no bytes.
    /// A live answer defers trimming without using the scheduler's budget.
    /// Call only after a pressure decision at a GC safepoint.
    #[cfg(all(feature = "pressure-dense-active", feature = "pressure-shape-trim"))]
    pub(in crate::hashlife) fn trim_idle_active_storage(&mut self) -> bool {
        debug_assert!(self.at_gc_safepoint());
        let before = self.active_jump_results.allocated_bytes();
        let report = self.active_jump_results.trim_idle_storage();
        self.stats.gc.record_cache_slices(report);
        let freed = before.saturating_sub(self.active_jump_results.allocated_bytes());
        self.stats.gc.gc_cache_bytes_released =
            self.stats.gc.gc_cache_bytes_released.saturating_add(freed);
        report.count != 0
    }

    /// The caller owns the session and has not started mandatory filtering.
    /// Emptying every weak owner first makes an interrupted page release safe.
    #[cfg(any(
        feature = "reserved-gc-step",
        all(test, feature = "segmented-transform-storage")
    ))]
    pub(in crate::hashlife) fn begin_bounded_optional_release(&mut self) {
        self.result_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage);
        self.begin_owned_optional_release();
        #[cfg(feature = "pressure-dense-active")]
        self.active_jump_results.begin_bounded_release();
    }

    /// Owned cursor only: active shards are released by later polls before
    /// mandatory indexes can be filtered. Cancellation leaves their rows live.
    pub(in crate::hashlife) fn begin_owned_optional_release(&mut self) {
        self.canonical_caches
            .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage, false);
        self.embed_layout_cache = std::collections::HashMap::new();
        self.begin_bounded_transform_release();
        self.release_future_state();
        #[cfg(not(feature = "pressure-dense-active"))]
        self.active_jump_results.release_storage();
    }

    pub(in crate::hashlife) fn release_optional_pages_slice(
        &mut self,
        budget: &mut usize,
        result_cursor: &mut u8,
        shard_cursor: &mut usize,
    ) -> bool {
        if !self
            .result_caches
            .release_owned_result_slice(result_cursor, budget)
        {
            return false;
        }
        #[cfg(feature = "pressure-dense-active")]
        {
            self.active_jump_results
                .release_owned_shard(shard_cursor, budget)
                && self.release_transform_pages_slice(budget)
                && self.active_jump_results.release_pages_slice(budget)
        }
        #[cfg(not(feature = "pressure-dense-active"))]
        {
            let _ = shard_cursor;
            self.release_transform_pages_slice(budget)
        }
    }
}

#[cfg(all(test, feature = "segmented-transform-storage"))]
mod tests {
    use super::HashLifeEngine;
    use crate::RequiredExt;

    #[test]
    fn interrupted_page_release_leaves_a_usable_exact_engine() {
        let mut engine = HashLifeEngine::default();
        engine.begin_allocation_transaction(u128::MAX);
        let root = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        engine.ensure_packed_transform_state();
        engine
            .transform_state
            .nodes
            .try_reserve_exact(8192)
            .or_invariant("transform pages");
        engine
            .transform_state
            .packed_roots
            .try_reserve_exact(8192)
            .or_invariant("root pages");
        assert_eq!(engine.take_allocation_failure(), None);
        let epoch = engine.arena_epoch;
        let before = engine.allocated_bytes();
        engine.begin_bounded_optional_release();
        assert_eq!(engine.transform_state.nodes.len(), 0);
        let mut one = 1;
        let mut result_cursor = 9;
        let mut shard_cursor = usize::MAX;
        assert!(!engine.release_optional_pages_slice(
            &mut one,
            &mut result_cursor,
            &mut shard_cursor
        ));
        assert_eq!(one, 0);
        assert!(engine.allocated_bytes() < before);
        // Dropping the cursor here models cancellation before publication.
        engine.ensure_packed_transform_state();
        assert_eq!(engine.transform_state.nodes.len(), 2);
        assert_eq!(engine.arena_epoch, epoch);
        assert!(engine.node_cell_alive(root, 0, 0, 0, 0));
        assert!(!engine.node_cell_alive(root, 0, 0, 1, 0));
        assert_eq!(engine.take_allocation_failure(), None);
    }
}
