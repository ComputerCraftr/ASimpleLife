//! Safepoint-only cleanup after a rolled-back, memory-limited large jump.
use super::*;

impl HashLifeSession {
    pub(super) fn pressure_retry_next_cap(&mut self, previous: u32) -> u32 {
        self.engine.allocation_lifetime.pressure_retries = self
            .engine
            .allocation_lifetime
            .pressure_retries
            .saturating_add(1);
        previous - 1
    }

    pub(super) fn pressure_retry_is_admitted(&self) -> bool {
        self.engine.allocation_lifetime.pressure_denied
            && self.engine.at_gc_safepoint()
            && self.current_root.is_some()
            && self.engine.retained_roots.len() <= 1
    }

    pub(super) fn reclaim_failed_jump(&mut self) {
        // The failed transaction has already restored its committed root.
        // No in-flight scheduler result survives at this safepoint.
        debug_assert!(self.engine.at_gc_safepoint());
        self.engine.active_jump_results.release_storage();
        self.engine.release_optional_cache_storage();
        if let Some(root) = self.current_root {
            self.engine.record_retained_root(root);
        } else {
            self.engine.retained_roots.clear();
        }
        let epoch = self.engine.arena_epoch;
        self.engine
            .maybe_garbage_collect_with_budget("root_changed", self.limits.hard_memory_bytes);
        self.current_root = self.engine.retained_roots.last().copied();
        if self.engine.arena_epoch != epoch {
            self.previous_root = self.current_root;
            self.checkpoint_epoch = self.checkpoint_epoch.wrapping_add(1);
            self.clear_cached_samples();
        }
        self.memory_budget.sync_retained(self.allocated_bytes());
    }

    pub(super) fn pressure_retry_cancellation(
        &self,
        starting_generation: u64,
        requested_delta: u64,
    ) -> Option<HashLifeAdvanceError> {
        self.engine
            .advance_cancellation
            .as_ref()
            .is_some_and(|tokens| {
                tokens
                    .iter()
                    .any(|token| token.load(std::sync::atomic::Ordering::Relaxed))
            })
            .then_some(HashLifeAdvanceError::Cancelled {
                starting_generation,
                requested_delta,
                completed_generations: self.current_generation - starting_generation,
                reached_generation: self.current_generation,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hashlife::{HashLifeAllocationClass, HashLifeAllocationFailure};
    use std::sync::{Arc, atomic::AtomicBool};

    #[test]
    fn denial_classification_requires_real_budget_pressure() {
        let mut engine = HashLifeEngine::default();
        let retained = engine.allocated_bytes() as u128;
        engine.begin_allocation_transaction(retained);
        assert!(!engine.reserve_transient_bytes(1));
        assert!(engine.allocation_lifetime.pressure_denied);
        assert!(engine.take_allocation_failure().is_some());
        engine.begin_allocation_transaction(u128::MAX);
        assert!(!engine.reject_allocation(1));
        assert!(!engine.allocation_lifetime.pressure_denied);
        assert!(engine.take_allocation_failure().is_some());
        engine.begin_allocation_transaction(retained);
        assert!(!engine.reject_allocation(1));
        assert!(!engine.allocation_lifetime.pressure_denied);
        assert!(engine.take_allocation_failure().is_some());
        engine.begin_allocation_transaction(retained);
        assert!(!engine.reject_allocation(u128::MAX));
        assert!(!engine.allocation_lifetime.pressure_denied);
        assert!(engine.take_allocation_failure().is_some());
    }

    #[test]
    fn retry_reclamation_preserves_committed_board_and_releases_active_storage() {
        let original = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1), (41, 29)]);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&original).or_invariant("load");
        crate::hashlife::memory::tests::reserve_active_fixture(&mut session.engine, 0)
            .or_invariant("active capacity");
        let before = session.engine.active_jump_results.allocated_bytes();
        session.reclaim_failed_jump();
        assert!(session.engine.active_jump_results.allocated_bytes() < before);
        assert_eq!(session.generation(), 0);
        assert_eq!(
            session.sample_grid().or_invariant("retained board"),
            original
        );
        assert!(session.engine.at_gc_safepoint());
    }

    #[test]
    fn injected_failure_and_cancellation_are_not_pressure_retries() {
        let original = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&original).or_invariant("load");
        session.configure_allocation_failure(Some(HashLifeAllocationFailure {
            class: HashLifeAllocationClass::ArenaGrowth,
            ordinal: 1,
        }));
        assert!(matches!(
            session.advance_root(8),
            Err(HashLifeAdvanceError::AllocationFailed {
                completed_generations: 0,
                ..
            })
        ));
        assert_eq!(session.generation(), 0);
        assert_eq!(
            session.sample_grid().or_invariant("unmodified board"),
            original
        );
        let cancel = Arc::new(AtomicBool::new(true));
        session.engine.advance_cancellation = Some([cancel.clone(), cancel]);
        assert!(matches!(
            session.pressure_retry_cancellation(0, 8),
            Some(HashLifeAdvanceError::Cancelled {
                completed_generations: 0,
                ..
            })
        ));
    }
    #[cfg(feature = "pressure-shape-trim")]
    #[test]
    fn compacted_retry_releases_dead_shape_segments_and_keeps_snapshot() {
        let large = crate::generators::random_soup(512, 512, 37, 0x8a4d_41c2);
        let small = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&large).or_invariant("large load");
        session
            .try_load_grid(&small)
            .or_invariant("replacement load");
        let before = session.engine.canonical_caches.shapes.allocated_bytes();
        let epoch = session.engine.arena_epoch;
        // Several physical nodes can share one D4 record. Require a second
        // canonical segment before exercising physical tail release.
        assert!(session.engine.canonical_caches.shapes.len() > 4096);
        session.reclaim_failed_jump();
        assert!(session.engine.arena_epoch > epoch, "fixture must compact");
        assert!(session.engine.canonical_caches.shapes.allocated_bytes() < before);
        assert!(
            session.engine.stats.gc.gc_engine_slice_max_units
                <= crate::hashlife::gc::GC_SLICE_UNITS
        );
        assert_eq!(session.sample_grid().or_invariant("exact board"), small);
        let mut snapshot = Vec::new();
        assert!(
            session
                .write_binary_snapshot(&mut snapshot)
                .or_invariant("snapshot")
        );
        let mut restored = HashLifeSession::new();
        restored
            .load_binary_snapshot_reader(snapshot.as_slice())
            .or_invariant("reload");
        assert_eq!(restored.sample_grid().or_invariant("restored board"), small);
    }
    #[cfg(feature = "pressure-shape-trim")]
    #[test]
    fn ordinary_compaction_releases_shape_tail_and_keeps_published_board() {
        let large = crate::generators::random_soup(256, 256, 37, 0x72aa_0921);
        let small = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&large).or_invariant("large load");
        session
            .try_load_grid(&small)
            .or_invariant("replacement load");
        let before = session.engine.canonical_caches.shapes.allocated_bytes();
        let epoch = session.engine.arena_epoch;
        session
            .engine
            .maybe_garbage_collect_with_budget("root_changed", u128::MAX);
        assert!(session.engine.arena_epoch > epoch, "fixture must compact");
        session.current_root = session.engine.retained_roots.last().copied();
        assert!(session.engine.canonical_caches.shapes.allocated_bytes() < before);
        assert!(
            session.engine.stats.gc.gc_engine_slice_max_units
                <= crate::hashlife::gc::GC_SLICE_UNITS
        );
        assert_eq!(session.sample_grid().or_invariant("published cells"), small);
        let mut snapshot = Vec::new();
        assert!(
            session
                .write_binary_snapshot(&mut snapshot)
                .or_invariant("snapshot")
        );
        let mut restored = HashLifeSession::new();
        restored
            .load_binary_snapshot_reader(snapshot.as_slice())
            .or_invariant("reload");
        assert_eq!(restored.sample_grid().or_invariant("restored cells"), small);
    }
}
