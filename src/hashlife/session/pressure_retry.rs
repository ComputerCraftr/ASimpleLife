//! Safepoint-only cleanup after a rolled-back, memory-limited large jump.
#[cfg(test)]
use super::{BitGrid, HashLifeEngine, RequiredExt};
use super::{HashLifeAdvanceError, HashLifeSession};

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
    use super::{BitGrid, HashLifeAdvanceError, HashLifeEngine, HashLifeSession, RequiredExt};
    #[cfg(all(feature = "pressure-dense-active", feature = "pressure-shape-trim"))]
    use crate::hashlife::HashLifeLimits;
    use crate::hashlife::{HashLifeAllocationClass, HashLifeAllocationFailure};
    use std::sync::{Arc, atomic::AtomicBool};

    #[cfg(all(feature = "pressure-dense-active", feature = "pressure-shape-trim"))]
    #[test]
    fn mark_only_pressure_trims_idle_answers_and_advances_at_the_same_cap() {
        let old = crate::generators::random_soup(64, 64, 37, 0x7192);
        let current = crate::generators::random_soup(64, 64, 37, 0x7193);
        let expected = crate::life::step_grid(&current);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&old).or_invariant("old board");
        session
            .try_load_grid(&current)
            .or_invariant("current board");
        session
            .engine
            .active_jump_results
            .try_reserve_for_metered(0, 131_072)
            .0
            .or_invariant("idle answer pages");
        let active_before = session.engine.active_jump_results.allocated_bytes();
        let cap = session.allocated_bytes();
        let root = session.current_root.or_invariant("root");
        let epoch = session.engine.arena_epoch;
        // Temporarily remove the exact mandatory table to force its existing
        // allocation-free repack guard to fail, then restore it unchanged.
        let shape_index = std::mem::take(&mut session.engine.canonical_caches.shape_intern);
        assert_eq!(session.engine.canonical_caches.shape_intern.capacity(), 0);
        assert!(session.allocated_bytes() >= cap - cap / 5);
        session
            .engine
            .maybe_garbage_collect_with_budget("budget_pressure", cap);
        assert_eq!(session.engine.stats.gc.gc_reason, "budget_pressure");
        assert!(session.engine.stats.gc.nodes_after_mark > 0);
        assert!(
            session.engine.stats.gc.nodes_before_mark > session.engine.stats.gc.nodes_after_mark
        );
        assert_eq!(
            session.engine.stats.gc.nodes_before_compact,
            session.engine.stats.gc.nodes_after_compact
        );
        assert_eq!(session.engine.arena_epoch, epoch);
        assert_eq!(session.current_root, Some(root));
        let active_after = session.engine.active_jump_results.allocated_bytes();
        assert!(active_after < active_before);
        assert_eq!(
            session.engine.stats.gc.gc_cache_bytes_released,
            active_before - active_after
        );
        session.engine.canonical_caches.shape_intern = shape_index;
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: cap,
            hard_memory_bytes: cap,
        });
        let before_advance = session.allocated_bytes();
        let retries = session.engine.allocation_lifetime.pressure_retries;
        session.advance_root(1).or_invariant("same-cap advance");
        assert_eq!(session.engine.allocation_lifetime.pressure_retries, retries);
        assert_eq!(session.generation(), 1);
        let active_repurchase = session.engine.active_jump_results.allocated_bytes();
        assert!(active_repurchase > active_after);
        assert!(session.allocated_bytes() <= cap);
        assert_eq!(
            session.sample_grid().or_invariant("advanced cells"),
            expected
        );
        eprintln!(
            "cap={cap} active_before={active_before} active_after={active_after} before_advance={before_advance} retained_after_advance={} active_after_advance={}",
            session.allocated_bytes(),
            active_repurchase
        );
    }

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
        check_compaction(true, 0x8a4d_41c2);
    }

    #[cfg(feature = "pressure-shape-trim")]
    #[test]
    fn ordinary_compaction_releases_shape_tail_and_keeps_published_board() {
        check_compaction(false, 0x72aa_0921);
    }

    #[cfg(feature = "pressure-shape-trim")]
    fn check_compaction(retry: bool, seed: u64) {
        let large = crate::generators::random_soup(512, 512, 37, seed);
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
        if retry {
            session.checkpoint_epoch = u64::MAX;
            let sample = *session.signature_checkpoint().or_invariant("before retry");
            let bounds = session.try_bounds().or_invariant("before retry bounds");
            assert_eq!(sample.identity.epoch, u64::MAX);
            session.reclaim_failed_jump();
            assert_eq!(session.previous_root, session.current_root);
            assert!(session.sampled_checkpoint.is_none());
            assert!(session.sampled_bounds.is_none());
            let after = *session.signature_checkpoint().or_invariant("after retry");
            assert_eq!(after.identity.epoch, 0);
            assert_ne!(after.identity, sample.identity);
            assert_eq!(after.origin, sample.origin);
            assert_eq!(after.generation, sample.generation);
            assert_eq!(after.population, sample.population);
            assert_eq!(
                session.try_bounds().or_invariant("after retry bounds"),
                bounds
            );
        } else {
            session
                .engine
                .maybe_garbage_collect_with_budget("root_changed", u128::MAX);
            session.current_root = session.engine.retained_roots.last().copied();
        }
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
}
