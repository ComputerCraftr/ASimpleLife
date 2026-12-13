#[cfg(any(feature = "reserved-gc-step", feature = "gc-between-jumps"))]
mod advance_error;
#[cfg(feature = "reserved-gc-step")]
pub(super) mod reserved_step;
use super::*;

#[cfg(feature = "resumable-gc")]
mod shape_reclaim;
#[cfg(feature = "resumable-gc")]
pub(super) use shape_reclaim::ShapeReclaimCursor;
#[cfg(feature = "gc-between-jumps")]
mod jump_entry;
#[cfg(all(test, feature = "resumable-gc"))]
mod shape_tests;
#[cfg(feature = "resumable-gc")]
mod tail;
#[cfg(feature = "resumable-gc")]
mod tail_advance;
#[cfg(feature = "resumable-gc")]
pub use crate::hashlife::gc::shape_mark::HashLifeShapeMarkPoll;
#[cfg(feature = "resumable-gc")]
pub use shape_reclaim::{HashLifeShapeReclaimPoll, HashLifeShapeReclamation};
#[cfg(feature = "resumable-gc")]
pub use tail::{HashLifeOwnedTailReclamation, HashLifeTailPoll, HashLifeTailReclamation};
#[cfg(feature = "resumable-gc")]
pub use tail_advance::{HashLifeAdvancePoll, HashLifeOwnedAdvance};

impl HashLifeSession {
    pub fn execution_stats(&self) -> HashLifeExecutionStats {
        let materialization = self.engine.stats.materialization;
        HashLifeExecutionStats {
            allocated_bytes: wide_allocated_bytes(self.engine.allocated_bytes()),
            nodes: self.engine.node_count(),
            arena_epoch: self.engine.arena_epoch,
            gc_runs: self.engine.stats.gc.gc_runs,
            #[cfg(feature = "resumable-gc")]
            reclaimed_slot_reuses: self.engine.node_columns.slot_revision(),
            #[cfg(feature = "resumable-gc")]
            last_gc_reason: self.engine.stats.gc.gc_reason,
            #[cfg(feature = "resumable-gc")]
            gc_nodes_before_mark: self.engine.stats.gc.nodes_before_mark,
            #[cfg(feature = "resumable-gc")]
            gc_nodes_after_mark: self.engine.stats.gc.nodes_after_mark,
            #[cfg(feature = "resumable-gc")]
            gc_cache_bytes_released: self.engine.stats.gc.gc_cache_bytes_released,
            dependency_stalls: self.engine.stats.scheduler.dependency_stalls,
            materializations: materialization.session_full_grid_materializations
                + materialization.embedded_result_full_extractions
                + materialization.clipped_viewport_extractions
                + materialization.checkpoint_cell_materializations
                + materialization.oracle_confirmation_materializations,
            candidate_lanes: self.engine.stats.simd.kernel.candidate_lanes,
            portable_vector_lanes: self.engine.stats.simd.kernel.portable_vector_lanes,
            vectorized_structural_lanes: self.engine.stats.simd.kernel.vectorized_structural_lanes,
            scalar_fallback_lanes: self.engine.stats.simd.kernel.scalar_fallback_lanes,
            native_avx2_lanes: self.engine.stats.simd.kernel.native_avx2_lanes,
            native_neon_lanes: self.engine.stats.simd.kernel.native_neon_lanes,
            d4_candidate_lanes: self.engine.stats.simd.kernel.d4_candidate_lanes,
            native_d4_candidate_lanes: self.engine.stats.simd.kernel.native_d4_candidate_lanes,
            native_d4_prefix_compare_lanes: self
                .engine
                .stats
                .simd
                .kernel
                .native_d4_prefix_compare_lanes,
            native_d4_exact_winner_lanes: self
                .engine
                .stats
                .simd
                .kernel
                .native_d4_exact_winner_lanes,
            swar_control_groups: self.engine.stats.simd.kernel.swar_control_groups,
            native_avx2_control_groups: self.engine.stats.simd.kernel.native_avx2_control_groups,
            native_neon_control_groups: self.engine.stats.simd.kernel.native_neon_control_groups,
        }
    }

    #[cfg(feature = "future-memory-audit")]
    pub(crate) fn trace_memory(&self, phase: &str) {
        if std::env::var_os("ASL_TRACE_HASHLIFE_MEMORY").as_deref()
            != Some(std::ffi::OsStr::new("1"))
        {
            return;
        }
        let a = &self.engine.allocation_lifetime;
        eprintln!(
            "hashlife_memory phase={phase} generation={} retained_bytes={} hard_bytes={} soft_bytes={} sampled_peak_bytes={} reservation_bound_peak_bytes={} scoped_total_peak_bytes={} scoped_transient_peak_bytes={} coverage_complete={}",
            self.generation(),
            self.allocated_bytes(),
            self.limits.hard_memory_bytes,
            self.limits.soft_memory_bytes,
            a.sampled_owned_peak_bytes,
            a.reservation_bound_peak_bytes,
            a.scoped_total_peak_bytes,
            a.scoped_transient_peak_bytes,
            a.lifetime_coverage_complete
        );
        #[cfg(feature = "pressure-jump-backoff")]
        eprintln!(
            "hashlife_pressure_retries phase={phase} count={}",
            a.pressure_retries
        );
        if let Some((canonical, secondary, resident_jump)) = a.last_denial_reclaimable {
            eprintln!(
                "hashlife_denial_reclaimable phase={phase} canonical={canonical} secondary={secondary} resident_jump={resident_jump}"
            );
        }
        let e = &self.engine;
        eprintln!(
            "hashlife_reclamation phase={phase} gc_runs={} nodes_before_compact={} nodes_after_compact={}",
            e.stats.gc.gc_runs, e.stats.gc.nodes_before_compact, e.stats.gc.nodes_after_compact,
        );
        #[cfg(feature = "resumable-gc")]
        eprintln!(
            "hashlife_reuse phase={phase} reclaimed_slot_reuses={} cache_bytes_released={}",
            e.node_columns.slot_revision(),
            e.stats.gc.gc_cache_bytes_released,
        );
        let constraint = e.stats.scheduler.constraint_separator;
        eprintln!(
            "hashlife_constraint phase={phase} child_opens={} enabled={} attempts={} hits={} refusals={} deep_attempts={} deep_hits={} variables={} factors={} seam_factors={} variable_reads={} tasks={} jump_hits={} symmetric_jump_hits={}",
            e.node_columns.quadrant_reads(),
            e.future_state.experimental.constraint_separator.enabled,
            constraint.attempts,
            constraint.hits,
            constraint.refusals,
            constraint.deep_attempts,
            constraint.deep_hits,
            constraint.variables,
            constraint.life_factors,
            constraint.seam_factors,
            constraint.variable_reads,
            e.stats.scheduler.scheduler_tasks,
            e.stats.result_cache.jump_result_cache_hits,
            e.stats.result_cache.symmetric_jump_result_cache_hits,
        );
        eprintln!(
            "hashlife_constraint_deep phase={phase} demand_reads={} demand_factors={} max_width={} successor_reads={} successor_factors={} transports={} derivative={} memo_hits={} transposed_hits={}",
            constraint.demand_reads,
            constraint.demand_factors,
            constraint.demand_max_width,
            constraint.successor_reads,
            constraint.successor_factors,
            constraint.transports,
            constraint.last_derivative,
            constraint.deep_memo_hits,
            constraint.deep_transposed_hits,
        );
        let t = &e.stats.transform;
        eprintln!(
            "hashlife_d4 phase={phase} authoritative={} pressure_jump_backoff={} shape_rows={} transform_rows={} requests={} resolved_signatures={} orientation_hits={} recursive_hits={} recursive_misses={} materializations={} candidate_requests={} exact_comparisons={} canonical_reconstructions={} oriented_reconstructions={}",
            cfg!(feature = "authoritative-d4"),
            cfg!(feature = "pressure-jump-backoff"),
            e.canonical_caches.shapes.len(),
            e.transform_state.nodes.len(),
            t.orientation_requests,
            t.orientation_resolved_signatures,
            t.orientation_cache_hits,
            t.packed_recursive_transform_hits,
            t.packed_recursive_transform_misses,
            t.packed_cache_result_materializations,
            t.d4_candidate_requests,
            t.d4_exact_comparator_calls,
            e.stats
                .canonical_fallback
                .canonical_transform_root_reconstructions,
            e.stats
                .canonical_fallback
                .oriented_transform_root_reconstructions,
        );
        eprintln!(
            "hashlife_projected_frames phase={phase} physical={} nonidentity={} recursive_nonidentity={}",
            e.stats.scheduler.frames.projected_physical_lanes,
            e.stats.scheduler.frames.projected_nonidentity_lanes,
            e.stats.scheduler.frames.recursive_nonidentity_lanes,
        );
        #[cfg(feature = "packed-eight-crop")]
        eprintln!(
            "hashlife_eight_tick phase={phase} crops={}",
            e.stats.scheduler.frames.eight_tick_crops
        );
        eprintln!(
            "hashlife_grouped_owner phase={phase} probes={} fallbacks={}",
            e.stats.scheduler.frames.grouped_owned_probes,
            e.stats.scheduler.frames.grouped_owned_fallbacks,
        );
        eprintln!(
            "hashlife_framed_publications phase={phase} count={} physical_child_labels={} packed_nibble_reuses={} uniform_parent_owners={}",
            e.stats.scheduler.frames.framed_publications,
            e.stats.scheduler.frames.physical_child_labels,
            e.stats.scheduler.frames.packed_nibble_reuses,
            e.stats.scheduler.frames.uniform_parent_owners,
        );
        eprintln!(
            "hashlife_components phase={phase} nodes={} arena={} node_index={} shapes={} shape_index={} canonical={} transform={} results={} active={} future={} scoped_peak={:?} denial={:?}",
            e.node_count(),
            e.node_columns.allocated_bytes(),
            e.intern.allocated_bytes(),
            e.canonical_shape_rows_allocated_bytes(),
            e.canonical_caches.shape_intern.allocated_bytes(),
            e.canonical_caches.allocated_bytes(),
            e.transform_state.allocated_bytes(),
            e.result_caches.allocated_bytes(),
            e.active_jump_results.allocated_bytes(),
            e.future_state.allocated_bytes(),
            a.scoped_peak_attribution,
            a.last_denial,
        );
    }

    /// Current canonical storage. Sampled peaks may miss short-lived allocations.
    #[cfg(feature = "resumable-gc")]
    pub fn reclamation_stats(&self) -> super::super::HashLifeReclamationStats {
        super::super::HashLifeReclamationStats {
            #[cfg(feature = "future-memory-audit")]
            last_denial: self.engine.allocation_lifetime.last_denial,
            reclaimed_shape_row_reuses: self.engine.canonical_caches.shape_reuse_revision,
            canonical_shape_rows: self.engine.canonical_caches.shapes.len(),
            canonical_shape_index_entries: self.engine.canonical_caches.shape_intern.len(),
            canonical_shape_index_capacity: self.engine.canonical_caches.shape_intern.capacity(),
            canonical_shape_index_bytes: self
                .engine
                .canonical_caches
                .shape_intern
                .allocated_bytes(),
            #[cfg(feature = "future-memory-audit")]
            engine_sampled_owned_peak_bytes: self
                .engine
                .allocation_lifetime
                .sampled_owned_peak_bytes,
            #[cfg(feature = "future-memory-audit")]
            engine_scoped_total_peak_bytes: self.engine.allocation_lifetime.scoped_total_peak_bytes,
            #[cfg(feature = "future-memory-audit")]
            engine_lifetime_coverage_complete: self
                .engine
                .allocation_lifetime
                .lifetime_coverage_complete,
        }
    }

    /// Advance a best-effort optional-cache eviction pass by one bounded slice.
    /// Cache activity between calls may repopulate entries.
    #[cfg(feature = "resumable-gc")]
    pub fn poll_gc_reclamation(&mut self) -> bool {
        self.engine.poll_incremental_cache_reclamation()
    }

    /// Begin bounded optional-cache reclamation at a committed boundary.
    /// The returned guard holds exclusive access to this session until dropped.
    #[cfg(feature = "resumable-gc")]
    pub fn begin_gc_reclamation(&mut self) -> Option<super::super::HashLifeReclamation<'_>> {
        self.engine.begin_quiescent_reclamation()
    }

    /// Perform at most one bounded marking slice at a committed boundary.
    /// Returns the live-node count when the current graph has been marked.
    /// A later graph change restarts marking before its result can be reused.
    #[cfg(feature = "resumable-gc")]
    pub fn poll_gc_mark(&mut self) -> Option<usize> {
        self.engine.poll_incremental_mark()
    }

    /// Reserve reusable canonical-mark workspace before entering a polling window.
    /// The reservation is charged to the current hard limit and does not mark rows.
    #[cfg(feature = "resumable-gc")]
    pub fn reserve_gc_shape_workspace(&mut self, max_shape_rows: usize) -> bool {
        if self.pending_shape_reclaim.is_some() {
            return false;
        }
        let reserved = self
            .engine
            .reserve_shape_mark_workspace(max_shape_rows, self.limits.hard_memory_bytes);
        self.memory_budget.sync_retained(self.allocated_bytes());
        reserved
    }

    /// Poll one bounded canonical-shape reachability slice against the current
    /// committed root. The result is observational and publishes no free IDs.
    #[cfg(feature = "resumable-gc")]
    pub fn poll_gc_shape_mark(&mut self) -> HashLifeShapeMarkPoll {
        if self.engine.retained_roots.first().copied() != self.current_root {
            return HashLifeShapeMarkPoll::Unavailable;
        }
        let result = self
            .engine
            .poll_incremental_shape_mark(self.limits.hard_memory_bytes);
        self.memory_budget.sync_retained(self.allocated_bytes());
        result
    }

    /// Exclusively filter dead canonical rows after a completed current mark.
    /// Published free rows are not yet consumed by normal allocation.
    #[cfg(feature = "resumable-gc")]
    pub fn begin_gc_shape_reclamation(&mut self) -> Option<HashLifeShapeReclamation<'_>> {
        shape_reclaim::begin(self)
    }

    /// Advance one mark slice and report trailing arena segments containing no
    /// live nodes. The count is a candidate, not published reclamation, and is
    /// does not itself authorize release and must be revalidated before use.
    #[cfg(feature = "resumable-gc")]
    pub fn poll_gc_dead_tail_segments(&mut self) -> Option<usize> {
        self.engine.poll_incremental_dead_tail()
    }

    /// Begin exclusive, nonmoving reclamation of a completed marked dead tail.
    /// The guard holds the session borrow across polls. Dropping it cancels
    /// remaining work; an already published cutoff remains valid.
    #[cfg(feature = "resumable-gc")]
    pub fn begin_gc_dead_tail_reclamation(&mut self) -> Option<HashLifeTailReclamation<'_>> {
        tail::begin(self)
    }

    /// Move this session into an exclusive continuation that can be polled
    /// across event-loop turns and cancelled by taking the session back.
    #[cfg(feature = "resumable-gc")]
    pub fn into_gc_dead_tail_reclamation(self) -> HashLifeOwnedTailReclamation {
        tail::begin_owned(self)
    }

    /// Move this session into an opt-in advance continuation. GC preparation
    /// yields between bounded polls. A current reserved-step admission can
    /// also advance packed tiles incrementally; otherwise Life uses the
    /// existing synchronous scheduler.
    #[cfg(feature = "resumable-gc")]
    pub fn into_polled_advance(self, generations: u64) -> HashLifeOwnedAdvance {
        tail_advance::begin(self, generations, None)
    }

    /// As `into_polled_advance`, with pause and shutdown tokens checked between
    /// GC slices and passed to the existing interruptible Life advance.
    #[cfg(feature = "resumable-gc")]
    pub fn into_polled_advance_interruptible(
        self,
        generations: u64,
        pause: std::sync::Arc<std::sync::atomic::AtomicBool>,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> HashLifeOwnedAdvance {
        tail_advance::begin(self, generations, Some([pause, stop]))
    }

    /// Reclaim only at a committed boundary, before a transaction reserves new storage.
    pub(super) fn collect_before_allocation(&mut self) {
        let epoch = self.engine.arena_epoch;
        self.current_root = self.engine.maybe_collect_active_run(
            self.current_root,
            self.limits.soft_memory_bytes,
            self.limits.hard_memory_bytes,
        );
        if self.engine.arena_epoch != epoch {
            self.previous_root = self.current_root;
            self.checkpoint_epoch = self.checkpoint_epoch.wrapping_add(1);
            self.clear_cached_samples();
        }
        self.memory_budget.sync_retained(self.allocated_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn empty_optional_table_releases_in_one_foreground_poll() {
        let mut session = HashLifeSession::new();
        session
            .engine
            .result_caches
            .bounds
            .try_reserve(16_384)
            .or_invariant("cache reserves");
        let bytes = session.engine.result_caches.bounds.allocated_bytes();
        assert!(bytes > 0);
        assert!(session.poll_gc_reclamation());
        assert_eq!(session.engine.result_caches.bounds.allocated_bytes(), 0);
        assert!(session.execution_stats().gc_cache_bytes_released >= bytes);
        assert!(
            session.engine.stats.gc.gc_cache_slice_max_units <= crate::hashlife::gc::GC_SLICE_UNITS
        );
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn public_reclamation_polls_and_cancellation_preserves_session() {
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]))
            .or_invariant("block loads");
        let root = session.current_root.or_invariant("root exists");
        let expected = session.engine.node_bounds(root, 0, 0);
        session
            .engine
            .result_caches
            .bounds
            .try_reserve(16_384)
            .or_invariant("cache reserves");
        let (min_x, min_y, max_x, max_y) = expected.or_invariant("block has bounds");
        session
            .engine
            .result_caches
            .bounds
            .try_insert(
                root,
                super::super::super::RelativeBounds {
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                },
            )
            .or_invariant("cache entry inserts");
        let cache_bytes = session.engine.result_caches.bounds.allocated_bytes();
        {
            let mut reclaim = session
                .begin_gc_reclamation()
                .or_invariant("committed boundary");
            assert!(!reclaim.poll());
        }
        assert_eq!(session.sample_cell(0, 0), Some(true));
        let mut polls = 0;
        {
            let mut reclaim = session
                .begin_gc_reclamation()
                .or_invariant("restart boundary");
            while !reclaim.poll() {
                polls += 1;
                assert!(polls < 1000);
            }
            assert!(reclaim.poll());
        }
        assert!(polls > 1);
        assert!(session.engine.result_caches.bounds.get(&root).is_none());
        assert_eq!(session.engine.result_caches.bounds.allocated_bytes(), 0);
        assert!(session.execution_stats().gc_cache_bytes_released >= cache_bytes);
        assert_eq!(session.engine.node_bounds(root, 0, 0), expected);
        session
            .advance_root(1)
            .or_invariant("advance after reclamation");
        assert_eq!(session.sample_cell(0, 0), Some(true));
        assert!(
            session.engine.stats.gc.gc_cache_slice_max_units <= crate::hashlife::gc::GC_SLICE_UNITS
        );
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn persistent_reclamation_preserves_fresh_cache_entries() {
        let mut session = HashLifeSession::new();
        let root = session.engine.dead_leaf;
        session
            .engine
            .result_caches
            .bounds
            .try_reserve(16_384)
            .or_invariant("cache reserves");
        let old = super::super::super::RelativeBounds {
            min_x: 0,
            min_y: 0,
            max_x: 0,
            max_y: 0,
        };
        session
            .engine
            .result_caches
            .bounds
            .try_insert(root, old)
            .or_invariant("old entry inserts");
        assert!(!session.poll_gc_reclamation());
        let fresh = super::super::super::RelativeBounds {
            min_x: 1,
            min_y: 1,
            max_x: 1,
            max_y: 1,
        };
        session
            .engine
            .result_caches
            .bounds
            .try_insert(root, fresh)
            .or_invariant("fresh entry inserts");
        assert!(session.poll_gc_reclamation());
        assert_eq!(session.engine.result_caches.bounds.get(&root), Some(fresh));
        assert!(session.engine.result_caches.bounds.allocated_bytes() > 0);
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn persistent_reclamation_survives_foreground_changes_and_table_release() {
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0), (1, 0), (2, 0)]))
            .or_invariant("blinker loads");
        session
            .engine
            .result_caches
            .bounds
            .try_reserve(16_384)
            .or_invariant("cache reserves");
        let root = session.current_root.or_invariant("root exists");
        let bounds = super::super::super::RelativeBounds {
            min_x: 0,
            min_y: 0,
            max_x: 1,
            max_y: 0,
        };
        session
            .engine
            .result_caches
            .bounds
            .try_insert(root, bounds)
            .or_invariant("cache entry inserts");
        assert!(!session.poll_gc_reclamation());
        session.engine.result_caches.bounds.release_storage();
        session.advance_root(1).or_invariant("foreground advance");
        let mut polls = 0;
        while !session.poll_gc_reclamation() {
            polls += 1;
            assert!(polls < 1000);
        }
        for y in [-1, 0, 1] {
            assert_eq!(session.sample_cell(1, y), Some(true));
        }
        assert_eq!(session.sample_cell(0, 0), Some(false));
        assert!(
            session.engine.stats.gc.gc_cache_slice_max_units <= crate::hashlife::gc::GC_SLICE_UNITS
        );
    }

    #[test]
    fn snapshot_session_parser_uses_remaining_budget_not_whole_limit() {
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]))
            .or_invariant("authoritative fixture loads");
        let before = session
            .export_snapshot_owned()
            .or_invariant("fixture exports");
        session.engine.release_optional_cache_storage();
        session.engine.last_collection.nodes = session.engine.node_count();
        let limits = session.limits();
        session.set_limits(HashLifeLimits {
            hard_memory_bytes: session.allocated_bytes() + 1_024,
            ..limits
        });
        let legacy = b"# hashlife-snapshot v1\ngeneration 0\norigin 0 0\nroot N0@0\nnodes 1\nnode 1 L@0 L@0 L@0 L@0\n";
        let error = session.load_snapshot_reader(&legacy[..]);
        assert!(
            matches!(
                error,
                Err(super::super::super::HashLifeConversionError::AllocationFailed { .. })
            ),
            "parser must reject inadequate remaining scratch budget: {error:?}"
        );
        session.set_limits(limits);
        assert_eq!(
            session
                .export_snapshot_owned()
                .or_invariant("retained state exports"),
            before,
            "failed import changed authoritative semantics"
        );
    }

    #[test]
    fn binary_import_transform_allocation_failure_preserves_root_and_retries() {
        let bytes = crate::hashlife::snapshot::framed_binary_snapshot_fixture();
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]))
            .or_invariant("original state loads");
        session.engine.release_optional_cache_storage();
        session.engine.last_collection.nodes = session.engine.node_count();
        let limits = session.limits();
        session.set_limits(HashLifeLimits {
            hard_memory_bytes: session.allocated_bytes() + 256,
            ..limits
        });
        let before_transforms = session.engine.stats.transform.packed_inverse_transform_hits;
        let result = session.load_binary_snapshot_reader(bytes.as_slice());
        assert!(
            matches!(
                result,
                Err(super::super::super::HashLifeConversionError::AllocationFailed { .. })
            ),
            "expected allocation error: {result:?}"
        );
        assert_eq!(
            session.engine.stats.transform.packed_inverse_transform_hits,
            before_transforms + 1
        );
        assert_eq!(session.sample_cell(0, 0), Some(true));
        assert_eq!(session.generation(), 0);
        session.set_limits(limits);
        session
            .load_binary_snapshot_reader(bytes.as_slice())
            .or_invariant("binary import retry");
        assert_eq!(session.sample_cell(0, 0), Some(false));
        assert_eq!(session.sample_cell(-11, -8), Some(true));
        assert_eq!(session.population_count(), Some(PopulationCount::Exact(1)));
        assert_eq!(session.generation(), 19);
    }

    fn add_unreachable_patterns(engine: &mut HashLifeEngine) {
        for bits in 1..8_192_u32 {
            let children = std::array::from_fn::<_, 4, _>(|quadrant| {
                let cells = std::array::from_fn::<_, 4, _>(|cell| {
                    if bits & (1 << (quadrant * 4 + cell)) == 0 {
                        engine.dead_leaf
                    } else {
                        engine.live_leaf
                    }
                });
                engine.join(cells[0], cells[1], cells[2], cells[3])
            });
            engine.join(children[0], children[1], children[2], children[3]);
        }
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn public_mark_poll_restarts_after_replacement_and_preserves_evolution() {
        let mut session = HashLifeSession::new();
        let cells: Vec<_> = (0..128_i64)
            .flat_map(|y| (0..128_i64).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                crate::hashing::mix64(x.cast_unsigned() | (y.cast_unsigned() << 32)) & 1 != 0
            })
            .collect();
        session
            .try_load_grid(&BitGrid::from_cells(&cells))
            .or_invariant("initial state loads");
        add_unreachable_patterns(&mut session.engine);
        assert_eq!(session.poll_gc_mark(), None);
        let replacement = BitGrid::from_cells(&[(3, 4), (4, 4), (3, 5), (4, 5)]);
        session
            .try_load_grid(&replacement)
            .or_invariant("replacement loads");
        let mut polls = 0;
        let marked = loop {
            polls += 1;
            if let Some(live) = session.poll_gc_mark() {
                break live;
            }
            assert!(polls < 1000);
        };
        assert_eq!(session.engine.mark_live_nodes(), marked);
        let reused_marks: Vec<_> = (0..session.engine.node_count())
            .map(|index| session.engine.node_columns.is_marked(index))
            .collect();
        assert_eq!(session.engine.mark_live_nodes(), marked);
        assert_eq!(
            reused_marks,
            (0..session.engine.node_count())
                .map(|index| session.engine.node_columns.is_marked(index))
                .collect::<Vec<_>>()
        );
        session.advance_root(1).or_invariant("advance succeeds");
        for (x, y) in [(3, 4), (4, 4), (3, 5), (4, 5)] {
            assert_eq!(session.sample_cell(x, y), Some(true));
        }
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    fn checkpoint_identity_rejects_recycled_shell_slot() {
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0)]))
            .or_invariant("initial cell loads");
        let root = session.current_root.or_invariant("root exists");
        let level = session.engine.node_columns.level(root);
        let empty = session.engine.empty(level);
        let old = *session
            .try_signature_checkpoint()
            .or_invariant("checkpoint geometry")
            .or_invariant("checkpoint exists");
        assert_eq!(
            session
                .signature_checkpoint()
                .or_invariant("cached checkpoint")
                .identity,
            old.identity
        );
        let old_slot = usize::try_from(old.identity.root).or_invariant("checkpoint slot fits");
        session.engine.record_retained_root(root);
        session
            .engine
            .maybe_garbage_collect_with_budget("root_changed", u128::MAX);
        assert_eq!(session.engine.stats.gc.gc_reason, "root_changed_mark_only");
        // The free bitmap may choose a lower eligible hole first. Require
        // reuse of the actual checkpoint slot, independent of search order.
        let replacement = (1_u8..16)
            .map(|mask| {
                let child = |bit: u8| if mask & (1 << bit) == 0 { empty } else { root };
                session.engine.join(child(0), child(1), child(2), child(3))
            })
            .find(|id| id.index() == old_slot)
            .or_invariant("fixture must claim the recycled checkpoint slot");
        assert_eq!(
            replacement.index(),
            old_slot,
            "fixture must recycle the checkpoint shell"
        );
        session.current_root = Some(replacement);
        session.checkpoint_level = Some(old.identity.level);
        session.clear_cached_samples();
        let new = *session
            .try_signature_checkpoint()
            .or_invariant("checkpoint geometry")
            .or_invariant("replacement checkpoint");
        assert_eq!(new.identity.root, old.identity.root);
        assert_eq!(new.identity.level, old.identity.level);
        assert_ne!(new.identity, old.identity);
    }

    #[cfg(feature = "resumable-gc")]
    #[test]
    #[ignore = "non-release benchmark: measures opt-in GC polling latency"]
    fn measure_public_mark_poll_latency() {
        use std::time::Instant;

        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0)]))
            .or_invariant("initial state loads");
        add_unreachable_patterns(&mut session.engine);
        let started = Instant::now();
        let mut nanos = Vec::new();
        for cycle in 0..20 {
            let x = if cycle % 2 == 0 { 0_i64 } else { 1_i64 };
            session
                .try_load_grid(&BitGrid::from_cells(&[(x, 0)]))
                .or_invariant("replacement loads");
            loop {
                let before = Instant::now();
                let done = session.poll_gc_mark().is_some();
                nanos.push(before.elapsed().as_nanos());
                assert_eq!(session.sample_cell(x, 0), Some(true));
                if done {
                    break;
                }
            }
        }
        nanos.sort_unstable();
        let p95 = nanos[(nanos.len() * 95).div_ceil(100) - 1];
        println!(
            "mark polls={} p95_ns={} max_ns={} total_ns={} engine_bytes={} max_units={}",
            nanos.len(),
            p95,
            nanos[nanos.len() - 1],
            started.elapsed().as_nanos(),
            session.allocated_bytes(),
            session.engine.stats.gc.gc_engine_slice_max_units
        );
    }

    #[test]
    #[ignore = "non-release benchmark: measures cache-only collection boundaries"]
    fn measure_cache_only_collection_boundary() {
        use std::time::Instant;
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0)]))
            .or_invariant("fixture loads");
        session.engine.last_collection.nodes = session.engine.node_count();
        session.engine.last_collection.needs_repack = false;
        let mut samples = Vec::new();
        let mut peak = 0_u128;
        for _ in 0..30 {
            session
                .engine
                .result_caches
                .bounds
                .try_reserve(16_384)
                .or_invariant("cache fixture reserves");
            let bytes = session.allocated_bytes();
            peak = peak.max(bytes);
            session.set_limits(HashLifeLimits {
                soft_memory_bytes: bytes / 2,
                hard_memory_bytes: bytes + 1,
            });
            let started = Instant::now();
            session.collect_before_allocation();
            samples.push(started.elapsed().as_nanos());
            assert!(session.allocated_bytes() < bytes);
        }
        samples.sort_unstable();
        println!(
            "cache-only samples={} p95_ns={} max_ns={} engine_peak_bytes={}",
            samples.len(),
            samples[(samples.len() * 95).div_ceil(100) - 1],
            samples[samples.len() - 1],
            peak
        );
    }

    #[test]
    #[ignore = "non-release benchmark: measures synchronous collection boundaries"]
    fn measure_full_collection_boundary() {
        use std::time::Instant;
        let mut samples = Vec::new();
        let mut peak = 0_u128;
        let mut max_slice = 0_u128;
        for _ in 0..10 {
            let mut session = HashLifeSession::new();
            session
                .try_load_grid(&BitGrid::from_cells(&[(0, 0)]))
                .or_invariant("fixture loads");
            add_unreachable_patterns(&mut session.engine);
            let bytes = session.allocated_bytes();
            peak = peak.max(bytes);
            session.set_limits(HashLifeLimits {
                soft_memory_bytes: bytes / 2,
                hard_memory_bytes: bytes - 1,
            });
            let started = Instant::now();
            session.collect_before_allocation();
            samples.push(started.elapsed().as_nanos());
            max_slice = max_slice.max(session.engine.stats.gc.gc_slice_max_elapsed_ns);
            assert_eq!(session.engine.stats.gc.gc_reason, "compacted");
            assert_eq!(session.sample_cell(0, 0), Some(true));
        }
        samples.sort_unstable();
        println!(
            "full-gc samples={} p95_ns={} max_ns={} max_slice_ns={} engine_peak_bytes={}",
            samples.len(),
            samples[(samples.len() * 95).div_ceil(100) - 1],
            samples[samples.len() - 1],
            max_slice,
            peak
        );
    }

    #[test]
    fn replacement_publishes_the_new_gc_root_for_grid_and_snapshot_loads() {
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0)]))
            .or_invariant("initial state loads");
        let first = session.current_root;
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1)]))
            .or_invariant("replacement loads");
        assert_ne!(
            session.current_root, first,
            "fixture must change structural identity"
        );
        assert_eq!(
            session.engine.retained_roots.last().copied(),
            session.current_root,
            "grid replacement left the old GC root published"
        );
        let mut snapshot = Vec::new();
        super::super::super::snapshot::serialize_grid_to_writer(
            &BitGrid::from_cells(&[(8, 8)]),
            &mut snapshot,
        )
        .or_invariant("replacement snapshot serializes");
        session
            .load_snapshot_reader(snapshot.as_slice())
            .or_invariant("snapshot replacement loads");
        assert_eq!(
            session.engine.retained_roots.last().copied(),
            session.current_root,
            "snapshot replacement left the old GC root published"
        );
        let retained = session.engine.mark_live_nodes();
        assert!(retained >= 2);
        assert!(
            session
                .engine
                .node_columns
                .is_marked(session.current_root.or_invariant("loaded root").index())
        );
        assert_eq!(session.sample_cell(8, 8), Some(true));
    }

    #[test]
    fn cache_only_pressure_releases_storage_without_repeated_marking() {
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0)]))
            .or_invariant("fixture loads");
        session.engine.last_collection.nodes = session.engine.node_count();
        session
            .engine
            .result_caches
            .bounds
            .try_reserve(16_384)
            .or_invariant("cache fixture reserves");
        let bytes = session.allocated_bytes();
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: bytes / 2,
            hard_memory_bytes: bytes + 1,
        });
        let marks = session.engine.stats.gc.gc_mark_batches;
        let epoch = session.engine.arena_epoch;
        session.collect_before_allocation();
        assert!(
            session.allocated_bytes() < bytes,
            "cache-only pressure retained backing storage"
        );
        session.collect_before_allocation();
        assert_eq!(
            session.engine.stats.gc.gc_mark_batches, marks,
            "unchanged DAG was traversed for cache pressure"
        );
        assert_eq!(session.engine.arena_epoch, epoch);
        assert_eq!(session.sample_cell(0, 0), Some(true));
    }

    #[test]
    fn advancement_reclaims_dead_segments_before_rejecting_lowered_hard_limit() {
        let block = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&block).or_invariant("block loads");
        add_unreachable_patterns(&mut session.engine);
        let bytes = session.allocated_bytes();
        let epoch = session.engine.arena_epoch;
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: bytes / 2,
            hard_memory_bytes: bytes - 1,
        });

        let result = session
            .advance_root(1)
            .or_invariant("reclaimable arena must not strand advancement");
        assert_eq!(result.completed_generations, 1);
        assert!(
            session.engine.arena_epoch > epoch,
            "pressure did not repack dead nodes"
        );
        assert!(session.allocated_bytes() <= session.limits().hard_memory_bytes);
        assert_eq!(session.population_count(), Some(PopulationCount::Exact(4)));
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            assert_eq!(
                session.sample_cell(x, y),
                Some(true),
                "repacking changed block at ({x},{y})"
            );
        }
    }

    #[test]
    fn lowered_limit_retries_reclamation_after_mark_only_collection() {
        let block = BitGrid::from_cells(&[(0, 0), (1, 0), (0, 1), (1, 1)]);
        let mut session = HashLifeSession::new();
        session.try_load_grid(&block).or_invariant("block loads");
        add_unreachable_patterns(&mut session.engine);
        let root_before = session.current_root.or_invariant("root is loaded");

        // A temporary lack of mandatory index capacity prevents the first
        // collection from repacking even though the arena has dead segments.
        #[cfg(not(feature = "compact-shape-index"))]
        session
            .engine
            .canonical_caches
            .shape_intern
            .release_storage();
        #[cfg(feature = "compact-shape-index")]
        {
            session.engine.canonical_caches.shape_intern = Default::default();
        }
        session
            .engine
            .maybe_garbage_collect_with_budget("root_changed", u128::MAX);
        assert_eq!(session.engine.stats.gc.gc_reason, "root_changed_mark_only");
        assert!(session.engine.last_collection.needs_repack);
        assert_eq!(session.current_root, Some(root_before));
        let live_nodes = session.engine.stats.gc.nodes_after_mark;
        session
            .engine
            .reserve_shape_index(live_nodes)
            .or_invariant("mandatory shape index capacity restored");

        let retained_before = session.allocated_bytes();
        let segments_before = session.engine.node_columns.segment_count();
        let epoch_before = session.engine.arena_epoch;
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: retained_before / 2,
            hard_memory_bytes: retained_before - 1,
        });
        let result = session
            .advance_root(1)
            .or_invariant("pressure retries compaction");
        assert_eq!(result.completed_generations, 1);
        assert!(session.engine.arena_epoch > epoch_before);
        assert!(session.engine.node_columns.segment_count() < segments_before);
        assert!(session.allocated_bytes() <= session.limits().hard_memory_bytes);
        assert_eq!(session.population_count(), Some(PopulationCount::Exact(4)));
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            assert_eq!(session.sample_cell(x, y), Some(true));
        }
    }

    #[test]
    fn unload_retires_authoritative_root_and_pressure_reclaims_it_before_reload() {
        let mut session = HashLifeSession::new();
        let grid = BitGrid::from_cells(&[(10, 10), (11, 10), (12, 10)]);
        session.try_load_grid(&grid).or_invariant("fixture loads");
        session.unload();
        assert!(
            session.engine.retained_roots.is_empty(),
            "unload kept the old universe pinned"
        );
        add_unreachable_patterns(&mut session.engine);
        let bytes = session.allocated_bytes();
        session.set_limits(HashLifeLimits {
            soft_memory_bytes: bytes / 2,
            hard_memory_bytes: bytes - 1,
        });
        session
            .try_load_grid(&BitGrid::from_cells(&[(7, 8)]))
            .or_invariant("replacement must reuse reclaimed storage");
        assert_eq!(session.sample_cell(7, 8), Some(true));
        assert_eq!(session.population_count(), Some(PopulationCount::Exact(1)));
        assert!(
            session.engine.node_count() < 100,
            "unloaded or unreachable nodes survived pressure GC"
        );
    }
}
