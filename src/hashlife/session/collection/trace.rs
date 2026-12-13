//! Opt-in headless memory, reclamation and dispatch counters.
use super::HashLifeSession;

impl HashLifeSession {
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
            "hashlife_constraint phase={phase} child_opens={} enabled={} attempts={} hits={} refusals={} deep_attempts={} deep_hits={} variables={} factors={} seam_factors={} variable_reads={} tasks={} jump_hits={} symmetric_jump_hits={} symmetric_publications={}",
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
            e.stats.result_cache.symmetric_publications,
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
}
