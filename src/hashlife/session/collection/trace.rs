//! Opt-in headless memory, reclamation and dispatch counters.
use super::HashLifeSession;

impl HashLifeSession {
    pub(crate) fn trace_memory(&self, phase: &str) {
        let legacy = std::env::var_os("ASL_TRACE_HASHLIFE_MEMORY").as_deref()
            == Some(std::ffi::OsStr::new("1"));
        let receipt = std::env::var_os("ASL_TRACE_HASHLIFE_RECEIPT").as_deref()
            == Some(std::ffi::OsStr::new("1"));
        if !legacy && !receipt {
            return;
        }
        let a = &self.engine.allocation_lifetime;
        if receipt && matches!(phase, "loaded" | "target" | "advance") {
            let gc = &self.engine.stats.gc;
            #[cfg(feature = "resumable-gc")]
            let reuses = self.engine.node_columns.slot_revision();
            #[cfg(not(feature = "resumable-gc"))]
            let reuses = 0_u64;
            // Fixed field names and a whitelisted phase allow direct formatting
            // without building a heap-backed JSON value on a pressure path.
            eprintln!(
                concat!(
                    "hashlife_receipt ",
                    "{{\"version\":1,\"kind\":\"snapshot\",\"phase\":\"{}\",",
                    "\"generation\":{},\"hard_bytes\":{},\"sampled_peak_bytes\":{},",
                    "\"gc_runs\":{},\"nodes_before_compact\":{},\"nodes_after_compact\":{},",
                    "\"reclaimed_slot_reuses\":{},\"reuse_available\":{},",
                    "\"authoritative\":{},\"pressure_jump_backoff\":{},\"pressure_reuse_tasks\":{},",
                    "\"pressure_flat_answer\":{},\"pressure_compact_answer\":{},\"pressure_dense_active\":{},",
                    "\"pressure_compact_active\":{},\"pressure_sharded_active\":{},\"pressure_result_reclaim\":{},",
                    "\"resumable_gc\":{},\"compact_shape_index\":{},\"compact_node_index\":{},\"compact_transform_index\":{}}}"
                ),
                phase,
                self.generation(),
                self.limits.hard_memory_bytes,
                a.sampled_owned_peak_bytes,
                gc.gc_runs,
                gc.nodes_before_compact,
                gc.nodes_after_compact,
                reuses,
                cfg!(feature = "resumable-gc"),
                cfg!(feature = "authoritative-d4"),
                cfg!(feature = "pressure-jump-backoff"),
                cfg!(feature = "pressure-reuse-tasks"),
                cfg!(feature = "pressure-flat-answer"),
                cfg!(feature = "pressure-compact-answer"),
                cfg!(feature = "pressure-dense-active"),
                cfg!(feature = "pressure-compact-active"),
                cfg!(feature = "pressure-sharded-active"),
                cfg!(feature = "pressure-result-reclaim"),
                cfg!(feature = "resumable-gc"),
                cfg!(feature = "compact-shape-index"),
                cfg!(feature = "compact-node-index"),
                cfg!(feature = "compact-transform-index")
            );
        }
        if !legacy {
            return;
        }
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
        #[cfg(feature = "future-memory-audit")]
        {
            let cache = &e.stats.result_cache;
            let scheduler = &e.stats.scheduler;
            let simd = &e.stats.simd;
            let kernel = &simd.kernel;
            let gc = &e.stats.gc;
            eprintln!(
                "hashlife_presence_levels phase={phase} requests={:?} hits={:?}",
                cache.presence_requests_by_level, cache.presence_hits_by_level,
            );
            eprintln!(
                "hashlife_cache_work phase={phase} jump_lookups={} jump_hits={} jump_misses={} root_lookups={} root_hits={} root_misses={} oriented_lookups={} oriented_hits={} oriented_misses={} overlap_hits={} overlap_misses={} presence_batches={} presence_lanes={} presence_hits={}",
                cache.jump_result_cache_lookups,
                cache.jump_result_cache_hits,
                cache.jump_result_cache_misses,
                cache.root_result_cache_lookups,
                cache.root_result_cache_hits,
                cache.root_result_cache_misses,
                cache.oriented_result_cache_lookups,
                cache.oriented_result_cache_hits,
                cache.oriented_result_cache_misses,
                cache.overlap_cache_hits,
                cache.overlap_cache_misses,
                e.stats.canonical_fallback.jump_presence_probe_batches,
                e.stats.canonical_fallback.jump_presence_probe_lanes,
                e.stats.canonical_fallback.jump_presence_probe_hits,
            );
            eprintln!(
                "hashlife_join_work phase={phase} parent_cold_joins={} parent_word_lanes={} separator_inputs={} separator_ticks={} overlap_batches={} overlap_lanes={} recursive_batches={} recursive_lanes={} overlap_reuses={} packed_overlap_outputs={} cache_probe_batches={} scheduler_probe_batches={}",
                scheduler.packed_parent_cold_joins,
                scheduler.packed_parent_word_kernel_lanes,
                scheduler.packed_separator_inputs,
                scheduler.packed_separator_ticks,
                simd.overlap_prep_batches,
                simd.overlap_prep_lanes,
                simd.recursive_overlap_batch_batches,
                simd.recursive_overlap_batch_lanes,
                simd.overlap_local_reuse_lanes,
                e.stats.transform.packed_overlap_outputs_produced,
                scheduler.cache_probe_batches,
                scheduler.scheduler_probe_batches,
            );
            eprintln!(
                "hashlife_kernel_work phase={phase} candidate_lanes={} portable_vector_lanes={} structural_vector_lanes={} scalar_fallback_lanes={} avx2_lanes={} neon_lanes={} base_transition_lanes={} native_base_transition_lanes={} swar_control_groups={} avx2_control_groups={} neon_control_groups={} step0_lanes={} phase1_lanes={} phase2_lanes={}",
                kernel.candidate_lanes,
                kernel.portable_vector_lanes,
                kernel.vectorized_structural_lanes,
                kernel.scalar_fallback_lanes,
                kernel.native_avx2_lanes,
                kernel.native_neon_lanes,
                kernel.base_transition_kernel_lanes,
                kernel.native_base_transition_kernel_lanes,
                kernel.swar_control_groups,
                kernel.native_avx2_control_groups,
                kernel.native_neon_control_groups,
                simd.step0_kernel_candidate_lanes,
                simd.phase1_kernel_candidate_lanes,
                simd.phase2_kernel_candidate_lanes,
            );
            eprintln!(
                "hashlife_gc_work phase={phase} skips={} elapsed_ns={} mark_batches={} remap_batches={} engine_slices={} engine_max_units={} cache_slices={} cache_max_units={} max_slice_ns={}",
                gc.gc_skips,
                gc.gc_elapsed_ns,
                gc.gc_mark_batches,
                gc.gc_remap_batches,
                gc.gc_engine_slice_count,
                gc.gc_engine_slice_max_units,
                gc.gc_cache_slice_count,
                gc.gc_cache_slice_max_units,
                gc.gc_slice_max_elapsed_ns,
            );
        }
        #[cfg(feature = "future-work-audit")]
        eprintln!(
            "hashlife_work_ledger phase={phase} snapshot={:?}",
            e.future_state.admission.work_snapshot()
        );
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
            "hashlife_d4 phase={phase} authoritative={} pressure_jump_backoff={} pressure_reuse_tasks={} pressure_reuse_edges={} pressure_flat_answer={} pressure_compact_answer={} pressure_dense_active={} pressure_compact_active={} pressure_sharded_active={} pressure_result_reclaim={} resumable_gc={} compact_shape_index={} compact_node_index={} compact_transform_index={} shape_rows={} transform_rows={} requests={} resolved_signatures={} orientation_hits={} recursive_hits={} recursive_misses={} materializations={} candidate_requests={} exact_comparisons={} canonical_reconstructions={} oriented_reconstructions={}",
            cfg!(feature = "authoritative-d4"),
            cfg!(feature = "pressure-jump-backoff"),
            cfg!(feature = "pressure-reuse-tasks"),
            cfg!(feature = "pressure-reuse-edges"),
            cfg!(feature = "pressure-flat-answer"),
            cfg!(feature = "pressure-compact-answer"),
            cfg!(feature = "pressure-dense-active"),
            cfg!(feature = "pressure-compact-active"),
            cfg!(feature = "pressure-sharded-active"),
            cfg!(feature = "pressure-result-reclaim"),
            cfg!(feature = "resumable-gc"),
            cfg!(feature = "compact-shape-index"),
            cfg!(feature = "compact-node-index"),
            cfg!(feature = "compact-transform-index"),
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
