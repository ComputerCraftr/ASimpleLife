use super::{
    CandidateTrace, Deserialize, ExecutionProfile, HashLifeEngine, HashLifeSession, NodeId,
    Serialize, workloads,
};

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Measurement {
    pub profile: ExecutionProfile,
    pub fixture: String,
    pub exact_digest: String,
    pub generation: u64,
    pub elapsed_nanos: u128,
    pub allocated_bytes: u128,
    pub scheduler_tasks: usize,
    #[serde(flatten, default)]
    pub cutover_counters: CutoverCounters,
    pub native_lanes: usize,
    pub future_hits: usize,
    pub candidate_hits: usize,
    pub candidate_classes: usize,
    pub candidate_merges: usize,
    pub candidate_unavailable: usize,
    pub candidate_operations: usize,
    pub packed_native_lanes: usize,
    pub packed_scalar_lanes: usize,
    pub candidate_peak_bytes: usize,
    pub proved_family_members: usize,
    pub full_grid_materializations: usize,
    pub work: serde_json::Value,
    pub promotion_eligible: bool,
    pub candidate_trace: CandidateTrace,
    pub memory_evidence: MemoryEvidence,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, rename_all = "camelCase")]
pub struct CutoverCounters {
    pub packed_parent_joins: usize,
    pub closed_action_guards: usize,
    pub closed_action_hits: usize,
    pub h2_empty_guard_attempts: usize,
    pub h2_empty_guard_hits: usize,
    pub h2_empty_guard_wave_hits: usize,
    pub h2_empty_guard_shape_checks: usize,
    pub h2_table_builds: usize,
    pub certified_action_owners: usize,
    pub certified_action_aliases: usize,
    pub certified_action_resolved_aliases: usize,
    pub certified_action_capacity_bypasses: usize,
    pub certified_action_completed_hits: usize,
    pub overlap_prep_batches: usize,
    pub separator_ticks: usize,
    pub jump_cache_hits: usize,
    pub symmetric_jump_cache_hits: usize,
    pub orientation_requests: usize,
    pub orientation_eliminations: usize,
    pub orientation_cache_hits: usize,
    pub d4_candidate_requests: usize,
    pub d4_duplicate_candidates: usize,
    pub path_receipt: CutoverPathReceipt,
    pub constraint_receipt: ConstraintReceipt,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, rename_all = "camelCase")]
pub struct StoragePathReceipt {
    pub pressure_reuse_tasks_enabled: bool,
    pub pressure_flat_answer_enabled: bool,
    pub pressure_compact_answer_enabled: bool,
    pub pressure_dense_active_enabled: bool,
    pub pressure_compact_active_enabled: bool,
    pub pressure_sharded_active_enabled: bool,
    pub pressure_result_reclaim_enabled: bool,
    pub resumable_gc_enabled: bool,
    pub compact_shape_index_enabled: bool,
    pub compact_node_index_enabled: bool,
    pub compact_transform_index_enabled: bool,
    pub segmented_transform_storage_enabled: bool,
    pub reserved_gc_step_enabled: bool,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, rename_all = "camelCase")]
pub struct CutoverPathReceipt {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub miter_receipt: Option<MiterReceipt>,
    pub pressure_jump_backoff_enabled: bool,
    #[serde(flatten)]
    pub storage: StoragePathReceipt,
    pub spatial_jump_enabled: bool,
    pub spatial_projected_lanes: usize,
    pub spatial_warm_hit_delta: usize,
    pub spatial_warm_projected_delta: usize,
    pub authoritative_d4_enabled: bool,
    pub authoritative_d4_orbit_records: usize,
    /// Uncached orientation requests plus attested acquired root frames.
    pub authoritative_d4_transforms: usize,
    pub authoritative_d4_shared_nonidentity_roots: usize,
    pub gc_runs: usize,
    pub gc_engine_slice_count: usize,
    pub gc_engine_slice_max_units: usize,
    pub gc_cache_slice_count: usize,
    pub gc_cache_slice_max_units: usize,
    pub gc_elapsed_nanos: u64,
    pub gc_slice_max_elapsed_nanos: u64,
    pub h2_empty_guard_enabled: bool,
    #[serde(flatten)]
    pub tiles: TileReceipt,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, rename_all = "camelCase")]
pub struct TileReceipt {
    pub packed_portable_lanes: usize,
    pub packed_parent_enabled: bool,
    pub packed_parent_word_kernel_lanes: usize,
    pub packed_leaf_enabled: bool,
    pub output_presence_lanes: usize,
    pub portable_output_presence_lanes: usize,
    pub native_output_presence_lanes: usize,
    pub base_transition_lanes: usize,
    pub native_base_transition_lanes: usize,
    pub separator_enabled: bool,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct MiterReceipt {
    pub parent: ParentMiterReceipt,
    pub miter_enabled: bool,
    pub miter_prefix_reads: usize,
    pub miter_prefilter_rejections: usize,
    pub miter_base_batches: usize,
    pub miter_max_base_batch: usize,
    pub miter_peer_captures: usize,
    pub miter_level2_lanes: usize,
    pub miter_ready_lanes: usize,
    pub miter_indexed_lanes: usize,
    pub miter_consumer_lanes: usize,
    pub miter_no_peer_lanes: usize,
    pub miter_owner_refusals: usize,
    pub miter_attempts: usize,
    pub miter_hits: usize,
    pub miter_different: usize,
    pub miter_witness_replayed: usize,
    pub miter_last_witness: u32,
    pub miter_unknown: usize,
    pub miter_gate_evaluations: usize,
    pub miter_verify_work: usize,
    pub miter_cubes: usize,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct ParentMiterReceipt {
    pub enabled: bool,
    pub peer_captures: usize,
    pub prefilter_rejections: usize,
    pub attempts: usize,
    pub correlated_attempts: usize,
    pub correlated_hits: usize,
    pub extinction_hits: usize,
    pub extinction_level5_hits: usize,
    pub extinction_zero_hits: usize,
    pub extinction_zero_work: usize,
    pub extinction_factor_work: usize,
    pub source_reads: usize,
    pub hits: usize,
    pub refused: usize,
    pub different: usize,
    pub fixed_witnesses: usize,
    pub witnesses: usize,
    pub last_witness: u8,
    pub analyze_work: usize,
    pub verify_work: usize,
    pub child_reads_audited: bool,
    pub hit_child_reads: u64,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct ConstraintReceipt {
    pub attempts: usize,
    pub hits: usize,
    pub refusals: usize,
    pub variables: usize,
    pub life_factors: usize,
    pub seam_factors: usize,
    pub propagated: usize,
    pub variable_reads: usize,
    pub storage_bytes: usize,
    pub deep_attempts: usize,
    pub deep_hits: usize,
    pub demand_source_variables: usize,
    pub demand_factors: usize,
    pub demand_max_width: usize,
    pub demand_reads: usize,
    pub successor_factors: usize,
    pub successor_reads: usize,
    pub reused_nonempty: usize,
    pub transports: usize,
    pub last_derivative: i8,
    pub normalized_pairs: usize,
    pub deep_memo_hits: usize,
    pub deep_transposed_hits: usize,
    pub through_sector_hits: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MemoryEvidence {
    pub sampled_owned_peak_bytes: u128,
    pub scoped_total_peak_bytes: u128,
    pub replacement_bound_peak_bytes: u128,
    pub reservation_bound_peak_bytes: u128,
    pub lifetime_coverage_complete: bool,
    #[cfg(feature = "future-memory-audit")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) scoped_peak_attribution: Option<crate::hashlife::memory::EngineOwnedAttribution>,
}

pub fn measure(profile: ExecutionProfile, fixture: &str) -> Result<Measurement, String> {
    match fixture {
        "block" | "glider" => measure_pattern(profile, fixture),
        "interface-pair" | "dense-border-pair" | "live-residual-pair" => {
            measure_pair(profile, fixture)
        }
        _ => Err(format!("unknown future workload: {fixture}")),
    }
}

pub(in crate::hashlife) fn report(
    engine: &HashLifeEngine,
    profile: ExecutionProfile,
    fixture: &str,
    generation: u64,
    elapsed_nanos: u128,
    exact: &[u8],
) -> Result<Measurement, String> {
    let state = &engine.future_state.experimental;
    let lifetime = engine.allocation_lifetime;
    let owned_bytes = engine.allocated_bytes() as u128;
    let authoritative_d4_enabled = cfg!(feature = "authoritative-d4");
    Ok(Measurement {
        profile,
        fixture: fixture.to_owned(),
        generation,
        elapsed_nanos,
        exact_digest: crate::hashing::sha256_hex(exact),
        allocated_bytes: owned_bytes,
        scheduler_tasks: engine.stats.scheduler.scheduler_tasks,
        cutover_counters: CutoverCounters {
            packed_parent_joins: engine.stats.scheduler.packed_parent_cold_joins,
            closed_action_guards: engine.stats.scheduler.closed_action_guards,
            closed_action_hits: engine.stats.scheduler.closed_action_hits,
            h2_empty_guard_attempts: engine.stats.scheduler.h2_guard.attempts,
            h2_empty_guard_hits: engine.stats.scheduler.h2_guard.hits,
            h2_empty_guard_wave_hits: engine.stats.scheduler.h2_guard.wave_hits,
            h2_empty_guard_shape_checks: engine.stats.scheduler.h2_guard.shape_checks,
            h2_table_builds: engine.stats.scheduler.h2_guard.table_builds,
            certified_action_owners: engine.stats.scheduler.certified.owners,
            certified_action_aliases: engine.stats.scheduler.certified.aliases,
            certified_action_resolved_aliases: engine.stats.scheduler.certified.resolved_aliases,
            certified_action_capacity_bypasses: engine.stats.scheduler.certified.capacity_bypasses,
            certified_action_completed_hits: engine.stats.scheduler.certified.completed_hits,
            overlap_prep_batches: engine.stats.simd.overlap_prep_batches,
            separator_ticks: engine.stats.scheduler.packed_separator_ticks,
            jump_cache_hits: engine.stats.result_cache.jump_result_cache_hits,
            symmetric_jump_cache_hits: engine.stats.result_cache.symmetric_jump_result_cache_hits,
            orientation_requests: engine.stats.transform.orientation_requests,
            orientation_eliminations: engine.stats.transform.orientation_quotient_eliminations,
            orientation_cache_hits: engine.stats.transform.orientation_cache_hits,
            d4_candidate_requests: engine.stats.transform.d4_candidate_requests,
            d4_duplicate_candidates: engine.stats.transform.d4_duplicate_candidates,
            path_receipt: CutoverPathReceipt {
                miter_receipt: (engine
                    .future_state
                    .experimental
                    .constraint_separator
                    .miter_fullcrop
                    || engine
                        .future_state
                        .experimental
                        .constraint_separator
                        .miter_parent)
                    .then(|| {
                        let stats = engine.stats.miter;
                        MiterReceipt {
                            parent: ParentMiterReceipt {
                                enabled: engine
                                    .future_state
                                    .experimental
                                    .constraint_separator
                                    .miter_parent,
                                peer_captures: stats.parent.peer_captures,
                                prefilter_rejections: stats.parent.prefilter_rejections,
                                attempts: stats.parent.attempts,
                                correlated_attempts: stats.parent.correlated_attempts,
                                correlated_hits: stats.parent.correlated_hits,
                                extinction_hits: stats.parent.extinction_hits,
                                extinction_level5_hits: stats.parent.extinction_level5_hits,
                                extinction_zero_hits: stats.parent.extinction_zero_hits,
                                extinction_zero_work: stats.parent.extinction_zero_work,
                                extinction_factor_work: stats.parent.extinction_factor_work,
                                source_reads: stats.parent.source_reads,
                                hits: stats.parent.hits,
                                refused: stats.parent.refused,
                                different: stats.parent.different,
                                fixed_witnesses: stats.parent.fixed_witnesses,
                                witnesses: stats.parent.witnesses,
                                last_witness: stats.parent.last_witness,
                                analyze_work: stats.parent.analyze_work,
                                verify_work: stats.parent.verify_work,
                                child_reads_audited: cfg!(feature = "future-memory-audit"),
                                hit_child_reads: stats.parent.hit_child_reads,
                            },
                            miter_enabled: engine
                                .future_state
                                .experimental
                                .constraint_separator
                                .miter_fullcrop,
                            miter_prefix_reads: stats.miter_prefix_reads,
                            miter_prefilter_rejections: stats.miter_prefilter_rejections,
                            miter_base_batches: stats.miter_base_batches,
                            miter_max_base_batch: stats.miter_max_base_batch,
                            miter_peer_captures: stats.miter_peer_captures,
                            miter_level2_lanes: stats.miter_level2_lanes,
                            miter_ready_lanes: stats.miter_ready_lanes,
                            miter_indexed_lanes: stats.miter_indexed_lanes,
                            miter_consumer_lanes: stats.miter_consumer_lanes,
                            miter_no_peer_lanes: stats.miter_no_peer_lanes,
                            miter_owner_refusals: stats.miter_owner_refusals,
                            miter_attempts: stats.miter_attempts,
                            miter_hits: stats.miter_hits,
                            miter_different: stats.miter_different,
                            miter_witness_replayed: stats.miter_witness_replayed,
                            miter_last_witness: stats.miter_last_witness,
                            miter_unknown: stats.miter_unknown,
                            miter_gate_evaluations: stats.miter_gate_evaluations,
                            miter_verify_work: stats.miter_verify_work,
                            miter_cubes: stats.miter_cubes,
                        }
                    }),
                pressure_jump_backoff_enabled: cfg!(feature = "pressure-jump-backoff"),
                storage: StoragePathReceipt {
                    pressure_reuse_tasks_enabled: cfg!(feature = "pressure-reuse-tasks"),
                    pressure_flat_answer_enabled: cfg!(feature = "pressure-flat-answer"),
                    pressure_compact_answer_enabled: cfg!(feature = "pressure-compact-answer"),
                    pressure_dense_active_enabled: cfg!(feature = "pressure-dense-active"),
                    pressure_compact_active_enabled: cfg!(feature = "pressure-compact-active"),
                    pressure_sharded_active_enabled: cfg!(feature = "pressure-sharded-active"),
                    pressure_result_reclaim_enabled: cfg!(feature = "pressure-result-reclaim"),
                    resumable_gc_enabled: cfg!(feature = "resumable-gc"),
                    compact_shape_index_enabled: cfg!(feature = "compact-shape-index"),
                    compact_node_index_enabled: cfg!(feature = "compact-node-index"),
                    compact_transform_index_enabled: cfg!(feature = "compact-transform-index"),
                    segmented_transform_storage_enabled: cfg!(
                        feature = "segmented-transform-storage"
                    ),
                    reserved_gc_step_enabled: cfg!(feature = "reserved-gc-step"),
                },
                spatial_jump_enabled: cfg!(feature = "spatial-jump"),
                spatial_projected_lanes: engine.stats.scheduler.frames.projected_lanes,
                spatial_warm_hit_delta: 0,
                spatial_warm_projected_delta: 0,
                authoritative_d4_enabled,
                authoritative_d4_orbit_records: if authoritative_d4_enabled {
                    // The two leaf records exist before acquiring any input.
                    engine.canonical_caches.shapes.len().saturating_sub(2)
                } else {
                    0
                },
                authoritative_d4_transforms: if authoritative_d4_enabled
                    && !state.exhaustive_orientations
                {
                    engine.stats.transform.orientation_uncached_requests
                } else {
                    0
                },
                authoritative_d4_shared_nonidentity_roots: 0,
                gc_runs: engine.stats.gc.gc_runs,
                gc_engine_slice_count: engine.stats.gc.gc_engine_slice_count,
                gc_engine_slice_max_units: engine.stats.gc.gc_engine_slice_max_units,
                gc_cache_slice_count: engine.stats.gc.gc_cache_slice_count,
                gc_cache_slice_max_units: engine.stats.gc.gc_cache_slice_max_units,
                gc_elapsed_nanos: u64::try_from(engine.stats.gc.gc_elapsed_ns).unwrap_or(u64::MAX),
                gc_slice_max_elapsed_nanos: u64::try_from(engine.stats.gc.gc_slice_max_elapsed_ns)
                    .unwrap_or(u64::MAX),
                h2_empty_guard_enabled: engine.future_state.h2_guard_enabled(),
                tiles: TileReceipt {
                    packed_portable_lanes: state.portable_lanes,
                    packed_parent_enabled: state.exact_parent_join_h1,
                    packed_parent_word_kernel_lanes: engine
                        .stats
                        .scheduler
                        .packed_parent_word_kernel_lanes,
                    packed_leaf_enabled: cfg!(feature = "packed-leaf"),
                    output_presence_lanes: engine.stats.simd.kernel.output_presence_kernel_lanes,
                    portable_output_presence_lanes: engine
                        .stats
                        .simd
                        .kernel
                        .presence_portable_lanes,
                    native_output_presence_lanes: engine.stats.simd.kernel.presence_native_lanes,
                    base_transition_lanes: engine.stats.simd.kernel.base_transition_kernel_lanes,
                    native_base_transition_lanes: engine
                        .stats
                        .simd
                        .kernel
                        .native_base_transition_kernel_lanes,
                    separator_enabled: state.exact_separator_join,
                },
            },
            constraint_receipt: {
                let stats = engine.stats.scheduler.constraint_separator;
                ConstraintReceipt {
                    attempts: stats.attempts,
                    hits: stats.hits,
                    refusals: stats.refusals,
                    variables: stats.variables,
                    life_factors: stats.life_factors,
                    seam_factors: stats.seam_factors,
                    propagated: stats.propagated,
                    variable_reads: stats.variable_reads,
                    storage_bytes: stats.storage_bytes,
                    deep_attempts: stats.deep_attempts,
                    deep_hits: stats.deep_hits,
                    demand_source_variables: stats.demand_source_variables,
                    demand_factors: stats.demand_factors,
                    demand_max_width: stats.demand_max_width,
                    demand_reads: stats.demand_reads,
                    successor_factors: stats.successor_factors,
                    successor_reads: stats.successor_reads,
                    reused_nonempty: stats.reused_nonempty,
                    transports: stats.transports,
                    last_derivative: stats.last_derivative,
                    normalized_pairs: stats.normalized_pairs,
                    deep_memo_hits: stats.deep_memo_hits,
                    deep_transposed_hits: stats.deep_transposed_hits,
                    through_sector_hits: stats.through_sector_hits,
                }
            },
        },
        native_lanes: engine.stats.simd.kernel.native_avx2_lanes
            + engine.stats.simd.kernel.native_neon_lanes,
        future_hits: engine.stats.future.saved_jump_lookups,
        candidate_hits: state.hits,
        candidate_classes: state.registry.records.len(),
        candidate_merges: state.merges,
        candidate_operations: state.operations,
        packed_native_lanes: state.native_lanes,
        packed_scalar_lanes: state.scalar_lanes,
        candidate_peak_bytes: state.peak_bytes,
        proved_family_members: 0,
        candidate_unavailable: state.unavailable,
        full_grid_materializations: engine
            .stats
            .materialization
            .session_full_grid_materializations,
        work: serde_json::to_value(engine.future_state.admission.work_snapshot())
            .map_err(|error| error.to_string())?,
        // No evidence is promoted while ordinary/probe/adaptation coverage is
        // incomplete. Decision dispatch counts are not WorkCostV1 primitives.
        promotion_eligible: false,
        candidate_trace: state.trace,
        memory_evidence: MemoryEvidence {
            sampled_owned_peak_bytes: lifetime.sampled_owned_peak_bytes.max(owned_bytes),
            scoped_total_peak_bytes: lifetime.scoped_total_peak_bytes,
            replacement_bound_peak_bytes: lifetime.replacement_bound_peak_bytes,
            reservation_bound_peak_bytes: lifetime.reservation_bound_peak_bytes,
            lifetime_coverage_complete: lifetime.lifetime_coverage_complete,
            #[cfg(feature = "future-memory-audit")]
            scoped_peak_attribution: lifetime.scoped_peak_attribution,
        },
    })
}

fn measure_pattern(profile: ExecutionProfile, fixture: &str) -> Result<Measurement, String> {
    let started = std::time::Instant::now();
    let grid = crate::generators::pattern_by_name(fixture).ok_or("unknown pattern")?;
    let mut session = HashLifeSession::default();
    session.future_profile(profile);
    session
        .try_load_grid(&grid)
        .map_err(|error| format!("embed failed: {error:?}"))?;
    session
        .advance_root(64)
        .map_err(|error| format!("advance failed: {error:?}"))?;
    let elapsed = started.elapsed().as_nanos();
    let mut measurement = session.future_measurement(profile, fixture, elapsed, &[])?;
    let snapshot = session
        .export_snapshot_owned()
        .map_err(|error| error.to_string())?
        .ok_or("missing result")?;
    let mut reference = crate::life::GameOfLife::new(grid);
    for _ in 0..64 {
        reference.step_with_chunk_changes();
    }
    // The snapshot includes generation, so compare exact bounded state cells
    // through the snapshot decoder outside the measured simulation path.
    let actual = super::super::snapshot::deserialize_from_reader(snapshot.as_bytes())
        .map_err(|error| error.to_string())?;
    if actual != *reference.grid() {
        return Err("exact scalar differential".into());
    }
    measurement.exact_digest = workloads::digest(snapshot.as_bytes());
    Ok(measurement)
}

fn measure_pair(profile: ExecutionProfile, fixture: &str) -> Result<Measurement, String> {
    let started = std::time::Instant::now();
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = profile;
    let block = (1 << 18) | (1 << 19) | (1 << 26) | (1 << 27);
    let inputs = if fixture == "live-residual-pair" {
        let source = 0x0000_1818_00FF_FFFF;
        [source, source ^ (1 << 11)]
    } else if fixture == "dense-border-pair" {
        [u64::MAX, u64::MAX ^ (1 << 11)]
    } else {
        [block, block | (1 << 45)]
    };
    let mut results = [engine.dead_leaf; 2];
    for (input, result) in inputs.into_iter().zip(&mut results) {
        let root = tile_node(&mut engine, input, 8);
        *result = engine.advance_pow2(root, 0);
        if engine.allocation_failed() {
            return Err("mandatory allocation failed".into());
        }
    }
    let elapsed = started.elapsed().as_nanos();
    // Independent validation is mandatory, but not part of simulation timing.
    let mut outputs = [0_u64; 2];
    for ((input, result), output) in inputs.into_iter().zip(results).zip(&mut outputs) {
        *output = tile_bits(&engine, result, 4)?;
        if *output != scalar_center(input) {
            return Err("exact centered scalar differential".into());
        }
    }
    let exact: Vec<_> = outputs.into_iter().flat_map(u64::to_le_bytes).collect();
    report(&engine, profile, fixture, 1, elapsed, &exact)
}

pub(in crate::hashlife) use crate::hashlife::scheduler::packed_parent::tile_node;

pub(super) fn tile_bits(
    engine: &HashLifeEngine,
    node: NodeId,
    width: usize,
) -> Result<u64, String> {
    if width > 8
        || !width.is_power_of_two()
        || engine.node_columns.level(node) != width.trailing_zeros()
    {
        return Err("invalid bounded tile observation".into());
    }
    let mut bits = 0;
    for y in 0..width {
        for x in 0..width {
            let mut leaf = node;
            let mut half = width / 2;
            while half != 0 {
                let quadrant = usize::from(y & half != 0) * 2 + usize::from(x & half != 0);
                leaf = engine.node_columns.packed_key(leaf).children[quadrant];
                half /= 2;
            }
            bits |= u64::from(engine.node_columns.population(leaf) != 0) << (y * width + x);
        }
    }
    Ok(bits)
}

pub(super) fn scalar_center(bits: u64) -> u64 {
    let mut result = 0;
    for y in 2..6 {
        for x in 2..6 {
            let mut neighbors = 0;
            for ny in y - 1..=y + 1 {
                for nx in x - 1..=x + 1 {
                    if (nx, ny) != (x, y) {
                        neighbors += (bits >> (ny * 8 + nx)) & 1;
                    }
                }
            }
            let live = (bits >> (y * 8 + x)) & 1 != 0;
            result |=
                u64::from(neighbors == 3 || (live && neighbors == 2)) << ((y - 2) * 4 + x - 2);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::{
        CutoverCounters, CutoverPathReceipt, ExecutionProfile, HashLifeEngine, Measurement, report,
    };

    #[test]
    fn cutover_counters_keep_flat_json_and_accept_older_receipts() -> Result<(), String> {
        let measurement = report(
            &HashLifeEngine::default(),
            ExecutionProfile::Interface8,
            "serialization",
            0,
            0,
            &[],
        )?;
        let mut json = serde_json::to_value(measurement).map_err(|error| error.to_string())?;
        let current: Measurement =
            serde_json::from_value(json.clone()).map_err(|error| error.to_string())?;
        let mut old_counters = current.cutover_counters;
        old_counters.path_receipt = CutoverPathReceipt::default();
        assert_eq!(old_counters, CutoverCounters::default());
        let object = json.as_object_mut().ok_or("measurement is not an object")?;
        let fields = [
            "packedParentJoins",
            "separatorTicks",
            "jumpCacheHits",
            "symmetricJumpCacheHits",
            "orientationRequests",
            "orientationEliminations",
            "orientationCacheHits",
            "d4CandidateRequests",
            "d4DuplicateCandidates",
        ];
        for field in fields {
            assert_eq!(object.remove(field), Some(serde_json::json!(0)), "{field}");
        }
        assert!(!object.contains_key("cutoverCounters"));
        assert!(
            object
                .get("pathReceipt")
                .is_some_and(serde_json::Value::is_object)
        );
        let path = object["pathReceipt"]
            .as_object_mut()
            .ok_or("missing path receipt")?;
        assert!(!path.contains_key("storage"));
        assert_eq!(
            path.remove("compactNodeIndexEnabled"),
            Some(serde_json::json!(cfg!(feature = "compact-node-index")))
        );
        assert_eq!(
            path.remove("pressureReuseTasksEnabled"),
            Some(serde_json::json!(cfg!(feature = "pressure-reuse-tasks")))
        );
        let legacy: CutoverPathReceipt = serde_json::from_value(object["pathReceipt"].clone())
            .map_err(|error| error.to_string())?;
        assert!(!legacy.storage.compact_node_index_enabled);
        assert!(!legacy.storage.pressure_reuse_tasks_enabled);
        object.remove("pathReceipt");
        assert!(object.remove("constraintReceipt").is_some());
        let decoded: Measurement =
            serde_json::from_value(json.clone()).map_err(|error| error.to_string())?;
        assert_eq!(decoded.cutover_counters, CutoverCounters::default());
        assert_eq!(
            decoded.cutover_counters.path_receipt,
            CutoverPathReceipt::default()
        );
        json["unexpectedField"] = serde_json::json!(true);
        assert!(serde_json::from_value::<Measurement>(json).is_err());
        Ok(())
    }
}
