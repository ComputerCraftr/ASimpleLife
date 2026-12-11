use super::measurement::tile_node;
use super::*;
use crate::bitgrid::BitGrid;
use crate::hashlife::future::promotion::{CorpusCaseV1, WorkloadV1};
use sha2::{Digest, Sha256};
use std::hash::{BuildHasher, Hasher};

mod d4_joint;
mod faq_four_tick;
mod faq_marked_seam;
mod monge_four_tick;
mod monge_marked_seam;
mod oracle;
mod through_first_hit;

fn pristine_engine(engine: &HashLifeEngine) -> bool {
    let caches = &engine.result_caches;
    let future = &engine.future_state;
    let candidate = &future.experimental;
    engine.node_count() == 2
        && engine.retained_roots.is_empty()
        && engine.active_jump_results.len() == 0
        && !engine.scheduler_active
        && !engine.allocation_transaction_active
        && engine.allocation_transient_reserved == 0
        && !engine.allocation_failed()
        && engine.embed_layout_cache.is_empty()
        && caches.jump.len() == 0
        && caches.root.len() == 0
        && caches.overlap.len() == 0
        && caches.oriented.len() == 0
        && caches.materialized_packed.len() == 0
        && caches.shells.len() == 0
        && caches.bounds.len() == 0
        && future.class_count == 0
        && future.records.is_empty()
        && future.orientations.len() == 0
        && future.results.len() == 0
        && future.tickets.iter().all(Option::is_none)
        && future.admission.is_pristine()
        && candidate.inputs.iter().all(Option::is_none)
        && candidate.tickets.iter().all(Option::is_none)
        && candidate.registry.records.is_empty()
        && candidate.trace.events == 0
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    schema_version: u32,
    profile: ExecutionProfile,
    case: CorpusCaseV1,
    warm_prefix: bool,
    controls: Option<Controls>,
    #[serde(default)]
    allocation_audit_scope: Option<String>,
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Controls {
    warm_hit: bool,
    packed_parent: bool,
    separator: bool,
    separator_candidate: bool,
    direct_canonical: bool,
    exhaustive_orientations: bool,
    #[serde(default)]
    h2_empty_guard: Option<bool>,
    #[serde(default)]
    constraint_separator: Option<bool>,
    #[serde(default)]
    faq_marked: Option<bool>,
    #[serde(default)]
    monge_marked: Option<bool>,
    #[serde(default)]
    through_sector: Option<bool>,
}

impl Controls {
    fn apply(self, engine: &mut HashLifeEngine) {
        let state = &mut engine.future_state.experimental;
        if let Some(enabled) = self.constraint_separator {
            state.constraint_separator.enabled = enabled;
        }
        if let Some(enabled) = self.faq_marked {
            state.constraint_separator.faq_marked = enabled;
        }
        if let Some(enabled) = self.monge_marked {
            state.constraint_separator.monge_marked = enabled;
        }
        if let Some(enabled) = self.through_sector {
            state.constraint_separator.through_sector = enabled;
        }
        state.exact_warm_hit = self.warm_hit;
        if let Some(enabled) = self.h2_empty_guard {
            state.h2_empty_guard = enabled;
        }
        state.direct_canonical_probe = self.direct_canonical;
        state.exhaustive_orientations = self.exhaustive_orientations;
        state.exact_parent_join_h1 = self.packed_parent;
        state.exact_separator_join = self.separator || self.separator_candidate;
        state.exact_separator_candidate = self.separator_candidate;
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Envelope {
    schema_version: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    allocation_audit_scope: Option<String>,
    request_sha256: String,
    warm_prefix_complete: bool,
    process_id: u32,
    process_nonce: String,
    zero_start_state: bool,
    tracked_memory_limit_bytes: u128,
    // Sampled retained allocation at workload operation boundaries. This is a
    // lower bound and does not observe transient allocation peaks.
    observed_retained_high_water_bytes: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    process_rust_allocation_peak_upper_bound_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    process_rust_logical_peak_upper_bound_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    engine_accounted_inline_upper_bound_bytes: Option<usize>,
    /// Inline fields that the engine accounting actually charges and that
    /// are disjoint from allocator-requested heap while the session exists.
    #[serde(skip_serializing_if = "Option::is_none")]
    engine_accounted_inline_lower_bound_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    solver_logical_allocation_peak_lower_bound_bytes: Option<usize>,
    // Phase indexes: input grid, session, snapshot serialization, initial
    // load, round-trip export, reopen, first advance, second advance, GC.
    // Zero means that phase did not occur in this workload. Peaks and boundary
    // samples include preexisting process-requested heap, not RSS.
    #[serde(skip_serializing_if = "Option::is_none")]
    allocation_phase_requested_peak_bytes: Option<[usize; 9]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    allocation_phase_requested_live_bytes: Option<[usize; 9]>,
    measurement: Measurement,
}

pub enum AllocationAuditCheckpoint {
    BeforeSolver,
    AfterSolver,
    #[cfg(feature = "future-memory-audit")]
    Phase(usize),
}

pub struct AllocationAuditPeaks {
    pub process_upper_bound: usize,
    pub process_logical_upper_bound: usize,
    pub solver_lower_bound: usize,
    pub phase_peaks: [usize; 9],
    pub phase_live: [usize; 9],
}

pub fn measure_request_json(request: &str) -> Result<String, String> {
    measure_request(request, |_| None)
}

/// For the fresh-process audit executable. Checkpoints delimit synchronous
/// solver calls from input construction through independent result checking.
#[cfg(feature = "future-memory-audit")]
pub fn measure_request_json_with_allocation_bound(
    request: &str,
    observe: fn(AllocationAuditCheckpoint) -> Option<AllocationAuditPeaks>,
) -> Result<String, String> {
    measure_request(request, observe)
}

fn d4_inline_upper(workload: &WorkloadV1) -> Option<usize> {
    match workload {
        WorkloadV1::D4Orbit { .. } => Some(std::mem::size_of::<HashLifeEngine>()),
        WorkloadV1::D4Session { operation, .. } if operation == "snapshot-open" => {
            std::mem::size_of::<HashLifeSession>().checked_mul(2)
        }
        WorkloadV1::D4Session { .. } | WorkloadV1::SeededSoup { .. } => {
            Some(std::mem::size_of::<HashLifeSession>())
        }
        WorkloadV1::FaqFourTick { .. }
        | WorkloadV1::MongeMarkedSeam { .. }
        | WorkloadV1::MongeFourTick { .. } => Some(std::mem::size_of::<HashLifeSession>()),
        _ => None,
    }
}

fn measure_request(
    request: &str,
    observe: fn(AllocationAuditCheckpoint) -> Option<AllocationAuditPeaks>,
) -> Result<String, String> {
    if request.len() > 64 * 1024 {
        return Err("measurement request too large".into());
    }
    let parsed: Request = serde_json::from_str(request).map_err(|error| error.to_string())?;
    if parsed
        .allocation_audit_scope
        .as_deref()
        .is_some_and(|scope| !matches!(scope, "d4-joint-v1" | "faq-four-v1"))
    {
        return Err("unsupported allocation audit scope".into());
    }
    let d4_inline = if parsed.allocation_audit_scope.is_some() {
        if parsed.profile != ExecutionProfile::Interface8 {
            return Err("unsupported D4 profile for allocation scope".into());
        }
        if parsed.allocation_audit_scope.as_deref() == Some("d4-joint-v1")
            && matches!(&parsed.case.workload, WorkloadV1::FaqFourTick { .. })
        {
            return Err("unsupported D4 workload for allocation scope".into());
        }
        Some(
            d4_inline_upper(&parsed.case.workload)
                .ok_or("unsupported D4 workload for allocation scope")?,
        )
    } else {
        None
    };
    if parsed.schema_version != 1 {
        return Err("unsupported measurement schema".into());
    }
    let mut peaks = None;
    let mut checkpoint = |phase| {
        peaks = observe(phase);
    };
    let (measurement, zero_start_state, observed_retained_high_water_bytes) =
        measure_case(&parsed, &mut checkpoint)?;
    let tracked_memory_limit_bytes = allocation_limit(&parsed.case);
    let mut nonce = std::collections::hash_map::RandomState::new().build_hasher();
    nonce.write(request.as_bytes());
    nonce.write_u32(std::process::id());
    let envelope = Envelope {
        schema_version: 1,
        allocation_audit_scope: parsed.allocation_audit_scope.clone(),
        request_sha256: digest(request.as_bytes()),
        warm_prefix_complete: parsed.warm_prefix,
        process_id: std::process::id(),
        process_nonce: format!("{}-{:016x}", std::process::id(), nonce.finish()),
        zero_start_state,
        tracked_memory_limit_bytes,
        observed_retained_high_water_bytes,
        process_rust_allocation_peak_upper_bound_bytes: peaks
            .as_ref()
            .map(|evidence| evidence.process_upper_bound),
        process_rust_logical_peak_upper_bound_bytes: peaks
            .as_ref()
            .map(|evidence| evidence.process_logical_upper_bound),
        // Interface8 has no modeled packed-H2 topology charge. Its inline
        // charges (admission, tickets, experimental state) fit in FutureState.
        engine_accounted_inline_upper_bound_bytes: peaks
            .as_ref()
            .filter(|_| parsed.profile == ExecutionProfile::Interface8)
            .map(|_| d4_inline.unwrap_or(std::mem::size_of::<FutureState>())),
        engine_accounted_inline_lower_bound_bytes: {
            #[cfg(feature = "future-memory-audit")]
            {
                if parsed.allocation_audit_scope.as_deref() == Some("faq-four-v1")
                    && peaks.is_some()
                    && matches!(
                        &parsed.case.workload,
                        WorkloadV1::FaqFourTick { .. } | WorkloadV1::D4Session { .. }
                    )
                {
                    Some(FutureState::accounted_inline_lower_bound())
                } else {
                    None
                }
            }
            #[cfg(not(feature = "future-memory-audit"))]
            {
                None
            }
        },
        solver_logical_allocation_peak_lower_bound_bytes: peaks
            .as_ref()
            .map(|evidence| evidence.solver_lower_bound),
        allocation_phase_requested_peak_bytes: peaks.as_ref().map(|evidence| evidence.phase_peaks),
        allocation_phase_requested_live_bytes: peaks.as_ref().map(|evidence| evidence.phase_live),
        measurement,
    };
    serde_json::to_string(&envelope).map_err(|error| error.to_string())
}

pub(super) fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn allocation_limit(case: &CorpusCaseV1) -> u128 {
    case.allocation_hard_limit_bytes
        .unwrap_or_else(|| crate::hashlife::HashLifeLimits::default().hard_memory_bytes)
}

fn measure_case(
    request: &Request,
    checkpoint: &mut dyn FnMut(AllocationAuditCheckpoint),
) -> Result<(Measurement, bool, u128), String> {
    match &request.case.workload {
        WorkloadV1::Pattern { name, generations } => {
            let grid = crate::generators::pattern_by_name(name).ok_or("unknown corpus pattern")?;
            measure_grid(request, grid, *generations, checkpoint)
        }
        WorkloadV1::SeededSoup { side, generations } => {
            if request.allocation_audit_scope.as_deref() == Some("d4-joint-v1") {
                return d4_joint::measure_session(request, "soup", *side, *generations, checkpoint);
            }
            if !(1..=64).contains(side) {
                return Err("soup side exceeds bounded validation domain".into());
            }
            let grid = crate::generators::random_soup(
                i64::from(*side),
                i64::from(*side),
                35,
                request.case.seed,
            );
            measure_grid(request, grid, *generations, checkpoint)
        }
        WorkloadV1::TilePair {
            bits_a,
            bits_b,
            level,
            exponent,
            repetitions,
        } => measure_tiles(
            request,
            TileBatch {
                bits: &[*bits_a, *bits_b],
                quadrants: None,
            },
            *level,
            *exponent,
            *repetitions,
            checkpoint,
        ),
        WorkloadV1::FaqFourTick {
            words,
            frame,
            seam,
            marks,
            weights,
            work_budget,
            repetitions,
            background_side,
            prelude_generations,
        } => {
            let demand = crate::hashlife::scheduler::packed_parent::faq_four_tick::Demand {
                frame: *frame,
                seam: *seam,
                marks: *marks,
                weights: *weights,
            };
            faq_four_tick::measure(
                request,
                *words,
                demand,
                *work_budget,
                *repetitions,
                (*background_side, *prelude_generations),
                checkpoint,
            )
        }
        WorkloadV1::FaqMarkedSeam {
            words,
            frame,
            seam,
            marks,
            weights,
            live_range,
        } => {
            let demand =
                crate::hashlife::scheduler::packed_parent::deep_constraint::faq_ai::Demand {
                    frame: *frame,
                    seam: *seam,
                    marks: *marks,
                    weights: *weights,
                    live_range: *live_range,
                };
            faq_marked_seam::measure(request, *words, demand, checkpoint)
        }
        WorkloadV1::MongeMarkedSeam {
            words,
            frame,
            seam,
            marks,
            weights,
            repetitions,
            background_side,
            prelude_generations,
        } => {
            let demand =
                crate::hashlife::scheduler::packed_parent::deep_constraint::faq_ai::Demand {
                    frame: *frame,
                    seam: *seam,
                    marks: *marks,
                    weights: *weights,
                    live_range: [0, 6],
                };
            monge_marked_seam::measure(
                request,
                *words,
                demand,
                *repetitions,
                (*background_side, *prelude_generations),
                checkpoint,
            )
        }
        WorkloadV1::MongeFourTick {
            words,
            frame,
            seam,
            marks,
            weights,
            rows,
            columns,
            work_budget,
            carry_sector,
            repetitions,
            background_side,
            prelude_generations,
        } => {
            let chart = crate::hashlife::scheduler::packed_parent::faq_four_tick::Demand {
                frame: *frame,
                seam: *seam,
                marks: *marks,
                weights: *weights,
            };
            let demand = crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::CostDemand {
                chart, rows: *rows, columns: *columns, carry_sector: *carry_sector,
            };
            monge_four_tick::measure(
                request,
                *words,
                demand,
                *work_budget,
                *repetitions,
                (*background_side, *prelude_generations),
                checkpoint,
            )
        }
        WorkloadV1::ThroughFirstHit {
            words,
            frames,
            covector,
            modulus,
            prior,
            physical_seam,
        } => {
            let demand = crate::hashlife::scheduler::packed_parent::through_glider::Demand {
                frames: *frames,
                covector: *covector,
                modulus: *modulus,
                prior: *prior,
                physical_seam: *physical_seam,
            };
            through_first_hit::measure(request, *words, demand, checkpoint)
        }
        WorkloadV1::H2EmptyQuadrants {
            tiles,
            quadrants,
            exponent,
            repetitions,
        } => {
            if tiles.len() != quadrants.len()
                || !(1..=16).contains(&tiles.len())
                || tiles.contains(&0)
                || quadrants.iter().any(|&quadrant| quadrant > 3)
                || tiles
                    .iter()
                    .zip(quadrants)
                    .enumerate()
                    .any(|(i, (bits, quadrant))| {
                        tiles[..i]
                            .iter()
                            .zip(&quadrants[..i])
                            .any(|pair| pair == (bits, quadrant))
                    })
            {
                return Err("invalid bounded H2 quadrant workload".into());
            }
            measure_tiles(
                request,
                TileBatch {
                    bits: tiles,
                    quadrants: Some(quadrants),
                },
                4,
                *exponent,
                *repetitions,
                checkpoint,
            )
        }
        WorkloadV1::D4Orbit {
            bits,
            shape_class,
            level,
            exponent,
            repetitions,
        } => d4_joint::measure_orbit(
            request,
            *bits,
            shape_class,
            *level,
            *exponent,
            *repetitions,
            checkpoint,
        ),
        WorkloadV1::D4Session {
            operation,
            side,
            generations,
        } => d4_joint::measure_session(request, operation, *side, *generations, checkpoint),
        WorkloadV1::TileFamily {
            base,
            variable_bits,
            max_members,
            level,
            exponent,
        } => measure_family(
            request,
            *base,
            *variable_bits,
            *max_members,
            *level,
            *exponent,
            checkpoint,
        ),
    }
}

fn measure_grid(
    request: &Request,
    grid: BitGrid,
    generations: u64,
    checkpoint: &mut dyn FnMut(AllocationAuditCheckpoint),
) -> Result<(Measurement, bool, u128), String> {
    if generations == 0 || generations > 8192 {
        return Err("generation count outside validation budget".into());
    }
    checkpoint(AllocationAuditCheckpoint::BeforeSolver);
    let started = std::time::Instant::now();
    let defaults = crate::hashlife::HashLifeLimits::default();
    let hard_memory_bytes = allocation_limit(&request.case);
    let mut session = HashLifeSession::with_limits(crate::hashlife::HashLifeLimits {
        soft_memory_bytes: defaults.soft_memory_bytes.min(hard_memory_bytes),
        hard_memory_bytes,
    });
    let mut observed_retained_high_water_bytes = session.allocated_bytes();
    let zero = session.generation() == 0 && session.population_count().is_none();
    session.future_profile(request.profile);
    if let Some(controls) = request.controls {
        if let Some(enabled) = controls.h2_empty_guard {
            session.set_h2_empty_guard(enabled);
        }
        if let Some(enabled) = controls.constraint_separator {
            session.set_constraint_separator(enabled);
        }
        if let Some(enabled) = controls.through_sector {
            session.set_through_sector(enabled);
        }
        session.future_cutover_controls(
            controls.warm_hit,
            controls.packed_parent,
            controls.separator || controls.separator_candidate,
            controls.separator_candidate,
            controls.direct_canonical,
            controls.exhaustive_orientations,
        );
    }
    session
        .try_load_grid(&grid)
        .map_err(|error| format!("embed: {error:?}"))?;
    observed_retained_high_water_bytes =
        observed_retained_high_water_bytes.max(session.allocated_bytes());
    let prefix = if request.warm_prefix {
        generations.min(8)
    } else {
        0
    };
    if prefix != 0 {
        session
            .advance_root(prefix)
            .map_err(|error| format!("prefix: {error:?}"))?;
        observed_retained_high_water_bytes =
            observed_retained_high_water_bytes.max(session.allocated_bytes());
    }
    if prefix < generations {
        session
            .advance_root(generations - prefix)
            .map_err(|error| format!("advance: {error:?}"))?;
        observed_retained_high_water_bytes =
            observed_retained_high_water_bytes.max(session.allocated_bytes());
    }
    let elapsed = started.elapsed().as_nanos();
    checkpoint(AllocationAuditCheckpoint::AfterSolver);
    let mut measurement =
        session.future_measurement(request.profile, &request.case.name, elapsed, &[])?;
    let actual = session
        .extract_grid(crate::hashlife::GridExtractionPolicy::FullGridIfUnder {
            max_population: oracle::MAX_CELLS as u128,
            max_chunks: oracle::MAX_CELLS,
            max_bounds_span: 1 << 20,
        })
        .map_err(|error| format!("validation extraction: {error:?}"))?;
    let expected = oracle::evolve(grid, generations)?;
    if actual != expected {
        return Err("independent cell differential".into());
    }
    measurement.exact_digest = oracle::exact_digest(&actual);
    Ok((measurement, zero, observed_retained_high_water_bytes))
}

#[derive(Clone, Copy)]
struct TileBatch<'a> {
    bits: &'a [u64],
    quadrants: Option<&'a [u8]>,
}

impl TileBatch<'_> {
    fn quadrant(self, index: usize) -> Option<usize> {
        self.quadrants
            .map(|quadrants| usize::from(quadrants[index]))
    }
}

fn measure_tiles(
    request: &Request,
    inputs: TileBatch<'_>,
    level: u32,
    exponent: u32,
    repetitions: u32,
    checkpoint: &mut dyn FnMut(AllocationAuditCheckpoint),
) -> Result<(Measurement, bool, u128), String> {
    if !(3..=8).contains(&level) || exponent > level - 2 || repetitions == 0 || repetitions > 8192 {
        return Err("tile workload exceeds bounded validation domain".into());
    }
    checkpoint(AllocationAuditCheckpoint::BeforeSolver);
    let started = std::time::Instant::now();
    let mut engine = HashLifeEngine {
        allocation_hard_limit: allocation_limit(&request.case),
        ..HashLifeEngine::default()
    };
    #[cfg(feature = "authoritative-d4")]
    let acquisition_epoch = engine.arena_epoch;
    let mut observed_retained_high_water_bytes = engine.allocated_bytes() as u128;
    let zero = pristine_engine(&engine);
    engine.future_state.experimental.profile = request.profile;
    if let Some(controls) = request.controls {
        controls.apply(&mut engine);
    }
    let mut roots = [engine.dead_leaf; 16];
    let mut results = [engine.dead_leaf; 16];
    let count = inputs.bits.len();
    #[cfg(feature = "authoritative-d4")]
    {
        crate::hashlife::scheduler::packed_parent::tile_nodes_8x8(
            &mut engine,
            inputs.bits,
            &mut roots[..count],
        );
        if engine.allocation_failed() {
            return Err("mandatory tile acquisition allocation failed".into());
        }
    }
    for (index, (&bits, root)) in inputs.bits.iter().zip(&mut roots).enumerate() {
        #[cfg(not(feature = "authoritative-d4"))]
        let leaf = tile_node(&mut engine, bits, 8);
        #[cfg(feature = "authoritative-d4")]
        let leaf = {
            let _ = bits;
            *root
        };
        *root = leaf;
        observed_retained_high_water_bytes =
            observed_retained_high_water_bytes.max(engine.allocated_bytes() as u128);
        for _ in 3..level {
            *root = if let Some(quadrant) = inputs.quadrant(index) {
                let mut children = [engine.empty(3); 4];
                children[quadrant] = leaf;
                engine.join(children[0], children[1], children[2], children[3])
            } else {
                engine.join(*root, *root, *root, *root)
            };
            observed_retained_high_water_bytes =
                observed_retained_high_water_bytes.max(engine.allocated_bytes() as u128);
        }
        if engine.allocation_failed() {
            return Err("mandatory tile acquisition allocation failed".into());
        }
    }
    // A requested prefix is measured, not hidden cache warming.
    let queries = repetitions + u32::from(request.warm_prefix);
    for _ in 0..queries {
        for (&root, result) in roots[..count].iter().zip(&mut results[..count]) {
            *result = engine.advance_pow2(root, exponent);
            observed_retained_high_water_bytes =
                observed_retained_high_water_bytes.max(engine.allocated_bytes() as u128);
            if engine.allocation_failed() {
                return Err("mandatory tile allocation failed".into());
            }
        }
    }
    let elapsed = started.elapsed().as_nanos();
    checkpoint(AllocationAuditCheckpoint::AfterSolver);
    let mut measurement = report(
        &engine,
        request.profile,
        &request.case.name,
        1_u64 << exponent,
        elapsed,
        &[],
    )?;
    #[cfg(feature = "authoritative-d4")]
    if engine.arena_epoch == acquisition_epoch
        && !engine.future_state.experimental.exhaustive_orientations
    {
        // Read the acquired occurrences after timing. Distinct physical roots
        // with one owner and a nonidentity frame attest actual D4 use even
        // when every frame was restored without an uncached orientation request.
        let acquired = &roots[..count];
        let shared = acquired
            .iter()
            .enumerate()
            .filter(|&(i, &root)| {
                if acquired[..i].contains(&root) {
                    return false;
                }
                let frame = engine.node_columns.identity_ref(root);
                frame.frame() != crate::symmetry::D4Symmetry::Identity
                    && acquired.iter().any(|&other| {
                        root != other
                            && engine.node_columns.identity_ref(other).raw() == frame.raw()
                    })
            })
            .count();
        let path = &mut measurement.cutover_counters.path_receipt;
        path.authoritative_d4_shared_nonidentity_roots = shared;
        path.authoritative_d4_transforms += shared;
    }
    measurement.exact_digest = digest(&validate_tiles(
        &engine,
        inputs,
        &results[..count],
        level,
        exponent,
    )?);
    Ok((measurement, zero, observed_retained_high_water_bytes))
}

fn validate_tiles(
    engine: &HashLifeEngine,
    inputs: TileBatch<'_>,
    results: &[NodeId],
    level: u32,
    exponent: u32,
) -> Result<Vec<u8>, String> {
    if inputs.bits.len() != results.len() {
        return Err("missing tile result".into());
    }
    let side = 1_u32 << level;
    let mut observed = Vec::new();
    for (index, (&bits, &result)) in inputs.bits.iter().zip(results).enumerate() {
        let quadrant = inputs.quadrant(index);
        let mut grid = BitGrid::empty();
        for y in 0..side {
            for x in 0..side {
                let local = (y % 8) * 8 + x % 8;
                let occupied_quadrant =
                    quadrant.is_none_or(|q| usize::try_from((y / 8) * 2 + (x / 8)).ok() == Some(q));
                if occupied_quadrant && bits & (1_u64 << local) != 0 {
                    grid.set(i64::from(x), i64::from(y), true);
                }
            }
        }
        let expected_grid = oracle::evolve(grid, 1_u64 << exponent)?;
        for y in 0..side / 2 {
            for x in 0..side / 2 {
                let actual = engine.node_cell_alive(result, 0, 0, i64::from(x), i64::from(y));
                let expected = expected_grid.get(i64::from(x + side / 4), i64::from(y + side / 4));
                if actual != expected {
                    return Err("independent centered tile differential".into());
                }
                observed.push(u8::from(actual));
            }
        }
    }
    Ok(observed)
}

fn measure_family(
    request: &Request,
    base: u64,
    variables: u64,
    members: u32,
    level: u32,
    exponent: u32,
    checkpoint: &mut dyn FnMut(AllocationAuditCheckpoint),
) -> Result<(Measurement, bool, u128), String> {
    if !(3..=4).contains(&level)
        || exponent > level - 2
        || variables.count_ones() > 8
        || members == 0
        || members > 128
        || members > (1_u32 << variables.count_ones())
    {
        return Err("family workload outside bounded validation domain".into());
    }
    let mut positions = [0_u32; 8];
    let mut count = 0;
    for bit in 0..64 {
        if variables & (1_u64 << bit) != 0 {
            positions[count] = bit;
            count += 1;
        }
    }
    checkpoint(AllocationAuditCheckpoint::BeforeSolver);
    let started = std::time::Instant::now();
    let mut engine = HashLifeEngine {
        allocation_hard_limit: allocation_limit(&request.case),
        ..HashLifeEngine::default()
    };
    let mut observed_retained_high_water_bytes = engine.allocated_bytes() as u128;
    let zero = pristine_engine(&engine);
    engine.future_state.experimental.profile = request.profile;
    if let Some(controls) = request.controls {
        controls.apply(&mut engine);
    }
    let mut inputs = [0_u64; 128];
    let mut outputs = [engine.dead_leaf; 128];
    for member in 0..members {
        let mut bits = base;
        for (index, bit) in positions[..count].iter().enumerate() {
            if member & (1 << index) != 0 {
                bits ^= 1_u64 << bit;
            }
        }
        let slot = usize::try_from(member).map_err(|_| "member index")?;
        inputs[slot] = bits;
        let leaf = tile_node(&mut engine, bits, 8);
        observed_retained_high_water_bytes =
            observed_retained_high_water_bytes.max(engine.allocated_bytes() as u128);
        let root = if level == 3 {
            leaf
        } else {
            let root = engine.join(leaf, leaf, leaf, leaf);
            observed_retained_high_water_bytes =
                observed_retained_high_water_bytes.max(engine.allocated_bytes() as u128);
            root
        };
        outputs[slot] = engine.advance_pow2(root, exponent);
        observed_retained_high_water_bytes =
            observed_retained_high_water_bytes.max(engine.allocated_bytes() as u128);
        if engine.allocation_failed() {
            return Err("family allocation failure".into());
        }
    }
    let elapsed = started.elapsed().as_nanos();
    checkpoint(AllocationAuditCheckpoint::AfterSolver);
    let mut measurement = report(
        &engine,
        request.profile,
        &request.case.name,
        1_u64 << exponent,
        elapsed,
        &[],
    )?;
    let count = usize::try_from(members).map_err(|_| "member count")?;
    // A shared centered result alone would not prove family equivalence under
    // arbitrary exterior inputs. Validate the stronger exact H1 function after
    // measurement in an independent registry. Equal H1 functions also preserve
    // the composed parent context and all later positive times.
    let class = kernels::scalar_h1(inputs[0]);
    for &bits in &inputs[1..count] {
        if kernels::scalar_h1(bits) != class {
            return Err("tile family is not one exact packed H1 interface".into());
        }
    }
    measurement.proved_family_members = count;
    measurement.exact_digest = digest(&validate_tiles(
        &engine,
        TileBatch {
            bits: &inputs[..count],
            quadrants: None,
        },
        &outputs[..count],
        level,
        exponent,
    )?);
    Ok((measurement, zero, observed_retained_high_water_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    // This frozen future-profile corpus is for the production shape owner.
    // Authoritative D4 has a separate paired workload and pressure gate.
    #[cfg(not(feature = "authoritative-d4"))]
    #[test]
    fn frozen_selection_pressure_applies_and_reaches_its_declared_limit() -> Result<(), String> {
        let manifest: crate::hashlife::future::promotion::ApprovalManifestV1 =
            serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/benchmarks/future_promotion_v1.json"
            )))
            .map_err(|error| error.to_string())?;
        for case in manifest
            .expected_corpus
            .selection
            .iter()
            .filter(|case| case.family == "near-pressure")
        {
            let request = serde_json::json!({
                "schemaVersion": 1,
                "profile": "interface8",
                "case": case,
                "warmPrefix": true,
            });
            let reply: serde_json::Value =
                serde_json::from_str(&measure_request_json(&request.to_string())?)
                    .map_err(|error| error.to_string())?;
            let limit = reply["trackedMemoryLimitBytes"]
                .as_u64()
                .ok_or("pressure limit missing")?;
            let high_water = reply["observedRetainedHighWaterBytes"]
                .as_u64()
                .ok_or("pressure retained high-water missing")?;
            assert_eq!(
                u128::from(limit),
                case.allocation_hard_limit_bytes.unwrap_or_default()
            );
            assert!(
                u128::from(high_water) * 4 >= u128::from(limit) * 3,
                "{} retained_high_water={high_water} limit={limit}",
                case.name
            );
            assert!(
                reply["measurement"]["candidateUnavailable"]
                    .as_u64()
                    .is_some_and(|unavailable| unavailable == 0)
            );
        }
        Ok(())
    }

    #[test]
    fn family_profiles_execute_the_same_distinct_states() -> Result<(), String> {
        let mut request = serde_json::json!({
            "schemaVersion": 1,
            "profile": "interface8",
            "case": {
                "name": "family-protocol",
                "family": "reuse",
                "seed": 0,
                "workload": {
                    "kind": "tile-family",
                    "base": u64::MAX,
                    "variable_bits": (1_u64 << 10) | (1_u64 << 13),
                    "max_members": 4,
                    "level": 3,
                    "exponent": 0
                }
            },
            "warmPrefix": true
        });
        let mut expected = None;
        for profile in ["structural-only", "interface8", "candidate", "candidate-h2"] {
            request["profile"] = serde_json::Value::from(profile);
            let reply: serde_json::Value =
                serde_json::from_str(&measure_request_json(&request.to_string())?)
                    .map_err(|error| error.to_string())?;
            let measurement = &reply["measurement"];
            if let Some(expected) = &expected {
                assert_eq!(&measurement["exactDigest"], expected);
            } else {
                expected = Some(measurement["exactDigest"].clone());
            }
            assert_eq!(measurement["generation"], 1);
            assert_eq!(measurement["fullGridMaterializations"], 0);
        }
        request["case"]["workload"]["max_members"] = serde_json::Value::from(5);
        assert!(measure_request_json(&request.to_string()).is_err());
        request["case"]["workload"]["max_members"] = serde_json::Value::from(4);
        request["case"]["workload"]["level"] = serde_json::Value::from(32);
        assert!(measure_request_json(&request.to_string()).is_err());
        Ok(())
    }

    #[test]
    fn request_validation_and_child_identity_are_not_parent_assertions() -> Result<(), String> {
        let request = r#"{"schemaVersion":1,"profile":"candidate","case":{"name":"small","family":"reuse","seed":1,"workload":{"kind":"tile-pair","bits_a":18446744073709551615,"bits_b":18446744073709549567,"level":3,"exponent":0,"repetitions":2}},"warmPrefix":true}"#;
        let first: serde_json::Value = serde_json::from_str(&measure_request_json(request)?)
            .map_err(|error| error.to_string())?;
        let second: serde_json::Value = serde_json::from_str(&measure_request_json(request)?)
            .map_err(|error| error.to_string())?;
        assert_eq!(first["processId"], std::process::id());
        assert_eq!(first["zeroStartState"], true);
        assert_ne!(first["processNonce"], second["processNonce"]);
        assert_eq!(
            first["measurement"]["exactDigest"],
            second["measurement"]["exactDigest"]
        );
        assert!(measure_request_json("{}").is_err());
        Ok(())
    }
}
