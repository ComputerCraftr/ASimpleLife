//! Frozen, paired D4 workloads. Both binaries execute this identical harness.
use super::{
    AllocationAuditCheckpoint, HashLifeSession, Measurement, Request, TileBatch, allocation_limit,
    corpus_v1_soft_limit, measure_tiles, oracle,
};

fn oriented_tile(bits: u64, rotations: usize, reflected: bool) -> u64 {
    let mut out = 0;
    for y in 0..8 {
        for x in 0..8 {
            if bits & (1_u64 << (y * 8 + x)) == 0 {
                continue;
            }
            let (mut a, mut b) = (if reflected { 7 - x } else { x }, y);
            for _ in 0..rotations {
                (a, b) = (7 - b, a);
            }
            out |= 1_u64 << (b * 8 + a);
        }
    }
    out
}

pub(super) fn measure_orbit(
    request: &Request,
    bits: u64,
    shape_class: &str,
    level: u32,
    exponent: u32,
    repetitions: u32,
    checkpoint: &mut dyn FnMut(AllocationAuditCheckpoint),
) -> Result<(Measurement, bool, u128), String> {
    let mut orientations = [0_u64; 8];
    for rotations in 0..4 {
        for reflected in [false, true] {
            orientations[rotations * 2 + usize::from(reflected)] =
                oriented_tile(bits, rotations, reflected);
        }
    }
    let unique = orientations
        .iter()
        .enumerate()
        .filter(|(i, value)| !orientations[..*i].contains(value))
        .count();
    if !matches!(
        (shape_class, unique),
        ("asymmetric", 8) | ("symmetric", 2..=7)
    ) {
        return Err("D4 shape class does not match exact orbit".into());
    }
    measure_tiles(
        request,
        TileBatch {
            bits: &orientations,
            quadrants: None,
        },
        level,
        exponent,
        repetitions,
        checkpoint,
    )
}

pub(super) fn measure_session(
    request: &Request,
    operation: &str,
    side: u32,
    generations: u64,
    checkpoint: &mut dyn FnMut(AllocationAuditCheckpoint),
) -> Result<(Measurement, bool, u128), String> {
    if !(1..=64).contains(&side)
        || !(1..=8192).contains(&generations)
        || !matches!(
            operation,
            "snapshot-open"
                | "snapshot-round-trip"
                | "pressure-gc"
                | "soup"
                | "wide-soup"
                | "wide-soup-warm"
        )
    {
        return Err("invalid bounded D4 session workload".into());
    }
    checkpoint(AllocationAuditCheckpoint::BeforeSolver);
    let mut started = std::time::Instant::now();
    // Inputs and snapshot buffers are created after the memory checkpoint.
    let mut grid =
        crate::generators::random_soup(i64::from(side), i64::from(side), 35, request.case.seed);
    if operation.starts_with("wide-soup") {
        for (x, y) in [
            (65536, 65536),
            (65537, 65536),
            (65536, 65537),
            (65537, 65537),
        ] {
            grid.set(x, y, true);
        }
    }
    #[cfg(feature = "future-memory-audit")]
    checkpoint(AllocationAuditCheckpoint::Phase(0));
    let hard = allocation_limit(&request.case);
    let soft = corpus_v1_soft_limit(hard, operation == "pressure-gc");
    let mut session = HashLifeSession::with_limits(crate::hashlife::HashLifeLimits {
        soft_memory_bytes: soft,
        hard_memory_bytes: hard,
    });
    #[cfg(feature = "future-memory-audit")]
    checkpoint(AllocationAuditCheckpoint::Phase(1));
    let zero = session.generation() == 0 && session.population_count().is_none();
    let mut retained = session.allocated_bytes();
    session.future_profile(request.profile);
    if let Some(controls) = request.controls {
        if let Some(enabled) = controls.h2_empty_guard {
            session.set_h2_empty_guard(enabled);
        }
        if let Some(enabled) = controls.constraint_separator {
            session.set_constraint_separator(enabled);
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
    if operation == "snapshot-open" {
        let mut snapshot = Vec::new();
        crate::hashlife::snapshot::serialize_grid_to_writer(&grid, &mut snapshot)
            .map_err(|error| format!("serialize input: {error}"))?;
        if !snapshot.starts_with(crate::persistence::HASHLIFE_BINARY_MAGIC.as_bytes()) {
            return Err("snapshot input did not use native binary format".into());
        }
        #[cfg(feature = "future-memory-audit")]
        checkpoint(AllocationAuditCheckpoint::Phase(2));
        session
            .load_snapshot_reader(snapshot.as_slice())
            .map_err(|error| format!("snapshot open: {error:?}"))?;
        #[cfg(feature = "future-memory-audit")]
        checkpoint(AllocationAuditCheckpoint::Phase(3));
    } else {
        session
            .try_load_grid(&grid)
            .map_err(|error| format!("embed: {error:?}"))?;
        #[cfg(feature = "future-memory-audit")]
        checkpoint(AllocationAuditCheckpoint::Phase(3));
        if operation == "snapshot-round-trip" {
            let snapshot = session
                .export_snapshot_owned()
                .map_err(|error| format!("snapshot export: {error}"))?
                .ok_or("missing snapshot")?;
            if !snapshot
                .as_bytes()
                .starts_with(crate::persistence::HASHLIFE_BINARY_MAGIC.as_bytes())
            {
                return Err("snapshot export did not use native binary format".into());
            }
            #[cfg(feature = "future-memory-audit")]
            checkpoint(AllocationAuditCheckpoint::Phase(4));
            session
                .load_snapshot_owned(&snapshot)
                .map_err(|error| format!("snapshot reopen: {error:?}"))?;
            #[cfg(feature = "future-memory-audit")]
            checkpoint(AllocationAuditCheckpoint::Phase(5));
        }
    }
    if operation.starts_with("wide-soup") {
        let (x0, _, x1, _) = session
            .viewport_root_bounds()
            .ok_or("wide root unavailable")?;
        if x1 - x0 + 1 < 65536 {
            return Err("wide input did not reach level 16".into());
        }
    }
    let first = generations / 2;
    let ticks_pair = [first, generations - first];
    let mut warm_hit_start = 0;
    let mut warm_projected_start = 0;
    if operation == "wide-soup-warm" {
        for ticks in ticks_pair {
            if ticks > 0 {
                session
                    .advance_root(ticks)
                    .map_err(|error| format!("warm advance: {error:?}"))?;
            }
        }
        session
            .try_load_grid(&grid)
            .map_err(|error| format!("warm reload: {error:?}"))?;
        let prior = session.future_measurement(request.profile, &request.case.name, 0, &[])?;
        warm_hit_start = prior.cutover_counters.jump_cache_hits;
        warm_projected_start = prior.cutover_counters.path_receipt.spatial_projected_lanes;
        started = std::time::Instant::now();
    }
    retained = retained.max(session.allocated_bytes());
    // Prime and measured warm advances use exactly the same sequence.
    for (index, ticks) in ticks_pair.into_iter().enumerate() {
        if ticks > 0 {
            session
                .advance_root(ticks)
                .map_err(|error| format!("advance: {error:?}"))?;
        }
        retained = retained.max(session.allocated_bytes());
        #[cfg(feature = "future-memory-audit")]
        checkpoint(AllocationAuditCheckpoint::Phase(6 + index));
        #[cfg(not(feature = "future-memory-audit"))]
        let _ = index;
    }
    if operation == "pressure-gc" {
        session.benchmark_finish_active_run();
        retained = retained.max(session.allocated_bytes());
        #[cfg(feature = "future-memory-audit")]
        checkpoint(AllocationAuditCheckpoint::Phase(8));
    }
    let elapsed = started.elapsed().as_nanos();
    checkpoint(AllocationAuditCheckpoint::AfterSolver);
    let mut measurement =
        session.future_measurement(request.profile, &request.case.name, elapsed, &[])?;
    if operation == "wide-soup-warm" {
        measurement
            .cutover_counters
            .path_receipt
            .spatial_warm_hit_delta = measurement
            .cutover_counters
            .jump_cache_hits
            .saturating_sub(warm_hit_start);
        measurement
            .cutover_counters
            .path_receipt
            .spatial_warm_projected_delta = measurement
            .cutover_counters
            .path_receipt
            .spatial_projected_lanes
            .saturating_sub(warm_projected_start);
    }
    let actual = session
        .extract_grid(crate::hashlife::GridExtractionPolicy::FullGridIfUnder {
            max_population: oracle::MAX_CELLS as u128,
            max_chunks: oracle::MAX_CELLS,
            max_bounds_span: 1 << 20,
        })
        .map_err(|error| format!("validation extraction: {error:?}"))?;
    let expected = oracle::evolve(grid, generations)?;
    if actual != expected {
        return Err("independent D4 session cell differential".into());
    }
    measurement.exact_digest = oracle::exact_digest(&actual);
    Ok((measurement, zero, retained))
}

#[cfg(test)]
mod tests {

    #[test]
    fn spatial_wide_session_attests_real_dispatch_and_exact_grid() -> Result<(), String> {
        let request = serde_json::json!({"schemaVersion": 1, "profile": "interface8", "warmPrefix": false,
            "allocationAuditScope": "d4-joint-v1", "case": {"name": "wide-dispatch", "family": "spatial-wide", "seed": 9,
                "workload": {"kind": "d4-session", "operation": "wide-soup", "side": 16, "generations": 16}}});
        let output = super::super::measure_request_json(&request.to_string())?;
        let envelope: serde_json::Value =
            serde_json::from_str(&output).map_err(|error| error.to_string())?;
        let path = &envelope["measurement"]["pathReceipt"];
        assert_eq!(path["spatialJumpEnabled"], cfg!(feature = "spatial-jump"));
        let lanes = path["spatialProjectedLanes"]
            .as_u64()
            .ok_or("missing lane evidence")?;
        assert_eq!(lanes > 0, cfg!(feature = "spatial-jump"));
        Ok(())
    }

    #[test]
    fn d4_selection_pressure_calibration() -> Result<(), String> {
        if std::env::var_os("ASL_D4_SELECTION_CALIBRATION").is_none() {
            return Ok(());
        }
        let request = serde_json::json!({"schemaVersion": 1, "profile": "interface8", "warmPrefix": false,
            "allocationAuditScope": "d4-joint-v1", "case": {"name": "selection-pressure-gc-0",
                "family": "near-pressure", "seed": 8010844654791652507_u64, "allocationHardLimitBytes": 32000000,
                "workload": {"kind": "d4-session", "operation": "pressure-gc", "side": 32, "generations": 128}}});
        let output = super::super::measure_request_json(&request.to_string())?;
        println!("{output}");
        Ok(())
    }

    #[test]
    fn bounded_orbit_attests_shared_nonidentity_frames() -> Result<(), String> {
        // This symmetric orbit exercises saved frames without needing a scan.
        let request = serde_json::json!({"schemaVersion": 1, "profile": "interface8",
        "warmPrefix": false, "allocationAuditScope": "d4-joint-v1", "case": {
            "name": "symmetric-root-frames", "family": "d4-repeat", "seed": 23,
            "workload": {"kind": "d4-orbit", "bits": 17869152944933298159_u64,
                "shape_class": "symmetric", "level": 6, "exponent": 3, "repetitions": 2}
        }});
        let reply: serde_json::Value =
            serde_json::from_str(&super::super::measure_request_json(&request.to_string())?)
                .map_err(|error| error.to_string())?;
        let path = &reply["measurement"]["pathReceipt"];
        let shared = path["authoritativeD4SharedNonidentityRoots"]
            .as_u64()
            .ok_or("missing acquired-frame attestation")?;
        assert_eq!(shared > 0, cfg!(feature = "authoritative-d4"));
        assert!(
            path["authoritativeD4Transforms"]
                .as_u64()
                .is_some_and(|n| n >= shared)
        );
        Ok(())
    }

    #[cfg(feature = "future-memory-audit")]
    #[test]
    fn orbit_lifetime_brackets_acquisition_and_queries() -> Result<(), String> {
        use super::super::{AllocationAuditCheckpoint, Request, measure_case};
        for scope in ["d4-joint-v1", "d4-joint-v2"] {
            let request: Request = serde_json::from_value(serde_json::json!({
                "schemaVersion": 1, "profile": "interface8", "warmPrefix": false,
                "allocationAuditScope": scope, "case": {
                    "name":"lifetime", "family":"d4-repeat", "seed":9,
                    "workload":{"kind":"d4-orbit","bits":12816651773576916420_u64,
                        "shape_class":"asymmetric","level":4,"exponent":1,"repetitions":2}
                }
            }))
            .map_err(|e| e.to_string())?;
            let mut seen = Vec::new();
            measure_case(&request, &mut |checkpoint| {
                seen.push(match checkpoint {
                    AllocationAuditCheckpoint::BeforeSolver => 10,
                    AllocationAuditCheckpoint::Phase(i) => i,
                    AllocationAuditCheckpoint::AfterSolver => 11,
                })
            })?;
            if scope == "d4-joint-v2" {
                assert_eq!(seen, [10, 0, 1, 2, 11]);
            } else {
                assert_eq!(seen, [10, 11]);
            }
        }
        Ok(())
    }

    #[test]
    fn d4_fixture_codecs_validate_orbits_and_snapshot_operations() -> Result<(), String> {
        let cases = [
            serde_json::json!({"kind": "d4-orbit", "bits": 12816651773576916420_u64,
                "shape_class": "asymmetric", "level": 4, "exponent": 1, "repetitions": 1}),
            serde_json::json!({"kind": "d4-session", "operation": "snapshot-open", "side": 8, "generations": 2}),
            serde_json::json!({"kind": "d4-session", "operation": "snapshot-round-trip", "side": 8, "generations": 2}),
            serde_json::json!({"kind": "d4-session", "operation": "pressure-gc", "side": 8, "generations": 2}),
        ];
        for workload in cases {
            let request = serde_json::json!({"schemaVersion": 1, "profile": "interface8", "warmPrefix": false,
                "allocationAuditScope": "d4-joint-v1", "case": {"name": "fixture", "family": "test", "seed": 9, "workload": workload}});
            let result = super::super::measure_request_json(&request.to_string())?;
            let envelope: serde_json::Value =
                serde_json::from_str(&result).map_err(|error| error.to_string())?;
            assert_eq!(envelope["allocationAuditScope"], "d4-joint-v1");
            assert!(
                envelope["measurement"]["exactDigest"]
                    .as_str()
                    .is_some_and(|digest| !digest.is_empty())
            );
        }
        Ok(())
    }
}
