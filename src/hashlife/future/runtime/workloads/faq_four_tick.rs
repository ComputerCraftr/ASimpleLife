//! Explicit source-bound four-tick marked continuation measurement.
use super::*;
use crate::hashlife::scheduler::packed_parent::faq_four_tick::{Demand, Response};

#[cfg(test)]
thread_local! { static ARM_FAQ_WARM_POISON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

// Independent scalar baseline over the complete local board for each legal
// assignment. It does not use the cone evaluator or its intermediate masks.
fn literal(words: [u64; 4], demand: Demand) -> Option<Response> {
    if demand.frame >= 8 || demand.seam != [0, 1, 2, 3, 4, 5] {
        return None;
    }
    let transform = |(mut x, mut y): (usize, usize)| {
        if demand.frame & 1 != 0 {
            x = 15 - x;
        }
        for _ in 0..demand.frame / 2 {
            (x, y) = (15 - y, x);
        }
        (x, y)
    };
    let marks = [(6, 7), (8, 7)].map(transform);
    if demand.marks
        != marks.map(|(x, y)| {
            (
                u8::try_from(x).unwrap_or(255),
                u8::try_from(y).unwrap_or(255),
            )
        })
    {
        return None;
    }
    let ports = [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)].map(transform);
    let mut output = Response {
        forward: [255; 64],
        reverse: [255; 64],
        coefficients: [[0; 2]; 64],
        source_reads: 0,
        factors: 0,
        work_bound: 0,
        cache_hit: false,
    };
    for assignment in 0_u8..64 {
        if !(2..=4).contains(&assignment.count_ones()) {
            continue;
        }
        let mut board = [[false; 16]; 16];
        for (y, row) in board.iter_mut().enumerate() {
            for (x, cell) in row.iter_mut().enumerate() {
                *cell = words[(y / 8) * 2 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
            }
        }
        for (i, (x, y)) in ports.into_iter().enumerate() {
            board[y][x] = assignment & (1 << i) != 0;
        }
        let mut pair = [0_u8; 2];
        for tick in 1..=4 {
            let mut next = [[false; 16]; 16];
            for y in 1..15 {
                for x in 1..15 {
                    let mut n = 0;
                    for dy in 0..3 {
                        for dx in 0..3 {
                            if (dx, dy) != (1, 1) {
                                n += u8::from(board[y + dy - 1][x + dx - 1]);
                            }
                        }
                    }
                    next[y][x] = n == 3 || (n == 2 && board[y][x]);
                }
            }
            board = next;
            if tick == 2 || tick == 4 {
                let weight: u32 = marks
                    .into_iter()
                    .zip(demand.weights)
                    .map(|((x, y), w)| u32::from(board[y][x]) * u32::from(w))
                    .sum();
                pair[tick / 2 - 1] =
                    u8::try_from((weight * weight.saturating_sub(1) / 2) % 25).ok()?;
            }
        }
        let run = |cs: [u8; 2]| {
            let mut row = [1_u16, 2_u16];
            for (i, c) in cs.into_iter().enumerate() {
                row = [(row[0] * u16::from(c) + row[1]) % 25, row[0]];
                if row[0] == 3 {
                    return u8::try_from(i + 1).unwrap_or(0);
                }
            }
            0
        };
        output.coefficients[usize::from(assignment)] = pair;
        output.forward[usize::from(assignment)] = run(pair);
        output.reverse[usize::from(assignment)] = run([pair[1], pair[0]]);
    }
    Some(output)
}

pub(super) fn sample_chart(
    session: &HashLifeSession,
    origin: (i64, i64),
) -> Result<[u64; 4], String> {
    let mut words = [0_u64; 4];
    for y in 0..16_usize {
        for x in 0..16_usize {
            let px = origin.0 + i64::try_from(x).map_err(|_| "chart x")?;
            let py = origin.1 + i64::try_from(y).map_err(|_| "chart y")?;
            if session
                .sample_cell(px, py)
                .ok_or("chart source unavailable")?
            {
                words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
            }
        }
    }
    Ok(words)
}

pub(super) fn measure(
    request: &Request,
    words: [u64; 4],
    demand: Demand,
    budget: usize,
    repetitions: u32,
    background: (u32, u64),
    checkpoint: &mut dyn FnMut(AllocationAuditCheckpoint),
) -> Result<(Measurement, bool, u128), String> {
    if request.warm_prefix
        || repetitions > 256
        || (background.0 == 0 && background.1 != 0)
        || (background.0 != 0
            && (!(32..=80).contains(&background.0) || !(1..=256).contains(&background.1)))
    {
        return Err("invalid four-tick prefix, repetition count or background prelude".into());
    }
    checkpoint(AllocationAuditCheckpoint::BeforeSolver);
    let started = std::time::Instant::now();
    let offset = if background.0 == 0 {
        0
    } else {
        i64::from((background.0 - 16) / 2)
    };
    let origin = (offset, offset);
    let mut grid = if background.0 == 0 {
        BitGrid::empty()
    } else {
        crate::generators::random_soup(
            i64::from(background.0),
            i64::from(background.0),
            35,
            request.case.seed,
        )
    };
    for y in 0..16 {
        for x in 0..16 {
            let value = words[(y / 8) * 2 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
            grid.set(
                offset + i64::try_from(x).map_err(|_| "x")?,
                offset + i64::try_from(y).map_err(|_| "y")?,
                value,
            );
        }
    }
    let hard = allocation_limit(&request.case);
    let mut session = HashLifeSession::with_limits(crate::hashlife::HashLifeLimits {
        soft_memory_bytes: corpus_v1_soft_limit(hard, background.0 != 0),
        hard_memory_bytes: hard,
    });
    // Phase 0 ends after construction; phase 1 runs entirely while this
    // same session owns its inline engine state.
    #[cfg(feature = "future-memory-audit")]
    checkpoint(AllocationAuditCheckpoint::Phase(0));
    let zero = session.generation() == 0 && session.population_count().is_none();
    session.future_profile(request.profile);
    let enabled = request
        .controls
        .and_then(|controls| controls.faq_marked)
        .unwrap_or(false);
    if let Some(controls) = request.controls {
        if let Some(enabled) = controls.constraint_separator {
            session.set_constraint_separator(enabled);
        }
        session.future_cutover_controls(
            controls.warm_hit,
            controls.packed_parent,
            controls.separator,
            controls.separator_candidate,
            controls.direct_canonical,
            controls.exhaustive_orientations,
        );
        if let Some(h2) = controls.h2_empty_guard {
            session.set_h2_empty_guard(h2);
        }
    }
    session.set_faq_marked(enabled);
    session
        .try_load_grid(&grid)
        .map_err(|error| format!("four-tick load: {error:?}"))?;
    let mut retained = session.allocated_bytes();
    if background.1 != 0 {
        session
            .advance_root(background.1)
            .map_err(|error| format!("four-tick prelude: {error:?}"))?;
        retained = retained.max(session.allocated_bytes());
        session.benchmark_finish_active_run();
    }
    let mut optimized = false;
    let (mut source_reads, mut factors, mut work_bound, mut hits) = (0, 0, 0, 0);
    let mut result = None;
    let mut chart = None;
    for iteration in 0..repetitions.max(1) {
        #[cfg(test)]
        if iteration == 1 && ARM_FAQ_WARM_POISON.with(|flag| flag.get()) {
            crate::hashlife::session::POISON_FAQ_SOURCE.with(|flag| flag.set(true));
        }
        #[cfg(not(test))]
        let _ = iteration;
        let admitted = if enabled {
            session.try_faq_four_tick(origin, demand, budget)
        } else {
            None
        };
        optimized |= admitted.is_some();
        let response = match admitted {
            Some(response) => response,
            None => {
                if chart.is_none() {
                    chart = Some(sample_chart(&session, origin)?);
                }
                literal(chart.ok_or("chart unavailable")?, demand)
                    .ok_or("four-tick demand refused")?
            }
        };
        source_reads += response.source_reads;
        factors += response.factors;
        work_bound += response.work_bound;
        hits += usize::from(response.cache_hit);
        result = Some(response);
    }
    let result = result.ok_or("four-tick demand missing")?;
    let elapsed = started.elapsed().as_nanos();
    retained = retained.max(session.allocated_bytes());
    #[cfg(feature = "future-memory-audit")]
    checkpoint(AllocationAuditCheckpoint::Phase(1));
    checkpoint(AllocationAuditCheckpoint::AfterSolver);
    let reference = literal(
        match chart {
            Some(words) => words,
            None => sample_chart(&session, origin)?,
        },
        demand,
    )
    .ok_or("four-tick demand refused")?;
    if (result.coefficients, result.forward, result.reverse)
        != (reference.coefficients, reference.forward, reference.reverse)
    {
        return Err("four-tick literal differential".into());
    }
    let mut bytes = Vec::new();
    for pair in result.coefficients {
        bytes.extend(pair);
    }
    bytes.extend(result.forward);
    bytes.extend(result.reverse);
    let mut measurement =
        session.future_measurement(request.profile, &request.case.name, elapsed, &bytes)?;
    measurement.exact_digest = digest(&bytes);
    measurement.work.as_object_mut().ok_or("work receipt must be an object")?.insert("faqFourTick".into(), serde_json::json!({"optimized":optimized,"guardedSourceReads":source_reads,"literalChartReads":if chart.is_some() { 256 } else { 0 },"factors":factors,"workBound":work_bound,"cacheHits":hits,"repetitions":repetitions.max(1),"contextLanes":64,"legalContexts":50,"forward":result.forward.as_slice(),"reverse":result.reverse.as_slice(),"coefficients":result.coefficients.as_slice()}));
    Ok((measurement, zero, retained))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hashlife::future::POISON_FUTURE_ACQUISITION;
    use crate::hashlife::scheduler::POISON_DEPENDENCY_EXPANSION;
    use crate::hashlife::scheduler::packed_parent::deep_constraint::POISON_DEEP_OPEN;
    use crate::hashlife::scheduler::packed_parent::faq_four_tick::POISON_FAQ_PACKED;
    use crate::hashlife::session::POISON_FAQ_SOURCE;

    #[cfg(feature = "future-memory-audit")]
    static PHASE_SEQUENCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    #[cfg(feature = "future-memory-audit")]
    static SNAPSHOT_SEQUENCE: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    #[cfg(feature = "future-memory-audit")]
    fn observe_session_phase(phase: AllocationAuditCheckpoint) -> Option<AllocationAuditPeaks> {
        use std::sync::atomic::Ordering;
        let expected = match &phase {
            AllocationAuditCheckpoint::BeforeSolver => 0,
            AllocationAuditCheckpoint::Phase(0) => 1,
            AllocationAuditCheckpoint::Phase(1) => 2,
            AllocationAuditCheckpoint::AfterSolver => 3,
            _ => 99,
        };
        if PHASE_SEQUENCE
            .compare_exchange(expected, expected + 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            PHASE_SEQUENCE.store(99, Ordering::SeqCst);
        }
        if matches!(phase, AllocationAuditCheckpoint::AfterSolver) {
            let mut phase_peaks = [0; 9];
            phase_peaks[1] = 200_000;
            Some(AllocationAuditPeaks {
                process_upper_bound: 200_000,
                process_logical_upper_bound: 200_000,
                solver_lower_bound: 190_000,
                phase_peaks,
                phase_live: [0; 9],
            })
        } else {
            None
        }
    }

    #[cfg(feature = "future-memory-audit")]
    #[test]
    fn faq_memory_phase_is_bracketed_by_a_live_session() -> Result<(), String> {
        use std::sync::atomic::Ordering;
        PHASE_SEQUENCE.store(0, Ordering::SeqCst);
        let request = serde_json::json!({"schemaVersion":1,"profile":"interface8","warmPrefix":false,
            "allocationAuditScope":"faq-four-v1", "case":{"name":"phase", "family":"experimental", "seed":0,
            "workload":{"kind":"faq-four-tick", "words":[1,0,0,0], "frame":0,
                "seam":[0,1,2,3,4,5], "marks":[[6,7],[8,7]], "weights":[2,5], "work_budget":10000}},
            "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,"faqMarked":true}});
        let response: serde_json::Value =
            serde_json::from_str(&measure_request_json_with_allocation_bound(
                &request.to_string(),
                observe_session_phase,
            )?)
            .map_err(|e| e.to_string())?;
        assert_eq!(PHASE_SEQUENCE.load(Ordering::SeqCst), 4);
        let lower = response["engineAccountedInlineLowerBoundBytes"]
            .as_u64()
            .ok_or("inline lower")?;
        let upper = response["engineAccountedInlineUpperBoundBytes"]
            .as_u64()
            .ok_or("inline upper")?;
        assert!(0 < lower && lower <= upper);
        assert_eq!(response["allocationPhaseRequestedPeakBytes"][1], 200_000);
        Ok(())
    }

    #[cfg(feature = "future-memory-audit")]
    fn observe_snapshot_phase(phase: AllocationAuditCheckpoint) -> Option<AllocationAuditPeaks> {
        use std::sync::atomic::Ordering;
        let expected = match &phase {
            AllocationAuditCheckpoint::BeforeSolver => 0,
            AllocationAuditCheckpoint::Phase(0) => 1,
            AllocationAuditCheckpoint::Phase(1) => 2,
            AllocationAuditCheckpoint::Phase(3) => 3,
            AllocationAuditCheckpoint::Phase(4) => 4,
            AllocationAuditCheckpoint::Phase(5) => 5,
            AllocationAuditCheckpoint::Phase(6) => 6,
            AllocationAuditCheckpoint::Phase(7) => 7,
            AllocationAuditCheckpoint::AfterSolver => 8,
            _ => 99,
        };
        if SNAPSHOT_SEQUENCE
            .compare_exchange(expected, expected + 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            SNAPSHOT_SEQUENCE.store(99, Ordering::SeqCst);
        }
        if matches!(phase, AllocationAuditCheckpoint::AfterSolver) {
            let mut phase_peaks = [0; 9];
            phase_peaks[7] = 200_000;
            Some(AllocationAuditPeaks {
                process_upper_bound: 200_000,
                process_logical_upper_bound: 200_000,
                solver_lower_bound: 190_000,
                phase_peaks,
                phase_live: [0; 9],
            })
        } else {
            None
        }
    }

    #[cfg(feature = "future-memory-audit")]
    #[test]
    fn faq_snapshot_phases_follow_session_construction() -> Result<(), String> {
        use std::sync::atomic::Ordering;
        SNAPSHOT_SEQUENCE.store(0, Ordering::SeqCst);
        let request = serde_json::json!({"schemaVersion":1,"profile":"interface8","warmPrefix":false,
            "allocationAuditScope":"faq-four-v1", "case":{"name":"snapshot-phase", "family":"experimental", "seed":0,
            "workload":{"kind":"d4-session", "operation":"snapshot-round-trip", "side":8, "generations":8}}});
        let response: serde_json::Value =
            serde_json::from_str(&measure_request_json_with_allocation_bound(
                &request.to_string(),
                observe_snapshot_phase,
            )?)
            .map_err(|e| e.to_string())?;
        assert_eq!(SNAPSHOT_SEQUENCE.load(Ordering::SeqCst), 9);
        assert!(
            response["engineAccountedInlineLowerBoundBytes"]
                .as_u64()
                .is_some_and(|v| v > 0)
        );
        assert_eq!(response["allocationPhaseRequestedPeakBytes"][7], 200_000);
        Ok(())
    }

    #[test]
    fn faq_four_tick_public_request_uses_loaded_session_and_exact_fallback() -> Result<(), String> {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                POISON_FUTURE_ACQUISITION.with(|v| v.set(false));
                POISON_DEPENDENCY_EXPANSION.with(|v| v.set(false));
                POISON_FAQ_PACKED.with(|v| v.set(false));
                POISON_DEEP_OPEN.with(|v| v.set(false));
                POISON_FAQ_SOURCE.with(|v| v.set(false));
                ARM_FAQ_WARM_POISON.with(|v| v.set(false));
            }
        }
        let mut words = [0_u64; 4];
        for i in [0_usize, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76] {
            let (x, y) = (3 + i % 9, 3 + i / 9);
            words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
        let mut request = serde_json::json!({"schemaVersion":1,"profile":"interface8","warmPrefix":false,"allocationAuditScope":"faq-four-v1",
            "case":{"name":"faq-four-control","family":"experimental","seed":0,"workload":{
                "kind":"faq-four-tick","words":words,"frame":0,"seam":[0,1,2,3,4,5],
                "marks":[[6,7],[8,7]],"weights":[2,5],"work_budget":10000,"repetitions":2}},
            "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,"faqMarked":true}});
        let reset = Reset;
        POISON_FUTURE_ACQUISITION.with(|v| v.set(true));
        POISON_DEPENDENCY_EXPANSION.with(|v| v.set(true));
        POISON_FAQ_PACKED.with(|v| v.set(true));
        POISON_DEEP_OPEN.with(|v| v.set(true));
        ARM_FAQ_WARM_POISON.with(|v| v.set(true));
        let candidate: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(candidate["allocationAuditScope"], "faq-four-v1");
        assert_eq!(
            candidate["measurement"]["work"]["faqFourTick"]["optimized"],
            true
        );
        assert_eq!(
            candidate["measurement"]["work"]["faqFourTick"]["coefficients"][5],
            serde_json::json!([1, 10])
        );
        assert_eq!(
            candidate["measurement"]["work"]["faqFourTick"]["cacheHits"],
            1
        );
        assert_eq!(
            candidate["measurement"]["work"]["faqFourTick"]["guardedSourceReads"],
            93
        );
        drop(reset);
        request["controls"]["faqMarked"] = false.into();
        let baseline: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            candidate["measurement"]["exactDigest"],
            baseline["measurement"]["exactDigest"]
        );
        request["controls"]["faqMarked"] = true.into();
        request["case"]["workload"]["work_budget"] = 0.into();
        let fallback: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            fallback["measurement"]["work"]["faqFourTick"]["optimized"],
            false
        );
        assert_eq!(
            candidate["measurement"]["exactDigest"],
            fallback["measurement"]["exactDigest"]
        );
        request["case"]["workload"]["work_budget"] = 10000.into();
        request["case"]["workload"]["weights"] = serde_json::json!([255, 255]);
        let high_weights: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            high_weights["measurement"]["work"]["faqFourTick"]["optimized"],
            true
        );
        request["case"]["workload"]["weights"] = serde_json::json!([2, 5]);
        request["case"]["workload"]["background_side"] = 32.into();
        request["case"]["workload"]["prelude_generations"] = 257.into();
        assert!(measure_request_json(&request.to_string()).is_err());
        request["case"]["workload"]["prelude_generations"] = 256.into();
        request["case"]["workload"]["background_side"] = 81.into();
        assert!(measure_request_json(&request.to_string()).is_err());
        request["case"]["workload"]["background_side"] = 32.into();
        let evolved: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            evolved["measurement"]["work"]["faqFourTick"]["optimized"],
            true
        );
        request["controls"]["faqMarked"] = false.into();
        let evolved_baseline: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            evolved["measurement"]["exactDigest"],
            evolved_baseline["measurement"]["exactDigest"]
        );
        request["controls"]["faqMarked"] = true.into();
        request["case"]["workload"] = serde_json::json!({"kind":"d4-session", "operation":"snapshot-round-trip", "side":8, "generations":8});
        let snapshot: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            snapshot["measurement"]["constraintReceipt"]["deepAttempts"],
            0
        );
        request["allocationAuditScope"] = "d4-joint-v1".into();
        request["case"]["workload"] = serde_json::json!({"kind":"faq-four-tick", "words":words, "frame":0,
            "seam":[0,1,2,3,4,5], "marks":[[6,7],[8,7]], "weights":[2,5], "work_budget":10000});
        assert!(measure_request_json(&request.to_string()).is_err());
        Ok(())
    }

    #[test]
    fn faq_public_frames_match_literal_and_guards_do_not_read_source() -> Result<(), String> {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                POISON_FAQ_SOURCE.with(|flag| flag.set(false));
            }
        }
        let _reset = Reset;
        let mut words = [0_u64; 4];
        for i in [0_usize, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76] {
            let (x, y) = (3 + i % 9, 3 + i / 9);
            words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
        let mut request = serde_json::json!({"schemaVersion":1,"profile":"interface8","warmPrefix":false,
            "case":{"name":"faq-frame-guards","family":"experimental","seed":0,"workload":{
                "kind":"faq-four-tick","words":words,"frame":0,"seam":[0,1,2,3,4,5],
                "marks":[[6,7],[8,7]],"weights":[2,5],"work_budget":10000,"repetitions":1}},
            "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,"faqMarked":true}});
        for frame in 0_u8..8 {
            let transform = |(mut x, mut y): (u8, u8)| {
                if frame & 1 != 0 {
                    x = 15 - x;
                }
                for _ in 0..frame / 2 {
                    (x, y) = (15 - y, x);
                }
                (x, y)
            };
            let marks = [(6_u8, 7_u8), (8, 7)].map(transform);
            request["case"]["workload"]["frame"] = frame.into();
            request["case"]["workload"]["marks"] = serde_json::json!(marks);
            request["controls"]["faqMarked"] = true.into();
            let candidate: serde_json::Value =
                serde_json::from_str(&measure_request_json(&request.to_string())?)
                    .map_err(|e| e.to_string())?;
            assert_eq!(
                candidate["measurement"]["work"]["faqFourTick"]["optimized"],
                true
            );
            assert_eq!(
                candidate["measurement"]["work"]["faqFourTick"]["guardedSourceReads"],
                93
            );
            request["controls"]["faqMarked"] = false.into();
            let baseline: serde_json::Value =
                serde_json::from_str(&measure_request_json(&request.to_string())?)
                    .map_err(|e| e.to_string())?;
            assert_eq!(
                candidate["measurement"]["exactDigest"], baseline["measurement"]["exactDigest"],
                "frame {frame}"
            );
            for field in ["coefficients", "forward", "reverse"] {
                assert_eq!(
                    candidate["measurement"]["work"]["faqFourTick"][field],
                    baseline["measurement"]["work"]["faqFourTick"][field],
                    "frame {frame}, {field}"
                );
            }
            for assignment in 0_u8..64 {
                if !(2..=4).contains(&assignment.count_ones()) {
                    let index = usize::from(assignment);
                    assert_eq!(
                        candidate["measurement"]["work"]["faqFourTick"]["forward"][index],
                        255
                    );
                    assert_eq!(
                        candidate["measurement"]["work"]["faqFourTick"]["reverse"][index],
                        255
                    );
                }
            }
        }
        request["controls"]["faqMarked"] = true.into();
        request["case"]["workload"]["frame"] = 0.into();
        request["case"]["workload"]["marks"] = serde_json::json!([[6, 7], [8, 7]]);
        POISON_FAQ_SOURCE.with(|flag| flag.set(true));
        request["case"]["workload"]["work_budget"] = 0.into();
        let fallback: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            fallback["measurement"]["work"]["faqFourTick"]["optimized"],
            false
        );
        assert_eq!(
            fallback["measurement"]["work"]["faqFourTick"]["literalChartReads"],
            256
        );
        request["controls"]["faqMarked"] = false.into();
        let baseline: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            fallback["measurement"]["exactDigest"],
            baseline["measurement"]["exactDigest"]
        );
        request["controls"]["faqMarked"] = true.into();
        request["case"]["workload"]["work_budget"] = 10000.into();
        request["case"]["workload"]["seam"] = serde_json::json!([1, 0, 2, 3, 4, 5]);
        assert!(measure_request_json(&request.to_string()).is_err());
        request["case"]["workload"]["seam"] = serde_json::json!([0, 1, 2, 3, 4, 5]);
        request["case"]["workload"]["marks"] = serde_json::json!([[8, 7], [6, 7]]);
        assert!(measure_request_json(&request.to_string()).is_err());
        request["case"]["workload"]["marks"] = serde_json::json!([[6, 7], [8, 7]]);
        request["case"]["workload"]["frame"] = 8.into();
        assert!(measure_request_json(&request.to_string()).is_err());
        Ok(())
    }

    #[test]
    fn interacting_hasse_first_hit_carries_the_nonzero_prior() -> Result<(), String> {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                POISON_FUTURE_ACQUISITION.with(|v| v.set(false));
                POISON_DEPENDENCY_EXPANSION.with(|v| v.set(false));
                POISON_FAQ_PACKED.with(|v| v.set(false));
                POISON_DEEP_OPEN.with(|v| v.set(false));
                POISON_FAQ_SOURCE.with(|v| v.set(false));
                ARM_FAQ_WARM_POISON.with(|v| v.set(false));
            }
        }

        let base = [
            (3_usize, 5_usize),
            (7, 7),
            (4, 9),
            (3, 8),
            (4, 7),
            (8, 7),
            (3, 9),
            (5, 7),
            (9, 7),
        ];
        for (extras, expected_marks, expected_coefficients, expected_residues, expected_hit) in [
            (
                vec![],
                [[false, true], [true, true]],
                [21_u16, 16],
                [23_u16, 19, 18, 18, 4],
                0,
            ),
            (
                vec![(8, 6), (9, 6)],
                [[true, false], [false, true]],
                [10, 21],
                [12, 3, 23, 23, 6],
                2,
            ),
        ] {
            let mut live = base.to_vec();
            live.extend(extras);
            let mut board = [[false; 16]; 16];
            for &(x, y) in &live {
                board[y][x] = true;
            }
            let mut observed = [[false; 2]; 2];
            for tick in 1..=4 {
                let mut next = [[false; 16]; 16];
                for y in 1..15 {
                    for x in 1..15 {
                        let mut neighbours = 0_u8;
                        for dy in 0..3 {
                            for dx in 0..3 {
                                if (dx, dy) != (1, 1) {
                                    neighbours += u8::from(board[y + dy - 1][x + dx - 1]);
                                }
                            }
                        }
                        next[y][x] = neighbours == 3 || (neighbours == 2 && board[y][x]);
                    }
                }
                board = next;
                if tick == 2 || tick == 4 {
                    observed[tick / 2 - 1] = [board[7][6], board[7][8]];
                }
            }
            assert_eq!(observed, expected_marks);
            let coefficients = observed.map(|marks| {
                let sum = 5 * u16::from(marks[0]) + 7 * u16::from(marks[1]);
                (sum * sum.saturating_sub(1) / 2) % 25
            });
            assert_eq!(coefficients, expected_coefficients);
            let first = (coefficients[0] + 2) % 25;
            let carried = (coefficients[1] * first + 1) % 25;
            let reset_prior = (coefficients[1] + 2) % 25;
            let reverse_first = (coefficients[1] + 2) % 25;
            let reverse_second = (coefficients[0] * reverse_first + 1) % 25;
            assert_eq!(
                [first, carried, reset_prior, reverse_first, reverse_second],
                expected_residues
            );
            assert_ne!(reset_prior, 3);
            assert_ne!(reverse_first, 3);
            assert_ne!(reverse_second, 3);

            for frame in 0_u8..8 {
                let physical = |(mut x, mut y): (usize, usize)| {
                    if frame & 1 != 0 {
                        x = 15 - x;
                    }
                    for _ in 0..frame / 2 {
                        (x, y) = (15 - y, x);
                    }
                    (x, y)
                };
                let mut words = [0_u64; 4];
                for &cell in &live {
                    let (x, y) = physical(cell);
                    words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
                }
                let marks = [(6, 7), (8, 7)].map(physical);
                let mut request = serde_json::json!({"schemaVersion":1,"profile":"interface8",
                "warmPrefix":false, "allocationAuditScope":"faq-four-v1",
                "case":{"name":"interacting-prior","family":"experimental","seed":0,"workload":{
                    "kind":"faq-four-tick","words":words,"frame":frame,"seam":[0,1,2,3,4,5],
                    "marks":marks,"weights":[5,7],"work_budget":10000,"repetitions":2}},
                "controls":{"warmHit":false,"packedParent":false,"separator":false,
                    "separatorCandidate":false,"directCanonical":false,"exhaustiveOrientations":false,
                    "h2EmptyGuard":false,"faqMarked":true}});
                let reset = Reset;
                POISON_FUTURE_ACQUISITION.with(|v| v.set(true));
                POISON_DEPENDENCY_EXPANSION.with(|v| v.set(true));
                POISON_FAQ_PACKED.with(|v| v.set(true));
                POISON_DEEP_OPEN.with(|v| v.set(true));
                ARM_FAQ_WARM_POISON.with(|v| v.set(true));
                let actual: serde_json::Value =
                    serde_json::from_str(&measure_request_json(&request.to_string())?)
                        .map_err(|error| error.to_string())?;
                let response = &actual["measurement"]["work"]["faqFourTick"];
                assert_eq!(response["optimized"], true);
                assert_eq!(response["guardedSourceReads"], 93);
                assert_eq!(response["cacheHits"], 1);
                assert_eq!(
                    response["coefficients"][12],
                    serde_json::json!(expected_coefficients)
                );
                assert_eq!(response["forward"][12], expected_hit);
                assert_eq!(response["reverse"][12], 0);
                drop(reset);
                request["controls"]["faqMarked"] = false.into();
                let reference: serde_json::Value =
                    serde_json::from_str(&measure_request_json(&request.to_string())?)
                        .map_err(|error| error.to_string())?;
                assert_eq!(
                    actual["measurement"]["exactDigest"],
                    reference["measurement"]["exactDigest"]
                );
                request["controls"]["faqMarked"] = true.into();
                request["case"]["workload"]["seam"] = serde_json::json!([0, 1, 3, 2, 4, 5]);
                assert!(measure_request_json(&request.to_string()).is_err());
                request["case"]["workload"]["seam"] = serde_json::json!([0, 1, 2, 3, 4, 5]);
                request["case"]["workload"]["marks"] = serde_json::json!([marks[1], marks[0]]);
                assert!(measure_request_json(&request.to_string()).is_err());
            }
        }
        Ok(())
    }
}
