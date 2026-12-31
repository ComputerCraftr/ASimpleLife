//! Public marked-query parity and opt-in timings. Run timings only on an idle host.
//! The JSON record is printed after all checks; it is not a promotion verdict.
use a_simple_life::bitgrid::BitGrid;
use a_simple_life::generators::random_soup;
use a_simple_life::hashlife::{
    HashLifeLimits, HashLifeSession, MarkedFourTickDemand, MarkedFourTickResponse,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::time::Instant;

const CAP: u128 = 32 * 1024 * 1024;
const FLOOR: u128 = 24 * 1024 * 1024;
const TRIALS: usize = 3;
const WARMUPS: usize = 1;
const PAIRS: usize = 7;
const FAST_BUDGET: usize = 20_000;

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    family: &'static str,
    seed: u64,
    pressure: bool,
    repetitions: usize,
}

// Fixed before timing; deliberately unrelated to the earlier v4/v5 hashes.
const CASES: [Case; 8] = [
    Case {
        name: "public-cold-0",
        family: "faq-cold",
        seed: 0x6d14_0f9a_7bc1_032e,
        pressure: false,
        repetitions: 1,
    },
    Case {
        name: "public-cold-1",
        family: "faq-cold",
        seed: 0xe4c1_02a7_55b9_8813,
        pressure: false,
        repetitions: 1,
    },
    Case {
        name: "public-warm-0",
        family: "faq-warm",
        seed: 0x7915_1d83_f240_6eac,
        pressure: false,
        repetitions: 16,
    },
    Case {
        name: "public-warm-1",
        family: "faq-warm",
        seed: 0x23b6_cf81_71e0_4d52,
        pressure: false,
        repetitions: 16,
    },
    Case {
        name: "public-refusal-0",
        family: "faq-refusal",
        seed: 0xa0e3_7642_09fd_1c7b,
        pressure: false,
        repetitions: 2,
    },
    Case {
        name: "public-refusal-1",
        family: "faq-refusal",
        seed: 0x1f4a_69bd_e7c0_3235,
        pressure: false,
        repetitions: 2,
    },
    Case {
        name: "public-pressure-0",
        family: "near-pressure",
        seed: 0x32d7_8e04_a16b_59c3,
        pressure: true,
        repetitions: 2,
    },
    Case {
        name: "public-pressure-1",
        family: "near-pressure",
        seed: 0xb192_4c7d_5ef0_682a,
        pressure: true,
        repetitions: 2,
    },
];

fn sha(bytes: &[u8]) -> String {
    use a_simple_life::RequiredExt;
    use std::fmt::Write;
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(hex, "{byte:02x}").or_invariant("format SHA-256 into a String");
    }
    hex
}

fn response_bytes(result: &MarkedFourTickResponse) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(256);
    for pair in result.coefficients {
        bytes.extend(pair);
    }
    bytes.extend(result.forward);
    bytes.extend(result.reverse);
    bytes
}

fn snapshot(session: &mut HashLifeSession) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    if !session
        .write_binary_snapshot(&mut bytes)
        .map_err(|e| format!("snapshot: {e:?}"))?
    {
        return Err("snapshot unavailable".into());
    }
    Ok(bytes)
}

fn same_response(a: &MarkedFourTickResponse, b: &MarkedFourTickResponse) -> bool {
    (a.coefficients, a.forward, a.reverse) == (b.coefficients, b.forward, b.reverse)
}

// This is the actual fallback reference, executed in a separate query context
// outside the timed interval. No experimental-future feature is required.
fn one(case: Case, candidate: bool) -> Result<Value, String> {
    let started = Instant::now();
    let grid: BitGrid = if case.pressure {
        random_soup(72, 72, 35, case.seed)
    } else {
        random_soup(16, 16, 35, case.seed)
    };
    let mut session = HashLifeSession::with_limits(HashLifeLimits {
        soft_memory_bytes: if case.pressure { FLOOR } else { CAP },
        hard_memory_bytes: CAP,
    });
    session
        .try_load_grid(&grid)
        .map_err(|e| format!("load: {e:?}"))?;
    if case.pressure {
        session
            .advance_root(224)
            .map_err(|e| format!("prelude: {e:?}"))?;
    }
    let origin = if case.pressure { (28, 28) } else { (0, 0) };
    let prepare_ns = started.elapsed().as_nanos();
    let mut sampled_owned = session.allocated_bytes();
    let before_board = snapshot(&mut session)?;
    sampled_owned = sampled_owned.max(session.allocated_bytes());
    let stats_before = session.execution_stats();
    let generation_before = session.generation();
    let demand = MarkedFourTickDemand {
        frame: 0,
        seam: [0, 1, 2, 3, 4, 5],
        marks: [(6, 7), (8, 7)],
        weights: [2, 5],
    };
    let budget = if candidate && case.family != "faq-refusal" {
        FAST_BUDGET
    } else {
        0
    };
    let query_started = Instant::now();
    let (answer, context_inline, hits, source_reads, factors, work) = {
        let mut query = session.marked_four_tick();
        let context_inline = std::mem::size_of_val(&query);
        let mut answer: Option<MarkedFourTickResponse> = None;
        let (mut hits, mut source_reads, mut factors, mut work) =
            (0_usize, 0_usize, 0_usize, 0_usize);
        for index in 0..case.repetitions {
            let result = query
                .query(origin, demand, budget)
                .ok_or("marked query refused")?;
            if let Some(previous) = answer
                && !same_response(&previous, &result)
            {
                return Err("repeated response changed".into());
            }
            if budget > 0 && result.cache_hit != (index > 0) {
                return Err("fast dispatch/hit not observed".into());
            }
            if budget == 0 && (result.cache_hit || result.source_reads != 0 || result.factors != 0)
            {
                return Err("literal fallback receipt invalid".into());
            }
            hits += usize::from(result.cache_hit);
            source_reads += result.source_reads;
            factors += result.factors;
            work += result.work_bound;
            answer = Some(result);
        }
        (answer, context_inline, hits, source_reads, factors, work)
    };
    let query_ns = query_started.elapsed().as_nanos();
    let answer = answer.ok_or("missing response")?;
    if budget > 0 && (source_reads != 93 || factors != 115 || hits != case.repetitions - 1) {
        return Err("marked source acquisition/hit counts invalid".into());
    }
    sampled_owned = sampled_owned.max(session.allocated_bytes());
    let stats_after = session.execution_stats();
    if stats_after.materializations != stats_before.materializations {
        return Err("query materialized a grid".into());
    }
    let after_board = snapshot(&mut session)?;
    sampled_owned = sampled_owned.max(session.allocated_bytes());
    if before_board != after_board || session.generation() != generation_before {
        return Err("query changed physical snapshot or generation".into());
    }
    let scalar = session
        .marked_four_tick()
        .query(origin, demand, 0)
        .ok_or("literal oracle")?;
    if !same_response(&answer, &scalar) {
        return Err("64-lane scalar differential failed".into());
    }
    let scalar_board = snapshot(&mut session)?;
    if before_board != scalar_board || session.generation() != generation_before {
        return Err("literal fallback changed physical snapshot or generation".into());
    }
    sampled_owned = sampled_owned.max(session.allocated_bytes());
    let session_inline = std::mem::size_of::<HashLifeSession>();
    let elapsed = u64::try_from(prepare_ns + query_ns).map_err(|_| "elapsed overflow")?;
    #[cfg(feature = "resumable-gc")]
    let (reuse, released, before_mark, after_mark, reason) = (
        Some(stats_before.reclaimed_slot_reuses),
        Some(stats_before.gc_cache_bytes_released),
        Some(stats_before.gc_nodes_before_mark),
        Some(stats_before.gc_nodes_after_mark),
        Some(stats_before.last_gc_reason),
    );
    #[cfg(not(feature = "resumable-gc"))]
    let (reuse, released, before_mark, after_mark, reason) = (
        None::<u64>,
        None::<usize>,
        None::<usize>,
        None::<usize>,
        None::<&str>,
    );
    #[cfg(feature = "resumable-gc")]
    let (before_gc, after_gc) = session.reclamation_stats().largest_active_reclaim;
    #[cfg(not(feature = "resumable-gc"))]
    let (before_gc, after_gc) = (0_usize, 0_usize);
    sampled_owned = sampled_owned.max(before_gc as u128);
    if sampled_owned > CAP {
        return Err("owned limit exceeded".into());
    }
    let evidence_reclaimed = before_gc > after_gc
        || reuse.is_some_and(|n| n > 0)
        || released.is_some_and(|n| n > 0)
        || (reason == Some("compacted") && before_mark.zip(after_mark).is_some_and(|(a, b)| a > b));
    let pressure_ok = !case.pressure
        || (sampled_owned >= FLOOR && stats_before.gc_runs > 0 && evidence_reclaimed);
    Ok(json!({
        "name":case.name,"family":case.family,"seed":case.seed,"budget":budget,
        "repetitions":case.repetitions,"elapsedNanos":elapsed,
        "prepareNanos":u64::try_from(prepare_ns).map_err(|_| "time overflow")?,
        "queryNanos":u64::try_from(query_ns).map_err(|_| "time overflow")?,
        "responseSha256":sha(&response_bytes(&answer)),"snapshotSha256":sha(&before_board),
        "generation":generation_before,"cacheHits":hits,"sourceReads":source_reads,
        "factors":factors,"workBound":work,"sampledOwnedBytes":u64::try_from(sampled_owned).map_err(|_| "owned overflow")?,
        "capBytes":u64::try_from(CAP).map_err(|_| "cap overflow")?,
        "sessionInlineBytes":session_inline,"contextInlineBytes":context_inline,
        "beforeGcBytes":before_gc,"afterGcBytes":after_gc,
        "gcRuns":stats_before.gc_runs,"gcRunsAfterQuery":stats_after.gc_runs,
        "reusedSlots":reuse,"cacheBytesReleased":released,"gcNodesBefore":before_mark,
        "gcNodesAfter":after_mark,"lastGcReason":reason,"reclaimObserved":evidence_reclaimed,
        "pressurePassed":pressure_ok,"boardUnchanged":true,"scalarAllLanesEqual":true,
    }))
}

#[test]
fn cold_marked_query_matches_literal_response_and_snapshot() -> Result<(), String> {
    let case = CASES[0];
    let baseline = one(case, false)?;
    let candidate = one(case, true)?;
    for field in ["responseSha256", "snapshotSha256"] {
        let expected = baseline[field].as_str().ok_or("missing literal digest")?;
        assert_eq!(candidate[field].as_str(), Some(expected));
    }
    assert_eq!(baseline["sourceReads"], 0);
    assert_eq!(candidate["sourceReads"], 93);
    Ok(())
}

#[test]
#[ignore = "non-release benchmark: compare 768 fresh marked-query sessions under the shared validation lease"]
fn faq_public_marked_benchmark() -> Result<(), String> {
    let mut samples = Vec::new();
    let mut known: BTreeMap<&str, (String, String)> = BTreeMap::new();
    let mut trials: Vec<BTreeMap<String, Value>> = Vec::new();
    for trial in 0..TRIALS {
        let mut trial_ratios = BTreeMap::new();
        for case in CASES {
            let mut candidate = Vec::new();
            let mut control = Vec::new();
            for pair in 0..(WARMUPS + PAIRS) {
                let mut order = [
                    ("baseline", false),
                    ("candidate", true),
                    ("control_left", false),
                    ("control_right", false),
                ];
                if (trial + pair) % 2 != 0 {
                    order.reverse();
                }
                let mut roles: BTreeMap<&str, Value> = BTreeMap::new();
                for (role, enabled) in order {
                    let sample = one(case, enabled)?;
                    let response = sample["responseSha256"]
                        .as_str()
                        .ok_or("response digest")?
                        .to_owned();
                    let board = sample["snapshotSha256"]
                        .as_str()
                        .ok_or("board digest")?
                        .to_owned();
                    if let Some(expected) = known.get(case.name) {
                        if expected != &(response.clone(), board.clone()) {
                            return Err(format!("{} digest mismatch", case.name));
                        }
                    } else {
                        known.insert(case.name, (response, board));
                    }
                    roles.insert(role, sample.clone());
                    samples.push(json!({"trial":trial,"pair":pair,"excluded":pair<WARMUPS,"role":role,"sample":sample}));
                }
                let elapsed = |role: &str| -> Result<f64, String> {
                    let n = roles
                        .get(role)
                        .and_then(|s| s["elapsedNanos"].as_u64())
                        .ok_or("elapsed")?;
                    if n == 0 {
                        return Err("zero elapsed".into());
                    }
                    Ok(n as f64)
                };
                if pair >= WARMUPS {
                    candidate.push(elapsed("candidate")? / elapsed("baseline")?);
                    control.push(elapsed("control_right")? / elapsed("control_left")?);
                }
            }
            trial_ratios.insert(
                case.name.to_owned(),
                json!({"candidate":candidate,"control":control}),
            );
        }
        trials.push(trial_ratios);
    }
    let pressure_passed = samples
        .iter()
        .filter(|row| row["sample"]["family"] == "near-pressure")
        .all(|row| row["sample"]["pressurePassed"] == true);
    let campaign = json!({"targetFamily":"faq-cold","cases":CASES.iter().map(|c| json!({"case":{"name":c.name,"family":c.family}})).collect::<Vec<_>>()});
    let output = json!({"schemaVersion":1,"kind":"faq-public-query","freshSessions":true,
        "freshProcesses":false,"trialsCount":TRIALS,"warmups":WARMUPS,"pairs":PAIRS,
        "pressureFloorBytes":u64::try_from(FLOOR).map_err(|_| "floor")?,
        "sampledOwnedIsPeak":false,"heapAuditIncluded":false,"pressureGatePassed":pressure_passed,
        "campaign":campaign,"trials":trials,"samples":samples});
    println!("FAQ_PUBLIC_BENCH_JSON={output}");
    Ok(())
}

// Compare repeated public calls with and without an explicit certificate on
// one fixed session. Cold certification is included in each timed batch.
// Session setup and the independent scalar check are deliberately excluded.
#[test]
#[ignore = "non-release benchmark: repeated marked placements under the shared validation lease"]
fn faq_paired_placements() -> Result<(), String> {
    let demand = MarkedFourTickDemand {
        frame: 0,
        seam: [0, 1, 2, 3, 4, 5],
        marks: [(6, 7), (8, 7)],
        weights: [3, 3],
    };
    let mut grid = BitGrid::empty();
    for i in [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76] {
        grid.set(3 + i % 9, 3 + i / 9, true);
        if i > 8 {
            grid.set(35 + i % 9, 3 + i / 9, true);
        }
    }
    for pressure in [false, true] {
        let mut session = HashLifeSession::with_limits(HashLifeLimits {
            soft_memory_bytes: FLOOR,
            hard_memory_bytes: CAP,
        });
        // Keep the two nonisometric charts on the current board. Vary only
        // unrelated cells, loading until the configured pressure floor is
        // actually reached. A previously busy but now empty arena cannot pass.
        for index in 0..256 {
            let mut input = grid.clone();
            if pressure {
                let noise = random_soup(192, 192, 35, 0x5345_414d_1201 + index);
                for (x, y) in noise.live_cells() {
                    input.set(x + 64, y, true);
                }
            }
            session
                .try_load_grid(&input)
                .map_err(|e| format!("load: {e:?}"))?;
            if !pressure || session.allocated_bytes() >= FLOOR {
                break;
            }
        }
        let before = snapshot(&mut session)?;
        let retained = session.allocated_bytes();
        assert!(retained <= CAP);
        assert!(
            !pressure || retained >= FLOOR,
            "pressure floor missed at {retained} bytes"
        );
        let expected = session
            .marked_four_tick()
            .query((0, 0), demand, 0)
            .ok_or("reference")?;
        let other = session
            .marked_four_tick()
            .query((32, 0), demand, 0)
            .ok_or("reference")?;
        assert!(same_response(&expected, &other));
        let mut sample = |bind: bool, reps: usize| -> Result<u128, String> {
            let start = Instant::now();
            for _ in 0..32 {
                let mut q = session.marked_four_tick();
                let first = q.query((0, 0), demand, FAST_BUDGET).ok_or("primary")?;
                assert!(!first.cache_hit && same_response(&first, &expected));
                if bind {
                    std::hint::black_box(
                        q.bind_equivalent((32, 0), demand, FAST_BUDGET)
                            .ok_or("certification")?,
                    );
                }
                for i in 1..reps {
                    let origin = if i % 2 == 0 { (0, 0) } else { (32, 0) };
                    let answer = q.query(origin, demand, FAST_BUDGET).ok_or("query")?;
                    assert_eq!(answer.cache_hit, bind);
                    assert!(same_response(&answer, &expected));
                }
            }
            Ok(start.elapsed().as_nanos())
        };
        for reps in [2, 32] {
            for trial in 0..TRIALS {
                for pair in 0..(WARMUPS + PAIRS) {
                    let mut order = [0, 1, 2, 3];
                    if (pair + trial) % 2 != 0 {
                        order.reverse();
                    }
                    let mut times = [0_u128; 4];
                    for i in order {
                        times[i] = sample(i == 1, reps)?;
                    }
                    println!(
                        "FAQ_PLACEMENTS pressure={pressure} retained={retained} reps={reps} trial={trial} pair={pair} nanos={times:?}"
                    );
                }
            }
        }
        assert_eq!(before, snapshot(&mut session)?);
        assert_eq!(retained, session.allocated_bytes());
    }
    Ok(())
}
