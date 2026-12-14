use crate::RequiredExt;
use crate::hashlife::future::runtime::{ExecutionProfile, tile_node};
use crate::hashlife::{EngineAllocationFailure, HashLifeEngine, NodeId, Symmetry};
use std::time::Instant;

pub(super) const CHILDREN: [u64; 4] = [
    0xa51b_738e_49c2_3f80,
    0x41f1_609f_d003_a583,
    0x5ca2_e7f9_a15b_9073,
    0x8902_b58a_b308_c051,
];

pub(super) fn reference_centre(children: [u64; 4], ticks: usize) -> u64 {
    let mut board: [[bool; 16]; 16] = std::array::from_fn(|y| {
        std::array::from_fn(|x| {
            let child = children[(y / 8) * 2 + x / 8];
            child & (1 << ((y % 8) * 8 + x % 8)) != 0
        })
    });
    for _ in 0..ticks {
        board = std::array::from_fn(|y: usize| {
            std::array::from_fn(|x: usize| {
                let mut count = 0;
                for (ny, row) in board
                    .iter()
                    .enumerate()
                    .take((y + 2).min(16))
                    .skip(y.saturating_sub(1))
                {
                    for (nx, alive) in row
                        .iter()
                        .enumerate()
                        .take((x + 2).min(16))
                        .skip(x.saturating_sub(1))
                    {
                        count += usize::from(*alive && (x != nx || y != ny));
                    }
                }
                count == 3 || (count == 2 && board[y][x])
            })
        });
    }
    let mut result = 0_u64;
    for y in 0..8 {
        for x in 0..8 {
            if board[y + 4][x + 4] {
                result |= 1 << (y * 8 + x);
            }
        }
    }
    result
}

pub(super) fn exact_centre(engine: &HashLifeEngine, node: NodeId) -> u64 {
    let mut bits = 0_u64;
    for y in 0..8 {
        for x in 0..8 {
            if engine.node_cell_alive(node, 0, 0, x, y) {
                bits |= 1 << (8 * y + x);
            }
        }
    }
    bits
}

pub(super) fn build_parent(engine: &mut HashLifeEngine, bits: [u64; 4]) -> NodeId {
    let [nw, ne, sw, se] = bits.map(|tile| tile_node(engine, tile, 8));
    engine.join(nw, ne, sw, se)
}

#[test]
fn guarded_separator_dispatch_completes_two_ticks_without_ordinary_child_expansion() {
    for exponent in 0..=2 {
        let ticks = 1_usize << exponent;
        let expected = reference_centre(CHILDREN, ticks);
        for separator_enabled in [false, true] {
            let mut engine = HashLifeEngine::default();
            engine.future_state.experimental.profile = ExecutionProfile::StructuralOnly;
            engine.future_state.experimental.exact_separator_join = separator_enabled;
            let root = build_parent(&mut engine, CHILDREN);
            engine.begin_allocation_transaction(u128::MAX);
            let result = engine.advance_pow2(root, exponent);
            assert!(!engine.allocation_failed());
            assert_eq!(engine.node_columns.level(result), 3);

            assert_eq!(
                exact_centre(&engine, result),
                expected,
                "mismatch at exponent {exponent}"
            );

            if separator_enabled && exponent < 2 {
                assert_eq!(engine.stats.scheduler.packed_separator_inputs, 4);
                assert_eq!(engine.stats.scheduler.packed_separator_ticks, ticks);
                assert_eq!(engine.stats.scheduler.packed_parent_cold_joins, 1);
                assert_eq!(engine.stats.scheduler.scheduler_tasks, 0);
                assert_eq!(engine.stats.simd.overlap_prep_batches, 0);
                assert_eq!(engine.stats.simd.recursive_overlap_batch_batches, 0);
                assert_eq!(engine.advance_pow2(root, exponent), result);
                assert_eq!(engine.stats.scheduler.packed_separator_inputs, 4);
                assert_eq!(engine.stats.scheduler.packed_separator_ticks, ticks);
            } else {
                assert_eq!(engine.stats.scheduler.packed_separator_ticks, 0);
                assert!(engine.stats.scheduler.scheduler_tasks > 0);
            }
            assert_eq!(engine.take_allocation_failure(), None);
        }
    }
}

#[test]
fn guarded_separator_timing_child() -> Result<(), String> {
    let Ok(mode) = std::env::var("ASIMPLELIFE_SEPARATOR_TIMING") else {
        return Ok(());
    };
    if mode == "memo-direct" || mode == "memo-on" {
        return guarded_memo_timing(&mode);
    }
    let separator_enabled = match mode.as_str() {
        "ordinary" => false,
        "separator" => true,
        _ => return Err("expected ordinary or separator timing mode".into()),
    };
    const COLD_RUNS: usize = 32;
    const WARM_RUNS: usize = 12;
    let mut samples = Vec::new();
    for exponent in 0..=1 {
        let ticks = 1_usize << exponent;
        let mut cold_ns = 0;
        let mut first_warm_ns = 0;
        let mut warm_ns = 0;
        let mut separator_inputs = 0;
        let mut separator_ticks = 0;
        let mut port_probe_bound = 0;
        let mut overlap_batches = 0;
        let mut jump_cache_lookups = 0;
        let mut jump_cache_hits = 0;
        let mut oriented_cache_misses = 0;
        let mut peak_owned = 0;
        let mut peak_scoped = 0;
        let mut output_digest = 0_u64;
        let mut work = Vec::new();
        for i in 0..COLD_RUNS {
            let mut input = CHILDREN;
            input[i % 4] ^= 1 << i;
            let started = Instant::now();
            let mut engine = HashLifeEngine::default();
            engine.future_state.experimental.profile = ExecutionProfile::StructuralOnly;
            engine.future_state.experimental.exact_separator_join = separator_enabled;
            engine.begin_allocation_transaction(u128::MAX);
            let root = build_parent(&mut engine, input);
            let successor = engine.advance_pow2(root, exponent);
            cold_ns += started.elapsed().as_nanos();
            assert_eq!(
                engine.stats.scheduler.packed_separator_ticks,
                if separator_enabled { ticks } else { 0 }
            );
            let started = Instant::now();
            let mut equal = engine.advance_pow2(root, exponent) == successor;
            first_warm_ns += started.elapsed().as_nanos();
            for _ in 1..WARM_RUNS {
                equal &= engine.advance_pow2(root, exponent) == successor;
            }
            warm_ns += started.elapsed().as_nanos();
            assert!(equal);
            assert_eq!(engine.take_allocation_failure(), None);
            let output = exact_centre(&engine, successor);
            assert_eq!(output, reference_centre(input, ticks));
            output_digest = output_digest.rotate_left(9) ^ output;
            separator_inputs += engine.stats.scheduler.packed_separator_inputs;
            separator_ticks += engine.stats.scheduler.packed_separator_ticks;
            port_probe_bound += engine.stats.scheduler.packed_separator_port_probe_bound;
            overlap_batches += engine.stats.simd.overlap_prep_batches
                + engine.stats.simd.recursive_overlap_batch_batches;
            jump_cache_lookups += engine.stats.result_cache.jump_result_cache_lookups;
            jump_cache_hits += engine.stats.result_cache.jump_result_cache_hits;
            oriented_cache_misses += engine.stats.result_cache.oriented_result_cache_misses;
            let lifetime = engine.sample_allocation_lifetime().to_owned();
            peak_owned = peak_owned.max(lifetime.sampled_owned_peak_bytes);
            peak_scoped = peak_scoped.max(lifetime.scoped_total_peak_bytes);
            work.push(engine.future_state.admission.work_snapshot());
        }
        assert_eq!(
            separator_inputs,
            if separator_enabled { 4 * COLD_RUNS } else { 0 }
        );
        assert_eq!(
            separator_ticks,
            if separator_enabled {
                ticks * COLD_RUNS
            } else {
                0
            }
        );
        assert_eq!(overlap_batches == 0, separator_enabled);
        samples.push(serde_json::json!({
            "ticks": ticks, "coldRuns": COLD_RUNS, "warmRunsPerEngine": WARM_RUNS,
            "coldNanos": cold_ns, "firstWarmNanos": first_warm_ns, "warmNanos": warm_ns,
            "separatorInputs": separator_inputs, "separatorTicks": separator_ticks,
            "portProbeUpperBound": port_probe_bound,
            "ordinaryOverlapBatches": overlap_batches, "outputDigest": output_digest,
            "jumpCacheLookups": jump_cache_lookups, "jumpCacheHits": jump_cache_hits,
            "orientedResultCacheMisses": oriented_cache_misses,
            "peakOwnedSampleBytes": peak_owned, "peakScopedBytes": peak_scoped,
            "workSnapshots": work,
        }));
    }
    println!(
        "packed-separator-timing {}",
        serde_json::json!({ "mode": mode, "samples": samples })
    );
    Ok(())
}

// Opt-in fresh-process diagnostic. Both modes acquire the same full sources;
// direct mode only discards the experimental slot before the second request.
fn guarded_memo_timing(mode: &str) -> Result<(), String> {
    const RUNS: usize = 32;
    let mut elapsed = 0_u128;
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    let mut hits = 0_usize;
    let mut peak = 0_u128;
    let mut reference_crop = None;
    for _ in 0..RUNS {
        let started = Instant::now();
        let mut engine = HashLifeEngine::default();
        engine.future_state.experimental.h2_empty_guard = false;
        engine.future_state.experimental.exact_separator_join = false;
        engine.future_state.experimental.exact_parent_join_h1 = false;
        engine
            .future_state
            .experimental
            .constraint_separator
            .enabled = true;
        engine.begin_allocation_transaction(u128::MAX);
        let mut words = [0_u64; 16];
        for i in [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76] {
            let x = 11 + i % 9;
            let y = 11 + i / 9;
            words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
        let make = |engine: &mut HashLifeEngine, tiles: [u64; 16]| {
            let tiles = tiles.map(|bits| tile_node(engine, bits, 8));
            let q: [NodeId; 4] = std::array::from_fn(|i| {
                let x = (i % 2) * 2;
                let y = (i / 2) * 2;
                engine.join(
                    tiles[y * 4 + x],
                    tiles[y * 4 + x + 1],
                    tiles[(y + 1) * 4 + x],
                    tiles[(y + 1) * 4 + x + 1],
                )
            });
            engine.join(q[0], q[1], q[2], q[3])
        };
        let a = make(&mut engine, words);
        for (x, y) in [(11_usize, 11_usize), (19, 11)] {
            words[(y / 8) * 4 + x / 8] &= !(1_u64 << ((y % 8) * 8 + x % 8));
        }
        let b = make(&mut engine, words);
        let first = engine.advance_pow2(a, 2);
        if mode == "memo-direct" {
            engine
                .future_state
                .experimental
                .constraint_separator
                .deep_memo = None;
        }
        let second = engine.advance_pow2(b, 2);
        elapsed += started.elapsed().as_nanos();
        if first != second || engine.take_allocation_failure().is_some() {
            return Err("memo diagnostic produced an invalid crop".into());
        }
        let mut crop = [0_u64; 4];
        for y in 0..16 {
            for x in 0..16 {
                let alive = engine.node_cell_alive(second, 0, 0, x, y);
                digest = (digest ^ u64::from(alive)).wrapping_mul(0x100_0000_01b3);
                let x = usize::try_from(x).or_invariant("crop x");
                let y = usize::try_from(y).or_invariant("crop y");
                crop[(y / 8) * 2 + x / 8] |= u64::from(alive) << ((y % 8) * 8 + x % 8);
            }
        }
        if let Some(expected) = reference_crop {
            if crop != expected {
                return Err("memo diagnostic crop changed between runs".into());
            }
        } else {
            reference_crop = Some(crop);
        }
        hits += engine.stats.scheduler.constraint_separator.deep_memo_hits;
        peak = peak.max(engine.sample_allocation_lifetime().sampled_owned_peak_bytes);
    }
    if hits != if mode == "memo-on" { RUNS } else { 0 } {
        return Err("memo diagnostic did not exercise the registered mode".into());
    }
    println!(
        "guarded-memo-timing {}",
        serde_json::json!({"mode": mode, "runs": RUNS, "elapsedNanos": elapsed, "outputDigest": digest, "cropWords": reference_crop, "memoHits": hits, "sampledOwnedPeakBytes": peak})
    );
    Ok(())
}

#[test]
fn pointed_constraints_match_independent_life_and_reject_bad_seams() {
    use super::constraint_separator::{self, Limits, Refusal, SeamClaim};
    let mut seed = 0x6b71_d032_ba43_c981_u64;
    for _ in 0..64 {
        let words = std::array::from_fn(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        });
        let (crop, receipt) = constraint_separator::solve(words, &[], Limits::exact())
            .or_invariant("bounded pointed constraint solution");
        assert_eq!(crop, reference_centre(words, 2));
        assert_eq!(Some(crop), super::separator::separator_center_16(words, 2));
        assert_eq!(
            (
                receipt.variables,
                receipt.life_factors,
                receipt.seam_factors
            ),
            (308, 164, 44)
        );
        assert_eq!((receipt.propagated, receipt.variable_reads), (164, 1520));
        assert!(receipt.storage_bytes > 0);
    }
    let words = CHILDREN;
    let value = u8::from(words[0] & (1_u64 << 63) != 0);
    let mut limits = Limits::exact();
    limits.factors += 1;
    limits.reads += 1;
    let claim = SeamClaim { x: 7, y: 7, value };
    assert!(constraint_separator::solve(words, &[claim], limits).is_ok());
    let bad = SeamClaim {
        value: 1 - value,
        ..claim
    };
    assert!(matches!(
        constraint_separator::solve(words, &[bad], limits),
        Err(Refusal::Contradiction)
    ));
    let invalid = SeamClaim {
        x: 6,
        y: 6,
        value: 0,
    };
    assert!(matches!(
        constraint_separator::solve(words, &[invalid], limits),
        Err(Refusal::Malformed)
    ));
    for field in 0..4 {
        let mut insufficient = Limits::exact();
        match field {
            0 => insufficient.variables -= 1,
            1 => insufficient.factors -= 1,
            2 => insufficient.reads -= 1,
            _ => insufficient.storage_bytes -= 1,
        }
        assert!(matches!(
            constraint_separator::solve(words, &[], insufficient),
            Err(Refusal::Budget)
        ));
    }
}

#[test]
fn pointed_constraint_cold_hit_precedes_poisoned_dependencies_and_budget_refusal_falls_back() {
    use super::super::discovery::POISON_DEPENDENCY_EXPANSION;
    use crate::hashlife::future::POISON_FUTURE_ACQUISITION;
    struct PoisonGuard;
    impl Drop for PoisonGuard {
        fn drop(&mut self) {
            POISON_DEPENDENCY_EXPANSION.with(|flag| flag.set(false));
            POISON_FUTURE_ACQUISITION.with(|flag| flag.set(false));
        }
    }
    let configure = |engine: &mut HashLifeEngine| {
        engine.future_state.experimental.profile = ExecutionProfile::StructuralOnly;
        engine.future_state.experimental.h2_empty_guard = false;
        engine.future_state.experimental.exact_separator_join = false;
        engine.future_state.experimental.exact_parent_join_h1 = false;
        engine
            .future_state
            .experimental
            .constraint_separator
            .enabled = true;
    };
    let mut engine = HashLifeEngine::default();
    configure(&mut engine);
    let root = build_parent(&mut engine, CHILDREN);
    let guard = PoisonGuard;
    POISON_DEPENDENCY_EXPANSION.with(|flag| flag.set(true));
    POISON_FUTURE_ACQUISITION.with(|flag| flag.set(true));
    let actual = engine.advance_pow2(root, 1);
    assert_eq!(engine.advance_pow2(root, 1), actual);
    drop(guard);
    assert!(!engine.allocation_failed());
    assert_eq!(exact_centre(&engine, actual), reference_centre(CHILDREN, 2));
    let stats = engine.stats.scheduler.constraint_separator;
    assert_eq!((stats.attempts, stats.hits, stats.refusals), (1, 1, 0));
    assert_eq!(
        (stats.variables, stats.life_factors, stats.seam_factors),
        (308, 164, 44)
    );
    assert_eq!((stats.propagated, stats.variable_reads), (164, 1520));
    assert!(stats.storage_bytes > 0);
    assert_eq!(engine.stats.scheduler.scheduler_tasks, 0);
    assert_eq!(engine.stats.simd.overlap_prep_batches, 0);

    let mut fallback = HashLifeEngine::default();
    configure(&mut fallback);
    fallback
        .future_state
        .experimental
        .constraint_separator
        .read_limit = 1;
    let root = build_parent(&mut fallback, CHILDREN);
    let actual = fallback.advance_pow2(root, 1);
    assert!(!fallback.allocation_failed());
    assert_eq!(
        exact_centre(&fallback, actual),
        reference_centre(CHILDREN, 2)
    );
    let stats = fallback.stats.scheduler.constraint_separator;
    assert!(stats.attempts >= 1);
    assert_eq!((stats.hits, stats.refusals), (0, stats.attempts));
    assert_eq!(
        (stats.variables, stats.propagated, stats.variable_reads),
        (0, 0, 0)
    );
    assert!(fallback.stats.scheduler.scheduler_tasks > 0);
}

#[test]
fn pointed_constraint_cancelled_root_is_not_published_and_retry_is_exact() {
    use std::sync::{Arc, atomic::AtomicBool};

    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::StructuralOnly;
    engine.future_state.experimental.h2_empty_guard = false;
    engine.future_state.experimental.exact_separator_join = false;
    engine.future_state.experimental.exact_parent_join_h1 = false;
    engine
        .future_state
        .experimental
        .constraint_separator
        .enabled = true;
    let root = build_parent(&mut engine, CHILDREN);
    let expected = reference_centre(CHILDREN, 2);

    engine.advance_cancellation = Some([
        Arc::new(AtomicBool::new(true)),
        Arc::new(AtomicBool::new(false)),
    ]);
    engine.begin_allocation_transaction(u128::MAX);
    let _cancelled = engine.advance_pow2(root, 1);
    assert_eq!(
        engine.take_allocation_failure(),
        Some(EngineAllocationFailure::Cancelled)
    );
    engine.advance_cancellation = None;
    assert_eq!(engine.stats.scheduler.constraint_separator.hits, 0);
    // cached_jump_result can solve a cold constraint, so inspect storage
    // directly before retrying through the scheduler.
    let probe = engine.canonical_jump_probe((root, 1));
    assert!(
        engine
            .result_caches
            .jump
            .get_with_fingerprint_metered(&probe.key, probe.fingerprint)
            .0
            .is_none()
    );
    assert!(
        engine
            .active_jump_results
            .get_with_fingerprint_metered(&probe.key, probe.fingerprint)
            .0
            .is_none()
    );

    engine.begin_allocation_transaction(u128::MAX);
    let result = engine.advance_pow2(root, 1);
    assert!(!engine.allocation_failed());
    assert_eq!(exact_centre(&engine, result), expected);
    let stats = engine.stats.scheduler.constraint_separator;
    assert_eq!((stats.attempts, stats.hits, stats.refusals), (1, 1, 0));
    assert_eq!(engine.stats.scheduler.scheduler_tasks, 0);
    assert_eq!(engine.take_allocation_failure(), None);
    assert_eq!(engine.advance_pow2(root, 1), result);
    assert_eq!(
        engine.stats.scheduler.constraint_separator.attempts, 1,
        "a successful retry must publish the exact result for the next hit"
    );
}

#[test]
fn pointed_constraint_nested_wave_precedes_future_and_matches_scalar() {
    use super::super::discovery::POISON_DEPENDENCY_EXPANSION;
    use crate::hashlife::future::POISON_FUTURE_ACQUISITION;
    struct PoisonGuard;
    impl Drop for PoisonGuard {
        fn drop(&mut self) {
            POISON_DEPENDENCY_EXPANSION.with(|flag| flag.set(false));
            POISON_FUTURE_ACQUISITION.with(|flag| flag.set(false));
        }
    }
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::ComposedParentH2;
    engine.future_state.experimental.h2_empty_guard = false;
    engine.future_state.experimental.exact_separator_join = false;
    engine.future_state.experimental.exact_parent_join_h1 = false;
    engine
        .future_state
        .experimental
        .constraint_separator
        .enabled = true;
    // Keep this a shallow-wave test: the newer four-tick root solver has a
    // larger budget and would otherwise legitimately finish before the wave.
    engine
        .future_state
        .experimental
        .constraint_separator
        .read_limit = super::constraint_separator::Limits::exact().reads;
    let original = build_parent(&mut engine, CHILDREN);
    let rotated = engine.transform_node(original, Symmetry::Rotate90);
    let root = engine.join(original, rotated, rotated, original);
    let mut board: [[bool; 32]; 32] = std::array::from_fn(|y| {
        std::array::from_fn(|x| {
            engine.node_cell_alive(
                root,
                0,
                0,
                i64::try_from(x).or_invariant("bounded x"),
                i64::try_from(y).or_invariant("bounded y"),
            )
        })
    });
    for _ in 0..4 {
        board = std::array::from_fn(|y: usize| {
            std::array::from_fn(|x: usize| {
                let mut count = 0;
                for (ny, row) in board
                    .iter()
                    .enumerate()
                    .take((y + 2).min(32))
                    .skip(y.saturating_sub(1))
                {
                    for (nx, alive) in row
                        .iter()
                        .enumerate()
                        .take((x + 2).min(32))
                        .skip(x.saturating_sub(1))
                    {
                        count += usize::from(*alive && (x != nx || y != ny));
                    }
                }
                count == 3 || (count == 2 && board[y][x])
            })
        });
    }
    let guard = PoisonGuard;
    POISON_DEPENDENCY_EXPANSION.with(|flag| flag.set(true));
    POISON_FUTURE_ACQUISITION.with(|flag| flag.set(true));
    let actual = engine.advance_pow2(root, 2);
    drop(guard);
    assert!(!engine.allocation_failed());
    assert!(
        engine.stats.scheduler.constraint_separator.hits > 0,
        "eligible subtask must actually run: {:?}",
        engine.stats.scheduler.constraint_separator
    );
    assert_eq!(engine.stats.scheduler.constraint_separator.deep_hits, 0);
    for y in 0..16 {
        for x in 0..16 {
            assert_eq!(
                engine.node_cell_alive(
                    actual,
                    0,
                    0,
                    i64::try_from(x).or_invariant("bounded x"),
                    i64::try_from(y).or_invariant("bounded y")
                ),
                board[y + 8][x + 8]
            );
        }
    }
}

#[test]
fn deep_constraint_nested_wave_precedes_target_future_and_matches_scalar() {
    use crate::hashlife::future::{DEEP_TARGET_SOLVED, POISON_DEEP_KEY};
    struct PoisonGuard;
    impl Drop for PoisonGuard {
        fn drop(&mut self) {
            POISON_DEEP_KEY.with(|key| key.set(None));
        }
    }
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::ComposedParentH2;
    engine.future_state.experimental.h2_empty_guard = false;
    engine.future_state.experimental.exact_separator_join = false;
    engine.future_state.experimental.exact_parent_join_h1 = false;
    engine
        .future_state
        .experimental
        .constraint_separator
        .enabled = true;
    let words = super::deep_constraint::tests::BLINKER_WORDS;
    let tiles = words.map(|bits| tile_node(&mut engine, bits, 8));
    let quadrants: [NodeId; 4] = std::array::from_fn(|i| {
        let x = (i % 2) * 2;
        let y = (i / 2) * 2;
        engine.join(
            tiles[y * 4 + x],
            tiles[y * 4 + x + 1],
            tiles[(y + 1) * 4 + x],
            tiles[(y + 1) * 4 + x + 1],
        )
    });
    let source = engine.join(quadrants[0], quadrants[1], quadrants[2], quadrants[3]);
    let root = engine.join(source, source, source, source);
    let key = engine.canonical_jump_probe((source, 2)).key;
    let mut board: [[bool; 64]; 64] = std::array::from_fn(|y| {
        std::array::from_fn(|x| {
            engine.node_cell_alive(
                root,
                0,
                0,
                i64::try_from(x).or_invariant("x"),
                i64::try_from(y).or_invariant("y"),
            )
        })
    });
    for _ in 0..8 {
        board = std::array::from_fn(|y: usize| {
            std::array::from_fn(|x: usize| {
                let mut count = 0;
                for (ny, row) in board
                    .iter()
                    .enumerate()
                    .take((y + 2).min(64))
                    .skip(y.saturating_sub(1))
                {
                    for (nx, alive) in row
                        .iter()
                        .enumerate()
                        .take((x + 2).min(64))
                        .skip(x.saturating_sub(1))
                    {
                        count += usize::from(*alive && (x != nx || y != ny));
                    }
                }
                count == 3 || (count == 2 && board[y][x])
            })
        });
    }
    let guard = PoisonGuard;
    DEEP_TARGET_SOLVED.with(|slot| slot.set(false));
    POISON_DEEP_KEY.with(|slot| slot.set(Some(key)));
    let actual = engine.advance_pow2(root, 3);
    drop(guard);
    assert!(!engine.allocation_failed());
    assert!(engine.stats.scheduler.constraint_separator.deep_hits > 0);
    assert!(
        DEEP_TARGET_SOLVED.with(|slot| slot.get()),
        "the poisoned target must be solved"
    );
    for y in 0..32 {
        for x in 0..32 {
            assert_eq!(
                engine.node_cell_alive(
                    actual,
                    0,
                    0,
                    i64::try_from(x).or_invariant("x"),
                    i64::try_from(y).or_invariant("y")
                ),
                board[y + 16][x + 16]
            );
        }
    }
}

#[test]
fn isolated_pair_normalization_runs_for_two_distinct_source_nodes() {
    use super::deep_constraint::POISON_DEEP_OPEN;
    use crate::hashlife::future::{DEEP_TARGET_SOLVED, POISON_DEEP_KEY};
    struct PoisonGuard;
    impl Drop for PoisonGuard {
        fn drop(&mut self) {
            POISON_DEEP_KEY.with(|slot| slot.set(None));
            POISON_DEEP_OPEN.with(|slot| slot.set(false));
        }
    }
    let mut engine = HashLifeEngine {
        symmetry_gate_override: Some((0, 0)),
        ..HashLifeEngine::default()
    };
    engine.future_state.experimental.h2_empty_guard = false;
    engine.future_state.experimental.exact_separator_join = false;
    engine.future_state.experimental.exact_parent_join_h1 = false;
    engine
        .future_state
        .experimental
        .constraint_separator
        .enabled = true;
    let mut words = [0_u64; 16];
    for i in [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76] {
        let x = 11 + i % 9;
        let y = 11 + i / 9;
        words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
    }
    let make = |engine: &mut HashLifeEngine, words: [u64; 16]| {
        let tiles = words.map(|bits| tile_node(engine, bits, 8));
        let quadrants: [NodeId; 4] = std::array::from_fn(|i| {
            let x = (i % 2) * 2;
            let y = (i / 2) * 2;
            engine.join(
                tiles[y * 4 + x],
                tiles[y * 4 + x + 1],
                tiles[(y + 1) * 4 + x],
                tiles[(y + 1) * 4 + x + 1],
            )
        });
        engine.join(quadrants[0], quadrants[1], quadrants[2], quadrants[3])
    };
    let original_words = words;
    let a = make(&mut engine, words);
    for (x, y) in [(11_usize, 11_usize), (19, 11)] {
        words[(y / 8) * 4 + x / 8] &= !(1_u64 << ((y % 8) * 8 + x % 8));
    }
    let b = make(&mut engine, words);
    let transpose_b = make(
        &mut engine,
        super::deep_constraint::transpose_words(words, 4),
    );
    assert_ne!(a, b);
    let key = engine.canonical_jump_probe((a, 2)).key;
    let guard = PoisonGuard;
    DEEP_TARGET_SOLVED.with(|slot| slot.set(false));
    POISON_DEEP_KEY.with(|slot| slot.set(Some(key)));
    let actual_a = engine.advance_pow2(a, 2);
    assert!(DEEP_TARGET_SOLVED.with(|slot| slot.get()));
    assert_eq!(
        engine.stats.scheduler.constraint_separator.normalized_pairs,
        1
    );
    POISON_DEEP_KEY.with(|slot| slot.set(None));
    engine.advance_cancellation = Some([
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
    ]);
    engine.begin_allocation_transaction(u128::MAX);
    engine.advance_pow2(b, 2);
    assert_eq!(
        engine.take_allocation_failure(),
        Some(EngineAllocationFailure::Cancelled)
    );
    assert_eq!(
        engine.stats.scheduler.constraint_separator.deep_memo_hits,
        0
    );
    engine.advance_cancellation = None;
    engine.begin_allocation_transaction(u128::MAX);
    POISON_DEEP_OPEN.with(|slot| slot.set(true));
    let actual_b = engine.advance_pow2(b, 2);
    let actual_transpose = engine.advance_pow2(transpose_b, 2);
    drop(guard);
    assert_eq!(actual_a, actual_b);
    assert_eq!(
        engine.stats.scheduler.constraint_separator.deep_memo_hits,
        2
    );
    assert_eq!(
        engine
            .stats
            .scheduler
            .constraint_separator
            .deep_transposed_hits,
        1
    );
    assert!(!engine.allocation_failed());
    for y in 0..16 {
        for x in 0..16 {
            assert_eq!(
                engine.node_cell_alive(actual_transpose, 0, 0, x, y),
                engine.node_cell_alive(actual_a, 0, 0, y, x)
            );
        }
    }
    for (source, expected) in [(a, original_words), (b, words)] {
        for y in 0..32 {
            for x in 0..32 {
                let alive = expected[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
                assert_eq!(
                    engine.node_cell_alive(
                        source,
                        0,
                        0,
                        i64::try_from(x).or_invariant("x"),
                        i64::try_from(y).or_invariant("y")
                    ),
                    alive
                );
            }
        }
    }
}

#[test]
fn repeated_guarded_aliases_hit_before_deep_opening() {
    use super::deep_constraint::{POISON_DEEP_OPEN, transpose_words};
    struct PoisonGuard;
    impl Drop for PoisonGuard {
        fn drop(&mut self) {
            POISON_DEEP_OPEN.with(|slot| slot.set(false));
        }
    }
    let mut engine = HashLifeEngine {
        symmetry_gate_override: Some((0, 0)),
        ..HashLifeEngine::default()
    };
    engine.future_state.experimental.h2_empty_guard = false;
    engine.future_state.experimental.exact_separator_join = false;
    engine.future_state.experimental.exact_parent_join_h1 = false;
    engine
        .future_state
        .experimental
        .constraint_separator
        .enabled = true;
    let mut base = [0_u64; 16];
    for i in [13_usize, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76] {
        let x = 11 + i % 9;
        let y = 11 + i / 9;
        base[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
    }
    let corners = [(11_usize, 11_usize), (19, 11), (11, 19), (19, 19)];
    let make = |engine: &mut HashLifeEngine, words: [u64; 16]| {
        let t = words.map(|bits| tile_node(engine, bits, 8));
        let q: [NodeId; 4] = std::array::from_fn(|i| {
            let x = (i % 2) * 2;
            let y = (i / 2) * 2;
            engine.join(
                t[y * 4 + x],
                t[y * 4 + x + 1],
                t[(y + 1) * 4 + x],
                t[(y + 1) * 4 + x + 1],
            )
        });
        engine.join(q[0], q[1], q[2], q[3])
    };
    let mut nodes = Vec::new();
    for mask in 0..8 {
        let mut words = base;
        for (i, (x, y)) in corners.into_iter().enumerate() {
            if mask & (1 << i) != 0 {
                words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
            }
        }
        if mask == 7 {
            words = transpose_words(words, 4);
        }
        nodes.push(make(&mut engine, words));
    }
    for (i, node) in nodes.iter().enumerate() {
        assert!(!nodes[..i].contains(node));
    }
    let first = engine.advance_pow2(nodes[0], 2);
    let mut board: [[bool; 32]; 32] = std::array::from_fn(|y| {
        std::array::from_fn(|x| base[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0)
    });
    for _ in 0..4 {
        board = std::array::from_fn(|y: usize| {
            std::array::from_fn(|x: usize| {
                let mut count = 0;
                for (ny, row) in board
                    .iter()
                    .enumerate()
                    .take((y + 2).min(32))
                    .skip(y.saturating_sub(1))
                {
                    for (nx, alive) in row
                        .iter()
                        .enumerate()
                        .take((x + 2).min(32))
                        .skip(x.saturating_sub(1))
                    {
                        count += usize::from(*alive && (x != nx || y != ny));
                    }
                }
                count == 3 || (count == 2 && board[y][x])
            })
        });
    }
    for y in 0..16 {
        for x in 0..16 {
            assert_eq!(
                engine.node_cell_alive(
                    first,
                    0,
                    0,
                    i64::try_from(x).or_invariant("x"),
                    i64::try_from(y).or_invariant("y")
                ),
                board[y + 8][x + 8]
            );
        }
    }
    let guard = PoisonGuard;
    POISON_DEEP_OPEN.with(|slot| slot.set(true));
    for (i, node) in nodes.iter().enumerate().skip(1) {
        let result = engine.advance_pow2(*node, 2);
        for y in 0..16 {
            for x in 0..16 {
                let (a, b) = if i == 7 { (y, x) } else { (x, y) };
                assert_eq!(
                    engine.node_cell_alive(result, 0, 0, x, y),
                    engine.node_cell_alive(first, 0, 0, a, b)
                );
            }
        }
    }
    drop(guard);
    assert_eq!(
        engine.stats.scheduler.constraint_separator.deep_memo_hits,
        7
    );
    assert_eq!(
        engine
            .stats
            .scheduler
            .constraint_separator
            .deep_transposed_hits,
        1
    );
    assert!(!engine.allocation_failed());
}
