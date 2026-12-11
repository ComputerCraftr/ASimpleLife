use super::*;
use crate::hashlife::future::runtime::{ExecutionProfile, tile_node};
use std::time::Instant;

const CHILDREN: [u64; 4] = [
    0xa51b_738e_49c2_3f80,
    0x41f1_609f_d003_a583,
    0x5ca2_e7f9_a15b_9073,
    0x8902_b58a_b308_c051,
];

fn reference_centre(children: [u64; 4], ticks: usize) -> u64 {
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

fn exact_centre(engine: &HashLifeEngine, node: NodeId) -> u64 {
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

fn build_parent(engine: &mut HashLifeEngine, bits: [u64; 4]) -> NodeId {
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
            let lifetime = engine.allocation_lifetime_snapshot();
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
