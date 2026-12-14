use super::tests::{fixture_engine, reference};
use crate::hashlife::future::runtime::tile_node;
use crate::{RequiredExt, hashlife::EngineAllocationFailure};
use std::sync::{Arc, atomic::AtomicBool};
use std::time::Instant;

const ASYMMETRIC: u64 = 0xa51b_738e_49c2_3f80;

#[test]
fn resident_jump_probe_preserves_exact_key_and_orientation() {
    let mut engine = fixture_engine(true);
    for bits in [ASYMMETRIC, ASYMMETRIC.reverse_bits(), 0x1818_0000_0000_1818] {
        let node = tile_node(&mut engine, bits, 8);
        engine.future_state.experimental.exact_parent_join_h1 = false;
        let ordinary = engine.canonical_jump_probe((node, 0));
        engine.future_state.experimental.exact_parent_join_h1 = true;
        let resident = engine.canonical_jump_probe((node, 0));
        assert_eq!(resident.key, ordinary.key);
        assert_eq!(resident.node, ordinary.node);
        assert_eq!(resident.fingerprint, ordinary.fingerprint);
        assert_eq!(
            resident.used_cached_fingerprint,
            ordinary.used_cached_fingerprint
        );
    }
}

#[test]
fn warm_exact_results_skip_packed_parent_dispatch_in_each_frame() {
    use super::super::discovery::packed::PACKED_PARENT_ATTEMPTS;

    let rotate = |bits: u64| {
        let mut rotated = 0_u64;
        for y in 0..8 {
            for x in 0..8 {
                rotated |= ((bits >> (y * 8 + x)) & 1) << (x * 8 + 7 - y);
            }
        }
        rotated
    };
    let rotated = rotate(ASYMMETRIC);
    let mut engine = fixture_engine(true);
    engine.begin_allocation_transaction(u128::MAX);
    for bits in [ASYMMETRIC, rotated, rotated, ASYMMETRIC] {
        let root = tile_node(&mut engine, bits, 8);
        let expected = reference(bits);
        let result = engine.advance_pow2(root, 0);
        assert_eq!(engine.level2_to_4x4_mask(result), expected);
        let attempts = PACKED_PARENT_ATTEMPTS.with(|count| count.get());
        for _ in 0..2 {
            let warm = engine.advance_pow2(root, 0);
            assert_eq!(engine.level2_to_4x4_mask(warm), expected);
            assert_eq!(PACKED_PARENT_ATTEMPTS.with(|count| count.get()), attempts);
        }
    }
    assert_eq!(engine.take_allocation_failure(), None);
}

#[test]
fn missing_optional_jump_cache_uses_the_cold_path() {
    use super::super::discovery::packed::PACKED_PARENT_ATTEMPTS;

    let mut engine = fixture_engine(true);
    engine.future_state.experimental.profile =
        crate::hashlife::future::runtime::ExecutionProfile::StructuralOnly;
    engine.begin_allocation_transaction(u128::MAX);
    let root = tile_node(&mut engine, ASYMMETRIC, 8);
    let result = engine.advance_pow2(root, 0);
    assert_eq!(engine.level2_to_4x4_mask(result), reference(ASYMMETRIC));
    engine.result_caches.jump.release_storage();
    let attempts = PACKED_PARENT_ATTEMPTS.with(|count| count.get());
    let recomputed = engine.advance_pow2(root, 0);
    assert_eq!(engine.level2_to_4x4_mask(recomputed), reference(ASYMMETRIC));
    assert!(PACKED_PARENT_ATTEMPTS.with(|count| count.get()) > attempts);
    assert_eq!(engine.take_allocation_failure(), None);
}

#[test]
fn nested_join_wakes_the_ordinary_parent_in_the_correct_frame() {
    let input = [
        ASYMMETRIC,
        ASYMMETRIC.reverse_bits(),
        0x0100_1818_0040_0100,
        0x8080_8300_000c_0000,
    ];
    for exponent in 0..=2 {
        let mut results = [0_u64; 2];
        for (result, packed) in results.iter_mut().zip([false, true]) {
            let mut engine = fixture_engine(packed);
            let [nw, ne, sw, se] = input.map(|bits| tile_node(&mut engine, bits, 8));
            let root = engine.join(nw, ne, sw, se);
            let successor = engine.advance_pow2(root, exponent);
            assert!(!engine.allocation_failed());
            assert_eq!(engine.node_columns.level(successor), 3);
            // The maximal four-tick split uses level-3 children at exponent one.
            assert_eq!(
                engine.stats.scheduler.packed_parent_cold_joins > 0,
                packed && exponent < 2,
                "unexpected join admission for exponent {exponent}"
            );
            for y in 0..8 {
                for x in 0..8 {
                    if engine.node_cell_alive(successor, 0, 0, x, y) {
                        *result |= 1 << (y * 8 + x);
                    }
                }
            }
        }
        assert_eq!(results[0], results[1], "jump exponent {exponent}");
    }
}

#[test]
fn cancelled_and_denied_joins_do_not_publish_and_can_retry() {
    let mut engine = fixture_engine(true);
    let root = tile_node(&mut engine, ASYMMETRIC, 8);

    engine.advance_cancellation = Some([
        Arc::new(AtomicBool::new(true)),
        Arc::new(AtomicBool::new(false)),
    ]);
    engine.begin_allocation_transaction(u128::MAX);
    engine.advance_pow2(root, 0);
    assert_eq!(
        engine.take_allocation_failure(),
        Some(EngineAllocationFailure::Cancelled)
    );
    engine.advance_cancellation = None;
    assert_eq!(engine.stats.scheduler.packed_parent_cold_joins, 0);
    assert_eq!(engine.result_caches.jump.len(), 0);

    engine.active_jump_results.release_storage();
    engine.begin_allocation_transaction(0);
    engine.advance_pow2(root, 0);
    let failure = engine.take_allocation_failure();
    assert!(
        matches!(failure, Some(EngineAllocationFailure::Allocation { .. })),
        "mandatory growth must be denied: {failure:?}"
    );
    assert_eq!(engine.stats.scheduler.packed_parent_cold_joins, 0);
    assert_eq!(engine.result_caches.jump.len(), 0);
    assert_eq!(engine.active_jump_results.len(), 0);

    engine.begin_allocation_transaction(u128::MAX);
    let successor = engine.advance_pow2(root, 0);
    assert_eq!(engine.take_allocation_failure(), None);
    assert_eq!(engine.stats.scheduler.packed_parent_cold_joins, 1);
    assert_eq!(engine.level2_to_4x4_mask(successor), reference(ASYMMETRIC));
}

/// Opt-in fresh-process fixture. The paired driver captures stdout in ignored storage.
#[test]
fn packed_parent_timing_child() -> Result<(), String> {
    let Ok(mode) = std::env::var("ASIMPLELIFE_PACKED_PARENT_TIMING") else {
        return Ok(());
    };
    let packed = match mode.as_str() {
        "ordinary" => false,
        "packed" => true,
        _ => return Err("expected ordinary or packed timing mode".into()),
    };
    const COLD_RUNS: usize = 64;
    const WARM_RUNS: usize = 16;
    let mut samples = Vec::new();
    for (family, seed) in [
        ("asymmetric", ASYMMETRIC),
        ("sparse-seam", 0x0100_1818_0040_0100),
    ] {
        let mut cold_ns = 0;
        let mut warm_ns = 0;
        let mut first_warm_ns = 0;
        let mut output_digest = 0_u64;
        let mut joins = 0;
        let mut overlap_batches = 0;
        let mut peak_owned_sample = 0;
        let mut peak_scoped_bytes = 0;
        for i in 0..COLD_RUNS {
            let bits = seed ^ (1_u64 << i);
            let started = Instant::now();
            let mut engine = fixture_engine(packed);
            engine.begin_allocation_transaction(u128::MAX);
            let root = tile_node(&mut engine, bits, 8);
            let successor = engine.advance_pow2(root, 0);
            let cold_elapsed = started.elapsed().as_nanos();
            let cold_joins = engine.stats.scheduler.packed_parent_cold_joins;
            let cold_overlap = engine.stats.simd.recursive_overlap_batch_batches
                + engine.stats.simd.overlap_prep_batches;
            let started = Instant::now();
            let mut all_equal = engine.advance_pow2(root, 0) == successor;
            first_warm_ns += started.elapsed().as_nanos();
            for _ in 1..WARM_RUNS {
                all_equal &= engine.advance_pow2(root, 0) == successor;
            }
            let warm_elapsed = started.elapsed().as_nanos();
            assert_eq!(engine.take_allocation_failure(), None);
            assert!(all_equal);
            assert_eq!(cold_joins, usize::from(packed));
            assert_eq!(engine.stats.scheduler.packed_parent_cold_joins, cold_joins);
            let bits_out = engine.level2_to_4x4_mask(successor);
            assert_eq!(bits_out, reference(bits));
            output_digest = output_digest.rotate_left(9) ^ u64::from(bits_out);
            cold_ns += cold_elapsed;
            warm_ns += warm_elapsed;
            joins += cold_joins;
            overlap_batches += cold_overlap;
            let memory = engine.sample_allocation_lifetime().to_owned();
            peak_owned_sample = peak_owned_sample.max(memory.sampled_owned_peak_bytes);
            peak_scoped_bytes = peak_scoped_bytes.max(memory.scoped_total_peak_bytes);
        }
        samples.push(serde_json::json!({
            "family": family, "coldRuns": COLD_RUNS, "warmRunsPerEngine": WARM_RUNS,
            "coldNanos": cold_ns, "warmNanos": warm_ns, "outputDigest": output_digest,
            "firstWarmNanos": first_warm_ns,
            "coldJoins": joins, "ordinaryOverlapBatches": overlap_batches,
            "peakOwnedSampleBytes": peak_owned_sample, "peakScopedBytes": peak_scoped_bytes,
        }));
    }
    println!(
        "packed-parent-timing {}",
        serde_json::json!({ "mode": mode, "samples": samples })
    );
    Ok(())
}

#[test]
fn ordinary_and_packed_resident_hits_use_one_probe_and_preserve_frames() {
    use super::super::discovery::packed::PACKED_PARENT_ATTEMPTS;

    for (packed, warm_hit) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut engine = fixture_engine(packed);
        engine.future_state.experimental.exact_warm_hit = warm_hit;
        engine.begin_allocation_transaction(u128::MAX);
        let root = tile_node(&mut engine, ASYMMETRIC, 8);
        let rotated_bits = ASYMMETRIC.reverse_bits();
        let rotated = tile_node(&mut engine, rotated_bits, 8);
        let successor = engine.advance_pow2(root, 0);
        assert_eq!(engine.level2_to_4x4_mask(successor), reference(ASYMMETRIC));
        assert_eq!(
            engine.stats.scheduler.packed_parent_cold_joins,
            usize::from(packed)
        );

        let attempts = PACKED_PARENT_ATTEMPTS.with(|count| count.get());
        for (node, bits) in [
            (root, ASYMMETRIC),
            (rotated, rotated_bits),
            (rotated, rotated_bits),
        ] {
            let lanes = engine.stats.simd.canonical_batch_lanes;
            let lookups = engine.stats.result_cache.jump_result_cache_lookups;
            let hits = engine.stats.result_cache.jump_result_cache_hits;
            let result = engine.advance_pow2(node, 0);
            assert_eq!(engine.level2_to_4x4_mask(result), reference(bits));
            // The authoritative owner serves a resident hit without a
            // structural canonicalization lane; both paths probe once below.
            assert_eq!(
                engine.stats.simd.canonical_batch_lanes,
                lanes + usize::from(!cfg!(feature = "authoritative-d4"))
            );
            assert_eq!(
                engine.stats.result_cache.jump_result_cache_lookups,
                lookups + 1
            );
            assert_eq!(engine.stats.result_cache.jump_result_cache_hits, hits + 1);
        }
        assert_eq!(PACKED_PARENT_ATTEMPTS.with(|count| count.get()), attempts);

        engine.insert_jump_result((root, 0), successor);
        engine.result_caches.jump.release_storage();
        engine.result_caches.oriented.release_storage();
        engine.result_caches.materialized_packed.release_storage();
        let hits = engine.stats.result_cache.jump_result_cache_hits;
        let active = engine
            .cached_jump_result((rotated, 0))
            .or_invariant("active exact result");
        assert_eq!(engine.level2_to_4x4_mask(active), reference(rotated_bits));
        assert_eq!(engine.stats.result_cache.jump_result_cache_hits, hits);
        assert_eq!(engine.take_allocation_failure(), None);
    }
}

#[test]
fn warm_exact_hit_preserves_all_d4_frames() {
    for packed in [false, true] {
        for warm_hit in [false, true] {
            let mut engine = fixture_engine(packed);
            engine.future_state.experimental.exact_warm_hit = warm_hit;
            engine.begin_allocation_transaction(u128::MAX);
            let original = tile_node(&mut engine, ASYMMETRIC, 8);
            let _ = engine.advance_pow2(original, 0);
            for reflection in [false, true] {
                for rotation in 0..4 {
                    let mut bits = 0_u64;
                    for y in 0..8 {
                        for x in 0..8 {
                            let (mut xx, mut yy) = (if reflection { 7 - x } else { x }, y);
                            for _ in 0..rotation {
                                (xx, yy) = (7 - yy, xx);
                            }
                            bits |= ((ASYMMETRIC >> (y * 8 + x)) & 1) << (yy * 8 + xx);
                        }
                    }
                    let root = tile_node(&mut engine, bits, 8);
                    let successor = engine.advance_pow2(root, 0);
                    assert_eq!(engine.level2_to_4x4_mask(successor), reference(bits));
                    assert_eq!(engine.take_allocation_failure(), None);
                }
            }
        }
    }
}
