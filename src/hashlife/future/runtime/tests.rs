use super::measurement::{scalar_center, tile_bits, tile_node};
use super::{
    CandidateTicket, CandidateTrace, CanonicalJumpKey, ClassSignature, ExecutionProfile,
    FUTURE_OPTIONAL_MAX_BYTES, Frame, FutureClass, FutureProofBudget, HashLifeEngine, MAX_LANES,
    Measurement, ProbeKey, RESULT_SLOTS, SIMD_BATCH_LANES, h1, kernels, measure,
    measure_request_json, registry,
};
use crate::hashlife::Symmetry;
const CANDIDATE_ALLOWANCE: usize = FUTURE_OPTIONAL_MAX_BYTES;
use crate::RequiredExt;
use crate::hashlife::future::promotion::WorkPhaseV1;

#[test]
fn runtime_probe_and_adapter_emit_separate_phase_receipts() {
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::StructuralOnly;
    let key = CanonicalJumpKey::empty();
    let before = engine.future_state.admission.work_snapshot();
    assert_eq!(engine.lookup_parametric_jump_result(key), None);
    let after_probe = engine.future_state.admission.work_snapshot();
    let probe_after = after_probe
        .phase(WorkPhaseV1::AdmissionProbing)
        .scalar_equivalent_total();
    let probe_before = before
        .phase(WorkPhaseV1::AdmissionProbing)
        .scalar_equivalent_total();
    assert!(matches!((probe_after, probe_before), (Ok(after), Ok(before)) if after > before));

    let frame = Frame {
        id: FutureClass(0),
        to_canonical: Symmetry::Identity,
    };
    engine.future_state.experimental.profile = ExecutionProfile::Candidate;
    let slot = usize::from(key.fingerprint().to_le_bytes()[0]) % RESULT_SLOTS;
    engine.future_state.experimental.tickets[slot] = Some(CandidateTicket {
        key: key.into(),
        frame,
        adapting: true,
    });
    engine.finish_parametric_adapter(key, true);
    let after_adapter = engine.future_state.admission.work_snapshot();
    let adapter_after = after_adapter
        .phase(WorkPhaseV1::Adaptation)
        .scalar_equivalent_total();
    let adapter_before = after_probe
        .phase(WorkPhaseV1::Adaptation)
        .scalar_equivalent_total();
    assert!(matches!((adapter_after, adapter_before), (Ok(after), Ok(before)) if after > before));
    assert!(!after_adapter.is_complete());
}

#[test]
fn analysis_trace_is_epoch_independent_and_overflow_is_explicit() -> Result<(), String> {
    let first = measure(ExecutionProfile::Candidate, "live-residual-pair")?;
    let second = measure(ExecutionProfile::Candidate, "live-residual-pair")?;
    assert_eq!(first.exact_digest, second.exact_digest);
    assert_eq!(first.candidate_trace, second.candidate_trace);
    assert!(first.candidate_trace.events > 0);
    let mut exhausted = CandidateTrace {
        events: u64::MAX,
        ..CandidateTrace::default()
    };
    exhausted.record(CanonicalJumpKey::empty(), 0);
    assert!(exhausted.exhausted);
    assert_eq!(exhausted.events, u64::MAX);
    Ok(())
}

#[test]
fn horizon_two_profiles_never_analyze_one_generation_queries() {
    for profile in [
        ExecutionProfile::CandidateH2,
        ExecutionProfile::ComposedParentH2,
    ] {
        let mut engine = HashLifeEngine::default();
        engine.future_state.experimental.profile = profile;
        let leaf = tile_node(&mut engine, u64::MAX, 8);
        let root = if profile == ExecutionProfile::CandidateH2 {
            leaf
        } else {
            engine.join(leaf, leaf, leaf, leaf)
        };
        engine.advance_pow2(root, 0);
        assert!(!engine.allocation_failed());
        assert!(engine.future_state.experimental.registry.records.is_empty());
        assert_eq!(engine.future_state.experimental.trace.events, 0);
    }
}

#[test]
fn production_successor_reuses_a_class_the_baseline_distinguishes() -> Result<(), String> {
    for (fixture, source) in [
        ("dense-border-pair", u64::MAX),
        ("live-residual-pair", 0x0000_1818_00FF_FFFF),
    ] {
        // Compare successor reuse in the ordinary scheduler in both profiles.
        let run = |profile| -> Result<Measurement, String> {
            let request = serde_json::json!({
                "schemaVersion": 1,
                "profile": profile,
                "warmPrefix": false,
                "controls": {
                    "warmHit": false,
                    "packedParent": false,
                    "separator": false,
                    "separatorCandidate": false,
                    "directCanonical": false,
                    "exhaustiveOrientations": false,
                },
                "case": {
                    "name": fixture,
                    "family": "cold",
                    "seed": 0,
                    "workload": {
                        "kind": "tile-pair",
                        "bits_a": source,
                        "bits_b": source ^ (1 << 11),
                        "level": 3,
                        "exponent": 0,
                        "repetitions": 1,
                    },
                },
            });
            let reply = measure_request_json(&request.to_string())?;
            let mut envelope: serde_json::Value =
                serde_json::from_str(&reply).map_err(|error| error.to_string())?;
            serde_json::from_value(envelope["measurement"].take())
                .map_err(|error| error.to_string())
        };
        let baseline = run(ExecutionProfile::Interface8)?;
        let candidate = run(ExecutionProfile::Candidate)?;
        assert_eq!(baseline.exact_digest, candidate.exact_digest);
        assert_eq!(baseline.future_hits, 0);
        assert!(
            candidate.candidate_hits > 0,
            "{fixture}: operations={}, classes={}, merges={}, unavailable={}, work={}",
            candidate.candidate_operations,
            candidate.candidate_classes,
            candidate.candidate_merges,
            candidate.candidate_unavailable,
            candidate.work
        );
        assert!(candidate.candidate_merges > 0);
        assert!(
            candidate.scheduler_tasks < baseline.scheduler_tasks,
            "{fixture}: candidate={} baseline={}",
            candidate.scheduler_tasks,
            baseline.scheduler_tasks
        );
        assert_eq!(candidate.full_grid_materializations, 0);
        assert!(!candidate.promotion_eligible);
    }
    Ok(())
}

#[test]
fn nonempty_candidate_results_preserve_every_caller_frame_and_insertion_order() -> Result<(), String>
{
    let source = 0x0000_1818_00FF_FFFF;
    let pair = [source, source ^ (1 << 11)];
    for symmetry in Symmetry::ALL {
        for reverse in [false, true] {
            let mut engine = HashLifeEngine::default();
            engine.future_state.experimental.profile = ExecutionProfile::Candidate;
            let mut inputs =
                pair.map(|bits| super::super::orientation::transform_square(bits, 8, symmetry));
            if reverse {
                inputs.reverse();
            }
            let mut admissions = Vec::new();
            for input in inputs {
                let root = tile_node(&mut engine, input, 8);
                let before = engine.future_state.admission.available();
                let successor = engine.advance_pow2(root, 0);
                admissions.push((
                    before,
                    engine.future_state.admission.available(),
                    engine.future_state.experimental.unavailable,
                ));
                assert!(!engine.allocation_failed());
                let expected = scalar_center(input);
                assert_ne!(expected, 0);
                assert_eq!(tile_bits(&engine, successor, 4)?, expected);
            }
            assert!(
                engine.future_state.experimental.hits > 0,
                "{symmetry:?}/{reverse}: {admissions:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn optional_budget_denial_preserves_exact_advancement_and_retry() {
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::Candidate;
    engine.future_state.experimental.candidate_limit = 1;
    let root = tile_node(&mut engine, u64::MAX, 8);
    let result = engine.advance_pow2(root, 0);
    assert!(!engine.allocation_failed());
    assert_eq!(engine.node_columns.population(result), 0);
    assert!(engine.future_state.experimental.registry.records.is_empty());
    assert!(engine.future_state.experimental.unavailable > 0);
    assert_eq!(engine.allocation_transient_reserved, 0);
    engine.future_state.experimental.candidate_limit = CANDIDATE_ALLOWANCE;
    engine.result_caches.jump.clear();
    engine.future_state.results.clear();
    assert_eq!(engine.advance_pow2(root, 0), result);
    assert!(!engine.allocation_failed());
}

#[test]
fn eight_distinct_admitted_tiles_use_one_real_h1_wave() -> Result<(), String> {
    let mut engine = HashLifeEngine::default();
    fund_candidate_integration_with_ordinary_work(&mut engine)?;
    engine.future_state.experimental.profile = ExecutionProfile::Candidate;
    let dense = tile_node(&mut engine, u64::MAX, 8);
    let exact = engine.advance_pow2(dense, 0);
    let mut roots = [dense; MAX_LANES];
    let mut keys = [CanonicalJumpKey::empty(); MAX_LANES];
    let mut count = 0;
    let expected = kernels::scalar_h1(u64::MAX);
    let holes = (0..64).flat_map(|a| (a..64).map(move |b| (a, b)));
    for (a, b) in holes {
        if (a / 32, a % 8 / 4) != (b / 32, b % 8 / 4) {
            continue;
        }
        let bits = u64::MAX ^ ((1 << a) | (1 << b));
        if kernels::scalar_h1(bits) != expected {
            continue;
        }
        let node = tile_node(&mut engine, bits, 8);
        let key = engine.canonical_jump_probe((node, 0)).key;
        if keys[..count].contains(&key) {
            continue;
        }
        roots[count] = node;
        keys[count] = key;
        count += 1;
        if count == MAX_LANES {
            break;
        }
    }
    assert_eq!(count, MAX_LANES);
    let mut results = [None; MAX_LANES];
    engine.probe_packed_discovery_batch(&keys, &mut results);
    let state = &engine.future_state.experimental;
    assert_eq!(
        state.native_lanes + state.portable_lanes + state.scalar_lanes,
        MAX_LANES + 1
    );
    if kernels::KernelSet::selected().uses_portable_tiles() {
        assert_eq!(state.portable_lanes, MAX_LANES);
    } else if kernels::KernelSet::selected().supports_native_d4_prefix() {
        assert_eq!(state.native_lanes, MAX_LANES);
    } else {
        assert_eq!(state.native_lanes, 0);
    }
    for (entry, node) in results.into_iter().zip(roots) {
        let entry = entry.ok_or("admitted lane missed exact future class")?;
        let probe = engine.canonical_jump_probe((node, 0));
        assert_eq!(
            engine.materialize_oriented_packed_result(
                entry.packed,
                entry.symmetry,
                probe.node.symmetry.inverse()
            ),
            exact,
        );
    }
    Ok(())
}

fn exhaust_construction_credit(engine: &mut HashLifeEngine, key: CanonicalJumpKey) {
    let credit = engine.future_state.admission.available();
    // Simulate a previously exhausted optional analysis account. No credits
    // are minted and every hit below still uses an actually computed result.
    engine
        .future_state
        .admission
        .finish_charged(key, credit as u128, 0, false);
    assert_eq!(engine.future_state.admission.available(), 0);
}

#[test]
fn retained_candidate_hit_survives_zero_construction_credit() {
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::Candidate;
    let dense = tile_node(&mut engine, u64::MAX, 8);
    let changed = tile_node(&mut engine, u64::MAX ^ (1_u64 << 11), 8);
    let _ = engine.advance_pow2(dense, 0);
    let _ = engine.advance_pow2(changed, 0);
    assert!(!engine.allocation_failed());
    assert!(engine.future_state.experimental.hits > 0);

    let warm_key = engine.canonical_jump_probe((changed, 0)).key;
    exhaust_construction_credit(&mut engine, warm_key);
    let operations_before = engine.future_state.experimental.operations;
    assert!(engine.lookup_parametric_jump_result(warm_key).is_some());
    assert_eq!(
        engine.future_state.experimental.operations,
        operations_before
    );
    assert_eq!(engine.future_state.admission.available(), 0);
    engine.finish_parametric_adapter(warm_key, true);
}

#[test]
fn colliding_input_mappings_both_survive_zero_construction_credit() -> Result<(), String> {
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::Candidate;
    let full = tile_node(&mut engine, u64::MAX, 8);
    let _ = engine.advance_pow2(full, 0);
    let full_key = engine.canonical_jump_probe((full, 0)).key;
    let (_, full_frame) = engine
        .future_state
        .experimental
        .input_slot(full_key.structural)
        .ok_or("full-tile mapping missing")?;
    let full_frame = full_frame.ok_or("full-tile class missing")?;
    let ClassSignature::H1(full_signature) = engine
        .future_state
        .experimental
        .registry
        .record(full_frame.id)
        .ok_or("full-tile record missing")?
        .signature
    else {
        return Err("full tile must be an H1 class".into());
    };

    let mut homes: [Option<(CanonicalJumpKey, Symmetry, u8)>; RESULT_SLOTS] = [None; RESULT_SLOTS];
    let mut collision = None;
    'variants: for first in 0..36 {
        for second in first..36 {
            let bit = |index: usize| 1_u64 << ((1 + index / 6) * 8 + 1 + index % 6);
            let bits = !(bit(first) | bit(second));
            let node = tile_node(&mut engine, bits, 8);
            let key = engine.canonical_jump_probe((node, 0)).key;
            let shape = engine
                .find_canonical_shape(&key.structural)
                .ok_or("candidate shape missing")?;
            let exact = engine
                .canonical_shape_bits_8x8(shape, &mut FutureProofBudget::default())
                .ok_or("candidate bits missing")?;
            let (words, to, stabilizer) =
                registry::canonical_h1(h1::words(kernels::scalar_h1(exact)));
            if words != full_signature || key.structural == full_key.structural {
                continue;
            }
            let home = usize::from(key.structural.fingerprint().to_le_bytes()[0]) % RESULT_SLOTS;
            if let Some(prior) = homes[home] {
                if prior.0.structural != key.structural {
                    collision = Some([prior, (key, to, stabilizer)]);
                    break 'variants;
                }
            } else {
                homes[home] = Some((key, to, stabilizer));
            }
        }
    }
    let collision =
        collision.ok_or("bounded dense variants did not produce a packed mapping collision")?;
    for (key, to, stabilizer) in collision {
        let frame = engine
            .publish_packed_class(
                key,
                ClassSignature::H1(full_signature),
                to,
                stabilizer,
                None,
            )
            .ok_or("exact class mapping unavailable")?;
        assert_eq!(frame.id, full_frame.id);
    }

    exhaust_construction_credit(&mut engine, full_key);
    let operations_before = engine.future_state.experimental.operations;
    for (key, _, _) in collision {
        assert!(engine.lookup_parametric_jump_result(key).is_some());
        assert_eq!(
            engine.future_state.experimental.operations,
            operations_before
        );
        assert_eq!(engine.future_state.admission.available(), 0);
        engine.finish_parametric_adapter(key, true);
    }
    Ok(())
}

#[test]
fn epoch_transition_discards_every_parametric_result_and_ticket() {
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::Candidate;
    let root = tile_node(&mut engine, u64::MAX, 8);
    engine.advance_pow2(root, 0);
    assert!(!engine.future_state.experimental.registry.records.is_empty());
    let before = engine.future_state.registry_epoch;
    engine.prepare_future_for_shape_rebuild();
    assert!(engine.future_state.registry_epoch > before);
    assert!(engine.future_state.experimental.registry.records.is_empty());
    assert!(
        engine
            .future_state
            .experimental
            .tickets
            .iter()
            .all(Option::is_none)
    );
}

#[test]
fn unknown_measurement_is_not_a_zero_case_success() {
    assert!(measure(ExecutionProfile::Candidate, "not-a-workload").is_err());
}

const SYMBOLIC_INTEGRATION_CREDITS: usize = 16_000_000;
const MAX_ORDINARY_KERNEL_BATCHES: usize = 5_000_000;
const CANDIDATE_INTEGRATION_CREDITS: usize = 64_000;

fn fund_candidate_integration_with_ordinary_work(
    engine: &mut HashLifeEngine,
) -> Result<usize, String> {
    fund_integration_with_ordinary_work(
        engine,
        CANDIDATE_INTEGRATION_CREDITS,
        CANDIDATE_INTEGRATION_CREDITS,
    )
}

fn fund_symbolic_integration_with_ordinary_work(
    engine: &mut HashLifeEngine,
) -> Result<usize, String> {
    fund_integration_with_ordinary_work(
        engine,
        SYMBOLIC_INTEGRATION_CREDITS,
        MAX_ORDINARY_KERNEL_BATCHES,
    )
}

fn fund_integration_with_ordinary_work(
    engine: &mut HashLifeEngine,
    required: usize,
    max_batches: usize,
) -> Result<usize, String> {
    let kernels = kernels::KernelSet::selected();
    let mut boards = [0_u16; SIMD_BATCH_LANES];
    for batch in 0..max_batches {
        let batch_bytes = batch.to_le_bytes();
        let seed = u16::from_le_bytes([batch_bytes[0], batch_bytes[1]]);
        for (lane, board) in boards.iter_mut().enumerate() {
            *board = board
                .wrapping_add(seed)
                .rotate_left(u32::try_from(lane).or_invariant("SIMD lane fits u32"));
        }
        let (next, accounting) = kernels.base_transition(&boards, SIMD_BATCH_LANES);
        engine.record_kernel_accounting(accounting);
        for (board, output) in boards.iter_mut().zip(next) {
            *board ^= u16::from(output);
        }
        if batch & 1023 == 1023 {
            let available = engine.future_state.admission.available();
            if available >= required {
                return Ok(available);
            }
        }
    }
    let available = engine.future_state.admission.available();
    Err(format!(
        "ordinary integration warm-up produced {available} credits, below required {required}"
    ))
}

#[test]
fn h2_runtime_serves_exact_alias_from_legitimate_ordinary_credits() -> Result<(), String> {
    use crate::hashlife::future::promotion::WorkPhaseV1;

    let mut engine = HashLifeEngine::default();
    let credits_before = fund_symbolic_integration_with_ordinary_work(&mut engine)?;
    let ordinary_before = engine
        .future_state
        .admission
        .work_snapshot()
        .phase(WorkPhaseV1::OrdinaryExecution)
        .scalar_equivalent_total()
        .map_err(|_| "ordinary snapshot overflow")?;
    assert!(credits_before >= SYMBOLIC_INTEGRATION_CREDITS);

    engine.future_state.experimental.profile = ExecutionProfile::CandidateH2;
    let dense = tile_node(&mut engine, u64::MAX, 8);
    let changed = tile_node(&mut engine, u64::MAX ^ (1_u64 << 11), 8);
    let _ = engine.advance_pow2(dense, 1);
    assert!(!engine.allocation_failed());
    let _ = fund_symbolic_integration_with_ordinary_work(&mut engine)?;
    let _ = engine.advance_pow2(changed, 1);
    assert!(!engine.allocation_failed());

    let candidate_work = engine.future_state.experimental.operations;
    assert!(candidate_work > 0);
    assert!(engine.future_state.experimental.merges > 0);
    assert!(engine.future_state.experimental.hits > 0);

    let ordinary_after = engine
        .future_state
        .admission
        .work_snapshot()
        .phase(WorkPhaseV1::OrdinaryExecution)
        .scalar_equivalent_total()
        .map_err(|_| "ordinary snapshot overflow")?;
    let credits_after = engine.future_state.admission.available();
    let newly_earned = ordinary_after.saturating_sub(ordinary_before).div_ceil(64);
    assert!(
        (credits_after as u128).saturating_add(candidate_work as u128)
            <= (credits_before as u128).saturating_add(newly_earned)
    );
    Ok(())
}

#[test]
fn cold_h2_runtime_denial_is_bounded_and_publishes_nothing() -> Result<(), String> {
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::CandidateH2;
    for bits in [u64::MAX, u64::MAX ^ (1_u64 << 11)] {
        let root = tile_node(&mut engine, bits, 8);
        let _ = engine.advance_pow2(root, 1);
        assert!(!engine.allocation_failed());
    }

    // The complete H2 attempt cannot spend bootstrap credit alone.
    assert!(engine.future_state.experimental.registry.records.is_empty());
    assert_eq!(engine.future_state.experimental.operations, 0);
    assert_eq!(engine.future_state.experimental.hits, 0);
    assert!(engine.future_state.experimental.unavailable > 0);
    Ok(())
}

#[cfg(feature = "authoritative-d4")]
#[test]
fn composed_parent_resolves_each_asymmetric_child_in_its_own_frame() -> Result<(), String> {
    use super::super::orientation::transform_square;
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.profile = ExecutionProfile::ComposedParentH2;
    let _ = fund_symbolic_integration_with_ordinary_work(&mut engine)?;
    let bits = 0x1908_2642_1102_8041;
    let node = tile_node(&mut engine, bits, 8);
    let key = engine.canonical_jump_probe((node, 1)).key;
    let _ = engine.lookup_parametric_jump_result(key);
    let child = engine.node_columns.identity_ref(node);
    let base = engine.packed_child_frame(child).ok_or("missing child")?;
    let canonical = transform_square(bits, 8, base.to_canonical);
    for action in Symmetry::ALL {
        let placed = engine.apply_shape_frame(child, action);
        let frame = engine
            .packed_child_frame(placed)
            .ok_or("missing placed child")?;
        assert_eq!(frame.id, base.id);
        let physical = transform_square(bits, 8, action);
        assert_eq!(transform_square(physical, 8, frame.to_canonical), canonical);
    }
    Ok(())
}

#[test]
fn parent_h2_runtime_serves_exact_alias_from_legitimate_ordinary_credits() -> Result<(), String> {
    use crate::hashlife::future::promotion::WorkPhaseV1;

    let mut engine = HashLifeEngine::default();
    let credits_before = fund_symbolic_integration_with_ordinary_work(&mut engine)?;
    let ordinary_before = engine
        .future_state
        .admission
        .work_snapshot()
        .phase(WorkPhaseV1::OrdinaryExecution)
        .scalar_equivalent_total()
        .map_err(|_| "ordinary snapshot overflow")?;
    assert!(credits_before >= SYMBOLIC_INTEGRATION_CREDITS);

    engine.future_state.experimental.profile = ExecutionProfile::ComposedParentH2;
    let dense = tile_node(&mut engine, u64::MAX, 8);
    let changed = tile_node(&mut engine, u64::MAX ^ (1_u64 << 11), 8);
    let first_root = engine.join(dense, dense, dense, dense);
    let second_root = engine.join(changed, dense, dense, dense);
    let dense_key = engine.canonical_jump_probe((dense, 1)).key;
    assert!(engine.lookup_parametric_jump_result(dense_key).is_none());
    assert!(
        engine
            .future_state
            .experimental
            .input_slot(dense_key.structural)
            .and_then(|(_, frame)| frame)
            .is_some()
    );
    let _ = fund_symbolic_integration_with_ordinary_work(&mut engine)?;
    let first = engine.advance_pow2(first_root, 1);
    assert_eq!(tile_bits(&engine, first, 8)?, 0);
    assert!(!engine.allocation_failed());
    let _ = fund_symbolic_integration_with_ordinary_work(&mut engine)?;
    let changed_key = engine.canonical_jump_probe((changed, 1)).key;
    assert!(engine.lookup_parametric_jump_result(changed_key).is_none());
    assert!(
        engine
            .future_state
            .experimental
            .input_slot(changed_key.structural)
            .and_then(|(_, frame)| frame)
            .is_some()
    );
    let _ = fund_symbolic_integration_with_ordinary_work(&mut engine)?;

    let second = engine.advance_pow2(second_root, 1);
    assert_eq!(tile_bits(&engine, second, 8)?, 0);
    assert!(!engine.allocation_failed());

    let candidate_work = engine.future_state.experimental.operations;
    assert!(candidate_work > 0);
    assert!(engine.future_state.experimental.merges > 0);
    assert!(engine.future_state.experimental.hits > 0);

    let ordinary_after = engine
        .future_state
        .admission
        .work_snapshot()
        .phase(WorkPhaseV1::OrdinaryExecution)
        .scalar_equivalent_total()
        .map_err(|_| "ordinary snapshot overflow")?;
    let credits_after = engine.future_state.admission.available();
    let newly_earned = ordinary_after.saturating_sub(ordinary_before).div_ceil(64);
    assert!(
        (credits_after as u128).saturating_add(candidate_work as u128)
            <= (credits_before as u128).saturating_add(newly_earned)
    );
    Ok(())
}

#[test]
fn pointed_constraint_request_emits_solver_receipt() -> Result<(), String> {
    let request = serde_json::json!({
        "schemaVersion": 1, "profile": "structural-only", "warmPrefix": false,
        "controls": {"warmHit": false, "packedParent": false, "separator": false,
            "separatorCandidate": false, "directCanonical": false, "exhaustiveOrientations": false,
            "h2EmptyGuard": false, "constraintSeparator": true},
        "case": {"name": "constraint", "family": "cold", "seed": 7,
            "workload": {"kind": "tile-pair", "bits_a": 1189717487919824509_u64,
                "bits_b": 4703819598718174243_u64, "level": 4, "exponent": 1, "repetitions": 1}}
    });
    let json: serde_json::Value =
        serde_json::from_str(&measure_request_json(&request.to_string())?)
            .map_err(|error| error.to_string())?;
    let receipt = &json["measurement"]["constraintReceipt"];
    assert!(receipt["hits"].as_u64().is_some_and(|hits| hits > 0));
    assert!(
        receipt["variables"]
            .as_u64()
            .is_some_and(|vars| vars >= 308)
    );
    assert!(
        receipt["variableReads"]
            .as_u64()
            .is_some_and(|reads| reads >= 1520)
    );
    serde_json::from_value::<Measurement>(json["measurement"].clone())
        .map_err(|error| error.to_string())?;
    Ok(())
}
