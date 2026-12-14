use super::{FutureProofBudget, HashLifeEngine, ProbeKey, RequiredExt, node_from_8x8_bits};
use crate::hashlife::Symmetry;
use crate::hashlife::{future::orientation, kernels};

#[test]
fn ticket_collisions_lose_only_optional_publication() {
    let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(u32::MAX, u64::MAX);
    let mut seen = [None; 256];
    let mut collision = None;
    for bits in 1..=1024 {
        let node = node_from_8x8_bits(&mut engine, bits);
        let key = engine.canonical_jump_probe((node, 0)).key;
        let slot = usize::from(key.fingerprint().to_le_bytes()[0]);
        if let Some(previous) = seen[slot]
            && previous != key
        {
            collision = Some((previous, key));
            break;
        }
        seen[slot] = Some(key);
    }
    let (first, second) = collision.or_invariant("distinct colliding ticket keys");
    let shape = engine
        .find_canonical_shape(&first.structural)
        .or_invariant("first shape");
    let orientation = engine
        .future_orbit_for_shape(shape, &mut FutureProofBudget::default())
        .or_invariant("fixture orientation")
        .orientation;
    let before = engine.stats.future.proof_visits;
    engine.retain_future_ticket(first, orientation);
    engine.retain_future_ticket(second, orientation);
    assert!(engine.take_future_ticket(first).is_none());
    assert_eq!(
        engine.take_future_ticket(second).map(|ticket| ticket.key),
        Some(second.into())
    );
    assert_eq!(engine.stats.future.proof_visits, before);
    engine.retain_future_ticket(first, orientation);
    engine.release_future_state();
    assert!(engine.take_future_ticket(first).is_none());
    assert!(engine.resolved_future_orientation(first).is_none());
}

#[test]
fn publication_without_a_lookup_ticket_never_performs_analysis() {
    let mut engine = HashLifeEngine::default();
    let source = node_from_8x8_bits(&mut engine, 1 << 27);
    let result = engine.empty(2);
    for exponent in 0..=1 {
        engine.insert_jump_result((source, exponent), result);
    }
    assert_eq!(engine.future_state.class_count, 0);
    assert_eq!(engine.stats.future.proof_visits, 0);
    assert_eq!(
        engine.stats.future.economics.publication_without_analysis,
        2
    );
}

#[test]
fn unique_cold_misses_cannot_spend_more_than_bootstrap_without_scheduler_work() {
    let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(0, 0);
    for bits in 1_u64..=768 {
        let source = node_from_8x8_bits(&mut engine, bits);
        let key = engine.canonical_jump_probe((source, 0)).key;
        assert!(
            engine
                .lookup_future_jump_result_with_admission(key, true)
                .is_none()
        );
    }
    assert_eq!(engine.stats.scheduler.scheduler_tasks, 0);
    assert!(engine.stats.future.economics.analysis_work <= 4096);
    assert!(engine.stats.future.economics.admission_bypasses > 700);
    let available = engine.future_state.admission.available();
    engine.release_future_state();
    assert_eq!(engine.future_state.admission.available(), available);
    assert_eq!(engine.future_state.orientations.len(), 0);
    assert!(engine.future_state.records.is_empty());
}

#[test]
fn future_orbits_restore_each_independent_input_frame_and_reuse_warm_records() {
    let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(0, 0);
    let bits = (1 << 18) | (1 << 19) | (1 << 26) | (1 << 27);
    let source = node_from_8x8_bits(&mut engine, bits);
    let equivalent = node_from_8x8_bits(&mut engine, bits | (1 << 45));
    let source_shape = engine.node_columns.identity_ref(source);
    let source_orbit = engine
        .future_orbit_for_shape(source_shape, &mut FutureProofBudget::default())
        .or_invariant("complete source orbit");
    let expected = engine.advance_one_generation_centered(source);
    for symmetry in Symmetry::ALL {
        let rotated_bits = orientation::transform_square(bits | (1 << 45), 8, symmetry);
        let rotated = node_from_8x8_bits(&mut engine, rotated_bits);
        let shape = engine.node_columns.identity_ref(rotated);
        let orbit = engine
            .future_orbit_for_shape(shape, &mut FutureProofBudget::default())
            .or_invariant("complete rotated orbit");
        assert_eq!(orbit.orientation.class, source_orbit.orientation.class);
        let expected = engine.transform_node(expected, symmetry);
        let search_before = engine.stats.future.economics.orientations_built;
        assert_eq!(engine.cached_jump_result((rotated, 0)), Some(expected));
        assert_eq!(
            engine.stats.future.economics.orientations_built,
            search_before
        );
    }
    assert_ne!(source, equivalent);
    assert!(engine.stats.future.economics.eliminated_candidates > 0);
    let stats = engine.stats.future.economics;
    assert_eq!(
        stats.prefix_candidate_lanes,
        stats.native_prefix_lanes + stats.scalar_prefix_lanes
    );
    if kernels::KernelSet::selected().supports_native_d4_prefix() {
        assert!(stats.native_prefix_lanes > 0);
    }
    assert_eq!(
        engine
            .stats
            .materialization
            .session_full_grid_materializations,
        0
    );
}

#[test]
fn future_keys_ignore_structural_symmetry_policy() {
    let mut engine = HashLifeEngine::default();
    let source = node_from_8x8_bits(&mut engine, (1 << 18) | (1 << 26) | (1 << 34));
    let mut key = engine.canonical_jump_probe((source, 0)).key;
    assert!(
        engine
            .lookup_future_jump_result_with_admission(key, true)
            .is_none()
    );
    let result = engine.advance_one_generation_centered(source);
    assert!(
        engine
            .lookup_future_jump_result_with_admission(key, true)
            .is_some()
    );
    key.symmetry_admitted = !key.symmetry_admitted;
    let cached = engine
        .lookup_future_jump_result_with_admission(key, true)
        .or_invariant("policy-independent future key");
    let inverse = engine
        .canonical_jump_probe((source, 0))
        .node
        .symmetry
        .inverse();
    assert_eq!(
        engine.materialize_oriented_packed_result(cached.packed, cached.symmetry, inverse),
        result
    );
}
