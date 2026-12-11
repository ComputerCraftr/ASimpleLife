use super::*;

#[test]
fn nonstructural_reuse_crosses_different_structural_canonical_frames() {
    let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(u32::MAX, u64::MAX);
    let block = (1 << 18) | (1 << 19) | (1 << 26) | (1 << 27);
    let source = node_from_8x8_bits(&mut engine, block);
    let equivalent = node_from_8x8_bits(&mut engine, block | (1 << 45));
    let source_probe = engine.canonical_jump_probe((source, 0));
    let equivalent_probe = engine.canonical_jump_probe((equivalent, 0));
    assert_ne!(
        source_probe.node.symmetry, equivalent_probe.node.symmetry,
        "fixture must cross structural canonical frames"
    );
    let source_shape = engine
        .canonical_caches
        .shape_intern
        .get(&source_probe.key.structural)
        .or_invariant("source structural shape");
    let equivalent_shape = engine
        .canonical_caches
        .shape_intern
        .get(&equivalent_probe.key.structural)
        .or_invariant("equivalent structural shape");
    let source_orbit = engine
        .future_orbit_for_shape(source_shape, &mut FutureProofBudget::default())
        .or_invariant("source behavioral orbit");
    let equivalent_orbit = engine
        .future_orbit_for_shape(equivalent_shape, &mut FutureProofBudget::default())
        .or_invariant("equivalent behavioral orbit");
    assert_eq!(
        source_orbit.orientation.class,
        equivalent_orbit.orientation.class
    );
    assert_ne!(
        source_orbit.orientation.to_canonical,
        equivalent_orbit.orientation.to_canonical
    );
    let expected = node_from_4x4_bits(&mut engine, 0x33);
    assert_eq!(engine.advance_one_generation_centered(source), expected);
    let scheduled = engine.stats.scheduler.scheduler_tasks;
    assert_eq!(engine.advance_one_generation_centered(equivalent), expected);
    assert_eq!(engine.stats.scheduler.scheduler_tasks, scheduled);
    assert_eq!(engine.stats.future.saved_jump_lookups, 1);
}

#[test]
fn behavioral_stabilizer_can_be_larger_without_changing_present_identity() {
    let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(0, 0);
    let source = node_from_8x8_bits(&mut engine, 1 << 18);
    let present = engine.node_columns.identity_ref(source);
    let orbit = engine
        .future_orbit_for_shape(present, &mut FutureProofBudget::default())
        .or_invariant("dying asymmetric tile orbit");
    assert_eq!(orbit.orientation.aliases, u8::MAX);
    assert_eq!(orbit.orientation.stabilizer, u8::MAX);
    assert_eq!(orbit.orientation.to_canonical, Symmetry::Identity);
    let rotated = engine.transform_node(source, Symmetry::Rotate90);
    assert_ne!(engine.node_columns.identity_ref(rotated), present);
    assert_eq!(engine.node_columns.identity_ref(source), present);
}
