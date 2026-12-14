use super::{
    FutureProofBudget, HashLifeEngine, RequiredExt, node_from_4x4_bits, node_from_8x8_bits,
};
use crate::hashlife::Symmetry;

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
        .find_canonical_shape(&source_probe.key.structural)
        .or_invariant("source structural shape");
    let equivalent_shape = engine
        .find_canonical_shape(&equivalent_probe.key.structural)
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

#[test]
fn all_frames_match_scalar_life_on_active_and_resident_reuse() {
    let source_at = |frame: usize, x: usize, y: usize| {
        [
            (x, y),
            (7 - y, x),
            (7 - x, 7 - y),
            (y, 7 - x),
            (7 - x, y),
            (7 - y, 7 - x),
            (x, 7 - y),
            (y, x),
        ][frame]
    };
    let patterns = [
        (1_u64 << 9) | (1 << 10) | (1 << 18) | (1 << 34) | (1 << 45),
        (1_u64 << 27) | (1 << 28) | (1 << 35) | (1 << 36),
    ];
    for bits in patterns {
        let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(0, 0);
        let source = node_from_8x8_bits(&mut engine, bits);
        for (frame, symmetry) in Symmetry::ALL.into_iter().enumerate() {
            let alive = |x: usize, y: usize| {
                let (sx, sy) = source_at(frame, x, y);
                bits & (1_u64 << (sy * 8 + sx)) != 0
            };
            let mut expected_bits = 0_u16;
            for y in 2..6 {
                for x in 2..6 {
                    let mut neighbours = 0;
                    for ny in y - 1..=y + 1 {
                        for nx in x - 1..=x + 1 {
                            if (nx != x || ny != y) && alive(nx, ny) {
                                neighbours += 1;
                            }
                        }
                    }
                    if neighbours == 3 || (neighbours == 2 && alive(x, y)) {
                        expected_bits |= 1 << ((y - 2) * 4 + x - 2);
                    }
                }
            }
            let expected = node_from_4x4_bits(&mut engine, expected_bits);
            let rotated = engine.transform_node(source, symmetry);
            assert_eq!(
                engine.advance_one_generation_centered(rotated),
                expected,
                "cold result frame {frame}"
            );
            engine.insert_jump_result((rotated, 0), expected);
            let probe = engine.canonical_jump_probe((rotated, 0));
            let entry = engine
                .result_caches
                .jump
                .get(&probe.key)
                .or_invariant("resident entry is published");
            assert!(engine.active_jump_results.get(&probe.key).is_some());
            engine.active_jump_results.reset();
            assert_eq!(
                engine.cached_jump_result((rotated, 0)),
                Some(expected),
                "resident result frame {frame}"
            );
            assert!(engine.record_active_jump_result(probe.key, probe.fingerprint, entry));
            engine.result_caches.jump.reset();
            assert_eq!(
                engine.cached_jump_result((rotated, 0)),
                Some(expected),
                "active result frame {frame}"
            );
        }
    }
}
