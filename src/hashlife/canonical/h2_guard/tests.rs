use super::{H2_EMPTY_MASK, h2_leaf_empty};
use crate::hashlife::{HashLifeEngine, NodeId, Symmetry};
use std::collections::HashSet;

fn quadrant_address(mut x: usize, mut y: usize) -> usize {
    let mut address = 0;
    for half in [4, 2, 1] {
        let quadrant = usize::from(x >= half) + 2 * usize::from(y >= half);
        address += quadrant * half * half;
        x %= half;
        y %= half;
    }
    address
}

fn row_to_morton(bits: u64) -> u64 {
    let mut result = 0;
    for y in 0..8 {
        for x in 0..8 {
            if bits & (1_u64 << (y * 8 + x)) != 0 {
                let index = quadrant_address(x, y);
                result |= 1_u64 << (63 - index);
            }
        }
    }
    result
}

#[test]
fn exact_base_coordinates_and_all_63_d4_subsets_are_accepted() {
    let points = [(2, 2), (3, 3), (4, 4), (5, 2)];
    let base = points
        .iter()
        .fold(0_u64, |bits, &(x, y)| bits | (1_u64 << (y * 8 + x)));
    assert_eq!(base, H2_EMPTY_MASK);
    let mut accepted = HashSet::new();
    for symmetry in Symmetry::ALL {
        for subset in 0_u8..16 {
            let mut row = 0_u64;
            for (i, &(x, y)) in points.iter().enumerate() {
                if subset & (1 << i) != 0 {
                    let (x, y) = symmetry.transform_coords(x, y, 7);
                    row |= 1_u64 << (y * 8 + x);
                }
            }
            let bits = row_to_morton(row);
            assert!(h2_leaf_empty(bits), "symmetry={symmetry:?} subset={subset}");
            accepted.insert(bits);
            assert!(
                !h2_leaf_empty(bits | row_to_morton(1)),
                "corner is outside every allowed mask"
            );
        }
    }
    assert_eq!(accepted.len(), 63);
}

#[test]
fn single_cells_are_accepted_only_if_covered_by_a_mask() {
    for y in 0..8 {
        for x in 0..8 {
            let expected = Symmetry::ALL.into_iter().any(|symmetry| {
                [(2, 2), (3, 3), (4, 4), (5, 2)]
                    .into_iter()
                    .any(|(a, b)| symmetry.transform_coords(a, b, 7) == (x, y))
            });
            assert_eq!(
                h2_leaf_empty(row_to_morton(1_u64 << (y * 8 + x))),
                expected,
                "({x}, {y})"
            );
        }
    }
}

fn tile(engine: &mut HashLifeEngine, bits: u64) -> NodeId {
    let quadrants: [NodeId; 4] = std::array::from_fn(|q| {
        let sub: [NodeId; 4] = std::array::from_fn(|p| {
            let leaves: [NodeId; 4] = std::array::from_fn(|i| {
                let x = (q % 2) * 4 + (p % 2) * 2 + i % 2;
                let y = (q / 2) * 4 + (p / 2) * 2 + i / 2;
                if bits & (1_u64 << (y * 8 + x)) == 0 {
                    engine.dead_leaf
                } else {
                    engine.live_leaf
                }
            });
            engine.join(leaves[0], leaves[1], leaves[2], leaves[3])
        });
        engine.join(sub[0], sub[1], sub[2], sub[3])
    });
    engine.join(quadrants[0], quadrants[1], quadrants[2], quadrants[3])
}

#[test]
fn facts_are_conservative_when_disabled_and_rebuilt_from_live_children() {
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.h2_empty_guard = false;
    let older = tile(&mut engine, 1_u64 << 18);
    assert!(!engine.h2_empty_certified(older));
    engine.future_state.experimental.h2_empty_guard = true;
    let guarded = tile(&mut engine, H2_EMPTY_MASK);
    let rejected = tile(&mut engine, 1);
    assert!(engine.h2_empty_certified(guarded));
    assert!(!engine.h2_empty_certified(rejected));
    assert!(
        !engine.h2_empty_certified(older),
        "old unacquired fact stays conservative"
    );
    let root = engine.join(older, guarded, guarded, guarded);
    let invalid_root = engine.join(guarded, rejected, guarded, guarded);
    assert!(!engine.h2_empty_certified(root));
    assert!(!engine.h2_empty_certified(invalid_root));
    engine.record_retained_root(root);
    let previous_epoch = engine.arena_epoch;
    engine.maybe_garbage_collect_with_budget("budget_pressure", 0);
    assert!(engine.arena_epoch > previous_epoch, "fixture must compact");
    let root = engine.retained_roots[0];
    assert!(
        engine.h2_empty_certified(root),
        "rebuild must acquire exact live facts"
    );
    let children = engine.node_columns.quadrants(root);
    assert!(
        children
            .into_iter()
            .all(|node| engine.h2_empty_certified(node))
    );
}

#[test]
fn exact_guard_facts_follow_all_d4_transforms() {
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.h2_empty_guard = true;
    for symmetry in Symmetry::ALL {
        let mut bits = 0_u64;
        for (x, y) in [(2, 2), (3, 3), (4, 4), (5, 2)] {
            let (x, y) = symmetry.transform_coords(x, y, 7);
            bits |= 1_u64 << (y * 8 + x);
        }
        let node = tile(&mut engine, bits);
        assert!(engine.h2_empty_certified(node), "symmetry={symmetry:?}");
    }
}

#[test]
fn reclaimed_node_and_shape_handles_do_not_reuse_old_guard_facts() {
    let mut engine = HashLifeEngine::default();
    engine.future_state.experimental.h2_empty_guard = true;
    let old = tile(&mut engine, 1_u64 << 18);
    let old_shape = engine.node_columns.identity_ref(old);
    assert!(engine.h2_empty_certified(old));
    engine.record_retained_root(engine.dead_leaf);
    let epoch = engine.arena_epoch;
    engine.maybe_garbage_collect_with_budget("budget_pressure", 0);
    assert!(engine.arena_epoch > epoch, "fixture must compact");

    let replacement = tile(&mut engine, 1);
    assert_eq!(replacement, old, "fixture must reuse the node handle");
    assert_eq!(
        engine.node_columns.identity_ref(replacement),
        old_shape,
        "fixture must reuse the shape handle"
    );
    assert!(!engine.h2_empty_certified(replacement));
}

#[test]
fn morton_matches_recursive_physical_quadrants() {
    for y in 0..8 {
        for x in 0..8 {
            let expected = quadrant_address(x, y);
            assert_eq!(crate::hashlife::morton::morton3(x, y), expected);
            let row = 1_u64 << (y * 8 + x);
            assert_eq!(
                crate::hashlife::kernels::d4_tile::row_major_to_morton(row),
                1_u64 << (63 - expected),
                "physical cell ({x}, {y})"
            );
        }
    }
    assert_eq!(crate::hashlife::morton::morton3(1, 2), 9);
    assert_eq!(crate::hashlife::morton::morton3(2, 1), 6);
    // The 8×8 helper masks higher coordinate bits. This out-of-chart value
    // is a negative control, not an admitted physical coordinate.
    assert_eq!(crate::hashlife::morton::morton3(8, 0), 0);
}
