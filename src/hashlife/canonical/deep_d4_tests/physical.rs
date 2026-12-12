use super::*;

#[test]
fn physical_step0_tasks_publish_correct_owner_frame_in_all_orientations() {
    let source = random_grid(32, 0x663b_2134_9551_33c7, 91);
    for frame in Symmetry::ALL {
        let physical = source.transformed(frame);
        let mut engine = HashLifeEngine::default();
        let node = node_from_grid(&mut engine, &physical);
        let actual = engine.advance_one_generation_centered(node);
        assert_eq!(
            grid_from_node(&engine, actual, 16),
            reference_centered_life(&physical)
        );
        assert!(engine.stats.simd.step0_kernel_candidate_lanes > 0);
        let warm = engine.advance_one_generation_centered(node);
        assert_eq!(
            grid_from_node(&engine, warm, 16),
            reference_centered_life(&physical)
        );
    }
}

#[test]
#[cfg(all(feature = "authoritative-d4", feature = "future-memory-audit"))]
fn physical_recursive_frames_match_two_tick_scalar_life() {
    let source = random_grid(32, 0x8db2_7114_916a_3491, 97);
    let mut transported = 0;
    for frame in Symmetry::ALL {
        let physical = source.transformed(frame);
        let after_two = reference_interior_life(&reference_interior_life(&physical));
        let mut expected = OracleGrid::empty(16);
        for y in 0..16 {
            for x in 0..16 {
                expected.set(x, y, after_two.get(x + 6, y + 6));
            }
        }
        let mut engine = HashLifeEngine::default();
        let node = node_from_grid(&mut engine, &physical);
        let actual = engine.advance_power_of_two_recursive(node, 1);
        assert_eq!(grid_from_node(&engine, actual, 16), expected);
        let warm = engine.advance_power_of_two_recursive(node, 1);
        assert_eq!(grid_from_node(&engine, warm, 16), expected);
        transported += engine.stats.scheduler.frames.recursive_nonidentity_lanes;
    }
    assert!(
        transported > 0,
        "nonidentity recursive parent must dispatch"
    );
}

#[test]
fn recursive_ids_do_not_erase_physical_frame_at_three_cell_seam() {
    let mut engine = HashLifeEngine::default();
    let mut a = OracleGrid::empty(16);
    let mut b = OracleGrid::empty(16);
    for (x, y) in [(6, 6), (7, 6), (8, 6)] {
        a.set(x, y, true);
    }
    for (x, y) in [(0, 6), (1, 6), (8, 6)] {
        b.set(x, y, true);
    }
    let node_a = node_from_grid(&mut engine, &a);
    let node_b = node_from_grid(&mut engine, &b);
    let children_a = engine
        .node_columns
        .quadrants(node_a)
        .map(|n| engine.node_columns.identity_ref(n));
    let children_b = engine
        .node_columns
        .quadrants(node_b)
        .map(|n| engine.node_columns.identity_ref(n));
    for slot in 0..4 {
        assert_eq!(children_a[slot].raw(), children_b[slot].raw());
    }
    assert_ne!(children_a[0].frame(), children_b[0].frame());
    assert_ne!(
        engine.node_columns.identity_ref(node_a).raw(),
        engine.node_columns.identity_ref(node_b).raw()
    );
    for (node, input) in [(node_a, &a), (node_b, &b), (node_a, &a), (node_b, &b)] {
        let result = engine.advance_one_generation_centered(node);
        assert_eq!(
            grid_from_node(&engine, result, 8),
            reference_centered_life(input)
        );
    }
    let mut vertical = OracleGrid::empty(8);
    for y in 1..=3 {
        vertical.set(3, y, true);
    }
    assert_eq!(reference_centered_life(&a), vertical);
    assert_eq!(reference_centered_life(&b), OracleGrid::empty(8));
}

#[test]
fn physical_overlap_labels_use_existing_children_in_all_frames() {
    let mut engine = HashLifeEngine::default();
    let original = random_grid(16, 0x9f61_8112_5c2e_11a7, 91);
    let mut nonidentity = 0;
    for frame in Symmetry::ALL {
        let physical_grid = original.transformed(frame);
        let node = node_from_grid(&mut engine, &physical_grid);
        let [task] = engine.discovered_jump_tasks_from_nodes([node], 1);
        assert!(task.key.symmetry_admitted);
        let occurrence = engine.node_columns.identity_ref(node);
        let expected = engine.oriented_shape_key(occurrence);
        let transforms_before = engine.transform_state.nodes.len();
        let before = engine.stats.scheduler.frames.physical_child_labels;
        let actual = engine
            .physical_discovered_identity(task)
            .or_invariant("live task");
        assert_eq!(actual.structural, expected, "{frame:?}");
        assert_eq!(actual.packed, engine.node_columns.packed_key(node));
        assert_eq!(engine.transform_state.nodes.len(), transforms_before);
        let overlaps = engine
            .probe_and_build_canonical_overlaps_staged(&[actual], &[expected.fingerprint()], 1)
            .or_invariant("physical nine-overlap construction");
        assert_eq!(engine.transform_state.nodes.len(), transforms_before);
        for (slot, &overlap) in overlaps[0].iter().enumerate() {
            let mut expected_crop = OracleGrid::empty(8);
            for y in 0..8 {
                for x in 0..8 {
                    expected_crop.set(
                        x,
                        y,
                        physical_grid.get(x + (slot % 3) * 4, y + (slot / 3) * 4),
                    );
                }
            }
            assert_eq!(
                grid_from_node(&engine, overlap, 8),
                expected_crop,
                "{frame:?} overlap {slot}"
            );
        }
        if occurrence.frame() != Symmetry::Identity {
            nonidentity += 1;
            assert_eq!(
                engine.stats.scheduler.frames.physical_child_labels,
                before + 1
            );
        }
    }
    assert!(nonidentity > 0, "must exercise nonidentity physical labels");
}
