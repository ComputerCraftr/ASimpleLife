#[cfg(all(feature = "authoritative-d4", feature = "future-memory-audit"))]
use super::reference_interior_life;
use super::{OracleGrid, grid_from_node, node_from_grid, random_grid, reference_centered_life};
use crate::hashlife::{HashLifeEngine, ProbeKey, RequiredExt, Symmetry};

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
    let mut framed_publications = 0;
    let mut physical_child_labels = 0;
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
        framed_publications += engine.stats.scheduler.frames.framed_publications;
        physical_child_labels += engine.stats.scheduler.frames.physical_child_labels;
    }
    assert!(
        transported > 0,
        "nonidentity recursive parent must dispatch"
    );
    assert!(framed_publications > 0, "framed publication must dispatch");
    assert!(
        physical_child_labels > 0,
        "physical child labels must dispatch"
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
fn physical_nine_overlap_seam_misses_and_warm_hits_keep_relative_frames() {
    let mut engine = HashLifeEngine::default();
    let mut a = OracleGrid::empty(16);
    let mut b = OracleGrid::empty(16);
    for (x, y) in [(6, 6), (7, 6), (8, 6)] {
        a.set(x, y, true);
    }
    for (x, y) in [(0, 6), (1, 6), (8, 6)] {
        b.set(x, y, true);
    }
    let mut admitted_nonidentity = 0;
    let mut warm_hits = 0;
    for frame in Symmetry::ALL {
        for grid in [&a, &b] {
            let physical = grid.transformed(frame);
            let node = node_from_grid(&mut engine, &physical);
            let [task] = engine.discovered_jump_tasks_from_nodes([node], 1);
            assert!(task.key.symmetry_admitted);
            let identity = engine
                .physical_discovered_identity(task)
                .or_invariant("physical task");
            let transforms = engine.transform_state.nodes.len();
            let fingerprint = identity.structural.fingerprint();
            let cold = engine
                .probe_and_build_canonical_overlaps_staged(&[identity], &[fingerprint], 1)
                .or_invariant("cold nine-overlap");
            assert_eq!(engine.transform_state.nodes.len(), transforms);
            let hits_before = engine.stats.result_cache.overlap_cache_hits;
            let nodes_before_warm = engine.node_count();
            let warm = engine
                .probe_and_build_canonical_overlaps_staged(&[identity], &[fingerprint], 1)
                .or_invariant("warm nine-overlap");
            assert_eq!(cold, warm);
            assert_eq!(engine.transform_state.nodes.len(), transforms);
            assert_eq!(engine.node_count(), nodes_before_warm);
            warm_hits += engine.stats.result_cache.overlap_cache_hits - hits_before;
            for (slot, &overlap) in cold[0].iter().enumerate() {
                let actual = grid_from_node(&engine, overlap, 8);
                for y in 0..8 {
                    for x in 0..8 {
                        assert_eq!(
                            actual.get(x, y),
                            physical.get(x + 4 * (slot % 3), y + 4 * (slot / 3)),
                            "frame={frame:?} overlap={slot} ({x},{y})"
                        );
                    }
                }
            }
            admitted_nonidentity +=
                usize::from(engine.node_columns.identity_ref(node).frame() != Symmetry::Identity);
        }
    }
    assert!(
        admitted_nonidentity > 0,
        "nonidentity physical frames must dispatch"
    );
    assert!(warm_hits > 0, "warm overlap cache must dispatch");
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
