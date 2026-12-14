use super::{tile_node_impl, tile_nodes_8x8};
use crate::hashlife::{EngineIdCapacity, Symmetry};
use crate::{
    RequiredExt,
    hashlife::{HashLifeEngine, NodeId},
};

fn assert_cells(engine: &HashLifeEngine, node: NodeId, bits: u64) {
    for y in 0..8 {
        for x in 0..8 {
            assert_eq!(
                engine.node_cell_alive(node, 0, 0, x, y),
                bits & (1 << (8 * y + x)) != 0
            );
        }
    }
}

#[test]
fn packed_batch_and_scalar_interning_agree_with_physical_cells() {
    let mut seed = 77_u64;
    for length in 0..=9 {
        let mut input = Vec::new();
        for i in 0..length {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            input.push(match i {
                0 => 0,
                1 => u64::MAX,
                2 => 1,
                _ => seed,
            });
        }
        let mut fast = HashLifeEngine::default();
        let mut reference = HashLifeEngine::default();
        let mut output = vec![NodeId::MAX; length + 1];
        tile_nodes_8x8(&mut fast, &input, &mut output);
        assert_eq!(output[length], NodeId::MAX);
        for (index, &bits) in input.iter().enumerate() {
            let expected = tile_node_impl(&mut reference, bits, 8);
            let actual = output[index];
            assert_cells(&fast, actual, bits);
            let a = fast.node_columns.identity_ref(actual);
            let b = reference.node_columns.identity_ref(expected);
            let am = fast.canonical_caches.shapes[a.index()];
            let bm = reference.canonical_caches.shapes[b.index()];
            assert_eq!(am.prefix, bm.prefix);
            assert_eq!(am.stabilizer, bm.stabilizer);
            assert_eq!(a.frame(), b.frame());
            for action in Symmetry::ALL {
                let x = fast.transform_node(actual, action);
                let y = reference.transform_node(expected, action);
                assert_eq!(
                    fast.node_columns.population(x),
                    reference.node_columns.population(y)
                );
            }
        }
    }
}

#[test]
fn packed_batch_reuses_low_shapes_without_changing_physical_frames() {
    let mut engine = HashLifeEngine::default();
    let input = [
        0x91c3_6e50_2d47_80ab,
        0x0f0f_55aa_3333_cccc,
        0x1020_4080_0102_0408,
        0xdead_beef_7654_3210,
        0xa5a5_5a5a_f00f_6996,
        0x0123_4567_89ab_cdef,
        0xffff_0000_aaaa_5555,
        0x7c81_3844_aa12_9e01,
    ];
    let mut output = [engine.dead_leaf; 8];
    let before = engine.stats.scheduler.frames.packed_nibble_reuses;
    tile_nodes_8x8(&mut engine, &input, &mut output);
    assert!(!engine.allocation_failed());
    assert!(engine.stats.scheduler.frames.packed_nibble_reuses - before >= input.len() * 16 - 16);
    for (&bits, &node) in input.iter().zip(&output) {
        assert_cells(&engine, node, bits);
    }
}

#[test]
fn packed_batch_handles_capacity_failure_and_collection_retry() {
    let mut engine = HashLifeEngine::default();
    let words = [0x0123_4567_89ab_cdef, 0x3141_5926_5358_9793];
    let mut output = [engine.dead_leaf; 2];
    engine.fill_physical_index_for_denial();
    // Force denial even after reclaiming all optional mappings and results.
    engine.begin_allocation_transaction(crate::hashlife::memory::tests::mandatory_floor(&engine));
    tile_nodes_8x8(&mut engine, &words, &mut output);
    assert!(engine.take_allocation_failure().is_some());
    engine.id_capacity = EngineIdCapacity::FULL;
    engine.begin_allocation_transaction(u128::MAX);
    tile_nodes_8x8(&mut engine, &words, &mut output);
    assert_eq!(engine.take_allocation_failure(), None);
    for i in 0..2 {
        assert_cells(&engine, output[i], words[i]);
    }
    engine.record_retained_root(output[0]);
    let epoch = engine.arena_epoch;
    engine.maybe_garbage_collect_with_budget("budget_pressure", 0);
    if engine.arena_epoch != epoch {
        assert_cells(&engine, engine.retained_roots[0], words[0]);
    }
}

#[test]
fn packed_tile_snapshot_roundtrips_after_compaction() {
    use crate::bitgrid::BitGrid;
    use crate::hashlife::HashLifeSession;

    let words = [0x0123_4567_89ab_cdef, 0x3141_5926_5358_9793];
    let mut engine = HashLifeEngine::default();
    let mut nodes = [engine.dead_leaf; 2];
    tile_nodes_8x8(&mut engine, &words, &mut nodes);
    engine.record_retained_root(nodes[0]);
    let epoch = engine.arena_epoch;
    engine.maybe_garbage_collect_with_budget("budget_pressure", 0);
    assert!(engine.arena_epoch > epoch, "fixture must compact");
    let root = engine.retained_roots[0];
    assert_cells(&engine, root, words[0]);
    let mut snapshot = Vec::new();
    crate::hashlife::snapshot::write_legacy_snapshot_fixture(
        &mut engine,
        root,
        -17,
        23,
        42,
        &mut snapshot,
    )
    .or_invariant("snapshot exports");
    let mut session = HashLifeSession::new();
    let text = std::str::from_utf8(&snapshot).or_invariant("snapshot is UTF-8");
    session
        .load_snapshot_string(text)
        .or_invariant("snapshot loads");
    let mut cells = Vec::new();
    for y in 0..8 {
        for x in 0..8 {
            if words[0] & (1 << (8 * y + x)) != 0 {
                cells.push((-17 + x, 23 + y));
            }
        }
    }
    assert_eq!(session.generation(), 42);
    assert_eq!(
        session.sample_grid().or_invariant("snapshot samples"),
        BitGrid::from_cells(&cells)
    );
}

#[test]
fn packed_repeats_skip_quadrants_but_keep_distinct_seam_frames() {
    let mut engine = HashLifeEngine::default();
    let word = 0x0000_0100_0000_0000_u64;
    let reflected = word << 7;
    let input = [word, reflected, word, reflected, word];
    let mut nodes = [NodeId::MAX; 6];
    tile_nodes_8x8(&mut engine, &input, &mut nodes);
    assert_eq!(nodes[5], NodeId::MAX);
    assert_ne!(nodes[0], nodes[1]);
    for (i, bits) in input.into_iter().enumerate() {
        assert_eq!(nodes[i], nodes[i % 2]);
        assert_cells(&engine, nodes[i], bits);
    }
    // Two distinct words, three distinct nibbles (dead, NW, NE).
    assert_eq!(
        engine.stats.scheduler.frames.packed_nibble_reuses,
        2 * 16 - 3
    );
}
