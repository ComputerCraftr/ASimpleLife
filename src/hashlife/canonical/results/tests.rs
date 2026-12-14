use super::Phase2CommitLane;
use crate::hashlife::{
    CanonicalJumpKey, CanonicalStructKey, HashLifeEngine, NodeId, PackedNodeKey, PackedSymmetryKey,
    Symmetry,
};
#[cfg(feature = "authoritative-d4")]
use crate::hashlife::{ProbeKey, RequiredExt};

#[cfg(feature = "authoritative-d4")]
#[test]
fn canonical_task_publication_keeps_result_frame_without_reconstruction() {
    let mut engine = HashLifeEngine::default();
    let bits = 0x1273_u16;
    let quadrants = std::array::from_fn::<_, 4, _>(|q| {
        let cells = std::array::from_fn::<_, 4, _>(|i| {
            let x = 2 * (q % 2) + i % 2;
            let y = 2 * (q / 2) + i / 2;
            if bits & (1 << (4 * y + x)) != 0 {
                engine.live_leaf
            } else {
                engine.dead_leaf
            }
        });
        engine.join(cells[0], cells[1], cells[2], cells[3])
    });
    let source = engine.join(quadrants[0], quadrants[1], quadrants[2], quadrants[3]);
    let probe = engine.canonical_jump_probe((source, 0));
    let canonical = engine.materialize_packed_node_key(probe.node.packed);
    let result = engine.advance_pow2(canonical, 0);
    engine.result_caches.jump.release_storage();
    engine.active_jump_results.release_storage();
    let before = engine
        .stats
        .canonical_fallback
        .canonical_transform_root_reconstructions;
    engine.insert_canonical_jump_result(probe.key, result);
    assert_eq!(
        engine
            .stats
            .canonical_fallback
            .canonical_transform_root_reconstructions,
        before
    );
    for action in Symmetry::ALL {
        let transformed = engine.transform_node(canonical, action);
        let expected = engine.transform_node(result, action);
        assert_eq!(
            engine.cached_jump_result((transformed, 0)),
            Some(expected),
            "action={action:?}"
        );
    }
    engine.result_caches.jump.release_storage();
    engine.active_jump_results.release_storage();
    let packed = PackedSymmetryKey {
        packed: engine.node_columns.packed_key(result),
        symmetry: Symmetry::Identity,
    };
    let mut lanes = [Phase2CommitLane {
        key: probe.key,
        fallback: result,
        result,
        unique_input_index: 0,
        packed_input: packed,
        canonical_entry: packed,
    }];
    let before = engine
        .stats
        .canonical_fallback
        .canonical_transform_root_reconstructions;
    engine.canonicalize_phase2_commit_lanes(&mut lanes);
    assert_eq!(lanes[0].canonical_entry, packed);
    assert_eq!(
        engine
            .stats
            .canonical_fallback
            .canonical_transform_root_reconstructions,
        before
    );
    engine.record_and_publish_jump_entry(
        probe.key,
        probe.key.fingerprint(),
        lanes[0].canonical_entry,
    );
    for action in Symmetry::ALL {
        let transformed = engine.transform_node(canonical, action);
        let expected = engine.transform_node(result, action);
        assert_eq!(
            engine.cached_jump_result((transformed, 0)),
            Some(expected),
            "phase2 action={action:?}"
        );
    }
}

#[cfg(feature = "authoritative-d4")]
#[test]
fn owned_hit_frames_match_legacy_probe_for_all_4x4_stabilizers() {
    let mut examples = [None; 256];
    for bits in 0_u16..=u16::MAX {
        let mut stabilizer = 0_usize;
        for action in Symmetry::ALL {
            let mut transformed = 0_u16;
            for y in 0..4 {
                for x in 0..4 {
                    if bits & (1 << (4 * y + x)) != 0 {
                        let (tx, ty) = action.transform_coords(x, y, 3);
                        transformed |= 1 << (4 * ty + tx);
                    }
                }
            }
            if transformed == bits {
                stabilizer |= 1 << action.fingerprint_code();
            }
        }
        examples[stabilizer].get_or_insert(bits);
    }
    let mut engine = HashLifeEngine::default();
    for bits in examples.into_iter().flatten() {
        let children = std::array::from_fn::<_, 4, _>(|q| {
            let cells = std::array::from_fn::<_, 4, _>(|i| {
                let x = 2 * (q % 2) + i % 2;
                let y = 2 * (q / 2) + i / 2;
                if bits & (1 << (4 * y + x)) != 0 {
                    engine.live_leaf
                } else {
                    engine.dead_leaf
                }
            });
            engine.join(cells[0], cells[1], cells[2], cells[3])
        });
        let root = engine.join(children[0], children[1], children[2], children[3]);
        let result = engine.advance_pow2(root, 0);
        engine.insert_jump_result((root, 0), result);
        for action in Symmetry::ALL {
            let source = engine.transform_node(root, action);
            let occurrence = engine.node_columns.identity_ref(source);
            let legacy = engine.canonical_jump_probe((source, 0));
            assert_eq!(
                engine.owned_representative_action(occurrence),
                legacy.node.symmetry
            );
            assert_eq!(
                engine.canonical_caches.shapes[occurrence.index()].key,
                legacy.key.structural
            );
            let expected = engine.transform_node(result, action);
            assert_eq!(
                engine.try_owned_exact_jump_hit((source, 0)),
                Some(Some(expected))
            );
        }
        engine.active_jump_results.release_storage();
        assert_eq!(
            engine.try_owned_exact_jump_hit((root, 0)),
            Some(Some(result))
        );
        let probe = engine.canonical_jump_probe((root, 0));
        let entry = engine
            .result_caches
            .jump
            .get(&probe.key)
            .or_invariant("retained entry");
        engine.result_caches.jump.release_storage();
        assert!(engine.record_active_jump_result(probe.key, probe.fingerprint, entry));
        assert_eq!(
            engine.try_owned_exact_jump_hit((root, 0)),
            Some(Some(result))
        );
        engine.active_jump_results.release_storage();
    }
}

#[cfg(feature = "authoritative-d4")]
#[test]
fn owned_representative_action_matches_independent_lowest_scan() {
    let mut engine = HashLifeEngine::default();
    for bits in 0_u8..16 {
        let cells = std::array::from_fn::<_, 4, _>(|i| {
            if bits & (1 << i) != 0 {
                engine.live_leaf
            } else {
                engine.dead_leaf
            }
        });
        let node = engine.join(cells[0], cells[1], cells[2], cells[3]);
        let base = engine.node_columns.identity_ref(node);
        for action in Symmetry::ALL {
            let occurrence = engine.apply_shape_frame(base, action);
            let expected = Symmetry::ALL
                .into_iter()
                .find(|candidate| {
                    engine.apply_shape_frame(occurrence, *candidate)
                        == occurrence.with_frame(Symmetry::Identity)
                })
                .or_invariant("representative is reachable");
            assert_eq!(engine.owned_representative_action(occurrence), expected);
        }
    }
}

#[test]
fn phase2_canonicalization_respects_partial_lane_slice() {
    let mut engine = HashLifeEngine::default();
    let source = engine.empty(2);
    let result = engine.empty(1);
    let packed_input = PackedSymmetryKey {
        packed: engine.node_columns.packed_key(result),
        symmetry: Symmetry::Identity,
    };
    let key = engine.canonical_jump_probe((source, 0)).key;
    let sentinel_entry = PackedSymmetryKey {
        packed: PackedNodeKey::new(
            0,
            [engine.live_leaf, NodeId::ZERO, NodeId::ZERO, NodeId::ZERO],
        ),
        symmetry: Symmetry::Rotate180,
    };
    let sentinel = Phase2CommitLane {
        key,
        fallback: result,
        result,
        unique_input_index: 777,
        packed_input,
        canonical_entry: sentinel_entry,
    };
    let mut lanes = [sentinel; 8];
    for lane in &mut lanes[..2] {
        lane.unique_input_index = usize::MAX;
    }

    engine.canonicalize_phase2_commit_lanes(&mut lanes[..2]);

    assert_eq!(lanes[0].canonical_entry, lanes[1].canonical_entry);
    #[cfg(not(feature = "authoritative-d4"))]
    {
        assert_eq!(lanes[0].unique_input_index, 0);
        assert_eq!(lanes[1].unique_input_index, 0);
    }
    #[cfg(feature = "authoritative-d4")]
    {
        assert_eq!(lanes[0].unique_input_index, usize::MAX);
        assert_eq!(lanes[1].unique_input_index, usize::MAX);
        assert_eq!(lanes[0].canonical_entry, packed_input);
    }
    for lane in &lanes[2..] {
        assert_eq!(lane.unique_input_index, 777);
        assert_eq!(lane.canonical_entry, sentinel_entry);
    }
}

#[test]
#[cfg(feature = "authoritative-d4")]
fn phase2_preserves_nonidentity_physical_result_frame() {
    let mut engine = HashLifeEngine::default();
    let source = engine.empty(2);
    let result = engine.empty(1);
    let key = engine.canonical_jump_probe((source, 0)).key;
    assert!(key.symmetry_admitted);
    let packed_input = PackedSymmetryKey {
        packed: engine.node_columns.packed_key(result),
        symmetry: Symmetry::Rotate90,
    };
    let mut lanes = [Phase2CommitLane {
        key,
        fallback: result,
        result,
        unique_input_index: 0,
        packed_input,
        canonical_entry: PackedSymmetryKey {
            packed: PackedNodeKey::new(0, [NodeId::ZERO; 4]),
            symmetry: Symmetry::Identity,
        },
    }];
    let transforms_before = engine.transform_state.nodes.len();
    engine.canonicalize_phase2_commit_lanes(&mut lanes);
    assert_eq!(lanes[0].canonical_entry, packed_input);
    assert_eq!(lanes[0].unique_input_index, usize::MAX);
    assert_eq!(engine.transform_state.nodes.len(), transforms_before);
}

#[test]
fn phase2_without_admitted_lanes_uses_no_transient_storage() {
    let mut engine = HashLifeEngine::default();
    let packed_input = PackedSymmetryKey {
        packed: PackedNodeKey::new(
            0,
            [engine.live_leaf, NodeId::ZERO, NodeId::ZERO, NodeId::ZERO],
        ),
        symmetry: Symmetry::Rotate90,
    };
    let lane = Phase2CommitLane {
        key: CanonicalJumpKey {
            structural: CanonicalStructKey::leaf(false),
            step_exp: 0,
            symmetry_admitted: false,
        },
        fallback: engine.live_leaf,
        result: engine.live_leaf,
        unique_input_index: 0,
        packed_input,
        canonical_entry: PackedSymmetryKey {
            packed: PackedNodeKey::new(0, [NodeId::ZERO; 4]),
            symmetry: Symmetry::Identity,
        },
    };
    let mut lanes = [lane; crate::simd_layout::SIMD_BATCH_LANES];
    let bytes_before = engine.allocated_bytes();
    let unique_before = engine
        .stats
        .canonical_fallback
        .canonical_result_unique_inputs;

    engine.canonicalize_phase2_commit_lanes(&mut lanes);

    assert_eq!(engine.allocated_bytes(), bytes_before);
    assert_eq!(
        engine
            .stats
            .canonical_fallback
            .canonical_result_unique_inputs,
        unique_before
    );
    assert!(lanes.iter().all(|lane| {
        lane.unique_input_index == usize::MAX && lane.canonical_entry == packed_input
    }));
}

#[test]
fn pressured_optional_jump_publication_preserves_exact_active_result() {
    let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(0, 0);
    engine.begin_allocation_transaction(u128::MAX);
    let source = engine.empty(2);
    let result = engine.empty(1);
    assert_eq!(engine.take_allocation_failure(), None);

    // Prime the exact active shard before pinning the hard limit so
    // allocation pressure applies only to the optional resident cache.
    engine.insert_jump_result((source, 0), result);
    assert_eq!(engine.take_allocation_failure(), None);
    engine.result_caches.jump.release_storage();
    engine.active_jump_results.reset();
    let retained = crate::hashlife::memory::wide_allocated_bytes(engine.allocated_bytes());
    engine.begin_allocation_transaction(retained);
    engine.insert_jump_result((source, 0), result);

    assert_eq!(
        engine.take_allocation_failure(),
        None,
        "optional retained-cache pressure must not become a mandatory allocation failure"
    );
    assert_eq!(
        engine.result_caches.jump.len(),
        0,
        "the retained jump cache must bypass growth at its hard logical budget"
    );
    assert_eq!(
        engine.cached_jump_result((source, 0)),
        Some(result),
        "the exact scheduler result must remain usable after retained-cache publication is bypassed"
    );
}
