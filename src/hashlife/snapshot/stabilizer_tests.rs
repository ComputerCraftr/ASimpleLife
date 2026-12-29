//! Snapshot frame reconstruction controls.

use super::{HashLifeEngine, HashLifeSession, SnapshotChildRef, SnapshotNodeRef};
use crate::{RequiredExt, bitgrid::BitGrid};

#[test]
#[cfg(feature = "authoritative-d4")]
fn snapshot_fixed_frames_skip_oriented_lookup_and_preserve_all_frames() {
    use crate::hashlife::Symmetry;

    let mut engine = HashLifeEngine::default();
    let mut fixed = 0;
    let mut changed = 0;
    let mut avoided = 0;
    for bits in [0x0000_u16, 0xffff, 0x0660, 0x8001, 0x9a37] {
        let quadrants = std::array::from_fn::<_, 4, _>(|quadrant| {
            let x0 = quadrant % 2 * 2;
            let y0 = quadrant / 2 * 2;
            let cells = std::array::from_fn::<_, 4, _>(|child| {
                let x = x0 + child % 2;
                let y = y0 + child / 2;
                if bits & (1 << (y * 4 + x)) == 0 {
                    engine.dead_leaf
                } else {
                    engine.live_leaf
                }
            });
            engine.join(cells[0], cells[1], cells[2], cells[3])
        });
        let source = engine.join(quadrants[0], quadrants[1], quadrants[2], quadrants[3]);
        for orientation in Symmetry::ALL {
            let node = engine.transform_node(source, orientation);
            for action in Symmetry::ALL {
                let expected = engine.transform_node(node, action);
                let before = engine.stats.result_cache.oriented_result_cache_lookups;
                let actual = engine
                    .import_snapshot_child_ref(
                        SnapshotChildRef {
                            node: SnapshotNodeRef::Node(0),
                            symmetry: action,
                        },
                        &[node],
                    )
                    .or_invariant("valid snapshot occurrence");
                assert_eq!(
                    actual, expected,
                    "bits={bits:#06x} orientation={orientation:?} action={action:?}"
                );
                if expected == node {
                    fixed += 1;
                    let full = engine.canonical_caches.shapes
                        [engine.node_columns.identity_ref(node).index()]
                    .stabilizer
                        == u8::MAX;
                    if full && action != Symmetry::Identity {
                        avoided += 1;
                    }
                    if full || action == Symmetry::Identity {
                        assert_eq!(
                            engine.stats.result_cache.oriented_result_cache_lookups,
                            before
                        );
                    }
                } else {
                    changed += 1;
                }
            }
        }
    }
    eprintln!("snapshot fixed={fixed} changed={changed} bypasses={avoided}");
    assert!(fixed > 0 && changed > 0 && avoided > 0);
}

#[test]
#[cfg(feature = "authoritative-d4")]
fn snapshot_fixed_frame_records_adaptation_work() {
    use crate::hashlife::Symmetry;
    use crate::hashlife::future::promotion::WorkPhaseV1;

    let mut engine = HashLifeEngine::default();
    let live = engine.live_leaf;
    let uniform = engine.join(live, live, live, live);
    let before = engine
        .future_state
        .admission
        .work_snapshot()
        .phase(WorkPhaseV1::Adaptation)
        .scalar_equivalent_total()
        .or_invariant("adaptation work fits");
    let child = SnapshotChildRef {
        node: SnapshotNodeRef::Node(0),
        symmetry: Symmetry::Rotate90,
    };
    assert_eq!(
        engine
            .import_snapshot_child_ref(child, &[uniform])
            .or_invariant("valid reference"),
        uniform
    );
    let after = engine
        .future_state
        .admission
        .work_snapshot()
        .phase(WorkPhaseV1::Adaptation)
        .scalar_equivalent_total()
        .or_invariant("adaptation work fits");
    assert_eq!(after - before, 7);
}

#[test]
#[cfg(feature = "authoritative-d4")]
fn snapshot_fixed_frame_preserves_pending_allocation_failure() {
    use crate::hashlife::Symmetry;

    let mut engine = HashLifeEngine::default();
    let live = engine.live_leaf;
    let uniform = engine.join(live, live, live, live);
    engine.reject_allocation(1);
    let child = SnapshotChildRef {
        node: SnapshotNodeRef::Node(0),
        symmetry: Symmetry::Rotate90,
    };
    assert_eq!(
        engine
            .import_snapshot_child_ref(child, &[uniform])
            .or_invariant("valid reference"),
        engine.dead_leaf
    );
    assert!(engine.allocation_failed());
}

#[test]
fn snapshot_fixed_frame_public_binary_load_and_reload() {
    let cells: Vec<_> = (0..4).flat_map(|y| (0..4).map(move |x| (x, y))).collect();
    let expected = BitGrid::from_cells(&cells);
    for frame in 0_u8..8 {
        let mut bytes = format!("{}\n", crate::persistence::HASHLIFE_BINARY_MAGIC).into_bytes();
        bytes.extend_from_slice(b"B3/S23\0");
        bytes.extend_from_slice(&7_u64.to_le_bytes());
        bytes.extend_from_slice(&0_i64.to_le_bytes());
        bytes.extend_from_slice(&0_i64.to_le_bytes());
        bytes.extend_from_slice(&[4, 2, 1, 3]); // Level-2 live uniform node, then root.
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        bytes.push(frame);
        let mut session = HashLifeSession::new();
        session
            .load_binary_snapshot_reader(bytes.as_slice())
            .or_invariant("load fixed-frame binary");
        assert_eq!(session.generation(), 7);
        assert_eq!(session.sample_grid(), Ok(expected.clone()), "frame {frame}");
        let mut roundtrip = Vec::new();
        assert!(
            session
                .write_binary_snapshot(&mut roundtrip)
                .or_invariant("write binary")
        );
        let mut restored = HashLifeSession::new();
        restored
            .load_binary_snapshot_reader(roundtrip.as_slice())
            .or_invariant("reload binary");
        assert_eq!(restored.generation(), 7);
        assert_eq!(
            restored.sample_grid(),
            Ok(expected.clone()),
            "reload frame {frame}"
        );
    }
}
