//! Snapshot frame reconstruction controls.

use super::{HashLifeEngine, SnapshotChildRef, SnapshotNodeRef};
use crate::RequiredErrorExt;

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
