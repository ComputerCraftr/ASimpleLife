use super::*;
use crate::RequiredExt;
use crate::hashlife::{PackedSymmetryKey, RelativeBounds, Symmetry};

#[test]
fn mandatory_pressure_releases_secondary_caches_but_keeps_jump_dependencies() {
    let mut engine = HashLifeEngine::default();
    let root = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
    );
    let probe = engine.canonical_jump_probe((root, 1));
    let entry = PackedSymmetryKey {
        packed: probe.node.packed,
        symmetry: Symmetry::Identity,
    };
    engine.result_caches.jump.insert(probe.key, entry);
    engine
        .canonical_caches
        .node
        .try_reserve(128)
        .or_invariant("canonical mapping");
    engine
        .result_caches
        .overlap
        .try_reserve(256)
        .or_invariant("overlap cache");
    engine.result_caches.bounds.insert(
        root,
        RelativeBounds {
            min_x: 0,
            min_y: 0,
            max_x: 1,
            max_y: 1,
        },
    );
    let identity = engine.node_columns.identity_ref(root);
    let retained = wide_allocated_bytes(engine.allocated_bytes());
    let canonical = engine.canonical_caches.releasable_mapping_bytes();
    let secondary = engine.result_caches.releasable_secondary_bytes();
    assert!(canonical > 0 && secondary > 0);
    let requested = canonical + secondary + 1;
    engine.begin_allocation_transaction(retained + 1);
    engine.scheduler_active = true;
    assert!(engine.ensure_mandatory_reservation(requested));
    assert_eq!(engine.result_caches.jump.get(&probe.key), Some(entry));
    assert_eq!(engine.result_caches.releasable_secondary_bytes(), 0);
    assert_eq!(engine.canonical_caches.releasable_mapping_bytes(), 0);
    assert_eq!(engine.node_columns.identity_ref(root), identity);
    assert!(engine.node_cell_alive(root, 0, 0, 0, 0));
    assert_eq!(engine.take_allocation_failure(), None);
}

#[test]
fn insufficient_secondary_reclamation_preserves_all_caches_and_denies() {
    let mut engine = HashLifeEngine::default();
    let root = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
    );
    let probe = engine.canonical_jump_probe((root, 1));
    let entry = PackedSymmetryKey {
        packed: probe.node.packed,
        symmetry: Symmetry::Identity,
    };
    engine.result_caches.jump.insert(probe.key, entry);
    engine
        .result_caches
        .overlap
        .try_reserve(256)
        .or_invariant("overlap cache");
    let retained = wide_allocated_bytes(engine.allocated_bytes());
    let canonical = engine.canonical_caches.releasable_mapping_bytes();
    let result = engine.result_caches.allocated_bytes() as u128;
    let requested = canonical + result + 1;
    engine.begin_allocation_transaction(retained);
    engine.scheduler_active = true;
    assert!(!engine.ensure_mandatory_reservation(requested));
    assert_eq!(engine.allocated_bytes() as u128, retained);
    assert_eq!(engine.result_caches.jump.get(&probe.key), Some(entry));
    assert!(engine.result_caches.releasable_secondary_bytes() > 0);
    assert!(
        matches!(engine.take_allocation_failure(), Some(EngineAllocationFailure::Allocation { requested_bytes }) if requested_bytes == requested)
    );
}
