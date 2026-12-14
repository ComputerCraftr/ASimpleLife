use super::{EngineAllocationFailure, HashLifeEngine, wide_allocated_bytes};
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

#[test]
fn active_growth_reclaims_only_sufficient_non_jump_caches() {
    for enough in [false, true] {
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
            .canonical_caches
            .node
            .try_reserve(128)
            .or_invariant("canonical mapping");
        engine
            .result_caches
            .overlap
            .try_reserve(256)
            .or_invariant("secondary cache");
        engine.active_jump_results.release_storage();
        super::tests::reserve_active_fixture(&mut engine, 17).or_invariant("active reserve");
        let mut first = None;
        let mut pending = None;
        for n in 0..8192_u32 {
            let key = crate::hashlife::CanonicalJumpKey {
                structural: crate::hashlife::CanonicalStructKey::synthetic(
                    2,
                    [crate::hashlife::CanonicalShapeId::from_raw(n); 4],
                ),
                step_exp: 1,
                symmetry_admitted: false,
            };
            let bytes = engine
                .active_jump_results
                .reservation_bytes_for_insert_with_fingerprint(&key, 17)
                .or_invariant("active capacity");
            if bytes != 0 {
                pending = Some((key, bytes));
                break;
            }
            engine
                .active_jump_results
                .try_insert_with_fingerprint(key, 17, entry)
                .or_invariant("active insertion");
            first.get_or_insert(key);
        }
        let (next, requested) = pending.or_invariant("full active shard");
        let first = first.or_invariant("existing active entry");
        let retained = wide_allocated_bytes(engine.allocated_bytes());
        let canonical = engine.canonical_caches.releasable_mapping_bytes();
        let secondary = engine.result_caches.releasable_secondary_bytes();
        assert!(canonical > 0 && secondary > 0);
        #[cfg(feature = "pressure-result-reclaim")]
        let all_reclaimable = canonical + engine.result_caches.allocated_bytes() as u128;
        #[cfg(not(feature = "pressure-result-reclaim"))]
        let all_reclaimable = canonical + secondary;
        let reclaim = if enough {
            canonical + secondary
        } else {
            all_reclaimable + 1
        };
        let cap = retained + requested - reclaim;
        engine.begin_allocation_transaction(cap);
        engine.scheduler_active = true;
        assert_eq!(engine.record_active_jump_result(next, 17, entry), enough);
        assert_eq!(engine.result_caches.jump.get(&probe.key), Some(entry));
        assert_eq!(
            engine.active_jump_results.get_with_fingerprint(&first, 17),
            Some(entry)
        );
        if enough {
            assert_eq!(
                engine.active_jump_results.get_with_fingerprint(&next, 17),
                Some(entry)
            );
            assert_eq!(engine.result_caches.releasable_secondary_bytes(), 0);
            assert_eq!(engine.take_allocation_failure(), None);
        } else {
            assert_eq!(
                engine.active_jump_results.get_with_fingerprint(&next, 17),
                None
            );
            assert_eq!(engine.result_caches.releasable_secondary_bytes(), secondary);
            assert!(
                matches!(engine.take_allocation_failure(), Some(EngineAllocationFailure::Allocation { requested_bytes }) if requested_bytes == requested)
            );
        }
    }
}

#[test]
fn active_transient_reservation_reclaims_only_when_it_fits() {
    for enough in [false, true] {
        let mut engine = HashLifeEngine::default();
        let root = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
            engine.dead_leaf,
        );
        let identity = engine.node_columns.identity_ref(root);
        let probe = engine.canonical_jump_probe((root, 1));
        let entry = PackedSymmetryKey {
            packed: probe.node.packed,
            symmetry: Symmetry::Identity,
        };
        engine.result_caches.jump.insert(probe.key, entry);
        super::tests::reserve_active_fixture(&mut engine, probe.fingerprint)
            .or_invariant("active reserve");
        engine
            .active_jump_results
            .try_insert_with_fingerprint(probe.key, probe.fingerprint, entry)
            .or_invariant("active answer");
        engine
            .canonical_caches
            .node
            .try_reserve(128)
            .or_invariant("canonical mapping");
        engine
            .result_caches
            .overlap
            .try_reserve(256)
            .or_invariant("secondary cache");
        let retained = wide_allocated_bytes(engine.allocated_bytes());
        let canonical = engine.canonical_caches.releasable_mapping_bytes();
        let secondary = engine.result_caches.releasable_secondary_bytes();
        assert!(canonical > 0 && secondary > 0);
        #[cfg(feature = "pressure-result-reclaim")]
        let all_reclaimable = canonical + engine.result_caches.allocated_bytes() as u128;
        #[cfg(not(feature = "pressure-result-reclaim"))]
        let all_reclaimable = canonical + secondary;
        let requested = all_reclaimable + 1;
        let reclaim = if enough {
            canonical + secondary
        } else {
            all_reclaimable + 1
        };
        let cap = retained + requested - reclaim;
        engine.begin_allocation_transaction(cap);
        engine.scheduler_active = true;
        assert_eq!(engine.reserve_transient_bytes(requested), enough);
        assert_eq!(engine.result_caches.jump.get(&probe.key), Some(entry));
        assert_eq!(
            engine
                .active_jump_results
                .get_with_fingerprint(&probe.key, probe.fingerprint),
            Some(entry)
        );
        assert_eq!(engine.node_columns.identity_ref(root), identity);
        assert!(engine.node_cell_alive(root, 0, 0, 0, 0));
        if enough {
            assert_eq!(engine.canonical_caches.releasable_mapping_bytes(), 0);
            assert_eq!(engine.result_caches.releasable_secondary_bytes(), 0);
            assert!(
                wide_allocated_bytes(engine.allocated_bytes())
                    + engine.allocation_transient_reserved
                    <= cap
            );
            assert_eq!(engine.take_allocation_failure(), None);
        } else {
            assert_eq!(wide_allocated_bytes(engine.allocated_bytes()), retained);
            assert_eq!(engine.result_caches.releasable_secondary_bytes(), secondary);
            assert!(
                matches!(engine.take_allocation_failure(), Some(EngineAllocationFailure::Allocation { requested_bytes }) if requested_bytes == requested)
            );
        }
    }
}

#[cfg(feature = "future-memory-audit")]
#[test]
fn denial_attribution_captures_pre_cleanup_reclaimable_bytes() {
    let mut engine = HashLifeEngine::default();
    engine
        .canonical_caches
        .node
        .try_reserve(128)
        .or_invariant("canonical cache");
    engine
        .result_caches
        .overlap
        .try_reserve(256)
        .or_invariant("secondary cache");
    engine
        .result_caches
        .jump
        .try_reserve(64)
        .or_invariant("resident cache");
    let expected = (
        engine.canonical_caches.releasable_mapping_bytes(),
        engine.result_caches.releasable_secondary_bytes(),
        engine.result_caches.jump.allocated_bytes() as u128,
    );
    assert!(expected.0 > 0 && expected.1 > 0 && expected.2 > 0);
    engine.begin_allocation_transaction(engine.allocated_bytes() as u128);
    assert!(!engine.reject_allocation(7));
    assert!(matches!(
        engine.take_allocation_failure(),
        Some(EngineAllocationFailure::Allocation { requested_bytes: 7 })
    ));
    engine.release_optional_cache_storage();
    assert_eq!(
        engine.allocation_lifetime.last_denial_reclaimable,
        Some(expected)
    );
}
