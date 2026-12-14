use super::{GC_SLICE_UNITS, HashLifeEngine, NodeId, RequiredExt};
use crate::hashlife::{CanonicalJumpKey, PackedSymmetryKey};
use crate::probe_table::ProbeKey;

fn fixture(live_answer: bool) -> (HashLifeEngine, NodeId, CanonicalJumpKey, PackedSymmetryKey) {
    let mut engine = HashLifeEngine::default();
    let root = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
    );
    engine.record_retained_root(root);
    let probe = engine.canonical_jump_probe((root, 1));
    let value = PackedSymmetryKey {
        packed: probe.node.packed,
        symmetry: probe.node.symmetry,
    };
    engine
        .active_jump_results
        .try_reserve_for_metered(probe.fingerprint, 1)
        .0
        .or_invariant("active reservation");
    engine
        .active_jump_results
        .try_insert_with_fingerprint(probe.key, probe.fingerprint, value)
        .or_invariant("active answer");
    if !live_answer {
        engine.active_jump_results.reset();
    }
    engine
        .result_caches
        .bounds
        .try_reserve(16_384)
        .or_invariant("optional storage");
    for bits in 0..16 {
        let children = std::array::from_fn::<_, 4, _>(|i| {
            if bits & (1 << i) == 0 {
                engine.dead_leaf
            } else {
                engine.live_leaf
            }
        });
        engine.join(children[0], children[1], children[2], children[3]);
    }
    assert!(engine.canonical_caches.shapes.len() <= engine.node_count());
    engine.last_collection.nodes = engine.node_count();
    (engine, root, probe.key, value)
}

#[test]
fn pressure_cache_exits_trim_idle_storage_without_changing_live_answers() {
    for active_run in [false, true] {
        for live in [false, true] {
            let (mut engine, root, key, value) = fixture(live);
            let active_before = engine.active_jump_results.allocated_bytes();
            let hard = engine.allocated_bytes() as u128;
            let epoch = engine.arena_epoch;
            let mark = engine.stats.gc.gc_mark_batches;
            if active_run {
                assert_eq!(
                    engine.maybe_collect_active_run(Some(root), 0, hard),
                    Some(root)
                );
            } else {
                engine.maybe_garbage_collect_with_budget("budget_pressure", hard);
            }
            assert_eq!(engine.stats.gc.gc_reason, "pressure_cache_release");
            assert_eq!(engine.stats.gc.gc_mark_batches, mark);
            assert_eq!(engine.arena_epoch, epoch);
            assert_eq!(engine.retained_roots, [root]);
            let active_after = engine.active_jump_results.allocated_bytes();
            if live {
                assert_eq!(active_after, active_before);
                assert_eq!(engine.active_jump_results.get(&key), Some(value));
                assert_eq!(engine.stats.gc.gc_cache_bytes_released, 0);
            } else {
                assert!(active_after < active_before);
                assert_eq!(
                    engine.stats.gc.gc_cache_bytes_released,
                    active_before - active_after
                );
                assert!(engine.stats.gc.gc_cache_slice_count > 0);
                assert!(engine.stats.gc.gc_cache_slice_max_units <= GC_SLICE_UNITS);
                let accounted = engine.stats.gc.gc_cache_bytes_released;
                engine.trim_idle_active_storage();
                assert!(engine.stats.gc.gc_cache_bytes_released >= accounted);
            }
        }
    }
}

#[test]
fn normal_scheduler_safepoints_finish_pending_idle_release() {
    let (mut engine, root, _, _) = fixture(false);
    let before = engine.active_jump_results.allocated_bytes();
    engine.maybe_garbage_collect_with_budget("budget_pressure", engine.allocated_bytes() as u128);
    assert!(engine.active_jump_results.idle_trim_pending());
    let epoch = engine.arena_epoch;
    for _ in 0..100 {
        if !engine.active_jump_results.idle_trim_pending() {
            break;
        }
        assert_eq!(
            engine.maybe_collect_active_run(Some(root), u128::MAX, u128::MAX),
            Some(root)
        );
    }
    assert!(!engine.active_jump_results.idle_trim_pending());
    assert!(engine.active_jump_results.allocated_bytes() < before);
    assert_eq!(engine.arena_epoch, epoch);
    assert!(engine.stats.gc.gc_cache_slice_max_units <= 64);
    eprintln!(
        "idle release: slices={}, max_units={}, max_elapsed_ns={}, released_bytes={}",
        engine.stats.gc.gc_cache_slice_count,
        engine.stats.gc.gc_cache_slice_max_units,
        engine.stats.gc.gc_slice_max_elapsed_ns,
        engine.stats.gc.gc_cache_bytes_released
    );
}

#[test]
fn pressure_cache_paths_do_not_trim_while_scheduler_or_transaction_active() {
    for scheduler in [false, true] {
        let (mut engine, root, _, _) = fixture(false);
        let bytes = engine.active_jump_results.allocated_bytes();
        if scheduler {
            engine.scheduler_active = true;
        } else {
            engine.begin_allocation_transaction(u128::MAX);
        }
        engine.maybe_garbage_collect_with_budget("budget_pressure", 0);
        assert_eq!(engine.active_jump_results.allocated_bytes(), bytes);
        assert_eq!(engine.stats.gc.gc_cache_bytes_released, 0);
        assert_eq!(engine.retained_roots, [root]);
    }
}

#[test]
fn mark_only_pressure_does_not_trim_live_answer_storage() {
    let (mut engine, root, key, value) = fixture(true);
    engine
        .active_jump_results
        .try_reserve_for_metered(key.fingerprint(), 131_072)
        .0
        .or_invariant("active capacity");
    assert_eq!(engine.active_jump_results.get(&key), Some(value));
    engine.release_optional_cache_storage();
    let active = engine.active_jump_results.allocated_bytes();
    let cap = engine.allocated_bytes() as u128;
    let shape_index = std::mem::take(&mut engine.canonical_caches.shape_intern);
    assert!(!engine.can_repack_mandatory_indexes(2));
    assert!((engine.allocated_bytes() as u128) >= cap - cap / 5);
    engine.maybe_garbage_collect_with_budget("budget_pressure", cap);
    assert_eq!(engine.stats.gc.gc_reason, "budget_pressure");
    assert_eq!(engine.stats.gc.gc_cache_bytes_released, 0);
    assert_eq!(engine.active_jump_results.allocated_bytes(), active);
    assert_eq!(engine.retained_roots, [root]);
    engine.canonical_caches.shape_intern = shape_index;
}

#[test]
fn pending_live_trim_yields_to_optional_cache_reclamation() {
    let (mut engine, root, key, value) = fixture(true);
    let hard = 2 * engine.allocated_bytes() as u128;
    let active = engine.active_jump_results.allocated_bytes();
    let epoch = engine.arena_epoch;
    assert!(engine.result_caches.bounds.allocated_bytes() > 0);
    engine.trim_idle_active_storage();
    for _ in 0..128 {
        assert!(engine.active_jump_results.idle_trim_pending());
        let slices = engine.stats.gc.gc_cache_slice_count;
        assert_eq!(
            engine.maybe_collect_active_run(Some(root), 1, hard),
            Some(root)
        );
        assert!(engine.stats.gc.gc_cache_slice_count <= slices + 1);
        assert_eq!(engine.active_jump_results.get(&key), Some(value));
        assert_eq!(engine.active_jump_results.allocated_bytes(), active);
        if engine.result_caches.bounds.allocated_bytes() == 0 {
            break;
        }
    }
    assert_eq!(engine.result_caches.bounds.allocated_bytes(), 0);
    engine.active_jump_results.reset();
    for _ in 0..128 {
        if !engine.active_jump_results.idle_trim_pending() {
            break;
        }
        assert_eq!(
            engine.maybe_collect_active_run(Some(root), u128::MAX, hard),
            Some(root)
        );
    }
    assert!(!engine.active_jump_results.idle_trim_pending());
    assert!(engine.active_jump_results.allocated_bytes() < active);
    assert_eq!(engine.arena_epoch, epoch);
    assert_eq!(engine.retained_roots, [root]);
    assert!(engine.stats.gc.gc_cache_slice_max_units <= GC_SLICE_UNITS);
}
