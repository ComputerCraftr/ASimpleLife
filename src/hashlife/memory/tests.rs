use super::{
    AllocationBoundaryError, EngineAllocationFailure, GrowthMode, HashLifeEngine,
    HashLifeMemoryBudget, NodeId, ProbeKey, checked_alloc_bytes, checked_capacity, size_of,
    wide_allocated_bytes,
};
use crate::RequiredExt;
use crate::hashlife::future::promotion::WorkPhaseV1;

#[test]
fn rounded_transient_capacity_is_charged_or_denied() {
    let mut engine = HashLifeEngine::default();
    let retained = wide_allocated_bytes(engine.allocated_bytes());
    engine.begin_allocation_transaction(retained + 16);
    assert!(engine.reserve_transient_bytes(8));
    assert!(engine.charge_rounded_transient_capacity(8, 12));
    assert_eq!(engine.allocation_transient_reserved, 12);
    assert!(!engine.charge_rounded_transient_capacity(8, 13));
    assert!(engine.take_allocation_failure().is_some());
}

#[test]
fn rounded_replacement_includes_old_buffer_in_peak() {
    let mut engine = HashLifeEngine::default();
    let retained = wide_allocated_bytes(engine.allocated_bytes());
    engine.begin_allocation_transaction(retained + 15);
    assert!(engine.reserve_transient_bytes(4)); // Old buffer.
    assert!(engine.reserve_transient_bytes(8)); // Requested replacement.
    assert!(!engine.charge_rounded_transient_capacity(8, 12));
    assert!(engine.take_allocation_failure().is_some());
}

#[test]
fn optional_cache_growth_respects_limit_after_transaction_ends() {
    let mut engine = HashLifeEngine::default();
    engine.result_caches.bounds.release_storage();
    let retained = wide_allocated_bytes(engine.allocated_bytes());
    engine.begin_allocation_transaction(retained);
    assert_eq!(engine.take_allocation_failure(), None);
    assert!(!engine.publish_optional_cache(
        |engine| &engine.result_caches.bounds,
        |engine| &mut engine.result_caches.bounds,
        engine.live_leaf,
        ProbeKey::fingerprint(&engine.live_leaf),
        super::super::RelativeBounds {
            min_x: 0,
            min_y: 0,
            max_x: 0,
            max_y: 0
        },
    ));
    assert_eq!(wide_allocated_bytes(engine.allocated_bytes()), retained);
    assert_eq!(engine.take_allocation_failure(), None);
}

#[test]
fn mandatory_node_batch_preflight_rejects_before_any_capacity_changes() {
    let mut engine = HashLifeEngine::default();
    let additional = engine
        .node_columns
        .capacity()
        .checked_sub(engine.node_columns.len())
        .and_then(|remaining| remaining.checked_add(1))
        .or_invariant("fixture node batch should fit usize");
    let shape = engine
        .mandatory_shape_batch_reservation(additional)
        .or_invariant("fixture shape reservation should be representable");
    let arena_bytes = engine.node_columns.growth_reservation_bytes_for(additional);
    let intern_bytes = engine
        .intern
        .reservation_bytes(additional)
        .or_invariant("fixture intern reservation should be representable");
    let combined = shape
        .bytes
        .checked_add(arena_bytes)
        .and_then(|bytes| bytes.checked_add(intern_bytes))
        .or_invariant("fixture aggregate reservation should be representable");
    assert!(shape.bytes != 0, "shape reservation must require growth");
    assert!(
        arena_bytes != 0,
        "node arena reservation must require growth"
    );
    assert!(combined > shape.bytes);

    let retained = wide_allocated_bytes(engine.allocated_bytes());
    let capacities_before = (
        engine.node_columns.capacity(),
        engine.node_columns.allocated_bytes(),
        engine.intern.capacity(),
        engine.intern.allocated_bytes(),
        engine.canonical_caches.shape_intern.capacity(),
        engine.canonical_caches.shape_intern.allocated_bytes(),
        engine.canonical_caches.shapes.capacity(),
        engine.allocated_bytes(),
    );
    engine.begin_allocation_transaction(retained + shape.bytes);
    let work_before_denied = engine.future_state.admission.work_snapshot();
    assert!(
        !engine.prepare_mandatory_node_batch_growth(additional),
        "shape growth alone fits, but the joint mandatory reservation must not"
    );
    assert_eq!(
        (
            engine.node_columns.capacity(),
            engine.node_columns.allocated_bytes(),
            engine.intern.capacity(),
            engine.intern.allocated_bytes(),
            engine.canonical_caches.shape_intern.capacity(),
            engine.canonical_caches.shape_intern.allocated_bytes(),
            engine.canonical_caches.shapes.capacity(),
            engine.allocated_bytes(),
        ),
        capacities_before,
        "a preflight denial must not mutate any retained capacity"
    );
    let work_after_denied = engine.future_state.admission.work_snapshot();
    assert_eq!(
        work_after_denied
            .phase(WorkPhaseV1::OrdinaryExecution)
            .allocation,
        work_before_denied
            .phase(WorkPhaseV1::OrdinaryExecution)
            .allocation,
        "mandatory preflight denial must not report allocator API attempts"
    );
    assert_eq!(
        engine.take_allocation_failure(),
        Some(EngineAllocationFailure::Allocation {
            requested_bytes: combined
        })
    );

    engine.begin_allocation_transaction(retained + combined);
    let work_before = engine.future_state.admission.work_snapshot();
    assert!(engine.prepare_mandatory_node_batch_growth(additional));
    let work_after = engine.future_state.admission.work_snapshot();
    assert_eq!(engine.take_allocation_failure(), None);
    assert!(engine.node_columns.capacity() >= engine.node_columns.len() + additional);
    assert!(engine.canonical_caches.shapes.capacity() >= additional);
    assert!(
        work_after
            .phase(WorkPhaseV1::OrdinaryExecution)
            .allocation
            .allocations
            > work_before
                .phase(WorkPhaseV1::OrdinaryExecution)
                .allocation
                .allocations,
        "segment Vec allocator API receipts were not recorded"
    );
    assert!(
        work_after
            .phase(WorkPhaseV1::OrdinaryExecution)
            .primitives
            .init_word
            > work_before
                .phase(WorkPhaseV1::OrdinaryExecution)
                .primitives
                .init_word,
        "segment zero-initialization receipts were not recorded"
    );
}

#[test]
fn mandatory_node_batch_allows_zero_allocation_below_retained_limit() {
    let mut engine = HashLifeEngine::default();
    let shape = engine
        .mandatory_shape_batch_reservation(1)
        .or_invariant("fixture shape reservation should be representable");
    let arena_bytes = engine.node_columns.growth_reservation_bytes_for(1);
    let intern_bytes = engine
        .intern
        .reservation_bytes(1)
        .or_invariant("fixture intern reservation should be representable");
    assert_eq!((shape.bytes, arena_bytes, intern_bytes), (0, 0, 0));

    let retained = wide_allocated_bytes(engine.allocated_bytes());
    engine.begin_allocation_transaction(retained.saturating_sub(1));
    assert!(engine.prepare_mandatory_node_batch_growth(1));
    assert_eq!(engine.take_allocation_failure(), None);
}

#[test]
fn transient_vector_growth_checks_replacement_peak_before_mutating() {
    let mut engine = HashLifeEngine::default();
    let retained = wide_allocated_bytes(engine.allocated_bytes());
    engine.begin_allocation_transaction(retained + 16);
    let mut values = engine
        .try_transient_vec::<u8>(8)
        .or_invariant("initial buffer fits");
    values.extend_from_slice(&[3; 8]);
    assert!(
        !engine.try_push_transient(&mut values, 9),
        "replacement needs old 8 plus new 16 bytes, not just the growth delta"
    );
    assert_eq!(values, [3; 8]);
    assert_eq!(engine.allocation_transient_reserved, 8);
    assert!(engine.take_allocation_failure().is_some());
}

#[test]
fn transient_rehash_releases_the_replaced_table_charge() {
    let mut engine = HashLifeEngine::default();
    engine.begin_allocation_transaction(u128::MAX);
    let mut table = engine
        .try_transient_probe_table::<u64, u64>(1)
        .or_invariant("initial scratch table should allocate");
    let original_bytes = table.allocated_bytes();
    for key in 0..100_u64 {
        assert!(engine.try_insert_transient_table(&mut table, key, key * 2));
        assert_eq!(
            engine.allocation_transient_reserved,
            wide_allocated_bytes(table.allocated_bytes()),
            "rehash kept a freed table charged after key {key}"
        );
    }
    assert!(table.allocated_bytes() > original_bytes);
    assert_eq!(engine.take_allocation_failure(), None);
}

#[test]
fn replacement_reservation_does_not_charge_retained_bytes_twice() {
    let mut budget = HashLifeMemoryBudget::new(1_000);
    budget.sync_retained(600);
    let reserved = budget.reserve_candidate(350);
    assert!(reserved.is_ok(), "candidate should fit once: {reserved:?}");
    budget.commit_replacement(600, 350, 350);
    assert_eq!(budget.retained(), 350);
    assert_eq!(budget.peak(), 950);
}

#[test]
fn accounting_keeps_reservation_bounds_separate_from_observed_capacity() {
    let mut budget = HashLifeMemoryBudget::new(1_000);
    budget.sync_retained(100);
    budget
        .reserve_candidate(400)
        .or_invariant("test candidate should fit");
    let pending = budget.accounting();
    assert_eq!(pending.sampled_retained_peak_bytes, 100);
    assert_eq!(pending.reservation_bound_peak_bytes, 500);
    assert!(!pending.lifetime_coverage_complete);

    budget.release_candidate(400);
    budget.sync_retained(150);
    budget.sync_retained(50);
    let after_failure_and_release = budget.accounting();
    assert_eq!(after_failure_and_release.sampled_retained_bytes, 50);
    assert_eq!(after_failure_and_release.sampled_retained_peak_bytes, 150);
    assert_eq!(after_failure_and_release.reservation_bound_peak_bytes, 500);

    assert!(budget.reserve_candidate(1_000).is_err());
    assert_eq!(budget.accounting(), after_failure_and_release);
}

#[test]
fn scoped_capacity_tracks_actual_growth_and_cleans_up_after_denial() {
    let mut engine = HashLifeEngine::default();
    let initial = engine.sample_allocation_lifetime().to_owned();
    assert_eq!(
        initial.sampled_owned_bytes,
        wide_allocated_bytes(engine.allocated_bytes())
    );
    assert!(initial.sampled_owned_peak_bytes >= initial.sampled_owned_bytes);
    assert!(!initial.lifetime_coverage_complete);
    engine.begin_allocation_transaction(u128::MAX);
    engine.with_transient_allocation_scope(|engine| {
        let mut values = engine
            .try_transient_vec::<u8>(8)
            .or_invariant("scratch vector should allocate");
        let old = values.capacity() as u128;
        values.resize(values.capacity(), 0);
        assert!(engine.try_push_transient(&mut values, 1));
        let new = values.capacity() as u128;
        let grown = engine.sample_allocation_lifetime().to_owned();
        assert_eq!(grown.scoped_transient_bytes, new);
        assert!(grown.replacement_bound_peak_bytes >= grown.sampled_owned_bytes + old + new);
        engine.with_transient_allocation_scope(|engine| {
            let inner = engine
                .try_transient_vec::<u64>(4)
                .or_invariant("nested scratch vector should allocate");
            assert_eq!(
                engine.allocation_lifetime.scoped_transient_bytes,
                new + (inner.capacity() * 8) as u128
            );
        });
        assert_eq!(engine.allocation_lifetime.scoped_transient_bytes, new);
        engine.allocation_hard_limit = 0;
        assert!(engine.try_transient_vec::<u8>(1).is_none());
        assert_eq!(engine.allocation_lifetime.scoped_transient_bytes, new);
    });
    let after = engine.sample_allocation_lifetime().to_owned();
    assert_eq!(after.scoped_transient_bytes, 0);
    assert!(after.scoped_total_peak_bytes > initial.sampled_owned_bytes);
    assert!(engine.take_allocation_failure().is_some());
}

#[test]
fn scoped_table_replacement_tracks_capacity_not_reservation() {
    let mut engine = HashLifeEngine::default();
    engine.begin_allocation_transaction(u128::MAX);
    engine.with_transient_allocation_scope(|engine| {
        let mut table = engine
            .try_transient_probe_table::<u64, u64>(1)
            .or_invariant("scratch table should allocate");
        for key in 0..100 {
            assert!(engine.try_insert_transient_table(&mut table, key, key));
            assert_eq!(
                engine.allocation_lifetime.scoped_transient_bytes,
                table.allocated_bytes() as u128
            );
        }
        assert!(
            engine.allocation_lifetime.replacement_bound_peak_bytes
                > engine.allocation_lifetime.sampled_owned_bytes + table.allocated_bytes() as u128
        );
    });
    assert_eq!(engine.allocation_lifetime.scoped_transient_bytes, 0);
    assert_eq!(engine.take_allocation_failure(), None);
}

#[test]
fn arena_growth_records_construction_bound_and_retained_capacity() {
    let mut engine = HashLifeEngine::default();
    let before = engine.sample_allocation_lifetime().to_owned();
    let additional = engine.node_columns.capacity() - engine.node_columns.len() + 1;
    engine.begin_allocation_transaction(u128::MAX);
    assert!(engine.prepare_mandatory_node_batch_growth(additional));
    let after = engine.sample_allocation_lifetime().to_owned();
    assert_eq!(
        after.sampled_owned_bytes,
        wide_allocated_bytes(engine.allocated_bytes())
    );
    assert!(after.sampled_owned_bytes > before.sampled_owned_bytes);
    assert!(after.replacement_bound_peak_bytes >= after.sampled_owned_bytes);
    assert!(after.reservation_bound_peak_bytes >= before.sampled_owned_bytes);
    assert_eq!(engine.take_allocation_failure(), None);
}

#[test]
fn retained_release_updates_current_sample_without_erasing_peak() {
    let mut engine = HashLifeEngine::default();
    engine.begin_allocation_transaction(u128::MAX);
    assert!(engine.publish_optional_cache(
        |engine| &engine.result_caches.bounds,
        |engine| &mut engine.result_caches.bounds,
        engine.live_leaf,
        ProbeKey::fingerprint(&engine.live_leaf),
        super::super::RelativeBounds {
            min_x: 0,
            min_y: 0,
            max_x: 0,
            max_y: 0
        },
    ));
    let before_release = engine.sample_allocation_lifetime().to_owned();
    assert!(engine.result_caches.bounds.allocated_bytes() > 0);
    engine.result_caches.bounds.release_storage();
    let after_release = engine.sample_allocation_lifetime().to_owned();
    assert!(after_release.sampled_owned_bytes < before_release.sampled_owned_bytes);
    assert!(after_release.sampled_owned_peak_bytes >= before_release.sampled_owned_bytes);
    assert_eq!(engine.take_allocation_failure(), None);
}

#[test]
fn checked_allocator_boundaries_reject_unrepresentable_values() {
    assert_eq!(
        checked_alloc_bytes(u128::MAX),
        Err(AllocationBoundaryError::ByteCountOverflow)
    );
    assert_eq!(
        checked_capacity::<u64>(u128::MAX),
        Err(AllocationBoundaryError::CapacityOverflow)
    );
}

#[test]
fn empty_level_growth_preflights_and_records_retained_replacement() {
    let mut engine = HashLifeEngine::default();
    let capacity = engine.empty_by_level.capacity();
    while engine.empty_by_level.len() < capacity {
        engine.empty_by_level.push(engine.dead_leaf);
    }
    let before = wide_allocated_bytes(engine.allocated_bytes());
    engine.begin_allocation_transaction(before);
    assert!(!engine.reserve_empty_level_slot());
    assert_eq!(engine.empty_by_level.capacity(), capacity);
    assert!(matches!(
        engine.take_allocation_failure(),
        Some(EngineAllocationFailure::Allocation { .. })
    ));

    engine.begin_allocation_transaction(u128::MAX);
    assert!(engine.reserve_empty_level_slot());
    let new = (engine.empty_by_level.capacity() as u128) * size_of::<NodeId>() as u128;
    let lifetime = engine.sample_allocation_lifetime().to_owned();
    assert!(engine.empty_by_level.capacity() > capacity);
    assert!(lifetime.replacement_bound_peak_bytes >= before + new);
    let requested = (capacity * 2).max(4) as u128 * size_of::<NodeId>() as u128;
    assert!(lifetime.reservation_bound_peak_bytes >= before + requested);
    assert_eq!(engine.take_allocation_failure(), None);
    assert!(!lifetime.lifetime_coverage_complete);
}

#[test]
fn mandatory_shape_growth_releases_only_optional_canonical_storage() {
    let mut engine = HashLifeEngine::default();
    let live = engine.live_leaf;
    let dead = engine.dead_leaf;
    let root = engine.join(live, dead, live, dead);
    let identity = engine.node_columns.identity_ref(root);
    engine
        .canonical_caches
        .node
        .try_reserve(4_096)
        .or_invariant("optional table setup");
    reserve_active_fixture(&mut engine, 0).or_invariant("active table setup");
    let active = engine.active_jump_results.allocated_bytes();
    let transform = engine.transform_state.allocated_bytes();
    let shape_epoch = engine.canonical_caches.shape_epoch;
    let shape_count = engine.canonical_caches.shapes.len();
    let required = engine
        .mandatory_shape_batch_reservation(128)
        .or_invariant("shape reservation")
        .bytes;
    assert!(required > 0);
    let cap = wide_allocated_bytes(engine.allocated_bytes()) + required - 1;

    engine.begin_allocation_transaction(cap);
    engine.scheduler_active = true;
    assert!(engine.prepare_mandatory_shape_batch_growth(128));
    engine.scheduler_active = false;

    assert_eq!(engine.take_allocation_failure(), None);
    assert_eq!(engine.canonical_caches.node.allocated_bytes(), 0);
    assert_eq!(engine.active_jump_results.allocated_bytes(), active);
    assert_eq!(engine.transform_state.allocated_bytes(), transform);
    assert_eq!(engine.canonical_caches.shape_epoch, shape_epoch);
    assert_eq!(engine.canonical_caches.shapes.len(), shape_count);
    assert_eq!(engine.node_columns.identity_ref(root), identity);
    assert!(engine.node_cell_alive(root, 0, 0, 0, 0));
    assert!(!engine.node_cell_alive(root, 0, 0, 1, 0));
    assert!(wide_allocated_bytes(engine.allocated_bytes()) <= cap);
    assert!(engine.allocation_lifetime.reservation_bound_peak_bytes <= cap);
}

#[test]
fn mandatory_joint_growth_reclaims_only_when_reclamation_makes_it_fit() {
    for mode in 0..3 {
        let mut engine = HashLifeEngine::default();
        let root = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
        );
        let probe = engine.canonical_jump_probe((root, 1));
        let mapping = probe.node;
        engine
            .canonical_caches
            .node
            .try_reserve(32)
            .or_invariant("optional mapping");
        engine.canonical_caches.node.insert(root, mapping);
        let value = crate::hashlife::PackedSymmetryKey {
            packed: mapping.packed,
            symmetry: mapping.symmetry,
        };
        reserve_active_fixture(&mut engine, probe.fingerprint).or_invariant("active table");
        engine
            .active_jump_results
            .try_insert_with_fingerprint(probe.key, probe.fingerprint, value)
            .or_invariant("active insert");
        let identity = engine.node_columns.identity_ref(root);
        let transform = engine.transform_state.allocated_bytes();
        let optional = engine.canonical_caches.releasable_mapping_bytes();
        #[cfg(feature = "pressure-result-reclaim")]
        let result_optional = engine.result_caches.allocated_bytes() as u128;
        #[cfg(not(feature = "pressure-result-reclaim"))]
        let result_optional = engine.result_caches.releasable_secondary_bytes();
        // Size the synthetic reservation above both reclaimable owners, so
        // the one-byte-short arm cannot succeed by freeing a secondary table.
        let additional = engine.canonical_caches.shapes.capacity().max(8192);
        let shape = engine
            .mandatory_shape_batch_reservation(additional)
            .or_invariant("shape preflight")
            .bytes;
        let arena = engine.node_columns.growth_reservation_bytes_for(additional);
        let intern = engine
            .intern
            .reservation_bytes(additional)
            .or_invariant("intern preflight");
        let candidate = shape + arena + intern;
        let retained = wide_allocated_bytes(engine.allocated_bytes());
        assert!(optional > 0 && candidate > optional + result_optional + 1);
        let transient = 128_u128;
        let cap = match mode {
            0 => retained + transient + candidate,
            1 => retained + transient + candidate - 1,
            _ => retained + transient + candidate - optional - result_optional - 1,
        };
        engine.begin_allocation_transaction(cap);
        assert!(engine.reserve_transient_bytes(transient));
        engine.scheduler_active = true;
        let accepted = engine.prepare_mandatory_node_batch_growth(additional);
        engine.scheduler_active = false;
        assert_eq!(accepted, mode != 2);
        assert_eq!(engine.canonical_caches.node.get(&root).is_some(), mode != 1);
        assert_eq!(engine.active_jump_results.get(&probe.key), Some(value));
        assert_eq!(engine.transform_state.allocated_bytes(), transform);
        assert_eq!(engine.node_columns.identity_ref(root), identity);
        assert!(engine.node_cell_alive(root, 0, 0, 0, 0));
        if mode == 2 {
            assert!(matches!(
                engine.take_allocation_failure(),
                Some(EngineAllocationFailure::Allocation { .. })
            ));
        } else {
            assert_eq!(engine.take_allocation_failure(), None);
            assert!(engine.allocation_lifetime.reservation_bound_peak_bytes <= cap);
        }
    }
}

#[test]
fn mandatory_shape_unrecoverable_reservation_leaves_optional_mappings_intact() {
    let mut engine = HashLifeEngine::default();
    let root = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
    );
    let mapping = engine.canonical_jump_probe((root, 1)).node;
    engine
        .canonical_caches
        .node
        .try_reserve(32)
        .or_invariant("optional mapping");
    engine.canonical_caches.node.insert(root, mapping);
    let optional = engine.canonical_caches.releasable_mapping_bytes();
    let required = engine
        .mandatory_shape_batch_reservation(4096)
        .or_invariant("shape preflight")
        .bytes;
    let retained = wide_allocated_bytes(engine.allocated_bytes());
    #[cfg(feature = "pressure-result-reclaim")]
    let result_optional = engine.result_caches.allocated_bytes() as u128;
    #[cfg(not(feature = "pressure-result-reclaim"))]
    let result_optional = engine.result_caches.releasable_secondary_bytes();
    assert!(optional > 0 && required > optional + result_optional + 1);
    engine.begin_allocation_transaction(retained + required - optional - result_optional - 1);
    assert!(!engine.prepare_mandatory_shape_batch_growth(4096));
    assert_eq!(engine.canonical_caches.node.get(&root), Some(mapping));
    assert_eq!(engine.canonical_caches.releasable_mapping_bytes(), optional);
    assert!(matches!(
        engine.take_allocation_failure(),
        Some(EngineAllocationFailure::Allocation { .. })
    ));
}

#[cfg(feature = "resumable-gc")]
fn full_transform_columns() -> HashLifeEngine {
    let mut engine = HashLifeEngine::default();
    engine.release_optional_cache_storage();
    let leaf = super::super::PackedTransformNode {
        level: 0,
        leaf_alive: false,
        children: [super::super::PackedTransformId::ZERO; 4],
        canonical_ref: super::super::CanonicalNodeRef::DEAD,
    };
    #[cfg(not(feature = "segmented-transform-storage"))]
    {
        engine.transform_state.nodes = vec![leaf; 32];
        engine.transform_state.packed_roots = vec![None; 32];
    }
    #[cfg(feature = "segmented-transform-storage")]
    {
        engine.transform_state.nodes.clear();
        engine.transform_state.packed_roots.clear();
        engine
            .transform_state
            .nodes
            .try_reserve_exact(32)
            .or_invariant("reserve transform storage");
        engine
            .transform_state
            .packed_roots
            .try_reserve_exact(32)
            .or_invariant("reserve transform storage");
        for _ in 0..engine.transform_state.nodes.capacity() {
            engine.transform_state.nodes.push(leaf);
            engine.transform_state.packed_roots.push(None);
        }
    }
    engine
        .reserve_transform_index(1)
        .or_invariant("intern storage");
    engine
}

#[cfg(feature = "resumable-gc")]
#[cfg_attr(
    not(feature = "segmented-transform-storage"),
    allow(clippy::iter_cloned_collect)
)]
#[test]
fn transform_pressure_reservation_batches_without_exceeding_cap() {
    let mut engine = full_transform_columns();
    let normal = engine
        .transform_growth(1, GrowthMode::Geometric)
        .or_invariant("normal growth");
    let fractional = engine
        .transform_growth(1, GrowthMode::Fractional)
        .or_invariant("fractional growth");
    #[cfg(not(feature = "segmented-transform-storage"))]
    assert!(fractional.bytes < normal.bytes);
    #[cfg(feature = "segmented-transform-storage")]
    assert_eq!(fractional.bytes, normal.bytes);
    let before_nodes: Vec<_> = engine.transform_state.nodes.iter().copied().collect();
    let cap = wide_allocated_bytes(engine.allocated_bytes()) + fractional.bytes;
    engine.allocation_lifetime = Default::default();
    engine.begin_allocation_transaction(cap);
    assert!(engine.prepare_mandatory_transform_growth(1));
    assert_eq!(engine.take_allocation_failure(), None);
    assert_eq!(
        engine
            .transform_state
            .nodes
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        before_nodes
    );
    assert!(engine.transform_state.nodes.capacity() > engine.transform_state.nodes.len());
    assert!(engine.allocation_lifetime.reservation_bound_peak_bytes <= cap);
    assert!(wide_allocated_bytes(engine.allocated_bytes()) <= cap);
}

#[cfg(feature = "resumable-gc")]
#[test]
fn transform_pressure_reservation_denies_without_partial_growth() {
    let mut engine = full_transform_columns();
    let minimum = engine
        .transform_growth(1, GrowthMode::Exact)
        .or_invariant("minimum growth");
    let old = (
        engine.transform_state.nodes.capacity(),
        engine.transform_state.packed_roots.capacity(),
    );
    let cap = wide_allocated_bytes(engine.allocated_bytes()) + minimum.bytes - 1;
    engine.begin_allocation_transaction(cap);
    assert!(!engine.prepare_mandatory_transform_growth(1));
    assert_eq!(
        engine.take_allocation_failure(),
        Some(EngineAllocationFailure::Allocation {
            requested_bytes: minimum.bytes
        })
    );
    assert_eq!(
        (
            engine.transform_state.nodes.capacity(),
            engine.transform_state.packed_roots.capacity()
        ),
        old
    );
}

#[cfg(feature = "resumable-gc")]
#[cfg_attr(
    not(feature = "segmented-transform-storage"),
    allow(clippy::iter_cloned_collect)
)]
#[test]
fn transform_sequential_peak_reclaims_only_when_full_plan_fits() {
    for enough in [false, true] {
        let mut engine = full_transform_columns();
        engine
            .canonical_caches
            .node
            .try_reserve(256)
            .or_invariant("optional mappings");
        reserve_active_fixture(&mut engine, 0).or_invariant("active results");
        let active = engine.active_jump_results.allocated_bytes();
        let mapping = engine.canonical_caches.releasable_mapping_bytes();
        assert!(mapping > 0);
        let retained = wide_allocated_bytes(engine.allocated_bytes());
        let minimum = engine
            .transform_growth(1, GrowthMode::Exact)
            .or_invariant("minimum plan");
        let cap = retained - mapping + minimum.bytes + u128::from(enough) - 1;
        let old_nodes: Vec<_> = engine.transform_state.nodes.iter().copied().collect();
        engine.allocation_lifetime = Default::default();
        engine.begin_allocation_transaction(cap);
        engine.scheduler_active = true;
        let success = engine.prepare_mandatory_transform_growth(1);
        engine.scheduler_active = false;
        assert_eq!(success, enough);
        assert_eq!(
            engine
                .transform_state
                .nodes
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            old_nodes
        );
        assert_eq!(engine.active_jump_results.allocated_bytes(), active);
        if enough {
            assert_eq!(engine.take_allocation_failure(), None);
            assert_eq!(engine.canonical_caches.releasable_mapping_bytes(), 0);
            assert!(engine.allocation_lifetime.replacement_bound_peak_bytes <= cap);
            assert!(wide_allocated_bytes(engine.allocated_bytes()) <= cap);
        } else {
            assert!(matches!(
                engine.take_allocation_failure(),
                Some(EngineAllocationFailure::Allocation { .. })
            ));
            assert_eq!(engine.canonical_caches.releasable_mapping_bytes(), mapping);
        }
    }
}

#[cfg(not(feature = "resumable-gc"))]
#[test]
fn transform_growth_reclaims_only_sufficient_optional_mappings() {
    for enough in [false, true] {
        let mut engine = HashLifeEngine::default();
        let root = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
        );
        let probe = engine.canonical_jump_probe((root, 1));
        let entry = crate::hashlife::PackedSymmetryKey {
            packed: probe.node.packed,
            symmetry: probe.node.symmetry,
        };
        reserve_active_fixture(&mut engine, probe.fingerprint)
            .or_invariant("active result capacity");
        engine
            .active_jump_results
            .try_insert_with_fingerprint(probe.key, probe.fingerprint, entry)
            .or_invariant("active entry");
        engine
            .canonical_caches
            .node
            .try_reserve(64)
            .or_invariant("optional mapping capacity");
        engine.canonical_caches.node.insert(root, probe.node);
        let leaf = super::super::PackedTransformNode {
            level: 0,
            leaf_population: 0,
            children: [super::super::PackedTransformId::ZERO; 4],
            canonical_ref: super::super::CanonicalNodeRef::DEAD,
        };
        engine.transform_state.nodes = vec![leaf; 512];
        engine.transform_state.materialized = vec![None; 512];
        engine.transform_state.packed_roots = vec![None; 512];
        engine
            .reserve_transform_index(1)
            .or_invariant("transform index capacity");
        let retained = wide_allocated_bytes(engine.allocated_bytes());
        let reclaim = engine.canonical_caches.releasable_mapping_bytes()
            + engine.result_caches.releasable_secondary_bytes();
        let required = engine
            .transform_growth(1, GrowthMode::Geometric)
            .or_invariant("growth")
            .bytes;
        assert!(reclaim > 0 && required > reclaim + 1);
        let cap = retained + required - if enough { 1 } else { reclaim + 1 };
        let old = engine.transform_state.nodes.clone();
        engine.begin_allocation_transaction(cap);
        engine.scheduler_active = true;
        let success = engine.prepare_mandatory_transform_growth(1);
        engine.scheduler_active = false;
        assert_eq!(success, enough);
        assert_eq!(engine.transform_state.nodes, old);
        assert_eq!(engine.active_jump_results.get(&probe.key), Some(entry));
        assert_eq!(engine.canonical_caches.node.get(&root).is_some(), !enough);
        assert!(wide_allocated_bytes(engine.allocated_bytes()) <= cap);
        assert_eq!(engine.take_allocation_failure().is_none(), enough);
    }
}

#[cfg(feature = "pressure-result-reclaim")]
#[test]
fn active_result_growth_reclaims_only_when_complete_reservation_fits() {
    for enough in [false, true] {
        let mut engine = HashLifeEngine::default();
        let root = engine.join(
            engine.live_leaf,
            engine.dead_leaf,
            engine.live_leaf,
            engine.dead_leaf,
        );
        let probe = engine.canonical_jump_probe((root, 1));
        let entry = crate::hashlife::PackedSymmetryKey {
            packed: probe.node.packed,
            symmetry: probe.node.symmetry,
        };
        engine
            .result_caches
            .jump
            .try_reserve(if cfg!(feature = "pressure-dense-active") {
                4096
            } else {
                256
            })
            .or_invariant("resident capacity");
        engine.result_caches.jump.insert(probe.key, entry);
        engine.active_jump_results.release_storage();
        let requested = engine
            .active_jump_results
            .reservation_bytes_for_insert_with_fingerprint(&probe.key, probe.fingerprint)
            .or_invariant("active reservation");
        let resident = engine.result_caches.allocated_bytes() as u128;
        let canonical = engine.canonical_caches.releasable_mapping_bytes();
        assert!(requested > 0 && resident + canonical >= requested);
        let retained = wide_allocated_bytes(engine.allocated_bytes());
        // Price the actual reservation after releasing both optional owners.
        let exact_fit = retained - resident - canonical + requested;
        let cap = exact_fit - u128::from(!enough);
        engine.begin_allocation_transaction(cap);
        engine.scheduler_active = true;
        assert_eq!(
            engine.record_active_jump_result(probe.key, probe.fingerprint, entry),
            enough
        );
        engine.scheduler_active = false;
        if enough {
            assert_eq!(engine.active_jump_results.get(&probe.key), Some(entry));
            assert!(
                engine.result_caches.jump.allocated_bytes() == 0
                    || engine.canonical_caches.releasable_mapping_bytes() == 0
            );
            assert!(wide_allocated_bytes(engine.allocated_bytes()) <= cap);
            assert_eq!(engine.take_allocation_failure(), None);
        } else {
            assert_eq!(engine.result_caches.jump.get(&probe.key), Some(entry));
            assert_eq!(
                engine.canonical_caches.releasable_mapping_bytes(),
                canonical
            );
            assert!(engine.take_allocation_failure().is_some());
        }
    }
}

#[cfg(feature = "pressure-result-reclaim")]
#[test]
fn active_scratch_reclaims_only_when_the_full_overlap_fits() {
    for (active, extra) in [(false, 0_u128), (true, 1), (true, 0)] {
        let mut e = HashLifeEngine::default();
        e.result_caches
            .jump
            .try_reserve(2048)
            .or_invariant("resident backing");
        let resident = e.result_caches.allocated_bytes() as u128;
        let release = resident + e.canonical_caches.releasable_mapping_bytes();
        let retained = wide_allocated_bytes(e.allocated_bytes());
        let cap = retained + 16;
        e.begin_allocation_transaction(cap);
        e.scheduler_active = active;
        assert!(e.reserve_transient_bytes(16));
        assert!(!e.reserve_optional_transient_bytes(release));
        assert_eq!(e.result_caches.allocated_bytes() as u128, resident);
        let ok = active && extra == 0;
        assert_eq!(e.reserve_transient_bytes(release + extra), ok);
        assert_eq!(
            e.allocation_transient_reserved,
            16 + if ok { release } else { 0 }
        );
        assert_eq!(
            e.result_caches.allocated_bytes() as u128,
            if ok { 0 } else { resident }
        );
        assert!(wide_allocated_bytes(e.allocated_bytes()) + e.allocation_transient_reserved <= cap);
        e.scheduler_active = false;
        assert_eq!(e.take_allocation_failure().is_none(), ok);
    }
}

pub(in crate::hashlife) fn reserve_active_fixture(
    engine: &mut HashLifeEngine,
    fingerprint: u64,
) -> Result<(), crate::probe_table::ProbeReserveError> {
    #[cfg(feature = "pressure-sharded-active")]
    {
        engine
            .active_jump_results
            .try_reserve_for_metered(fingerprint, 32)
            .0
    }
    #[cfg(not(feature = "pressure-sharded-active"))]
    {
        let _ = fingerprint;
        engine.active_jump_results.try_reserve_metered(32).0
    }
}

#[cfg(test)]
impl HashLifeEngine {
    /// Force a real mandatory replacement on the next novel join, even
    /// when the segmented metadata page still has thousands of free rows.
    pub(in crate::hashlife) fn fill_physical_index_for_denial(&mut self) {
        let mut child = self.live_leaf;
        let capacity = self.intern.capacity();
        for _ in 0..capacity {
            if self.intern.len() == capacity {
                break;
            }
            child = self.join(child, child, child, child);
            assert!(!self.allocation_failed());
        }
        assert_eq!(self.intern.len(), capacity);
        assert!(self.intern.reservation_bytes(1).is_ok_and(|n| n > 0));
    }
}

pub(in crate::hashlife) fn mandatory_floor(engine: &HashLifeEngine) -> u128 {
    let retained = wide_allocated_bytes(engine.allocated_bytes());
    let floor = retained - engine.canonical_caches.releasable_mapping_bytes();
    #[cfg(feature = "pressure-result-reclaim")]
    let floor = floor - wide_allocated_bytes(engine.result_caches.allocated_bytes());
    #[cfg(not(feature = "pressure-result-reclaim"))]
    let floor = floor - engine.result_caches.releasable_secondary_bytes();
    floor
}
