use super::{
    CompareVisit, EngineStore, Expanded, GC_SLICE_UNITS, OrbitStore, ParentCursor, from_occurrence,
    to_occurrence,
};
use crate::hashlife::{
    CanonicalNodeRef, EngineAllocationFailure, EngineIdCapacity, HashLifeEngine, RequiredExt,
    Symmetry,
};

#[test]
fn parent_order_lookup_and_rebuild_preserve_physical_frames() {
    use crate::hashlife::scheduler::packed_parent::tile_node;
    let mut engine = HashLifeEngine::default();
    engine.begin_allocation_transaction(u128::MAX);
    let tiles = [
        0x1908_2642_1102_8041,
        0x8040_2010_0804_0201,
        0x1818_0000_0018_1800,
        0x0040_2008_0000_0003,
    ]
    .map(|bits| tile_node(&mut engine, bits, 8));
    let root = engine.join(tiles[0], tiles[1], tiles[2], tiles[3]);
    let variants = Symmetry::ALL.map(|action| engine.transform_node(root, action));
    let physical = variants.map(|node| {
        (0..16_i64)
            .flat_map(|y| (0..16_i64).map(move |x| (x, y)))
            .map(|(x, y)| engine.node_cell_alive(node, 0, 0, x, y))
            .collect::<Vec<_>>()
    });
    let check = |engine: &mut HashLifeEngine| {
        let first = engine.node_columns.identity_ref(variants[0]);
        for (index, node) in variants.into_iter().enumerate() {
            let identity = engine.node_columns.identity_ref(node);
            assert_eq!(identity.index(), first.index(), "orbit action {index}");
            let key = engine.oriented_shape_key(identity);
            assert_eq!(
                engine.lookup_owned_shape(key),
                Some(identity),
                "lookup action {index}"
            );
            let actual: Vec<_> = (0..16_i64)
                .flat_map(|y| (0..16_i64).map(move |x| (x, y)))
                .map(|(x, y)| engine.node_cell_alive(node, 0, 0, x, y))
                .collect();
            assert_eq!(actual, physical[index], "physical action {index}");
        }
    };
    check(&mut engine);
    let epoch = engine.canonical_caches.shape_epoch;
    assert!(engine.take_allocation_failure().is_none());
    assert!(engine.at_gc_safepoint());
    engine.rebuild_canonical_shapes_sliced();
    assert!(engine.canonical_caches.shape_epoch > epoch);
    check(&mut engine);
}

#[test]
fn corner_screen_preserves_full_winner_and_stabilizer() {
    use crate::hashlife::scheduler::packed_parent::tile_node;
    let mut engine = HashLifeEngine::default();
    let mut seed = 0x57ed_48ab_d30d_d598_u64;
    let mut unique = 0;
    let mut tied = 0;
    for trial in 0..96 {
        let mut children = std::array::from_fn(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let bits = match trial % 4 {
                0 => seed,
                1 => seed & 0x8040_2010_0804_0201,
                2 => 0x1818_0000_0018_1800,
                _ => 1 << (seed & 63),
            };
            let node = tile_node(&mut engine, bits, 8);
            engine.node_columns.identity_ref(node)
        });
        for level in 4..=8 {
            let mut images = [CanonicalNodeRef::DEAD; 8];
            for (index, frame) in Symmetry::ALL.into_iter().enumerate() {
                let physical = frame
                    .quadrant_perm()
                    .map(|slot| engine.apply_shape_frame(children[slot], frame));
                let key = engine.canonical_parent_key(level, physical);
                let mask = engine.corner_minima(key);
                let mut expected = 0_u8;
                let mut minimum = u64::MAX;
                for (i, action) in Symmetry::ALL.into_iter().enumerate() {
                    let inverse = action.inverse();
                    let nw =
                        engine.apply_shape_frame(physical[inverse.quadrant_perm()[0]], inverse);
                    let prefix = engine.canonical_prefix(nw).words[0];
                    if prefix < minimum {
                        minimum = prefix;
                        expected = 0;
                    }
                    if prefix == minimum {
                        expected |= 1 << i;
                    }
                }
                assert_eq!(
                    mask, expected,
                    "trial {trial}, level {level}, frame {frame:?}"
                );
                unique += usize::from(mask.count_ones() == 1);
                tied += usize::from(mask.count_ones() > 1);
                let mut cursor = ParentCursor::<_, false>::new(physical.map(to_occurrence));
                let mut budget = GC_SLICE_UNITS;
                let exact = cursor
                    .step(
                        &mut EngineStore {
                            engine: &mut engine,
                            level,
                            reclaim: false,
                            lookup_only: false,
                        },
                        &mut budget,
                    )
                    .or_invariant("exact cursor")
                    .or_invariant("full slice");
                let mut screened = ParentCursor::<_, false>::new(physical.map(to_occurrence));
                screened.retain_minima(mask);
                let mut budget = GC_SLICE_UNITS;
                let result = screened
                    .step(
                        &mut EngineStore {
                            engine: &mut engine,
                            level,
                            reclaim: false,
                            lookup_only: false,
                        },
                        &mut budget,
                    )
                    .or_invariant("screened cursor")
                    .or_invariant("full slice");
                assert_eq!(result, exact);
                assert_eq!(cursor.selection(), screened.selection());
                images[index] = from_occurrence(result);
            }
            children = [images[1], images[3], images[5], images[6]];
        }
    }
    assert!(unique > 0 && tied > 0);
}

#[test]
fn uniform_parent_fast_path_matches_complete_orbit_and_frame() {
    use crate::hashlife::scheduler::packed_parent::tile_node;
    let mut engine = HashLifeEngine::default();
    let mut exercised = 0;
    for bits in [0x92a1_6e80_34f2_9105, 0x1818_0000_0018_1800, u64::MAX, 0] {
        let base = tile_node(&mut engine, bits, 8);
        for action in Symmetry::ALL {
            let physical = engine.transform_node(base, action);
            let child = engine.node_columns.identity_ref(physical);
            let key = engine.canonical_parent_key(4, [child; 4]);
            let mut budget = GC_SLICE_UNITS;
            let mut started = std::time::Instant::now();
            let before = engine.stats.scheduler.frames.uniform_parent_owners;
            let fast = engine.intern_d4_shape(key, false, &mut budget, &mut started);
            assert!(!engine.allocation_failed());
            assert_eq!(
                engine.stats.scheduler.frames.uniform_parent_owners,
                before + 1
            );
            let expected = {
                let mut cursor = ParentCursor::<_, false>::new(key.children.map(to_occurrence));
                let mut store = EngineStore {
                    engine: &mut engine,
                    level: key.level,
                    reclaim: false,
                    lookup_only: false,
                };
                let mut remaining = GC_SLICE_UNITS;
                cursor
                    .step(&mut store, &mut remaining)
                    .or_invariant("generic parent scan")
                    .or_invariant("parent scan completed")
            };
            assert_eq!(
                fast,
                from_occurrence(expected),
                "bits={bits:x} action={action:?}"
            );
            assert_eq!(
                engine.canonical_caches.shapes[fast.index()].stabilizer,
                engine.canonical_caches.shapes[child.index()].stabilizer
            );
            let joined = engine.join(physical, physical, physical, physical);
            assert_eq!(engine.node_columns.identity_ref(joined), fast);
            exercised += 1;
        }
    }
    assert_eq!(exercised, 32);
}

#[test]
fn paired_visit_matches_full_physical_expansion_for_all_two_by_two_frames() {
    let mut engine = HashLifeEngine::default();
    let mut shapes = Vec::new();
    for mask in 0_u8..16 {
        let children = std::array::from_fn(|slot| {
            if mask & (1 << slot) == 0 {
                CanonicalNodeRef::DEAD
            } else {
                CanonicalNodeRef::LIVE
            }
        });
        let key = engine.canonical_parent_key(1, children);
        let shape = engine.intern_canonical_shape(key);
        for frame in Symmetry::ALL {
            shapes.push(to_occurrence(engine.apply_shape_frame(shape, frame)));
        }
    }
    let store = EngineStore {
        engine: &mut engine,
        level: 2,
        reclaim: false,
        lookup_only: false,
    };
    for &left in &shapes {
        for &right in &shapes {
            let expected = match (store.expand(left), store.expand(right)) {
                (Some(Expanded::Children(a)), Some(Expanded::Children(b))) => {
                    match a.into_iter().zip(b).find(|(x, y)| x != y) {
                        Some((x, y)) => CompareVisit::FirstDifference(x, y),
                        None => CompareVisit::EqualChildren,
                    }
                }
                _ => crate::invariant_failure!("expected equal-level parents"),
            };
            assert_eq!(store.compare_visit(left, right), Ok(expected));
        }
    }
}

#[cfg(feature = "compact-shape-index")]
#[test]
fn full_metadata_capacity_allows_duplicate_orbit_but_not_a_novel_orbit() {
    let mut engine = HashLifeEngine::default();
    let node = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
    );
    let original = engine.node_columns.identity_ref(node);
    let key = engine.canonical_caches.shapes[original.index()].key;
    let filler = engine.canonical_caches.shapes[original.index()];
    while engine.canonical_caches.shapes.len() < engine.canonical_caches.shapes.capacity() {
        engine.canonical_caches.shapes.push(filler);
    }
    assert_eq!(
        engine.canonical_caches.shapes.len(),
        engine.canonical_caches.shapes.capacity()
    );
    let rows = engine.canonical_caches.shapes.len();
    let entries = engine.canonical_caches.shape_intern.len();
    let mut budget = GC_SLICE_UNITS;
    let mut started = std::time::Instant::now();
    let duplicate = engine.intern_d4_shape(key, true, &mut budget, &mut started);
    assert_eq!(duplicate.raw(), original.raw());
    assert_eq!(engine.canonical_caches.shapes.len(), rows);
    assert_eq!(engine.canonical_caches.shape_intern.len(), entries);

    let missing = engine.canonical_parent_key(1, [CanonicalNodeRef::LIVE; 4]);
    assert!(engine.find_canonical_shape(&missing).is_none());
    let mut store = EngineStore {
        engine: &mut engine,
        level: 1,
        reclaim: true,
        lookup_only: false,
    };
    let mut probe = None;
    let mut budget = GC_SLICE_UNITS;
    assert!(
        store
            .intern_step(
                missing.children.map(to_occurrence),
                u8::MAX,
                0,
                &mut probe,
                &mut budget
            )
            .is_err()
    );
    assert_eq!(store.engine.canonical_caches.shapes.len(), rows);
    assert_eq!(store.engine.canonical_caches.shape_intern.len(), entries);
    assert!(store.engine.find_canonical_shape(&missing).is_none());
}

#[test]
fn owned_lookup_restores_frames_without_allocating() {
    let mut engine = HashLifeEngine::default();
    let dead = CanonicalNodeRef::DEAD;
    let live = CanonicalNodeRef::LIVE;
    let key = engine.canonical_parent_key(1, [live, dead, dead, dead]);
    let shape = engine.intern_canonical_shape(key);
    let records = engine.canonical_caches.shapes.len();
    let allocated = engine.allocated_bytes();
    engine.begin_allocation_transaction(u128::try_from(allocated).or_invariant("size"));
    for action in Symmetry::ALL {
        let physical = engine.apply_shape_frame(shape, action);
        let key = engine.oriented_shape_key(physical);
        assert_eq!(engine.lookup_owned_shape(key), Some(physical));
    }
    let missing = engine.canonical_parent_key(1, [live, live, dead, dead]);
    assert_eq!(engine.lookup_owned_shape(missing), None);
    assert_eq!(engine.canonical_caches.shapes.len(), records);
    assert_eq!(engine.allocated_bytes(), allocated);
    assert_eq!(engine.take_allocation_failure(), None);
}

#[test]
fn exhausted_orbit_capacity_does_not_publish_and_retry_succeeds() {
    let mut engine = HashLifeEngine::default();
    let key = engine.canonical_parent_key(
        1,
        [
            CanonicalNodeRef::LIVE,
            CanonicalNodeRef::DEAD,
            CanonicalNodeRef::DEAD,
            CanonicalNodeRef::DEAD,
        ],
    );
    let old_len = engine.canonical_caches.shapes.len();
    let old_table_len = engine.canonical_caches.shape_intern.len();
    engine.id_capacity.canonical_count = old_len;
    engine.begin_allocation_transaction(u128::MAX);
    assert_eq!(engine.intern_canonical_shape(key), CanonicalNodeRef::DEAD);
    assert_eq!(
        engine.take_allocation_failure(),
        Some(EngineAllocationFailure::CanonicalReferenceExhausted)
    );
    assert_eq!(engine.canonical_caches.shapes.len(), old_len);
    assert_eq!(engine.canonical_caches.shape_intern.len(), old_table_len);
    engine.id_capacity = EngineIdCapacity::FULL;
    let actual = engine.intern_canonical_shape(key);
    assert_eq!(engine.take_allocation_failure(), None);
    assert_ne!(actual, CanonicalNodeRef::DEAD);
    assert_eq!(engine.oriented_shape_key(actual), key);
}
