use super::*;
use crate::hashlife::PopulationStat;

fn occurrence_cells(engine: &HashLifeEngine, root: NodeId) -> Vec<(usize, usize)> {
    let mut pending = vec![(root, 0, 0)];
    let mut result = Vec::new();
    while let Some((node, x, y)) = pending.pop() {
        let level = engine.node_columns.level(node);
        if level == 0 {
            if node == engine.live_leaf {
                result.push((x, y));
            }
        } else {
            let size = 1_usize << (level - 1);
            for (quadrant, child) in engine.node_columns.quadrants(node).into_iter().enumerate() {
                pending.push((child, x + quadrant % 2 * size, y + quadrant / 2 * size));
            }
        }
    }
    result.sort_unstable();
    result
}

#[test]
fn mark_cursor_resumes_through_clear_roots_and_nodes() {
    let mut engine = HashLifeEngine::default();
    let root = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.live_leaf,
        engine.live_leaf,
    );
    engine.record_retained_root(root);
    let expected = engine.mark_live_nodes();
    let expected_marks: Vec<_> = (0..engine.node_count())
        .map(|index| engine.node_columns.is_marked(index))
        .collect();
    let mut cursor = MarkCursor {
        clear_word: 0,
        root: 0,
        next_node: engine.node_count(),
        live: 0,
        work: PrimitiveWorkV1::default(),
        #[cfg(feature = "resumable-gc")]
        walk: root_walk::RootWalk::default(),
    };
    let mut slices = 0;
    while !engine.mark_live_nodes_slice(&mut cursor, 5) {
        slices += 1;
        assert!(slices < 1000, "marking failed to make progress");
    }
    assert!(slices > 1);
    assert_eq!(cursor.live, expected);
    assert_eq!(
        (0..engine.node_count())
            .map(|index| engine.node_columns.is_marked(index))
            .collect::<Vec<_>>(),
        expected_marks
    );
}

#[test]
fn mark_session_yields_and_cancellation_restarts_from_current_roots() {
    let mut engine = HashLifeEngine::default();
    let old_root = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.live_leaf,
        engine.live_leaf,
    );
    let new_root = engine.join(
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
    );
    engine.record_retained_root(old_root);
    {
        let mut session = engine.begin_mark_session();
        assert_eq!(session.poll(5), None);
        // Cancellation releases the exclusive borrow without publishing marks.
    }
    engine.record_retained_root(new_root);
    let expected = engine.mark_live_nodes();
    let expected_marks: Vec<_> = (0..engine.node_count())
        .map(|index| engine.node_columns.is_marked(index))
        .collect();
    let mut session = engine.begin_mark_session();
    let mut polls = 0;
    let actual = loop {
        polls += 1;
        if let Some(live) = session.poll(5) {
            break live;
        }
        assert!(polls < 1000);
    };
    assert!(polls > 1);
    assert_eq!(session.poll(5), Some(actual));
    drop(session);
    assert_eq!(actual, expected);
    assert_eq!(
        (0..engine.node_count())
            .map(|index| engine.node_columns.is_marked(index))
            .collect::<Vec<_>>(),
        expected_marks
    );
}

#[cfg(feature = "resumable-gc")]
#[test]
fn completed_mark_is_invalidated_by_unchanged_intern_hit() {
    let mut engine = HashLifeEngine::default();
    let children = [
        engine.live_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
        engine.live_leaf,
    ];
    let candidate = engine.join(children[0], children[1], children[2], children[3]);
    let count = engine.node_count();
    let _live = loop {
        if let Some(live) = engine.poll_incremental_mark() {
            break live;
        }
    };
    assert!(!engine.node_columns.is_marked(candidate.index()));
    assert!(
        engine
            .last_collection
            .pending_mark
            .as_ref()
            .is_some_and(|mark| mark.complete)
    );
    assert_eq!(
        engine.join(children[0], children[1], children[2], children[3]),
        candidate
    );
    assert_eq!(engine.node_count(), count);
    assert!(engine.last_collection.pending_mark.is_none());
    engine.record_retained_root(candidate);
    while engine.poll_incremental_mark().is_none() {}
    assert!(engine.node_columns.is_marked(candidate.index()));
}

#[cfg(feature = "resumable-gc")]
#[test]
fn completed_mark_is_invalidated_by_unchanged_shell_cache_hit() {
    let mut engine = HashLifeEngine::default();
    let shell = engine.centered_shell(engine.live_leaf);
    let count = engine.node_count();
    while engine.poll_incremental_mark().is_none() {}
    assert!(!engine.node_columns.is_marked(shell.index()));
    assert_eq!(engine.centered_shell(engine.live_leaf), shell);
    assert_eq!(engine.node_count(), count);
    assert!(engine.last_collection.pending_mark.is_none());
    engine.record_retained_root(shell);
    while engine.poll_incremental_mark().is_none() {}
    assert!(engine.node_columns.is_marked(shell.index()));
}

#[cfg(feature = "resumable-gc")]
#[test]
fn incremental_mark_discards_progress_during_allocation_transaction() {
    let mut engine = HashLifeEngine::default();
    let root = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.live_leaf,
        engine.live_leaf,
    );
    engine.record_retained_root(root);
    let _ = engine.poll_incremental_mark();
    assert!(engine.last_collection.pending_mark.is_some());
    engine.begin_allocation_transaction(u128::MAX);
    assert_eq!(engine.poll_incremental_mark(), None);
    assert!(engine.last_collection.pending_mark.is_none());
    assert!(engine.take_allocation_failure().is_none());
    let live = loop {
        if let Some(live) = engine.poll_incremental_mark() {
            break live;
        }
    };
    assert_eq!(engine.mark_live_nodes(), live);
    assert!(engine.node_columns.is_marked(root.index()));
}

#[cfg(feature = "resumable-gc")]
#[test]
fn dead_slot_reuse_preserves_topology_and_survives_compaction() {
    let mut engine = HashLifeEngine::default();
    let root = engine.join(
        engine.live_leaf,
        engine.live_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
    );
    let old = engine.join(
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
    );
    let old_key = engine.node_columns.packed_key(old);
    engine
        .result_caches
        .bounds
        .try_insert(
            old,
            super::super::RelativeBounds {
                min_x: 1,
                min_y: 0,
                max_x: 1,
                max_y: 0,
            },
        )
        .or_invariant("stale cache witness inserts");
    engine.record_retained_root(root);
    engine.maybe_garbage_collect_with_budget("root_changed", u128::MAX);
    assert_eq!(engine.stats.gc.gc_reason, "root_changed_mark_only");
    assert!(engine.intern.get(&old_key).is_none());
    assert!(engine.result_caches.bounds.get(&old).is_none());
    let before = engine.node_count();
    assert!(engine.prepare_mandatory_node_growth());
    engine.id_capacity.node_count = before;
    engine.begin_allocation_transaction(engine.allocated_bytes() as u128);
    let reused = engine.join(
        engine.dead_leaf,
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
    );
    assert_eq!(reused, old);
    assert!(engine.take_allocation_failure().is_none());
    assert_eq!(engine.node_count(), before);
    assert_eq!(engine.node_columns.slot_generation(reused), 2);
    assert_eq!(engine.node_bounds(reused, 0, 0), Some((0, 1, 0, 1)));
    assert!(
        engine
            .node_columns
            .quadrants(reused)
            .into_iter()
            .all(|child| child.precedes(reused))
    );
    assert!(engine.intern.get(&old_key).is_none());
    engine.record_retained_root(reused);
    engine.mark_live_nodes();
    engine.compact_marked_nodes();
    let compacted = engine.retained_roots[0];
    let children = engine.node_columns.quadrants(compacted);
    assert_eq!(
        children.map(|node| engine.node_columns.population(node)),
        [0, 0, 1, 0]
    );
}

#[cfg(feature = "resumable-gc")]
#[test]
fn free_slot_before_child_cannot_bypass_node_id_limit() {
    let mut engine = HashLifeEngine::default();
    let dead = engine.join(
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
    );
    let root = engine.join(
        engine.live_leaf,
        engine.live_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
    );
    assert!(dead.precedes(root));
    engine.record_retained_root(root);
    engine.maybe_garbage_collect_with_budget("root_changed", u128::MAX);
    engine.id_capacity.node_count = engine.node_count();
    engine.begin_allocation_transaction(engine.allocated_bytes() as u128);
    let _ = engine.join(root, root, root, root);
    assert!(engine.take_allocation_failure().is_some());
    assert_eq!(engine.node_columns.population(root), 2);
}

#[cfg(feature = "resumable-gc")]
#[test]
fn full_segment_reuses_filtered_slot_at_exact_memory_and_id_limits() {
    let mut engine = HashLifeEngine::default();
    let root = engine.join(
        engine.live_leaf,
        engine.live_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
    );
    let missing = super::super::arena::NODE_SEGMENT_LEN - engine.node_count();
    engine
        .node_columns
        .try_reserve_nodes_with_receipt(missing)
        .0
        .or_invariant("fixture arena reserves one segment");
    while engine.node_count() < super::super::arena::NODE_SEGMENT_LEN - 2 {
        let id = NodeId::try_from(engine.node_count()).or_invariant("fixture id fits");
        engine.push_node(0, super::super::PopulationStat::exact(0), id, id, id, id);
    }
    assert!(engine.prepare_mandatory_node_batch_growth(2));
    let id = NodeId::try_from(engine.node_count()).or_invariant("fixture id fits");
    engine.push_node(0, super::super::PopulationStat::exact(0), id, id, id, id);
    let old = engine.join(
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
    );
    assert_eq!(engine.node_count(), super::super::arena::NODE_SEGMENT_LEN);
    engine.record_retained_root(root);
    engine.mark_live_nodes();
    engine.filter_caches_to_live_nodes();
    engine.clear_packed_transform_state_sliced();
    engine.publish_reusable_slots();
    let retained = engine.allocated_bytes() as u128;
    engine.id_capacity.node_count = engine.node_count();
    engine.begin_allocation_transaction(retained);
    let reused = engine.join(
        engine.dead_leaf,
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
    );
    assert!(engine.take_allocation_failure().is_none());
    assert_eq!(reused, old);
    assert_eq!(engine.node_count(), super::super::arena::NODE_SEGMENT_LEN);
    assert_eq!(engine.allocated_bytes() as u128, retained);
}

#[cfg(feature = "resumable-gc")]
#[test]
fn root_walk_matches_dense_marks_with_sparse_shared_graph() {
    let mut engine = HashLifeEngine::default();
    for bits in 0..4096_u32 {
        let children = std::array::from_fn::<_, 4, _>(|quadrant| {
            let cell = std::array::from_fn::<_, 4, _>(|index| {
                if bits & (1 << (4 * quadrant + index)) == 0 {
                    engine.dead_leaf
                } else {
                    engine.live_leaf
                }
            });
            engine.join(cell[0], cell[1], cell[2], cell[3])
        });
        engine.join(children[0], children[1], children[2], children[3]);
    }
    let root = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
    );
    engine.record_retained_root(root);
    assert!(engine.node_count() > 1000);
    let mut dense = engine.new_mark_cursor();
    while !engine.mark_live_nodes_dense_slice(&mut dense, GC_SLICE_UNITS) {}
    let expected: Vec<_> = (0..engine.node_count())
        .map(|i| engine.node_columns.is_marked(i))
        .collect();
    let before = engine.stats.gc.gc_engine_slice_count;
    let actual = engine.mark_live_nodes();
    let root_slices = engine.stats.gc.gc_engine_slice_count - before;
    assert_eq!(actual, dense.live);
    assert_eq!(
        expected,
        (0..engine.node_count())
            .map(|i| engine.node_columns.is_marked(i))
            .collect::<Vec<_>>()
    );
    assert_eq!(root_slices, 1, "sparse walk should not scan the arena");
}

#[test]
fn pressure_releases_optional_storage_before_marking() {
    let mut engine = HashLifeEngine::default();
    let root = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
    );
    engine.record_retained_root(root);
    engine
        .result_caches
        .bounds
        .try_reserve(16_384)
        .or_invariant("cache fixture reserves space");
    let hard_limit = engine.allocated_bytes() as u128;
    let mark_batches = engine.stats.gc.gc_mark_batches;
    let epoch = engine.arena_epoch;
    engine.maybe_garbage_collect_with_budget("budget_pressure", hard_limit);
    assert_eq!(engine.stats.gc.gc_reason, "pressure_cache_release");
    assert_eq!(engine.stats.gc.gc_mark_batches, mark_batches);
    assert_eq!(engine.arena_epoch, epoch);
    assert_eq!(engine.retained_roots, [root]);
    assert_eq!(engine.result_caches.bounds.allocated_bytes(), 0);
}

#[test]
fn multi_segment_collection_matches_reachable_reference() {
    let mut engine = HashLifeEngine::default();
    let a = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
    );
    let b = engine.join(
        engine.dead_leaf,
        engine.live_leaf,
        engine.dead_leaf,
        engine.live_leaf,
    );
    let root = engine.join(a, b, b, a);
    engine.record_retained_root(root);
    for _ in 0..super::super::arena::NODE_SEGMENT_LEN * 2 {
        engine
            .node_columns
            .try_reserve_nodes_with_receipt(1)
            .0
            .or_invariant("test arena segment allocation failed");
        engine.push_node(
            0,
            PopulationStat::exact(0),
            NodeId::ZERO,
            NodeId::ZERO,
            NodeId::ZERO,
            NodeId::ZERO,
        );
    }

    let mut reachable = vec![false; engine.node_count()];
    let mut pending = vec![root, engine.dead_leaf, engine.live_leaf];
    pending.extend(engine.empty_by_level.iter().copied());
    while let Some(node) = pending.pop() {
        if std::mem::replace(&mut reachable[node.index()], true) {
            continue;
        }
        if engine.node_columns.level(node) != 0 {
            pending.extend(engine.node_columns.quadrants(node));
        }
    }
    let expected_live = reachable.iter().filter(|&&live| live).count();
    let bits = |engine: &HashLifeEngine, root: NodeId| {
        engine.node_columns.quadrants(root).map(|child| {
            engine
                .node_columns
                .quadrants(child)
                .map(|leaf| engine.node_columns.population(leaf))
        })
    };
    let expected_bits = bits(&engine, root);
    let segments_before = engine.node_columns.segment_count();
    engine.maybe_garbage_collect_with_budget("budget_pressure", 0);
    let root = engine.retained_roots[0];
    assert_eq!(engine.stats.gc.gc_reason, "compacted");
    assert_eq!(engine.node_count(), expected_live);
    assert_eq!(bits(&engine, root), expected_bits);
    assert!(engine.node_columns.segment_count() < segments_before);
    assert!(engine.stats.gc.gc_engine_slice_count > 1);
    assert!(engine.stats.gc.gc_engine_slice_max_units <= GC_SLICE_UNITS);
    assert!(engine.stats.gc.gc_cache_slice_count > 0);
    assert!(engine.stats.gc.gc_cache_slice_max_units <= GC_SLICE_UNITS);
    eprintln!(
        "gc elapsed_ns={} engine_slices={} max_engine_slice_units={} cache_slices={} max_cache_slice_units={} max_slice_elapsed_ns={}",
        engine.stats.gc.gc_elapsed_ns,
        engine.stats.gc.gc_engine_slice_count,
        engine.stats.gc.gc_engine_slice_max_units,
        engine.stats.gc.gc_cache_slice_count,
        engine.stats.gc.gc_cache_slice_max_units,
        engine.stats.gc.gc_slice_max_elapsed_ns,
    );
}

#[test]
fn cache_retention_contributes_slice_measurements() {
    let mut engine = HashLifeEngine::default();
    engine
        .result_caches
        .bounds
        .try_reserve(10_000)
        .or_invariant("cache fixture reserves");
    engine.result_caches.bounds.insert(
        engine.dead_leaf,
        super::super::RelativeBounds {
            min_x: 0,
            min_y: 0,
            max_x: 0,
            max_y: 0,
        },
    );
    engine.mark_live_nodes();
    let before = engine.stats.gc.gc_cache_slice_count;
    engine.filter_caches_to_live_nodes();
    assert!(engine.stats.gc.gc_cache_slice_count > before + 1);
    assert!(engine.stats.gc.gc_cache_slice_max_units <= GC_SLICE_UNITS);
    assert!(engine.result_caches.bounds.get(&engine.dead_leaf).is_some());
}
use crate::hashlife::future::promotion::WorkPhaseV1;

#[test]
fn pressure_repack_is_allocation_free_and_preserves_structural_uniqueness() {
    let mut engine = HashLifeEngine::default();
    let d = engine.dead_leaf;
    let l = engine.live_leaf;
    engine.join(d, l, d, l); // Unreachable structure below normal GC thresholds.
    let retained = engine.join(l, l, d, l);
    engine.record_retained_root(retained);
    let children = [CanonicalNodeRef::LIVE; 4];
    let shape = engine.canonical_parent_key(1, children);
    engine.intern_canonical_shape(shape); // Shape-only historical identity.
    engine.release_packed_transform_state();
    let bytes = engine.allocated_bytes();
    let epoch = engine.arena_epoch;
    engine.allocation_hard_limit = bytes as u128;

    engine.maybe_garbage_collect_with_budget("budget_pressure", bytes as u128);

    assert_eq!(
        engine.arena_epoch,
        epoch + 1,
        "small dead DAG was stranded by size thresholds"
    );
    assert!(
        engine.allocated_bytes() <= bytes,
        "repacking allocated new storage"
    );
    assert!(
        engine.transform_state.nodes.is_empty(),
        "GC eagerly recreated transform leaves"
    );
    assert_eq!(engine.take_allocation_failure(), None);
    assert_eq!(engine.node_count(), 3);
    assert_eq!(
        engine.canonical_caches.shapes.len(),
        3,
        "historical shapes survived epoch rebuild"
    );
    let root = engine.retained_roots[0];
    let children = engine.node_columns.quadrants(root);
    let identity = engine.node_columns.identity_ref(root);
    for _ in 0..8 {
        assert_eq!(
            engine.join(children[0], children[1], children[2], children[3]),
            root,
            "exact structure received a duplicate node after index rebuild"
        );
        let key = engine.canonical_parent_key(
            1,
            children.map(|child| engine.node_columns.identity_ref(child)),
        );
        assert_eq!(
            engine.intern_canonical_shape(key),
            identity,
            "exact structure received a duplicate canonical identity after rebuild"
        );
    }
    assert_eq!(engine.node_count(), 3);
    assert_eq!(engine.canonical_caches.shapes.len(), 3);
}

#[test]
fn root_publication_and_transient_cleanup_do_not_allocate() {
    let mut engine = HashLifeEngine::default();
    let capacity = engine.retained_roots.capacity();
    for root in [engine.live_leaf, engine.dead_leaf, engine.live_leaf] {
        engine.record_retained_root(root);
        assert_eq!(engine.retained_roots.as_slice(), &[root]);
        assert_eq!(
            engine.retained_roots.capacity(),
            capacity,
            "root replacement grew storage"
        );
    }
    engine.result_caches.bounds.insert(
        engine.live_leaf,
        super::super::RelativeBounds {
            min_x: 0,
            min_y: 0,
            max_x: 0,
            max_y: 0,
        },
    );
    engine.release_packed_transform_state();
    let bytes = engine.allocated_bytes();
    engine.clear_transient_state(false);
    assert_eq!(engine.result_caches.bounds.len(), 0);
    assert_eq!(
        engine.allocated_bytes(),
        bytes,
        "cleanup seeded transform storage"
    );
    assert!(engine.transform_state.nodes.is_empty());
}

#[test]
fn shell_and_bounds_entries_contribute_to_gc_pressure() {
    let mut engine = HashLifeEngine::default();
    let baseline = engine.transient_cache_pressure_entries();
    let shell_key = super::super::ShellKey {
        node: engine.dead_leaf,
        target_level: 1,
    };
    engine
        .result_caches
        .shells
        .insert(shell_key, engine.dead_leaf);
    engine.result_caches.bounds.insert(
        engine.live_leaf,
        super::super::RelativeBounds {
            min_x: 0,
            min_y: 0,
            max_x: 0,
            max_y: 0,
        },
    );

    assert_eq!(
        engine.transient_cache_pressure_entries(),
        baseline + 2,
        "shell and bounds allocations must both increase GC pressure accounting"
    );
}

#[test]
fn garbage_collection_skips_non_safepoint_scheduler_state() {
    let mut engine = HashLifeEngine::default();
    let node_count = engine.node_count();
    engine.scheduler_active = true;

    engine.maybe_garbage_collect_with_budget("active", u128::MAX);

    assert_eq!(engine.node_count(), node_count);
    assert_eq!(engine.stats.gc.gc_runs, 0);
    assert_eq!(engine.stats.gc.gc_skips, 1);
    assert_eq!(engine.stats.gc.gc_reason, "scheduler_active");
}

#[test]
fn garbage_collection_skips_active_allocation_transaction() {
    let mut engine = HashLifeEngine::default();
    let node_count = engine.node_count();
    engine.begin_allocation_transaction(u128::MAX);

    engine.maybe_garbage_collect_with_budget("active", u128::MAX);

    assert_eq!(engine.node_count(), node_count);
    assert_eq!(engine.stats.gc.gc_runs, 0);
    assert_eq!(engine.stats.gc.gc_skips, 1);
    assert_eq!(engine.stats.gc.gc_reason, "transaction_active");
    assert!(engine.take_allocation_failure().is_none());
}

#[test]
fn repack_does_not_start_without_mandatory_index_capacity() {
    let mut engine = HashLifeEngine::default();
    for _ in 0..super::super::arena::NODE_SEGMENT_LEN {
        engine
            .node_columns
            .try_reserve_nodes_with_receipt(1)
            .0
            .or_invariant("test arena segment allocation failed");
        engine.push_node(
            0,
            PopulationStat::exact(0),
            NodeId::ZERO,
            NodeId::ZERO,
            NodeId::ZERO,
            NodeId::ZERO,
        );
    }
    engine.record_retained_root(engine.dead_leaf);
    engine.canonical_caches.shape_intern.release_storage();
    let nodes_before = engine.node_count();
    let epoch_before = engine.arena_epoch;

    engine.maybe_garbage_collect_with_budget("root_changed", u128::MAX);

    assert_eq!(engine.node_count(), nodes_before);
    assert_eq!(engine.arena_epoch, epoch_before);
    assert_eq!(engine.stats.gc.nodes_after_compact, nodes_before);
}

#[test]
fn quiescent_repack_reuses_arena_capacity_without_second_arena() {
    let mut engine = HashLifeEngine::default();
    for _ in 0..super::super::arena::NODE_SEGMENT_LEN * 4 {
        engine
            .node_columns
            .try_reserve_nodes_with_receipt(1)
            .0
            .or_invariant("test arena segment allocation failed");
        engine.push_node(
            0,
            PopulationStat::exact(0),
            NodeId::ZERO,
            NodeId::ZERO,
            NodeId::ZERO,
            NodeId::ZERO,
        );
    }
    let capacity_before = engine.node_columns.capacity();
    let segments_before = engine.node_columns.segment_count();
    let bytes_before = engine.allocated_bytes();
    let epoch_before = engine.arena_epoch;
    let work_before = engine.future_state.admission.work_snapshot();

    let live = engine.mark_live_nodes();
    engine.compact_marked_nodes();
    let work_after = engine.future_state.admission.work_snapshot();

    assert_eq!(
        live, 2,
        "only canonical dead/live leaves should remain reachable"
    );
    assert_eq!(engine.node_count(), 2);
    assert!(segments_before >= 4, "fixture did not span enough segments");
    assert_eq!(
        engine.node_columns.segment_count(),
        1,
        "dead tail segments were not physically released"
    );
    assert!(
        engine.node_columns.capacity() <= capacity_before,
        "quiescent compaction must not grow segmented arena capacity"
    );
    assert!(
        engine.allocated_bytes() <= bytes_before,
        "in-place repacking unexpectedly grew retained storage: before={bytes_before} after={}",
        engine.allocated_bytes()
    );
    assert_eq!(engine.arena_epoch, epoch_before + 1);
    assert!(matches!(
        (
            work_before.phase(WorkPhaseV1::Reclamation).scalar_equivalent_total(),
            work_after.phase(WorkPhaseV1::Reclamation).scalar_equivalent_total(),
        ),
        (Ok(before), Ok(after)) if after > before
    ));
    assert_eq!(
        work_after.phase(WorkPhaseV1::Reclamation).allocation,
        work_before.phase(WorkPhaseV1::Reclamation).allocation,
        "in-place repack must not report allocator attempts"
    );
    let resumed = engine.join(
        engine.dead_leaf,
        engine.live_leaf,
        engine.live_leaf,
        engine.dead_leaf,
    );
    assert!(
        engine.live_leaf.precedes(resumed),
        "mandatory interning did not resume from reclaimed segment capacity"
    );
    for parent in 0..engine.node_count() {
        let parent = NodeId::try_from(parent).or_invariant("test node id");
        if engine.node_columns.level(parent) != 0 {
            assert!(
                engine
                    .node_columns
                    .quadrants(parent)
                    .into_iter()
                    .all(|child| child.precedes(parent)),
                "repacked parent {parent:?} violates child-before-parent topology"
            );
        }
    }
}

#[test]
fn active_mark_and_filter_preserve_all_owned_capacities() {
    let mut engine = HashLifeEngine::default();
    engine.record_retained_root(engine.dead_leaf);
    let bytes_before = engine.allocated_bytes();

    engine.mark_live_nodes();
    engine.filter_caches_to_live_nodes();
    engine.reset_packed_transform_state();

    assert_eq!(
        engine.allocated_bytes(),
        bytes_before,
        "active mark/filter changed owned capacity"
    );
}

#[test]
fn mandatory_node_growth_is_rejected_before_publication_at_hard_limit() {
    let mut engine = HashLifeEngine::default();
    while engine.node_count() < engine.node_columns.capacity() {
        let id = NodeId::try_from(engine.node_count()).or_invariant("test node id");
        engine.push_node(0, PopulationStat::exact(0), id, id, id, id);
    }
    let nodes_before = engine.node_count();
    engine.begin_allocation_transaction(super::super::memory::wide_allocated_bytes(
        engine.allocated_bytes(),
    ));

    let result = engine.join(
        engine.dead_leaf,
        engine.live_leaf,
        engine.live_leaf,
        engine.dead_leaf,
    );

    assert_eq!(
        result, engine.dead_leaf,
        "failed join must remain unpublished"
    );
    assert_eq!(engine.node_count(), nodes_before);
    assert!(
        engine.take_allocation_failure().is_some(),
        "mandatory growth rejection was not propagated to the transaction"
    );
}

#[test]
fn scheduler_workspace_is_rejected_before_allocation_at_hard_limit() {
    let mut engine = HashLifeEngine::default();
    let quadrant = engine.join(
        engine.live_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
        engine.dead_leaf,
    );
    let root = engine.join(quadrant, quadrant, quadrant, quadrant);
    let retained = super::super::memory::wide_allocated_bytes(engine.allocated_bytes());
    engine.begin_allocation_transaction(retained);

    let result = engine.advance_pow2(root, 0);

    assert_eq!(result, engine.dead_leaf);
    assert_eq!(
        super::super::memory::wide_allocated_bytes(engine.allocated_bytes()),
        retained,
        "scheduler failure allocated outside the preflighted transaction"
    );
    assert!(
        engine.take_allocation_failure().is_some(),
        "scheduler workspace growth bypassed the active hard limit"
    );
    assert!(!engine.scheduler_active);
}

#[test]
fn hard_pressure_releases_transform_backing_storage_and_reinitializes_lazily() {
    let mut engine = HashLifeEngine::default();
    engine.transform_state.nodes.reserve(16_384);
    engine.transform_state.materialized.reserve(16_384);
    engine.transform_state.packed_roots.reserve(16_384);
    let bytes_before = engine.allocated_bytes();

    engine.release_optional_cache_storage();

    let bytes_after = engine.allocated_bytes();
    assert!(
        bytes_after < bytes_before,
        "hard-pressure release retained transform capacity: before={bytes_before} after={bytes_after}"
    );
    let leaf = super::super::PackedNodeKey::new(0, [super::super::NodeId::ZERO; 4]);
    assert_eq!(
        engine.transform_packed_node_key(leaf, crate::symmetry::D4Symmetry::Identity),
        super::super::PackedTransformId::ZERO,
        "released transform state did not reinitialize its canonical leaves"
    );
}

#[test]
fn shared_oriented_root_survives_compaction_with_exact_occurrences() {
    use crate::symmetry::D4Symmetry;

    for frame in D4Symmetry::ALL {
        let mut engine = HashLifeEngine::default();
        let tile = super::super::scheduler::packed_parent::tile_node(
            &mut engine,
            (1 << 9) | (1 << 10) | (1 << 18) | (1 << 34) | (1 << 45),
            8,
        );
        let oriented = engine.transform_node(tile, frame);
        let root = engine.join(tile, oriented, oriented, tile);
        engine.record_retained_root(root);
        let expected = occurrence_cells(&engine, root);
        for bits in 1..128 {
            let _ = super::super::scheduler::packed_parent::tile_node(&mut engine, bits, 8);
        }
        let epoch = engine.arena_epoch;
        let before_bytes = engine.allocated_bytes();
        engine.maybe_garbage_collect_with_budget("budget_pressure", 0);
        assert!(
            engine.arena_epoch > epoch,
            "fixture must repack frame {frame:?}"
        );
        let root = engine.retained_roots[0];
        assert_eq!(occurrence_cells(&engine, root), expected, "frame {frame:?}");
        let [northwest, northeast, southwest, southeast] = engine.node_columns.quadrants(root);
        assert_eq!(northwest, southeast);
        assert_eq!(northeast, southwest);
        assert!(engine.allocated_bytes() <= before_bytes);
        assert!(engine.stats.gc.gc_engine_slice_max_units <= GC_SLICE_UNITS);
        assert!(engine.stats.gc.gc_cache_slice_max_units <= GC_SLICE_UNITS);
    }
}

#[cfg(feature = "authoritative-d4")]
#[test]
fn shared_d4_orbits_preflight_rebuilds_framed_root_without_allocation() {
    use crate::hashlife::HashLifeSession;
    use crate::symmetry::D4Symmetry;

    let mut engine = HashLifeEngine::default();
    let mut nodes = Vec::new();
    for bit in 0..128 {
        let second = if bit < 64 {
            0
        } else {
            1_u64 << ((bit + 11) % 64)
        };
        let bits = 0x2184_1029_4a81_2084_u64 ^ (1_u64 << (bit % 64)) ^ second;
        let tile = super::super::scheduler::packed_parent::tile_node(&mut engine, bits, 8);
        for frame in D4Symmetry::ALL {
            nodes.push(engine.transform_node(tile, frame));
        }
    }
    while nodes.len() > 1 {
        nodes = nodes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|children| engine.join(children[0], children[1], children[2], children[3]))
            .collect();
    }
    let root = nodes[0];
    engine.record_retained_root(root);
    let expected_cells = occurrence_cells(&engine, root);
    let mut before_snapshot = Vec::new();
    engine
        .write_snapshot(root, 0, 0, 7, &mut before_snapshot)
        .or_invariant("framed snapshot before compaction");
    // Leave physical rows unreachable so pressure collection must repack.
    for bit in 0..128 {
        let _ = super::super::scheduler::packed_parent::tile_node(&mut engine, bit, 8);
    }
    let live = engine.mark_live_nodes();
    let orbit_count = engine.canonical_caches.shapes.len();
    assert!(
        orbit_count < live,
        "fixture must contain shared physical orbits"
    );
    assert!(engine.intern.can_rebuild_without_allocation(live));
    assert!(
        engine
            .canonical_caches
            .shape_intern
            .can_rebuild_without_allocation(orbit_count)
    );
    assert!(
        !engine
            .canonical_caches
            .shape_intern
            .can_rebuild_without_allocation(live),
        "fixture must reject the old physical-node preflight"
    );
    assert!(engine.can_repack_mandatory_indexes(live));
    let old_shape_epoch = engine.canonical_caches.shape_epoch;
    let old_arena_epoch = engine.arena_epoch;
    let bytes_before = engine.allocated_bytes();
    engine.allocation_hard_limit = bytes_before as u128;
    engine.maybe_garbage_collect_with_budget("budget_pressure", 0);
    assert!(engine.arena_epoch > old_arena_epoch);
    assert!(engine.canonical_caches.shape_epoch > old_shape_epoch);
    assert!(engine.allocated_bytes() <= bytes_before);
    assert_eq!(engine.take_allocation_failure(), None);
    let root = engine.retained_roots[0];
    assert_eq!(occurrence_cells(&engine, root), expected_cells);
    engine.begin_allocation_transaction(u128::MAX);
    let mut after_snapshot = Vec::new();
    engine
        .write_snapshot(root, 0, 0, 7, &mut after_snapshot)
        .or_invariant("framed snapshot after compaction");
    let mut before = HashLifeSession::new();
    before
        .load_snapshot_string(std::str::from_utf8(&before_snapshot).or_invariant("snapshot UTF-8"))
        .or_invariant("before snapshot loads");
    let mut after = HashLifeSession::new();
    after
        .load_snapshot_string(std::str::from_utf8(&after_snapshot).or_invariant("snapshot UTF-8"))
        .or_invariant("after snapshot loads");
    assert_eq!(before.generation(), 7);
    assert_eq!(after.generation(), 7);
    assert_eq!(
        before.sample_grid().or_invariant("before cells"),
        after.sample_grid().or_invariant("after cells")
    );
    assert!(engine.stats.gc.gc_engine_slice_max_units <= GC_SLICE_UNITS);
    assert!(engine.stats.gc.gc_cache_slice_max_units <= GC_SLICE_UNITS);
}
