use super::{CanonicalNodeRef, GC_SLICE_UNITS, HashLifeEngine, NodeId, RequiredExt};

#[test]
fn dead_tail_candidate_tracks_completed_marks_and_root_changes() {
    let mut engine = HashLifeEngine::default();
    let segment_len = crate::hashlife::arena::NODE_SEGMENT_LEN;
    engine
        .node_columns
        .try_reserve_nodes_with_receipt(segment_len + 1)
        .0
        .or_invariant("fixture reserves");
    for _ in 0..=segment_len {
        let id = NodeId::try_from(engine.node_count()).or_invariant("fixture id");
        engine.node_columns.push(
            0,
            crate::hashlife::PopulationStat::exact(0),
            [id; 4],
            CanonicalNodeRef::DEAD,
        );
    }
    let tail = NodeId::try_from(engine.node_count() - 1).or_invariant("tail id");
    let empty_tail = loop {
        if let Some(count) = engine.poll_incremental_dead_tail() {
            break count;
        }
    };
    assert_eq!(empty_tail, 1);
    engine.record_retained_root(tail);
    let retained_tail = loop {
        if let Some(count) = engine.poll_incremental_dead_tail() {
            break count;
        }
    };
    assert_eq!(retained_tail, 0);
}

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

#[test]
fn active_pressure_skips_only_a_provably_discarded_fresh_mark_slice() {
    fn fixture() -> HashLifeEngine {
        let mut engine = HashLifeEngine::default();
        let rows = (GC_SLICE_UNITS + 1) * 64;
        engine
            .node_columns
            .try_reserve_nodes_with_receipt(rows)
            .0
            .or_invariant("reserve mark words");
        assert!(engine.node_columns.capacity() / 64 > GC_SLICE_UNITS);
        engine
    }

    let optimized_slices = {
        let mut engine = fixture();
        let root = engine.live_leaf;
        let result = engine.maybe_collect_active_run(Some(root), 0, 0);
        assert_eq!(result, Some(root));
        assert!(engine.node_columns.is_marked(root.index()));
        assert_eq!(engine.stats.gc.gc_runs, 1);
        engine.stats.gc.gc_engine_slice_count
    };
    let mut control = fixture();
    let root = control.live_leaf;
    assert_eq!(control.poll_incremental_mark(), None);
    assert!(control.last_collection.pending_mark.is_some());
    let result = control.maybe_collect_active_run(Some(root), 0, 0);
    assert_eq!(result, Some(root));
    assert!(control.node_columns.is_marked(root.index()));
    assert_eq!(control.stats.gc.gc_runs, 1);
    assert_eq!(control.stats.gc.gc_engine_slice_count, optimized_slices + 2);
    drop(control);

    // A leaf alone cannot reveal reuse of stale reachability after the root
    // changes. Give the old root a different population, then publish a DAG
    // with repeated children and compare every occurrence after collection.
    fn replacement(poll_first: bool) -> (usize, usize, Vec<(usize, usize)>) {
        let mut engine = fixture();
        let live = engine.live_leaf;
        let dead = engine.dead_leaf;
        let previous = engine.join(live, live, live, dead);
        let tile = engine.join(live, dead, dead, live);
        let other = engine.join(dead, live, dead, dead);
        let next = engine.join(tile, other, other, tile);
        engine.record_retained_root(previous);
        let expected = super::occurrence_cells(&engine, next);
        assert_eq!(expected.len(), 6);
        if poll_first {
            assert_eq!(engine.poll_incremental_mark(), None);
        }
        let retained = engine
            .maybe_collect_active_run(Some(next), 0, 0)
            .or_invariant("replacement root survives pressure collection");
        assert_eq!(engine.retained_roots.as_slice(), &[retained]);
        let cells = super::occurrence_cells(&engine, retained);
        assert_eq!(cells, expected);
        let [nw, ne, sw, se] = engine.node_columns.quadrants(retained);
        assert_eq!(nw, se);
        assert_eq!(ne, sw);
        assert_ne!(nw, ne);
        assert_eq!(engine.stats.gc.gc_runs, 1);
        assert!(engine.stats.gc.nodes_after_mark < engine.stats.gc.nodes_before_mark);
        (engine.stats.gc.nodes_after_mark, engine.node_count(), cells)
    }
    assert_eq!(replacement(false), replacement(true));
}

#[test]
fn active_collection_keeps_incremental_and_nonsafepoint_behavior() {
    let mut quiet = HashLifeEngine::default();
    let quiet_root = quiet.live_leaf;
    assert_eq!(
        quiet.maybe_collect_active_run(Some(quiet_root), u128::MAX, u128::MAX),
        Some(quiet_root)
    );
    assert!(quiet.last_collection.pending_mark.is_some());
    assert_eq!(quiet.stats.gc.gc_runs, 0);
    assert_eq!(quiet.stats.gc.gc_engine_slice_count, 1);

    let mut engine = HashLifeEngine::default();
    let root = engine.live_leaf;
    engine.record_retained_root(root);
    assert!(engine.poll_incremental_mark().is_some());
    let batches = engine.stats.gc.gc_mark_batches;
    assert_eq!(
        engine.maybe_collect_active_run(Some(root), 0, 0),
        Some(root)
    );
    assert_eq!(
        engine.stats.gc.gc_mark_batches, batches,
        "completed mark is reused"
    );

    assert!(engine.poll_incremental_mark().is_some());
    assert!(engine.last_collection.pending_mark.is_some());
    engine.scheduler_active = true;
    engine.last_collection.needs_repack = true;
    assert_eq!(
        engine.maybe_collect_active_run(Some(root), 0, 0),
        Some(root)
    );
    assert!(engine.last_collection.pending_mark.is_none());
    assert_eq!(engine.stats.gc.gc_reason, "scheduler_active");
}

#[test]
fn active_pressure_retains_incremental_progress_when_cache_release_can_finish() {
    let mut engine = HashLifeEngine::default();
    engine
        .node_columns
        .try_reserve_nodes_with_receipt((GC_SLICE_UNITS + 1) * 64)
        .0
        .or_invariant("reserve mark words");
    engine
        .result_caches
        .bounds
        .try_reserve(1_048_576)
        .or_invariant("reserve optional cache");
    let hard_limit = engine.allocated_bytes() as u128;
    let root = engine.live_leaf;
    assert_eq!(
        engine.maybe_collect_active_run(Some(root), 0, hard_limit),
        Some(root)
    );
    assert_eq!(engine.stats.gc.gc_reason, "pressure_cache_release");
    assert!(engine.last_collection.pending_mark.is_some());
    assert_eq!(engine.stats.gc.gc_engine_slice_count, 1);
}

#[test]
fn active_pressure_mandatory_lower_bound_survives_optional_release() {
    let mut engine = HashLifeEngine::default();
    engine
        .result_caches
        .bounds
        .try_reserve(1024)
        .or_invariant("reserve optional cache");
    let mandatory = (engine.intern.allocated_bytes() as u128)
        .saturating_add(engine.canonical_shape_rows_allocated_bytes() as u128)
        .saturating_add(engine.canonical_caches.shape_intern.allocated_bytes() as u128);
    engine.release_optional_cache_storage();
    let remaining_mandatory = (engine.intern.allocated_bytes() as u128)
        .saturating_add(engine.canonical_shape_rows_allocated_bytes() as u128)
        .saturating_add(engine.canonical_caches.shape_intern.allocated_bytes() as u128);
    assert_eq!(remaining_mandatory, mandatory);
    assert!((engine.allocated_bytes() as u128) >= mandatory);
}

#[test]
fn fresh_mark_with_more_bitmap_words_than_budget_cannot_finish_first_slice() {
    let mut engine = HashLifeEngine::default();
    engine
        .node_columns
        .try_reserve_nodes_with_receipt((GC_SLICE_UNITS + 1) * 64)
        .0
        .or_invariant("reserve mark words");
    assert!(engine.node_columns.capacity() / 64 > GC_SLICE_UNITS);
    assert!(engine.last_collection.pending_mark.is_none());
    assert_eq!(engine.poll_incremental_mark(), None);
    let pending = engine
        .last_collection
        .pending_mark
        .as_ref()
        .or_invariant("fresh mark");
    assert!(!pending.complete);
    assert_eq!(pending.cursor.clear_word, GC_SLICE_UNITS);
}
