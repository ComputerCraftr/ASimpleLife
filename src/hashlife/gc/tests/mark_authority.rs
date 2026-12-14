use super::{CanonicalNodeRef, HashLifeEngine, NodeId, RequiredExt};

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
