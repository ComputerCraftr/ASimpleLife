use super::*;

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
