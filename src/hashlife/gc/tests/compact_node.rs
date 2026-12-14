use super::{GC_SLICE_UNITS, HashLifeEngine, InternCursor, PrimitiveWorkV1};

#[test]
fn compact_node_rebuild_yields_at_group_boundary_and_resumes() {
    let mut engine = HashLifeEngine::default();
    let mut clear_cursor = 0;
    let mut budget = GC_SLICE_UNITS;
    assert!(engine.intern.clear_slice(&mut clear_cursor, &mut budget));
    let mut cursor = InternCursor {
        next_node: 0,
        pending: None,
        pending_key: None,
        work: PrimitiveWorkV1::default(),
    };
    let minimum = crate::probe_table::INDIRECT_GROUP_UNITS;
    assert!(!engine.rebuild_intern_slice(&mut cursor, minimum));
    assert_eq!(cursor.next_node, 0);
    assert!(cursor.pending.is_none());
    assert!(!engine.rebuild_intern_slice(&mut cursor, minimum + 1));
    assert_eq!(cursor.next_node, 1);
    while !engine.rebuild_intern_slice(&mut cursor, GC_SLICE_UNITS) {}
    assert_eq!(
        engine.find_node(&HashLifeEngine::packed_leaf_key(false)),
        Some(engine.dead_leaf)
    );
    assert_eq!(
        engine.find_node(&HashLifeEngine::packed_leaf_key(true)),
        Some(engine.live_leaf)
    );
}
