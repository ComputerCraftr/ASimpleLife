//! Regression for the compact D4 result fast path across cancellation and reuse.
use super::HashLifeEngine;
use crate::hashlife::EngineAllocationFailure;
use crate::symmetry::D4Symmetry as Symmetry;
use std::sync::{Arc, atomic::AtomicBool};

#[test]
fn compact_result_hit_survives_cancellation_and_cannot_reuse_stale_node() {
    let mut engine = HashLifeEngine::default();
    let d = engine.dead_leaf;
    let l = engine.live_leaf;
    // This single-corner node is fixed by diagonal reflection, but not by a
    // quarter turn. A later all-live node is fixed by both.
    let old = engine.join(l, d, d, d);
    let retained = engine.join(l, l, d, d);
    assert_ne!(old, retained);
    engine.record_retained_root(retained);
    let old_key = engine.node_columns.packed_key(old);
    assert_eq!(engine.materialize_packed_node_key(old_key), old);
    assert_eq!(
        engine.result_caches.materialized_packed.get(&old_key),
        Some(old)
    );
    let limit = engine.allocated_bytes() as u128 + 65_536;
    engine.begin_allocation_transaction(limit);
    let reads = engine.node_columns.quadrant_reads();
    let transforms = engine.stats.transform.packed_inverse_transform_hits;
    assert_eq!(
        engine.oriented_packed_result(old_key, Symmetry::Identity, Symmetry::MirrorXRotate270),
        old_key
    );
    assert_eq!(engine.node_columns.quadrant_reads(), reads);
    assert_eq!(
        engine.stats.transform.packed_inverse_transform_hits,
        transforms
    );

    let cancelled = Arc::new(AtomicBool::new(true));
    engine.advance_cancellation = Some([cancelled.clone(), cancelled]);
    assert!(engine.poll_advance_cancellation());
    assert!(matches!(
        engine.take_allocation_failure(),
        Some(EngineAllocationFailure::Cancelled)
    ));
    engine.advance_cancellation = None;
    assert!(engine.at_gc_safepoint());
    assert_eq!(engine.retained_roots.as_slice(), &[retained]);

    engine.mark_live_nodes();
    engine.filter_caches_to_live_nodes();
    assert_eq!(engine.result_caches.materialized_packed.get(&old_key), None);
    engine.publish_reusable_slots();
    let generation = engine.node_columns.slot_generation(old) & 0x7fff_ffff;
    engine.begin_allocation_transaction(limit);
    let reused = engine.join(l, l, l, l);
    assert_eq!(reused, old, "fixture must reuse the exact old node ID");
    assert_eq!(engine.node_columns.slot_generation(reused), generation + 1);
    assert_eq!(engine.node_columns.quadrants(retained), [l, l, d, d]);
    // A stale key -> old ID mapping would now find the all-live stabilizer
    // and incorrectly return the unrotated single-corner result.
    let result = engine.oriented_packed_result(old_key, Symmetry::Identity, Symmetry::Rotate90);
    assert_ne!(result, old_key);
    assert_eq!(result.children.iter().filter(|&&node| node == l).count(), 1);
    assert_ne!(
        result.children[0], l,
        "quarter turn must move the live corner"
    );
    assert!(engine.allocated_bytes() as u128 <= limit);
    assert_eq!(engine.take_allocation_failure(), None);
}
