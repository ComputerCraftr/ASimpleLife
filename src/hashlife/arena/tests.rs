#[cfg(any(feature = "authoritative-d4", feature = "resumable-gc"))]
use super::NodeId;
#[cfg(feature = "resumable-gc")]
use super::NodeSegment;
use super::{
    CanonicalNodeRef, NODE_SEGMENT_LEN, NodeAllocationReceipt, NodeColumns, PopulationStat,
    RequiredExt, node_id, size_of, zeroed_boxed_len,
};

#[test]
fn partial_segment_receipt_survives_a_later_allocation_failure() {
    let mut receipt = NodeAllocationReceipt::default();
    let first =
        zeroed_boxed_len(16, 0_u64, &mut receipt).or_invariant("first test column should allocate");
    let second =
        zeroed_boxed_len(8, 0_u32, &mut receipt).or_invariant("second test column should allocate");
    let expected = (first.len() * size_of::<u64>() + second.len() * size_of::<u32>()) as u128;
    assert_eq!(receipt.current_extra_bytes, expected);
    assert!(zeroed_boxed_len(usize::MAX, 0_u64, &mut receipt).is_err());
    drop((first, second));
    assert!(receipt.peak_extra_bytes >= expected);
}

fn push_leaf(columns: &mut NodeColumns, alive: bool) {
    columns
        .try_reserve_nodes_with_receipt(1)
        .0
        .or_invariant("test segment allocation failed");
    let id = node_id(columns.len());
    columns.push(
        0,
        PopulationStat::exact(u128::from(alive)),
        [id; 4],
        if alive {
            CanonicalNodeRef::LIVE
        } else {
            CanonicalNodeRef::DEAD
        },
    );
}

#[cfg(feature = "resumable-gc")]
#[test]
fn slot_generations_are_initialized_and_counted_across_segments() {
    let mut columns = NodeColumns::default();
    for index in 0..=NODE_SEGMENT_LEN {
        push_leaf(&mut columns, index % 2 != 0);
    }
    assert_eq!(columns.slot_generation(node_id(0)), 1);
    assert_eq!(columns.slot_generation(node_id(NODE_SEGMENT_LEN)), 1);
    let generation_bytes = NODE_SEGMENT_LEN * size_of::<u32>();
    let segment_bytes_without_generations = NODE_SEGMENT_LEN
        * (size_of::<u8>() * 2
            + size_of::<u64>() * (3 - usize::from(cfg!(feature = "compact-arena-fingerprint")))
            + size_of::<NodeId>() * 5
            + size_of::<u32>())
        + NODE_SEGMENT_LEN / 64 * size_of::<u64>();
    assert_eq!(
        NodeSegment::allocated_bytes(),
        segment_bytes_without_generations + generation_bytes
    );
    assert_eq!(
        columns.allocated_bytes(),
        2 * NodeSegment::allocated_bytes() + columns.segments.capacity() * size_of::<NodeSegment>()
    );
}

#[cfg(feature = "resumable-gc")]
#[test]
fn free_slot_publication_without_row_budget_preserves_authority() {
    let mut columns = NodeColumns::default();
    let mut cursor = 0;
    let epoch = columns.free_epoch;
    let mut empty_budget = 0;
    assert!(columns.publish_free_slots_slice(&mut cursor, &mut empty_budget));
    assert_eq!(columns.free_epoch, epoch);
    for _ in 0..3 {
        push_leaf(&mut columns, false);
    }
    columns.mark(node_id(0));
    for initial in 0..4 {
        let mut budget = initial;
        assert!(!columns.publish_free_slots_slice(&mut cursor, &mut budget));
        assert_eq!(cursor, 0);
        assert_eq!(budget, initial);
        assert_eq!(columns.free_epoch, epoch);
        assert!(!columns.free_index_enabled);
        assert_eq!(columns.free_slots, 0);
    }
    let mut budget = 4;
    assert!(!columns.publish_free_slots_slice(&mut cursor, &mut budget));
    assert_eq!((cursor, budget), (1, 0));
    assert_eq!(columns.free_epoch, epoch + 1);
    assert_eq!(columns.slot_generation(node_id(0)), 1);
    let mut budget = 8;
    assert!(columns.publish_free_slots_slice(&mut cursor, &mut budget));
    assert_eq!((cursor, budget), (3, 0));
    assert_eq!(columns.free_epoch, epoch + 1);
    assert_eq!(columns.free_slots, 2);
    assert_eq!(columns.reusable_node_after(0).0, Some(node_id(1)));
    assert_eq!(columns.slot_generation(node_id(0)), 1);
}

#[cfg(feature = "resumable-gc")]
#[test]
fn free_slot_count_tracks_publication_and_claim() {
    let mut columns = NodeColumns::default();
    for _ in 0..4 {
        push_leaf(&mut columns, false);
    }
    assert_eq!(columns.reusable_node_after(0), (None, 0));
    columns.mark(node_id(0));
    columns.mark(node_id(2));
    let mut cursor = 0;
    while !columns.publish_free_slots_slice(&mut cursor, &mut 4) {}
    assert_eq!(columns.free_slots, 2);
    let children = [node_id(0); 4];
    let (reused, examined) = columns.reusable_node_after(0);
    assert_eq!(examined, 1);
    let reused = reused.or_invariant("filtered slot is available");
    columns.commit_reusable_node(
        reused,
        1,
        PopulationStat::exact(0),
        children,
        CanonicalNodeRef::DEAD,
    );
    assert_eq!(reused, node_id(1));
    assert_eq!(columns.free_slots, 1);
    assert_eq!(columns.slot_generation(reused), 2);
}

#[cfg(feature = "resumable-gc")]
#[test]
fn free_slot_index_finds_least_hole_beyond_the_old_scan_window() {
    let mut columns = NodeColumns::default();
    for index in 0..(NODE_SEGMENT_LEN * 3) {
        push_leaf(&mut columns, false);
        if index != 6000 && index != 5001 {
            columns.mark(node_id(index));
        }
    }
    let mut cursor = 0;
    while !columns.publish_free_slots_slice(&mut cursor, &mut 4096) {}
    assert_eq!(columns.reusable_node_after(5000), (Some(node_id(5001)), 1));
    let children = [node_id(0); 4];
    columns.commit_reusable_node(
        node_id(5001),
        1,
        PopulationStat::exact(0),
        children,
        CanonicalNodeRef::DEAD,
    );
    assert_eq!(columns.remap(node_id(5001)), None);
    assert_eq!(columns.reusable_node_after(5000), (Some(node_id(6000)), 1));
    assert_eq!(columns.reusable_node_after(6000), (None, 2));
    columns.commit_reusable_node(
        node_id(6000),
        1,
        PopulationStat::exact(0),
        children,
        CanonicalNodeRef::DEAD,
    );
    assert_eq!(columns.reusable_node_after(0), (None, 0));
}

#[test]
fn segmented_columns_preserve_rows_across_segment_boundaries() {
    let mut columns = NodeColumns::default();
    for index in 0..=NODE_SEGMENT_LEN {
        push_leaf(&mut columns, index % 2 != 0);
    }

    assert_eq!(columns.segment_count(), 2);
    assert_eq!(columns.population(node_id(NODE_SEGMENT_LEN - 1)), 1);
    assert_eq!(columns.population(node_id(NODE_SEGMENT_LEN)), 0);
}

#[cfg(feature = "authoritative-d4")]
#[test]
fn arena_frames_share_the_flag_column_and_survive_row_compaction() {
    use crate::symmetry::D4Symmetry;

    let mut columns = NodeColumns::default();
    let (reserved, receipt) = columns.try_reserve_nodes_with_receipt(NODE_SEGMENT_LEN + 1);
    reserved.or_invariant("test segments must allocate");
    let saved_bytes = columns.allocated_bytes();
    assert_eq!(receipt.bytes, saved_bytes as u128);
    for _ in 0..NODE_SEGMENT_LEN {
        push_leaf(&mut columns, false);
    }
    let saturated = PopulationStat::from_limbs(u64::MAX, u64::MAX, true);
    let orbit = CanonicalNodeRef::from_raw(u32::MAX - 1);
    let source = node_id(NODE_SEGMENT_LEN);
    columns.push(2, saturated, [NodeId::ZERO; 4], orbit);
    for frame in D4Symmetry::ALL {
        let occurrence = orbit.with_frame(frame);
        columns.set_identity_ref(source, occurrence);
        assert_eq!(columns.population_stat(source), saturated);
        assert_eq!(columns.identity_ref(source), occurrence);
        let unsaturated = node_id(NODE_SEGMENT_LEN - 1);
        columns.set_identity_ref(unsaturated, occurrence);
        assert_eq!(
            columns.population_stat(unsaturated),
            PopulationStat::exact(0)
        );
        assert_eq!(columns.identity_ref(unsaturated), occurrence);
        columns.copy_node(source.index(), 0);
        assert_eq!(columns.population_stat(NodeId::ZERO), saturated);
        assert_eq!(columns.identity_ref(NodeId::ZERO), occurrence);
    }
    assert_eq!(columns.allocated_bytes(), saved_bytes);
    columns.set_len_after_compaction(1);
    assert!(columns.release_tail_segments_slice(&mut 1));
    assert_eq!(
        columns.identity_ref(NodeId::ZERO),
        orbit.with_frame(D4Symmetry::MirrorXRotate270)
    );
    assert_eq!(columns.population_stat(NodeId::ZERO), saturated);
}

#[test]
fn truncation_drops_unreachable_tail_segment_storage() {
    let mut columns = NodeColumns::default();
    for index in 0..=NODE_SEGMENT_LEN {
        push_leaf(&mut columns, index % 2 != 0);
    }
    let bytes_before = columns.allocated_bytes();

    columns.set_len_after_compaction(2);
    let mut budget = usize::MAX;
    assert!(columns.release_tail_segments_slice(&mut budget));

    assert_eq!(columns.segment_count(), 1);
    assert!(columns.allocated_bytes() < bytes_before);
    push_leaf(&mut columns, true);
    assert_eq!(columns.population(node_id(2)), 1);
}

#[test]
fn reclamation_cursors_honor_small_budgets() {
    let mut columns = NodeColumns::default();
    for _ in 0..=NODE_SEGMENT_LEN {
        push_leaf(&mut columns, false);
    }
    columns.mark(node_id(0));
    columns.mark(node_id(NODE_SEGMENT_LEN));
    columns.set_remap(0, node_id(7));
    columns.set_remap(NODE_SEGMENT_LEN, node_id(8));

    let mut position = 0;
    let mut count = 0;
    loop {
        let before = position;
        let mut budget = 3;
        let done = columns.count_marks_slice(&mut position, &mut count, &mut budget);
        assert!(position - before <= 3);
        if done {
            break;
        }
    }
    assert_eq!(count, 2);

    position = 0;
    loop {
        let before = position;
        let mut budget = 3;
        let done = columns.clear_marks_slice(&mut position, &mut budget);
        assert!(position - before <= 3);
        if done {
            break;
        }
    }
    assert!(!columns.is_marked(0));
    assert!(!columns.is_marked(NODE_SEGMENT_LEN));

    position = 0;
    loop {
        let before = position;
        let mut budget = 3;
        let done = columns.clear_remap_slice(&mut position, &mut budget);
        assert!(position - before <= 3);
        if done {
            break;
        }
    }
    assert_eq!(columns.remap(node_id(0)), None);
    assert_eq!(columns.remap(node_id(NODE_SEGMENT_LEN)), None);

    columns.set_len_after_compaction(1);
    let mut budget = 0;
    assert!(!columns.release_tail_segments_slice(&mut budget));
    budget = 1;
    assert!(columns.release_tail_segments_slice(&mut budget));
    assert_eq!(columns.segment_count(), 1);
}

#[cfg(feature = "future-memory-audit")]
#[test]
fn child_read_audit_keeps_node_columns_sync() {
    fn requires_sync<T: Sync>() {}
    requires_sync::<NodeColumns>();
}

#[cfg(all(feature = "reserved-gc-step", feature = "future-memory-audit"))]
#[test]
fn staged_rows_reject_exhausted_or_stale_free_slots() {
    let mut columns = NodeColumns::default();
    for _ in 0..4 {
        push_leaf(&mut columns, false);
    }
    #[cfg(not(feature = "pooled-loader-scratch"))]
    {
        columns.segments[0].generations[1] = super::SLOT_FREE - 1;
    }
    #[cfg(feature = "pooled-loader-scratch")]
    columns.set_u32_word(1, true, super::SLOT_FREE - 1);
    columns.mark(node_id(0));
    columns.mark(node_id(3));
    let mut cursor = 0;
    while !columns.publish_free_slots_slice(&mut cursor, &mut 4096) {}
    assert!(!columns.staging_slot_available(0));
    assert!(!columns.staging_slot_available(1));
    assert!(columns.staging_slot_available(2));
    let generation = columns.slot_generation(node_id(2));
    assert!(!columns.stage_node_copy(0, 1));
    assert!(columns.stage_node_copy(0, 2));
    assert_eq!(columns.slot_generation(node_id(2)), generation);
    assert!(columns.staging_slot_available(2));
    assert_eq!(
        columns.population_stat(node_id(2)),
        columns.population_stat(node_id(0))
    );
    assert!(columns.staging_slot_available(4));
    columns.free_epoch += 1;
    assert!(!columns.staging_slot_available(2));
    assert!(columns.staging_slot_available(4));
}

#[test]
fn fingerprints_follow_exact_children_after_rewrite_and_copy() {
    let mut columns = NodeColumns::default();
    push_leaf(&mut columns, false);
    push_leaf(&mut columns, true);
    let children = [node_id(0), node_id(1), node_id(1), node_id(0)];
    columns.push(
        1,
        PopulationStat::exact(2),
        children,
        CanonicalNodeRef::DEAD,
    );
    let node = node_id(2);
    let expected = crate::hashing::hash_u64_words_with_level(1, children.map(u64::from));
    assert_eq!(columns.fingerprint(node), expected);
    let next = [node_id(1), node_id(0), node_id(0), node_id(1)];
    columns.set_quadrants(node, next);
    let updated = crate::hashing::hash_u64_words_with_level(1, next.map(u64::from));
    columns.set_fingerprint(node, updated);
    assert_eq!(columns.fingerprint(node), updated);
    columns.copy_node(2, 0);
    assert_eq!(columns.fingerprint(node_id(0)), updated);
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn unused_loader_pool_is_reclaimed_at_a_safe_point() {
    let mut engine = crate::hashlife::HashLifeEngine::default();
    engine.node_columns.loader_pool = {
        let mut pool = super::block_pool::BlockPool::default();
        pool.reserve(2000).or_invariant("reserve pool");
        while !pool.initialize(2000, &mut 4096) {}
        for _ in 0..2000 {
            pool.push(super::LoanTile {
                key_words: [1, 2],
                payload: 3,
            })
            .or_invariant("fill pool");
        }
        pool
    };
    let bytes = engine.allocated_bytes();
    assert!(engine.at_gc_safepoint());
    engine.release_optional_cache_storage();
    assert_eq!(engine.node_columns.loader_pool.capacity(), 0);
    assert!(engine.allocated_bytes() < bytes);
    assert_eq!(engine.node_columns.population(engine.dead_leaf), 0);
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn shape_pool_claim_is_disjoint_and_stale_claims_fail_closed() {
    let mut columns = NodeColumns::default();
    let tile = super::LoanTile {
        key_words: [7, 9],
        payload: 11,
    };
    let mut storage = {
        let mut pool = super::block_pool::BlockPool::default();
        pool.reserve(10000).or_invariant("reserve pool");
        while !pool.initialize(10000, &mut 4096) {}
        for _ in 0..10000 {
            pool.push(tile).or_invariant("fill pool");
        }
        pool
    };
    assert!(columns.install_unused_loader_pool(&mut storage));
    let limit = columns.pool_segment_limit_words().or_invariant("limit");
    let claim = columns.claim_shape_pool(3_000).or_invariant("claim");
    assert_eq!(claim.offset, limit);
    assert!(columns.claim_shape_pool(1).is_none());
    assert_eq!(columns.take_unused_loader_pool().capacity(), 0);
    assert_eq!(columns.set_shape_pool_word(claim, 0, 123), Some(()));
    assert_eq!(columns.shape_pool_word(claim, 0), Some(123));
    assert_eq!(columns.shape_pool_word(claim, 3_000), None);
    assert!(columns.release_shape_pool(claim));
    let replacement = columns.claim_shape_pool(3_000).or_invariant("replacement");
    assert_ne!(claim, replacement);
    assert!(!columns.release_shape_pool(claim));
    assert_eq!(columns.shape_pool_word(claim, 0), None);
    assert!(columns.release_shape_pool(replacement));
    columns.shape_pool_serial = u64::MAX;
    assert!(columns.claim_shape_pool(1).is_none());
    assert!(columns.release_unused_loader_pool() > 0);
}

#[cfg(all(feature = "resumable-gc", feature = "authoritative-d4"))]
#[test]
fn pooled_append_and_reuse_publish_children_and_frame_without_touching_neighbor() {
    use crate::symmetry::D4Symmetry;

    let mut columns = NodeColumns::default();
    for _ in 0..4 {
        push_leaf(&mut columns, false);
    }
    let children = [node_id(0), node_id(1), node_id(2), node_id(3)];
    let neighbor_identity = CanonicalNodeRef::from_raw(17).with_frame(D4Symmetry::Rotate90);
    let other_identity = CanonicalNodeRef::from_raw(23).with_frame(D4Symmetry::MirrorX);
    columns.push(1, PopulationStat::exact(0), children, neighbor_identity);
    columns.push(1, PopulationStat::exact(0), children, other_identity);
    let neighbor = node_id(4);
    let reused = node_id(5);
    assert_eq!(columns.quadrants(neighbor), children);
    assert_eq!(columns.identity_ref(neighbor), neighbor_identity);
    assert_eq!(columns.quadrants(reused), children);
    assert_eq!(columns.identity_ref(reused), other_identity);
    for index in 0..5 {
        columns.mark(node_id(index));
    }
    let mut cursor = 0;
    while !columns.publish_free_slots_slice(&mut cursor, &mut 64) {}
    assert_eq!(columns.reusable_node_after(0).0, Some(reused));
    let replacement = [node_id(3), node_id(2), node_id(1), node_id(0)];
    let identity = CanonicalNodeRef::from_raw(31).with_frame(D4Symmetry::MirrorXRotate270);
    columns.commit_reusable_node(reused, 1, PopulationStat::exact(0), replacement, identity);
    assert_eq!(columns.slot_generation(reused), 2);
    assert_eq!(columns.quadrants(reused), replacement);
    assert_eq!(columns.identity_ref(reused), identity);
    assert_eq!(columns.quadrants(neighbor), children);
    assert_eq!(columns.identity_ref(neighbor), neighbor_identity);
}
