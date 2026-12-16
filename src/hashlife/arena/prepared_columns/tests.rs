use super::{
    COMMIT_SEGMENT_LIMIT, NODE_SEGMENT_LEN, NodeAllocationReceipt, NodeColumns, PreparedNodeColumns,
};
use crate::RequiredExt;
use crate::hashlife::{CanonicalNodeRef, NodeId, PopulationStat};

fn leaf(columns: &mut NodeColumns) {
    columns.push(
        0,
        PopulationStat::exact(0),
        [NodeId::ZERO; 4],
        CanonicalNodeRef::DEAD,
    );
}

#[test]
fn private_directory_abort_stale_and_atomic_commit_preserve_old_nodes() {
    let mut columns = NodeColumns::default();
    columns
        .try_reserve_nodes_with_receipt(1)
        .0
        .or_invariant("initial reserve");
    leaf(&mut columns);
    let old_bytes = columns.allocated_bytes();
    let mut receipt = NodeAllocationReceipt::default();
    let mut cancelled = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("begin")
        .or_invariant("growth");
    let mut budget = NODE_SEGMENT_LEN;
    assert!(
        !cancelled
            .poll(&mut columns, &mut budget, &mut receipt)
            .or_invariant("poll")
    );
    assert!(budget <= NODE_SEGMENT_LEN);
    assert_eq!(columns.allocated_bytes(), old_bytes);
    drop(cancelled);
    assert_eq!(columns.len(), 1);
    assert_eq!(columns.allocated_bytes(), old_bytes);
    let mut stale = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("begin")
        .or_invariant("growth");
    leaf(&mut columns);
    assert!(
        stale
            .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
            .is_err()
    );
    drop(stale);
    assert_eq!(columns.len(), 2);
    assert_eq!(columns.allocated_bytes(), old_bytes);
    let mut prepared = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("begin")
        .or_invariant("growth");
    let mut polls = 0;
    loop {
        let mut budget = NODE_SEGMENT_LEN;
        polls += 1;
        let done = prepared
            .poll(&mut columns, &mut budget, &mut receipt)
            .or_invariant("poll");
        assert!(budget <= NODE_SEGMENT_LEN);
        if done {
            break;
        }
        assert_eq!(columns.allocated_bytes(), old_bytes);
        assert_eq!(columns.len(), 2);
    }
    assert!(polls > 1);
    assert_eq!(columns.allocated_bytes(), old_bytes);
    assert!(
        !prepared
            .commit(&mut columns, &mut 1)
            .or_invariant("short commit")
    );
    assert_eq!(columns.allocated_bytes(), old_bytes);
    assert!(
        prepared
            .commit(&mut columns, &mut { NODE_SEGMENT_LEN })
            .or_invariant("commit")
    );
    assert_eq!(columns.len(), 2);
    assert_eq!(columns.capacity(), 2 * NODE_SEGMENT_LEN);
    assert!(columns.allocated_bytes() > old_bytes);
    assert_eq!(columns.population(NodeId::ZERO), 0);
}

#[test]
fn exact_budget_falls_back_without_reserving_optional_header() {
    use crate::hashlife::HashLifeEngine;
    let mut engine = HashLifeEngine::default();
    engine.node_columns.segments.shrink_to_fit();
    let additional = NODE_SEGMENT_LEN;
    let rows = engine
        .canonical_caches
        .shapes
        .staged_growth_reservation_bytes(additional)
        .or_invariant("rows");
    let arena = engine
        .node_columns
        .staged_growth_reservation_bytes(additional)
        .or_invariant("arena");
    assert!(
        engine
            .node_columns
            .optional_directory_slack_bytes(additional)
            .or_invariant("slack")
            > 0
    );
    let shape = engine
        .canonical_caches
        .shape_intern
        .reservation_bytes(additional)
        .or_invariant("shape");
    let node = engine
        .intern
        .reservation_bytes(additional)
        .or_invariant("node");
    let old = engine.allocated_bytes();
    engine.allocation_hard_limit = old as u128 + rows + arena + shape + node;
    let batch = engine
        .begin_atomic_node_batch(additional, additional, additional)
        .or_invariant("exact cap")
        .or_invariant("supported");
    assert_eq!(
        engine.allocated_bytes() as u128 + engine.allocation_transient_reserved,
        engine.allocation_hard_limit
    );
    engine.abort_atomic_node_batch(batch);
    assert_eq!(engine.allocated_bytes(), old);
    assert_eq!(engine.allocation_transient_reserved, 0);
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn pooled_population_columns_are_claimed_only_at_publication_and_reused_after_abort() {
    let mut columns = NodeColumns::default();
    columns
        .try_reserve_nodes_with_receipt(1)
        .0
        .or_invariant("reserve");
    leaf(&mut columns);
    columns.loader_pool = {
        let mut pool = super::super::block_pool::BlockPool::default();
        pool.reserve(10000).or_invariant("reserve pool");
        while !pool.initialize(10000, &mut 4096) {}
        for _ in 0..10000 {
            pool.push(super::super::LoanTile {
                key_words: [7, 9],
                payload: 11,
            })
            .or_invariant("fill pool");
        }
        pool
    };
    let pointer = columns.loader_pool.as_ptr();
    let before_bytes = columns.allocated_bytes();
    let mut receipt = NodeAllocationReceipt::default();
    let mut cancelled = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("begin")
        .or_invariant("growth");
    assert_eq!(cancelled.pool_offset, Some(0));
    while !cancelled
        .poll_provision(&mut 1, &mut receipt)
        .or_invariant("provision")
    {}
    for _ in 0..3 {
        assert!(
            !cancelled
                .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
                .or_invariant("partial")
        );
    }
    drop(cancelled);
    assert_eq!(columns.pool_used_words, 0);
    assert_eq!(columns.loader_pool.as_ptr(), pointer);
    assert_eq!(columns.allocated_bytes(), before_bytes);
    let mut prepared = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("retry")
        .or_invariant("growth");
    assert_eq!(prepared.pool_offset, Some(0));
    let before = receipt.attempts;
    while !prepared
        .poll_provision(&mut 1, &mut receipt)
        .or_invariant("provision")
    {}
    assert_eq!(receipt.attempts - before, 0);
    while !prepared
        .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
        .or_invariant("build")
    {}
    assert_eq!(columns.pool_used_words, 0);
    assert!(
        prepared
            .commit(&mut columns, &mut { NODE_SEGMENT_LEN })
            .or_invariant("publish")
    );
    assert_eq!(
        columns.pool_used_words,
        (23 * NODE_SEGMENT_LEN / 4 + NODE_SEGMENT_LEN / 64)
    );
    assert_eq!(columns.pooled_segments, 1);
    assert_eq!(columns.release_unused_loader_pool(), 0);
    assert_eq!(columns.loader_pool.as_ptr(), pointer);
    for _ in 1..NODE_SEGMENT_LEN {
        leaf(&mut columns);
    }
    let exact = PopulationStat::from_limbs(3, 7, false);
    let children = [
        NodeId::try_from(13).or_invariant("id"),
        NodeId::try_from(17).or_invariant("id"),
        NodeId::try_from(42).or_invariant("id"),
        NodeId::try_from(99).or_invariant("id"),
    ];
    columns.push(1, exact, children, CanonicalNodeRef::LIVE);
    assert_eq!(
        columns.quadrants(NodeId::try_from(NODE_SEGMENT_LEN).or_invariant("pooled id")),
        children
    );
    assert_eq!(
        columns.population_stat(NodeId::try_from(NODE_SEGMENT_LEN).or_invariant("pooled id")),
        exact
    );
    let next = [
        NodeId::try_from(111).or_invariant("id"),
        NodeId::try_from(123).or_invariant("id"),
        NodeId::try_from(456).or_invariant("id"),
        NodeId::try_from(789).or_invariant("id"),
    ];
    columns.push(1, exact, next, CanonicalNodeRef::LIVE);
    assert_eq!(
        columns.quadrants(NodeId::try_from(NODE_SEGMENT_LEN + 1).or_invariant("id")),
        next
    );
    assert_eq!(
        columns.quadrants(NodeId::try_from(NODE_SEGMENT_LEN).or_invariant("id")),
        children
    );
    for row in 2..NODE_SEGMENT_LEN {
        let children = std::array::from_fn(|column| {
            NodeId::try_from((row * 17 + column * 101) % NODE_SEGMENT_LEN).or_invariant("child id")
        });
        let level = u32::try_from(row % 31 + 1).or_invariant("level");
        columns.push(level, exact, children, CanonicalNodeRef::LIVE);
    }
    for row in 2..NODE_SEGMENT_LEN {
        let expected = std::array::from_fn(|column| {
            NodeId::try_from((row * 17 + column * 101) % NODE_SEGMENT_LEN).or_invariant("child id")
        });
        let node = NodeId::try_from(NODE_SEGMENT_LEN + row).or_invariant("pooled id");
        assert_eq!(columns.quadrants(node), expected);
        assert_eq!(
            columns.level(node),
            u32::try_from(row % 31 + 1).or_invariant("level")
        );
    }
    #[cfg(feature = "authoritative-d4")]
    {
        let node = NodeId::try_from(NODE_SEGMENT_LEN + 2).or_invariant("id");
        let saturated = PopulationStat::from_limbs(u64::MAX, u64::MAX, true);
        let orbit = CanonicalNodeRef::from_raw(u32::MAX - 1);
        columns.write_node(node.index(), 2, saturated, children, orbit);
        for frame in crate::symmetry::D4Symmetry::ALL {
            let occurrence = orbit.with_frame(frame);
            columns.set_identity_ref(node, occurrence);
            assert_eq!(columns.identity_ref(node), occurrence);
            assert_eq!(columns.population_stat(node), saturated);
            let neighbor = NodeId::try_from(NODE_SEGMENT_LEN + 3).or_invariant("id");
            assert_eq!(columns.identity_ref(neighbor), CanonicalNodeRef::LIVE);
            assert_eq!(columns.population_stat(neighbor), exact);
        }
    }
    let marked_a = NodeId::try_from(NODE_SEGMENT_LEN + 2).or_invariant("id");
    let marked_b = NodeId::try_from(NODE_SEGMENT_LEN + 70).or_invariant("id");
    columns.mark(marked_a);
    columns.mark(marked_b);
    assert!(columns.is_marked(marked_a.index()));
    assert!(columns.is_marked(marked_b.index()));
    let mut mark_cursor = NODE_SEGMENT_LEN / 64;
    let mut mark_budget = 1;
    assert!(!columns.clear_marks_slice(&mut mark_cursor, &mut mark_budget));
    assert!(!columns.is_marked(marked_a.index()));
    assert!(columns.is_marked(marked_b.index()));
    let left = NodeId::try_from(NODE_SEGMENT_LEN + 2).or_invariant("id");
    let right = NodeId::try_from(NODE_SEGMENT_LEN + 3).or_invariant("id");
    assert_eq!(columns.remap(left), None);
    assert_eq!(columns.remap(right), None);
    columns.set_remap(left.index(), NodeId::try_from(31).or_invariant("id"));
    columns.set_remap(right.index(), NodeId::try_from(47).or_invariant("id"));
    assert_eq!(
        columns.remap(left),
        Some(NodeId::try_from(31).or_invariant("id"))
    );
    assert_eq!(
        columns.remap(right),
        Some(NodeId::try_from(47).or_invariant("id"))
    );
    let mut cursor = left.index();
    let mut budget = 1;
    assert!(!columns.clear_remap_slice(&mut cursor, &mut budget));
    assert_eq!(columns.remap(left), None);
    assert_eq!(
        columns.remap(right),
        Some(NodeId::try_from(47).or_invariant("id"))
    );
    columns.clear_node_remap(right);
    assert_eq!(columns.remap(right), None);
    assert_eq!(columns.slot_generation(left), 1);
    assert_eq!(columns.slot_generation(right), 1);
    columns.mark(left);
    let mut free_cursor = 0;
    let mut free_budget = 8 * NODE_SEGMENT_LEN;
    assert!(columns.publish_free_slots_slice(&mut free_cursor, &mut free_budget));
    assert!(!columns.is_free_slot(left));
    assert!(columns.is_free_slot(right));
    columns.commit_reusable_node(right, 1, exact, children, CanonicalNodeRef::LIVE);
    assert_eq!(columns.slot_generation(right), 2);
    assert!(!columns.is_free_slot(right));
    assert_eq!(columns.slot_generation(left), 1);
    columns.copy_node(NODE_SEGMENT_LEN + 3, NODE_SEGMENT_LEN + 2);
    assert_eq!(
        columns.quadrants(NodeId::try_from(NODE_SEGMENT_LEN + 2).or_invariant("id")),
        columns.quadrants(NodeId::try_from(NODE_SEGMENT_LEN + 3).or_invariant("id"))
    );
    columns.set_len_after_compaction(1);
    assert!(columns.release_tail_segments_slice(&mut 1));
    assert_eq!(columns.pooled_segments, 0);
    assert_eq!(columns.pool_used_words, 0);
    assert_eq!(columns.loader_pool.as_ptr(), pointer);
    let released = columns.loader_pool.reserved_bytes();
    assert_eq!(columns.release_unused_loader_pool(), released);
    assert_eq!(columns.loader_pool.capacity(), 0);
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn replacing_the_scratch_owner_invalidates_a_pending_claim() {
    let mut columns = NodeColumns::default();
    columns
        .try_reserve_nodes_with_receipt(1)
        .0
        .or_invariant("reserve");
    leaf(&mut columns);
    let tile = super::super::LoanTile {
        key_words: [7, 9],
        payload: 11,
    };
    columns.loader_pool = {
        let mut pool = super::super::block_pool::BlockPool::default();
        pool.reserve(10000).or_invariant("reserve pool");
        while !pool.initialize(10000, &mut 4096) {}
        for _ in 0..10000 {
            pool.push(tile).or_invariant("fill pool");
        }
        pool
    };
    let mut receipt = NodeAllocationReceipt::default();
    let mut pending = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("begin")
        .or_invariant("growth");
    assert_eq!(pending.pool_offset, Some(0));
    let original = std::mem::replace(&mut columns.loader_pool, {
        let mut pool = super::super::block_pool::BlockPool::default();
        pool.reserve(10000).or_invariant("reserve pool");
        while !pool.initialize(10000, &mut 4096) {}
        for _ in 0..10000 {
            pool.push(tile).or_invariant("fill pool");
        }
        pool
    });
    assert_ne!(original.as_ptr(), columns.loader_pool.as_ptr());
    assert!(!pending.can_publish(&columns));
    assert!(
        pending
            .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
            .is_err()
    );
    drop(pending);
    columns.loader_pool = original;
    assert_eq!(columns.pool_used_words, 0);
    assert_eq!(columns.population(NodeId::ZERO), 0);
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn staged_segment_and_bitmap_claims_are_disjoint() {
    let mut columns = NodeColumns::default();
    columns
        .try_reserve_nodes_with_receipt(1)
        .0
        .or_invariant("reserve");
    leaf(&mut columns);
    let tile = super::super::LoanTile {
        key_words: [7, 9],
        payload: 11,
    };
    let mut storage = {
        let mut pool = super::super::block_pool::BlockPool::default();
        pool.reserve(10000).or_invariant("reserve pool");
        while !pool.initialize(10000, &mut 4096) {}
        for _ in 0..10000 {
            pool.push(tile).or_invariant("fill pool");
        }
        pool
    };
    assert!(columns.install_unused_loader_pool(&mut storage));
    let mut receipt = NodeAllocationReceipt::default();
    let mut pending = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("begin")
        .or_invariant("growth");
    assert_eq!(pending.pool_offset, Some(0));
    let claim = columns.claim_shape_pool(1_000).or_invariant("bitmap claim");
    assert_eq!(columns.set_shape_pool_word(claim, 0, 123), Some(()));
    while !pending
        .poll_provision(&mut 1, &mut receipt)
        .or_invariant("provision")
    {}
    while !pending
        .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
        .or_invariant("build")
    {}
    assert!(
        pending
            .commit(&mut columns, &mut { NODE_SEGMENT_LEN })
            .or_invariant("commit")
    );
    assert_eq!(columns.shape_pool_word(claim, 0), Some(123));
    assert!(columns.release_shape_pool(claim));
}

#[cfg(feature = "pooled-loader-scratch")]
#[test]
fn returned_same_pool_does_not_revive_a_stale_claim() {
    let mut columns = NodeColumns::default();
    columns
        .try_reserve_nodes_with_receipt(1)
        .0
        .or_invariant("reserve");
    leaf(&mut columns);
    let tile = super::super::LoanTile {
        key_words: [7, 9],
        payload: 11,
    };
    let mut storage = {
        let mut pool = super::super::block_pool::BlockPool::default();
        pool.reserve(10000).or_invariant("reserve pool");
        while !pool.initialize(10000, &mut 4096) {}
        for _ in 0..10000 {
            pool.push(tile).or_invariant("fill pool");
        }
        pool
    };
    assert!(columns.install_unused_loader_pool(&mut storage));
    let mut receipt = NodeAllocationReceipt::default();
    let mut pending = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("begin")
        .or_invariant("growth");
    let pointer = columns.loader_pool.as_ptr();
    let mut returned = columns.take_unused_loader_pool();
    assert_eq!(returned.as_ptr(), pointer);
    assert!(columns.install_unused_loader_pool(&mut returned));
    assert_eq!(columns.loader_pool.as_ptr(), pointer);
    assert!(!pending.can_publish(&columns));
    assert!(
        pending
            .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
            .is_err()
    );
    columns.pool_epoch = u64::MAX;
    assert_eq!(columns.take_unused_loader_pool().capacity(), 0);
    assert_eq!(columns.release_unused_loader_pool(), 0);
    assert_eq!(columns.loader_pool.as_ptr(), pointer);
}

#[test]
fn directory_allocator_denial_retries_exact_capacity() {
    let mut receipt = NodeAllocationReceipt::default();
    let mut calls = 0;
    let directory = super::reserve_directory(3, 8, &mut receipt, |buffer, capacity| {
        calls += 1;
        if calls == 1 {
            Err(())
        } else {
            buffer.try_reserve_exact(capacity).map_err(|_| ())
        }
    })
    .or_invariant("exact fallback");
    assert_eq!(calls, 2);
    assert_eq!(directory.capacity(), 3);
    assert_eq!(receipt.attempts, 2);
    assert_eq!(
        receipt.current_extra_bytes,
        (3 * std::mem::size_of::<super::NodeSegment>()) as u128
    );
    let mut denied = NodeAllocationReceipt::default();
    let mut calls = 0;
    assert!(
        super::reserve_directory(3, 8, &mut denied, |_, _| {
            calls += 1;
            Err(())
        })
        .is_err()
    );
    assert_eq!(calls, 2);
    assert_eq!(denied.current_extra_bytes, 0);
}

#[test]
fn optional_header_uses_exact_fallback_and_aborts_cleanly() {
    let mut columns = NodeColumns::default();
    columns
        .try_reserve_nodes_with_receipt(1)
        .0
        .or_invariant("reserve");
    leaf(&mut columns);
    columns.segments.shrink_to_fit();
    let target = columns.segments.len() + 1;
    let old = columns.allocated_bytes();
    let mut receipt = NodeAllocationReceipt::default();
    let exact =
        PreparedNodeColumns::begin_with_slack(&columns, NODE_SEGMENT_LEN, &mut receipt, false)
            .or_invariant("exact")
            .or_invariant("growth");
    assert_eq!(exact.segments.capacity(), target);
    drop(exact);
    let slack =
        PreparedNodeColumns::begin_with_slack(&columns, NODE_SEGMENT_LEN, &mut receipt, true)
            .or_invariant("slack")
            .or_invariant("growth");
    assert_eq!(
        slack.segments.capacity(),
        super::directory_slack_capacity(target).or_invariant("capacity")
    );
    drop(slack);
    assert_eq!(columns.allocated_bytes(), old);
    assert_eq!(columns.len(), 1);
    assert_eq!(columns.population(NodeId::ZERO), 0);
}

#[test]
fn multi_segment_admission_charges_optional_directory_slack() {
    let columns = NodeColumns::default();
    let additional = 3 * NODE_SEGMENT_LEN;
    let extra = columns
        .optional_directory_slack_bytes(additional)
        .or_invariant("slack bytes");
    assert!(extra > 0);
    let mut receipt = NodeAllocationReceipt::default();
    let prepared = PreparedNodeColumns::begin_with_slack(&columns, additional, &mut receipt, true)
        .or_invariant("prepare")
        .or_invariant("growth");
    assert_eq!(
        prepared.segments.capacity(),
        super::directory_slack_capacity(3).or_invariant("capacity")
    );
    assert!(receipt.peak_extra_bytes >= extra);
    drop(prepared);
    assert_eq!(columns.len(), 0);
}

#[test]
fn spare_directory_appends_atomically_without_replacement() {
    let mut columns = NodeColumns::default();
    columns
        .try_reserve_nodes_with_receipt(1)
        .0
        .or_invariant("reserve");
    leaf(&mut columns);
    columns.segments.reserve_exact(1);
    assert!(columns.segments.capacity() >= 2);
    let directory = columns.segments.as_ptr();
    let bytes = columns.allocated_bytes();
    let mut receipt = NodeAllocationReceipt::default();
    let mut prepared = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("begin")
        .or_invariant("growth");
    assert_eq!(receipt.attempts, 0);
    assert!(!prepared.can_publish(&columns));
    while !prepared
        .poll_provision(&mut 1, &mut receipt)
        .or_invariant("provision")
    {}
    while !prepared
        .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
        .or_invariant("build")
    {}
    assert_eq!(columns.allocated_bytes(), bytes);
    assert!(prepared.can_publish(&columns));
    let attempts = receipt.attempts;
    assert!(!prepared.commit(&mut columns, &mut 1).or_invariant("short"));
    assert_eq!(columns.segments.as_ptr(), directory);
    assert!(
        prepared
            .commit(&mut columns, &mut { NODE_SEGMENT_LEN })
            .or_invariant("commit")
    );
    assert_eq!(receipt.attempts, attempts);
    assert_eq!(columns.segments.as_ptr(), directory);
    assert_eq!(columns.len(), 1);
    assert_eq!(columns.population(NodeId::ZERO), 0);
}

#[test]
fn one_segment_provision_reuses_inline_builder_and_commits() {
    let mut columns = NodeColumns::default();
    columns
        .try_reserve_nodes_with_receipt(1)
        .0
        .or_invariant("reserve");
    leaf(&mut columns);
    let mut receipt = NodeAllocationReceipt::default();
    let mut prepared = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("begin")
        .or_invariant("growth");
    assert_eq!(prepared.provision_pool_bytes(), Some(0));
    let before = receipt.attempts;
    assert!(
        !prepared
            .poll_provision(&mut 0, &mut receipt)
            .or_invariant("zero budget")
    );
    for _ in 0..32 {
        let mut budget = 1;
        if prepared
            .poll_provision(&mut budget, &mut receipt)
            .or_invariant("provision")
        {
            break;
        }
    }
    assert_eq!(
        receipt.attempts - before,
        13 - u128::from(cfg!(feature = "compact-arena-fingerprint"))
    );
    assert!(
        prepared
            .poll_provision(&mut 1, &mut receipt)
            .or_invariant("ready")
    );
    while !prepared
        .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
        .or_invariant("build")
    {}
    assert!(
        prepared
            .commit(&mut columns, &mut { NODE_SEGMENT_LEN })
            .or_invariant("commit")
    );
    assert_eq!(columns.len(), 1);
    assert_eq!(columns.population(NodeId::ZERO), 0);
}

#[test]
fn aborting_inline_provision_preserves_the_original_arena() {
    let mut columns = NodeColumns::default();
    columns
        .try_reserve_nodes_with_receipt(1)
        .0
        .or_invariant("reserve");
    leaf(&mut columns);
    let bytes = columns.allocated_bytes();
    let mut receipt = NodeAllocationReceipt::default();
    let mut prepared = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("begin")
        .or_invariant("growth");
    assert!(
        !prepared
            .poll_provision(&mut 1, &mut receipt)
            .or_invariant("builder")
    );
    assert!(
        !prepared
            .poll_provision(&mut 1, &mut receipt)
            .or_invariant("partial")
    );
    drop(prepared);
    assert_eq!(columns.allocated_bytes(), bytes);
    assert_eq!(columns.len(), 1);
    assert_eq!(columns.population(NodeId::ZERO), 0);
    let mut retry = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("retry")
        .or_invariant("growth");
    while !retry
        .poll_provision(&mut 1, &mut receipt)
        .or_invariant("retry provision")
    {}
    while !retry
        .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
        .or_invariant("retry build")
    {}
    assert!(
        retry
            .commit(&mut columns, &mut { NODE_SEGMENT_LEN })
            .or_invariant("retry commit")
    );
    assert_eq!(columns.len(), 1);
    assert_eq!(columns.population(NodeId::ZERO), 0);
}

#[test]
fn stale_ready_directory_is_never_published() {
    let mut columns = NodeColumns::default();
    columns
        .try_reserve_nodes_with_receipt(1)
        .0
        .or_invariant("initial reserve");
    leaf(&mut columns);
    let old_bytes = columns.allocated_bytes();
    let mut receipt = NodeAllocationReceipt::default();
    let mut preparation = PreparedNodeColumns::begin(&columns, NODE_SEGMENT_LEN, &mut receipt)
        .or_invariant("begin")
        .or_invariant("growth");
    loop {
        if preparation
            .poll(&mut columns, &mut { NODE_SEGMENT_LEN }, &mut receipt)
            .or_invariant("poll")
        {
            break;
        }
    }
    leaf(&mut columns);
    assert!(
        preparation
            .commit(&mut columns, &mut { NODE_SEGMENT_LEN })
            .is_err()
    );
    assert_eq!(columns.len(), 2);
    assert_eq!(columns.allocated_bytes(), old_bytes);
    assert_eq!(columns.population(NodeId::ZERO), 0);
}

#[test]
fn oversized_staging_refuses_before_mutating_the_arena() {
    let columns = NodeColumns::default();
    let mut receipt = NodeAllocationReceipt::default();
    let additional = (COMMIT_SEGMENT_LIMIT + 1) * NODE_SEGMENT_LEN;
    assert!(PreparedNodeColumns::begin(&columns, additional, &mut receipt).is_err());
    assert_eq!(columns.allocated_bytes(), 0);
    assert_eq!(receipt.attempts, 0);
}
