use super::{
    DELETED, INDIRECT_GROUP_UNITS, ProbeKeyEqualityReceipt, ProbeReserveError, ShapeHandleTable,
};
#[cfg(feature = "reserved-gc-step")]
use super::{GROUP_WIDTH, PreparedLookup};
#[cfg(feature = "resumable-gc")]
use super::{ProbeRetainCursor, ProbeWorkReceipt};
use crate::RequiredExt;
use crate::probe_table::ProbePrimitiveReceipt;

#[cfg(feature = "reserved-gc-step")]
fn fixed_absent() -> ProbeKeyEqualityReceipt {
    ProbeKeyEqualityReceipt {
        equal: false,
        primitives: ProbePrimitiveReceipt::default(),
        complete: false,
    }
}

#[test]
fn handle_table_preserves_exact_collisions_and_transactional_rehash() {
    let mut table = ShapeHandleTable::new();
    #[cfg(feature = "compact-node-index")]
    assert_eq!(table.home_group_lookup(17, |_| true), Some(None));
    for id in 0..200_u32 {
        table
            .try_reserve_with(1, |_| Some(17))
            .or_invariant("reserve");
        table.insert_reserved(id, 17).or_invariant("insert");
    }
    for id in 0..200_u32 {
        assert_eq!(
            table.get_matching_fingerprint(17, |value| value == id),
            Some(id)
        );
    }
    #[cfg(feature = "compact-node-index")]
    {
        let mut hits = 0;
        for id in 0..200 {
            if let Some(result) = table.home_group_lookup(17, |raw| raw == id) {
                assert_eq!(result, Some(id));
                hits += 1;
            }
        }
        assert_eq!(hits, super::GROUP_WIDTH);
        assert_eq!(table.home_group_lookup(17, |_| false), None);
    }
    let before = table.len();
    let bytes = table.allocated_bytes();
    let reserve = table
        .reservation_bytes(table.capacity())
        .or_invariant("reservation");
    assert!(reserve > 0);
    let mut copied = 0;
    assert_eq!(
        table.try_reserve_with(table.capacity(), |_| {
            copied += 1;
            (copied < 37).then_some(17)
        }),
        Err(ProbeReserveError::Full)
    );
    assert_eq!(copied, 37);
    assert_eq!(table.len(), before);
    assert_eq!(table.allocated_bytes(), bytes);
    for id in 0..200_u32 {
        assert_eq!(
            table.get_matching_fingerprint(17, |value| value == id),
            Some(id)
        );
    }
    table
        .try_reserve_with(table.capacity(), |_| Some(17))
        .or_invariant("rehash");
    for id in 0..200_u32 {
        assert_eq!(
            table.get_matching_fingerprint(17, |value| value == id),
            Some(id)
        );
    }
    let mut cursor = table.begin_insert_slice(17, 777).or_invariant("lookup");
    cursor.set_read_only();
    loop {
        let mut budget = INDIRECT_GROUP_UNITS;
        if let Some(found) = table
            .insert_slice_matching(&mut cursor, &mut budget, |id| ProbeKeyEqualityReceipt {
                equal: id == 777,
                primitives: ProbePrimitiveReceipt::default(),
                complete: false,
            })
            .or_invariant("read-only probe")
        {
            assert_eq!(found, None);
            break;
        }
    }
    assert_eq!(table.len(), before);
    #[cfg(feature = "resumable-gc")]
    {
        let mut cursor = ProbeRetainCursor::default();
        loop {
            let mut budget = 128;
            if table.retain_for_gc_bounded(
                &mut cursor,
                &mut budget,
                &mut ProbeWorkReceipt::default(),
                |id| id % 2 == 0,
            ) {
                break;
            }
        }
        table
            .try_reserve_with(1, |_| Some(17))
            .or_invariant("reserve");
        table.insert_reserved(999, 17).or_invariant("deleted slot");
        assert_eq!(
            table.get_matching_fingerprint(17, |id| id == 999),
            Some(999)
        );
        assert_eq!(table.get_matching_fingerprint(17, |id| id == 199), None);
    }
}

#[cfg(feature = "compact-node-index")]
#[test]
fn immutable_lookup_yields_on_collision_and_finishes_full_wrap() {
    fn equality(equal: bool) -> ProbeKeyEqualityReceipt {
        ProbeKeyEqualityReceipt {
            equal,
            primitives: ProbePrimitiveReceipt::default(),
            complete: false,
        }
    }
    let mut table = ShapeHandleTable::try_with_slots(256).or_invariant("table");
    for id in 0..224_u32 {
        table.insert_reserved(id, 17).or_invariant("insert");
    }
    let before = (table.len(), table.allocated_bytes());
    let mut cursor = table.begin_insert_slice(17, 0).or_invariant("cursor");
    let mut short = INDIRECT_GROUP_UNITS - 1;
    assert_eq!(
        table.lookup_slice_matching(&mut cursor, &mut short, |_| equality(false)),
        None
    );
    assert_eq!(short, INDIRECT_GROUP_UNITS - 1);
    let mut slices = 0;
    let found = loop {
        let mut budget = INDIRECT_GROUP_UNITS;
        let result =
            table.lookup_slice_matching(&mut cursor, &mut budget, |id| equality(id == 223));
        assert!(budget <= INDIRECT_GROUP_UNITS);
        slices += 1;
        if let Some(found) = result {
            break found;
        }
    };
    assert_eq!(found, Some(223));
    assert!(slices > 1);
    assert_eq!((table.len(), table.allocated_bytes()), before);

    let mut bounded = table
        .begin_insert_slice(17, 0)
        .or_invariant("bounded cursor");
    let mut budget = 4096;
    assert_eq!(
        table.lookup_slice_matching(&mut bounded, &mut budget, |id| equality(id == 223)),
        None
    );
    assert_eq!(budget, 0);
    let mut budget = 4096;
    assert_eq!(
        table.lookup_slice_matching(&mut bounded, &mut budget, |id| equality(id == 223)),
        Some(Some(223))
    );
    assert!(budget <= 4096);

    let mut full = ShapeHandleTable::try_with_slots(32).or_invariant("full table");
    for id in 0..32_u32 {
        full.write(usize::try_from(id).or_invariant("id"), id, 17);
    }
    let mut miss = full.begin_insert_slice(17, 0).or_invariant("cursor");
    for group in 0..2 {
        let mut budget = INDIRECT_GROUP_UNITS;
        let result = full.lookup_slice_matching(&mut miss, &mut budget, |_| equality(false));
        assert_eq!(budget, 0);
        assert_eq!(result, if group == 0 { None } else { Some(None) });
    }
    assert_eq!(full.len(), 32);
}

#[cfg(feature = "reserved-gc-step")]
#[test]
fn prepared_scan_charges_matching_lanes_and_retains_short_progress() {
    let mut table = ShapeHandleTable::try_with_slots(32).or_invariant("table");
    for id in 0..16_u32 {
        table.insert_reserved(id, 17).or_invariant("insert");
    }
    let mut cursor = table.begin_insert_slice(17, 0).or_invariant("cursor");
    // Validation + control load + group bookkeeping + all 16 lane checks.
    let mut short = 32 + 32 + 64 + 16 * 32 - 1;
    let mut calls = 0;
    assert!(matches!(
        table.prepare_slot_slice(&mut cursor, &mut short, |_| {
            calls += 1;
            fixed_absent()
        }),
        Ok(None)
    ));
    assert_eq!(calls, 0);
    let mut budget = 4096;
    assert!(matches!(
        table.prepare_slot_slice(&mut cursor, &mut budget, |_| {
            calls += 1;
            fixed_absent()
        }),
        Ok(Some(PreparedLookup::Vacant(_)))
    ));
    assert_eq!(calls, 16);
    assert!(budget < 4096 - 16 * 32);
}

#[cfg(feature = "reserved-gc-step")]
#[test]
fn prepared_vacancy_is_atomic_and_rejects_stale_table() {
    let mut table = ShapeHandleTable::try_with_slots(256).or_invariant("table");
    for id in 0..200_u32 {
        table.insert_reserved(id, 17).or_invariant("insert");
    }
    let before = (table.len(), table.allocated_bytes());
    let mut cursor = table.begin_insert_slice(17, 0).or_invariant("cursor");
    let mut short = 31;
    assert!(matches!(
        table.prepare_slot_slice(&mut cursor, &mut short, |_| fixed_absent()),
        Ok(None)
    ));
    assert_eq!(short, 31);
    let slot = loop {
        let mut budget = 4096;
        let result = table
            .prepare_slot_slice(&mut cursor, &mut budget, |_| fixed_absent())
            .or_invariant("prepare");
        assert!(budget <= 4096);
        if let Some(PreparedLookup::Vacant(slot)) = result {
            break slot;
        }
    };
    assert_eq!((table.len(), table.allocated_bytes()), before);
    table.commit_prepared(slot, 999).or_invariant("publish");
    assert_eq!(
        table.get_matching_fingerprint(17, |id| id == 999),
        Some(999)
    );

    let mut stale = table.begin_insert_slice(17, 0).or_invariant("cursor");
    let slot = loop {
        let mut budget = 4096;
        if let Some(PreparedLookup::Vacant(slot)) = table
            .prepare_slot_slice(&mut stale, &mut budget, |_| fixed_absent())
            .or_invariant("prepare")
        {
            break slot;
        }
    };
    table
        .insert_reserved(1000, 17)
        .or_invariant("intervening insert");
    let len = table.len();
    assert_eq!(
        table.commit_prepared(slot, 1001),
        Err(ProbeReserveError::WorkLimitExceeded)
    );
    assert_eq!(table.len(), len);
    assert_eq!(table.get_matching_fingerprint(17, |id| id == 1001), None);
}

#[cfg(feature = "reserved-gc-step")]
#[test]
fn handle_revision_invalidates_on_clear_and_never_wraps() {
    let mut table = ShapeHandleTable::try_with_slots(32).or_invariant("table");
    table.insert_reserved(7, 17).or_invariant("insert");
    let before = table.revision().or_invariant("revision");
    let mut cursor = 0;
    let mut short = GROUP_WIDTH;
    assert!(!table.clear_slice(&mut cursor, &mut short));
    assert_eq!(cursor, 0);
    assert_eq!(table.revision(), Some(before));
    let mut budget = GROUP_WIDTH + 1;
    assert!(!table.clear_slice(&mut cursor, &mut budget));
    assert_eq!(budget, 0);
    assert_ne!(table.revision(), Some(before));
    let mut remainder = GROUP_WIDTH + 1;
    assert!(table.clear_slice(&mut cursor, &mut remainder));
    table.revision = u64::MAX - 1;
    table.insert_reserved(8, 19).or_invariant("insert");
    assert_eq!(table.revision(), None);
}

#[test]
fn full_wrap_terminates_and_reservation_cleans_tombstones() {
    fn full_controls() -> ShapeHandleTable {
        let mut table = ShapeHandleTable::try_with_slots(32).or_invariant("fixture");
        for index in 0..32 {
            table.write(index, u32::try_from(index).or_invariant("id"), 17);
        }
        for index in 0..5 {
            table.set_control(index, DELETED);
        }
        table.len -= 5;
        table.deleted += 5;
        table
    }
    let mut table = full_controls();
    assert_eq!(table.reservation_bytes(1), Ok(160));
    let mut visited = 0;
    assert_eq!(
        table.get_matching_fingerprint(17, |_| {
            visited += 1;
            false
        }),
        None
    );
    assert_eq!(visited, 27);
    table
        .insert_reserved(999, 17)
        .or_invariant("full-wrap tombstone");
    assert_eq!(
        table.get_matching_fingerprint(17, |id| id == 999),
        Some(999)
    );

    let mut cleaned = full_controls();
    cleaned
        .try_reserve_with(1, |_| Some(17))
        .or_invariant("same-size cleanup");
    assert_eq!(cleaned.deleted, 0);
    assert_eq!(cleaned.len(), 27);
    for id in 5..32_u32 {
        assert_eq!(
            cleaned.get_matching_fingerprint(17, |value| value == id),
            Some(id)
        );
    }
}

#[cfg(feature = "resumable-gc")]
#[test]
fn bounded_tombstone_cleanup_preserves_collisions_and_wrap() {
    let mut table = ShapeHandleTable::new();
    table
        .try_reserve_with(40, |_| Some(3))
        .or_invariant("reserve");
    for id in 0..40_u32 {
        table.insert_reserved(id, 3).or_invariant("insert");
    }
    let scan = |table: &mut ShapeHandleTable, remove_odd: bool| {
        let mut cursor = ProbeRetainCursor::default();
        loop {
            let mut budget = 32;
            let done = table.retain_for_gc_bounded(
                &mut cursor,
                &mut budget,
                &mut ProbeWorkReceipt::default(),
                |id| !remove_odd || id % 2 == 0,
            );
            for id in (0..40_u32).step_by(2) {
                assert_eq!(
                    table.get_matching_fingerprint(3, |value| value == id),
                    Some(id)
                );
            }
            if done {
                break;
            }
        }
    };
    scan(&mut table, true);
    let before = table.deleted;
    assert!(before > 0);
    assert!(
        before < 20,
        "the first pass clears partial-group tombstones"
    );
    scan(&mut table, false);
    assert_eq!(
        table.deleted, before,
        "full groups still require tombstones"
    );
    assert!(
        table.deleted > 0,
        "full collision groups must keep tombstones"
    );
    let capacity = table.allocated_bytes();
    for id in 100..108_u32 {
        table.insert_reserved(id, 3).or_invariant("reuse");
    }
    assert_eq!(table.allocated_bytes(), capacity);
    for id in (0..40_u32).step_by(2) {
        assert_eq!(
            table.get_matching_fingerprint(3, |value| value == id),
            Some(id)
        );
    }
    for id in 100..108_u32 {
        assert_eq!(
            table.get_matching_fingerprint(3, |value| value == id),
            Some(id)
        );
    }
}

#[cfg(feature = "resumable-gc")]
#[test]
fn bounded_tombstone_cleanup_can_restart_mid_group() {
    let mut table = ShapeHandleTable::new();
    table
        .try_reserve_with(12, |_| Some(3))
        .or_invariant("reserve");
    for id in 0..12_u32 {
        table.insert_reserved(id, 3).or_invariant("insert");
    }
    let mut cursor = ProbeRetainCursor::default();
    loop {
        let mut budget = 32;
        let done = table.retain_for_gc_bounded(
            &mut cursor,
            &mut budget,
            &mut ProbeWorkReceipt::default(),
            |id| id % 2 == 0,
        );
        assert!(!done, "must pause with cleanup pending");
        if cursor.shape_cleanup_mask != 0 {
            break;
        }
    }
    // Cancellation abandons this mask before the table can be mutated.
    let old_slot = cursor.active_group * super::GROUP_WIDTH
        + cursor.shape_cleanup_mask.trailing_zeros() as usize;
    table
        .insert_reserved(99, 3)
        .or_invariant("reuse after cancellation");
    assert!(
        super::is_full(table.control(old_slot)),
        "fixture must reuse a saved slot"
    );
    let mut retry = ProbeRetainCursor::default();
    loop {
        for id in (0..12_u32).step_by(2) {
            assert_eq!(
                table.get_matching_fingerprint(3, |value| value == id),
                Some(id)
            );
        }
        let mut budget = 32;
        if table.retain_for_gc_bounded(
            &mut retry,
            &mut budget,
            &mut ProbeWorkReceipt::default(),
            |id| id % 2 == 0 || id == 99,
        ) {
            break;
        }
    }
    assert_eq!(table.deleted, 0);
    assert_eq!(
        table.get_matching_fingerprint(3, |value| value == 99),
        Some(99)
    );
}

#[cfg(feature = "resumable-gc")]
#[test]
fn bounded_tombstone_cleanup_preserves_full_table_wrap() {
    let mut table = ShapeHandleTable::try_with_slots(64).or_invariant("table");
    for id in 0..64_u32 {
        table
            .insert_unique_no_grow(id, 3)
            .or_invariant("fill table");
    }
    for remove_odd in [true, false] {
        let mut cursor = ProbeRetainCursor::default();
        loop {
            let mut budget = 32;
            let done = table.retain_for_gc_bounded(
                &mut cursor,
                &mut budget,
                &mut ProbeWorkReceipt::default(),
                |id| !remove_odd || id % 2 == 0,
            );
            for id in (0..64_u32).step_by(2) {
                assert_eq!(
                    table.get_matching_fingerprint(3, |value| value == id),
                    Some(id)
                );
            }
            if done {
                break;
            }
        }
    }
    assert_eq!(table.deleted, 32, "no empty group can authorize cleanup");
    table.insert_unique_no_grow(99, 3).or_invariant("reuse");
    assert_eq!(
        table.get_matching_fingerprint(3, |value| value == 99),
        Some(99)
    );
}

#[cfg(all(feature = "reserved-gc-step", feature = "resumable-gc"))]
#[test]
fn retention_invalidates_prepared_vacancy_even_at_revision_saturation() -> Result<(), String> {
    for saturated in [false, true] {
        let mut table = ShapeHandleTable::try_with_slots(32).or_invariant("table");
        table.insert_reserved(7, 17).or_invariant("insert");
        table.insert_reserved(8, 17).or_invariant("insert");
        if saturated {
            table.revision = u64::MAX - 1;
        }
        let mut pending = table.begin_insert_slice(17, 99).or_invariant("cursor");
        let mut budget = 4096;
        let Some(PreparedLookup::Vacant(vacancy)) = table
            .prepare_slot_slice(&mut pending, &mut budget, |_| fixed_absent())
            .map_err(|error| format!("prepare failed: {error:?}"))?
        else {
            return Err("expected a prepared vacancy".into());
        };
        assert_eq!(table.control(vacancy.index), super::EMPTY);
        let mut cursor = ProbeRetainCursor::default();
        let mut finished = false;
        for _ in 0..128 {
            let mut work = 32;
            if table.retain_for_gc_bounded(
                &mut cursor,
                &mut work,
                &mut ProbeWorkReceipt::default(),
                |id| id == 8,
            ) {
                finished = true;
                break;
            }
        }
        assert!(finished);
        assert_eq!(table.control(vacancy.index), super::EMPTY);
        assert_eq!(table.get_matching_fingerprint(17, |id| id == 7), None);
        assert_eq!(table.get_matching_fingerprint(17, |id| id == 8), Some(8));
        assert!(!table.prepared_is_current(vacancy));
        if saturated {
            assert_eq!(table.revision(), None);
        }
        let before = (table.len(), table.allocated_bytes());
        assert_eq!(
            table.commit_prepared(vacancy, 99),
            Err(ProbeReserveError::WorkLimitExceeded)
        );
        assert_eq!((table.len(), table.allocated_bytes()), before);
        assert_eq!(table.get_matching_fingerprint(17, |id| id == 99), None);
    }
    Ok(())
}
