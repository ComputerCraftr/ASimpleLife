//! Independent cross-page active-result and epoch-clear controls.
use super::{
    ActiveKey, Answer, COMPACT_FIRST_ROWS, CanonicalJumpKey, DenseActive, PackedSymmetryKey,
    ProbeKey, ProbeMode, ProbeReserveError, SHARDS, ShapeHandleTable, StoredFingerprint,
    active_key, load_fingerprint, store_fingerprint,
};
use crate::RequiredExt;
use crate::hashlife::{CanonicalShapeId, CanonicalStructKey, NodeId, PackedNodeKey, Symmetry};

#[test]
fn first_answer_reservation_uses_compact_page() {
    let mut index = DenseActive::new(ProbeMode::Mutable);
    let (result, _) = index.try_reserve_for_metered(17, 1);
    result.or_invariant("first answer reservation");
    assert_eq!(index.rows.capacity(), COMPACT_FIRST_ROWS);
    assert!(index.rows.allocated_bytes() >= COMPACT_FIRST_ROWS * std::mem::size_of::<Answer>());
}

fn entry(seed: u32) -> CanonicalJumpKey {
    CanonicalJumpKey {
        structural: CanonicalStructKey::synthetic(2, [CanonicalShapeId::from_raw(seed); 4]),
        step_exp: 1,
        symmetry_admitted: false,
    }
}

fn value(seed: u32) -> PackedSymmetryKey {
    PackedSymmetryKey {
        packed: PackedNodeKey::new(1, [NodeId::try_from(seed as usize).or_invariant("node"); 4]),
        symmetry: Symmetry::Identity,
    }
}

#[test]
fn cross_page_clear_and_reuse_never_return_previous_epoch_answers() {
    let mut index = DenseActive::new(ProbeMode::Mutable);
    for seed in 0..4105_u32 {
        let key = entry(seed);
        // Deliberately collide several keys while spreading the rest over shards.
        let fingerprint = if seed < 3 { 17 } else { key.fingerprint() };
        let bound = index
            .reservation_bytes_for_insert_with_fingerprint(&key, fingerprint)
            .or_invariant("bounded reserve");
        if bound != 0 {
            let before = index.allocated_bytes_for(fingerprint);
            let (result, _) = index.try_reserve_for_metered(fingerprint, 1);
            result.or_invariant("active reserve");
            let after = index.allocated_bytes_for(fingerprint);
            assert!((after - before) as u128 <= bound);
        }
        assert_eq!(
            index.try_insert_with_fingerprint(key, fingerprint, value(seed)),
            Ok(None)
        );
    }
    for seed in [0, 1, 2, 4095, 4096, 4104] {
        let key = entry(seed);
        let fingerprint = if seed < 3 { 17 } else { key.fingerprint() };
        assert_eq!(
            index.get_with_fingerprint(&key, fingerprint),
            Some(value(seed))
        );
    }
    let old_key = entry(4096);
    let old_fingerprint = old_key.fingerprint();
    let bytes = index.allocated_bytes();
    let _ = index.clear_sliced();
    assert_eq!(index.len(), 0);
    assert_eq!(index.allocated_bytes(), bytes);
    assert_eq!(index.get_with_fingerprint(&old_key, old_fingerprint), None);
    let fresh_key = entry(5000);
    let fresh_hash = fresh_key.fingerprint();
    let (reserve, _) = index.try_reserve_for_metered(fresh_hash, 1);
    reserve.or_invariant("reusing retained storage");
    assert_eq!(
        index.try_insert_with_fingerprint(fresh_key, fresh_hash, value(5000)),
        Ok(None)
    );
    assert_eq!(index.get_with_fingerprint(&old_key, old_fingerprint), None);
    assert_eq!(
        index.get_with_fingerprint(&fresh_key, fresh_hash),
        Some(value(5000))
    );
    index.release_storage();
    assert!(index.allocated_bytes() < bytes);
}

#[test]
fn unreserved_insert_and_replacement_leave_no_partial_or_duplicate_entry() {
    let mut index = DenseActive::new(ProbeMode::Mutable);
    let key = entry(7);
    let fingerprint = 17;
    assert_eq!(
        index.try_insert_with_fingerprint(key, fingerprint, value(7)),
        Err(ProbeReserveError::Full)
    );
    assert_eq!(index.len(), 0);
    assert_eq!(index.get_with_fingerprint(&key, fingerprint), None);
    let (reserve, _) = index.try_reserve_for_metered(fingerprint, 1);
    reserve.or_invariant("active reserve");
    assert_eq!(
        index.try_insert_with_fingerprint(key, fingerprint, value(7)),
        Ok(None)
    );
    assert_eq!(
        index.try_insert_with_fingerprint(key, fingerprint, value(8)),
        Ok(Some(value(7)))
    );
    assert_eq!(index.len(), 1);
    assert_eq!(
        index.get_with_fingerprint(&key, fingerprint),
        Some(value(8))
    );
}

#[cfg(feature = "pressure-compact-answer")]
#[test]
fn compact_answer_keeps_full_fingerprint_and_smaller_layout() {
    type Original = (ActiveKey, u64, PackedSymmetryKey);
    assert!(size_of::<Answer>() < size_of::<Original>());
    for word in [0, u64::MAX, 0x1234_5678_9abc_def0, 0x0000_0001_0000_0011] {
        assert_eq!(load_fingerprint(store_fingerprint(word)), word);
    }
    let mut index = DenseActive::new(ProbeMode::Mutable);
    let a = entry(101);
    let b = entry(102);
    let first = (7_u64 << 58) | 17;
    let second = first | (1_u64 << 32);
    for (key, hash, result) in [(a, first, value(1)), (b, second, value(2))] {
        let (reserve, _) = index.try_reserve_for_metered(hash, 1);
        reserve.or_invariant("reserve");
        index
            .try_insert_with_fingerprint(key, hash, result)
            .or_invariant("insert");
    }
    assert_eq!(index.get_with_fingerprint(&a, first), Some(value(1)));
    assert_eq!(index.get_with_fingerprint(&b, second), Some(value(2)));
    assert_eq!(index.get_with_fingerprint(&a, second), None);
    assert_eq!(index.get_with_fingerprint(&b, first), None);
}

#[cfg(feature = "pressure-shape-trim")]
#[test]
fn pressure_trim_retains_live_answers_and_releases_only_drained_storage() {
    let mut index = DenseActive::new(ProbeMode::Mutable);
    let empty_bytes = index.allocated_bytes();
    let key = entry(23);
    let hash = key.fingerprint();
    for seed in [11, 12] {
        let (reserve, _) = index.try_reserve_for_metered(hash, 1);
        reserve.or_invariant("answer page");
        assert_eq!(
            index.try_insert_with_fingerprint(key, hash, value(seed)),
            Ok(None)
        );
        let live_bytes = index.allocated_bytes();
        assert!(live_bytes > empty_bytes);
        assert_eq!(index.trim_idle_storage().count, 0);
        assert_eq!(index.allocated_bytes(), live_bytes);
        assert_eq!(index.get_with_fingerprint(&key, hash), Some(value(seed)));
        index.reset();
        assert_eq!(index.clear_sliced().count, 0);
        let release = index.trim_idle_storage();
        assert_eq!(release.count, 1);
        assert!(release.max_units <= 64);
        while index.idle_trim_pending() {
            assert!(index.trim_idle_storage().max_units <= 64);
        }
        assert_eq!(index.allocated_bytes(), empty_bytes);
        assert_eq!(index.get_with_fingerprint(&key, hash), None);
    }
}

#[cfg(feature = "pressure-shape-trim")]
#[test]
fn idle_trim_resumes_after_live_and_unobserved_growth() {
    let mut index = DenseActive::new(ProbeMode::Mutable);
    let baseline = index.allocated_bytes();
    index
        .rows
        .try_reserve_exact(70 * super::COMPACT_ROWS_PER_SEGMENT)
        .or_invariant("pages");
    assert_eq!(index.trim_idle_storage().max_units, 64);
    assert!(index.idle_trim_pending());
    let key = entry(42);
    let hash = key.fingerprint();
    index
        .try_reserve_for_metered(hash, 1)
        .0
        .or_invariant("reserve");
    index
        .try_insert_with_fingerprint(key, hash, value(9))
        .or_invariant("insert");
    assert_eq!(index.trim_idle_storage().count, 0);
    assert_eq!(index.get_with_fingerprint(&key, hash), Some(value(9)));
    index.reset();
    for _ in 0..100 {
        if !index.idle_trim_pending() {
            break;
        }
        assert!(index.trim_idle_storage().max_units <= 64);
    }
    assert!(!index.idle_trim_pending());
    assert_eq!(index.allocated_bytes(), baseline);
    assert_eq!(index.get_with_fingerprint(&key, hash), None);

    // A shard earlier than the cursor can grow and drain without an idle poll.
    index
        .try_reserve_for_metered(0, 1)
        .0
        .or_invariant("initial shard");
    index.trim_idle_storage();
    index
        .try_reserve_for_metered(0, 1)
        .0
        .or_invariant("regrown shard");
    while index.idle_trim_pending() {
        index.trim_idle_storage();
    }
    assert_eq!(index.allocated_bytes(), baseline);
}

#[cfg(feature = "pressure-flat-answer")]
#[test]
fn flat_answer_round_trips_all_symmetries_and_full_width_fields() {
    type PriorAnswer = (ActiveKey, StoredFingerprint, PackedSymmetryKey);
    assert!(size_of::<Answer>() < size_of::<PriorAnswer>());
    let mut key = entry(11);
    key.structural.level = u32::MAX;
    key.step_exp = u32::MAX;
    for admitted in [false, true] {
        key.symmetry_admitted = admitted;
        for frame in Symmetry::ALL {
            #[cfg(feature = "authoritative-d4")]
            {
                key.structural.children =
                    key.structural.children.map(|child| child.with_frame(frame));
            }
            #[cfg(not(feature = "authoritative-d4"))]
            let _ = frame;
            for symmetry in Symmetry::ALL {
                let output = PackedSymmetryKey {
                    packed: PackedNodeKey::new(u32::MAX, [NodeId::ZERO; 4]),
                    symmetry,
                };
                let source = active_key(&key);
                let mut row = Answer::new(source, u64::MAX, output);
                assert_eq!(row.key(), source);
                assert_eq!(load_fingerprint(row.fingerprint), u64::MAX);
                assert_eq!(row.value(), output);
                let replacement = value(7);
                assert_eq!(row.replace_value(replacement), output);
                assert_eq!(row.key(), source);
                assert_eq!(row.value(), replacement);
            }
        }
    }
}

#[test]
fn reset_visits_only_shards_with_published_answers() {
    let mut index = DenseActive::new(ProbeMode::Mutable);
    for shard in 0..64_u64 {
        index
            .try_reserve_for_metered(shard << 58, 1)
            .0
            .or_invariant("reserve shard");
    }
    let bytes = index.allocated_bytes();
    for shard in [63, 0, 17, 63] {
        let hash = u64::from(shard) << 58;
        let key = entry(shard);
        assert_eq!(index.get_with_fingerprint(&key, hash), None);
        assert_eq!(
            index.try_insert_with_fingerprint(key, hash, value(shard)),
            Ok(None)
        );
        assert_eq!(index.clear_sliced().count, 1);
        assert_eq!(index.get_with_fingerprint(&key, hash), None);
        assert_eq!(index.allocated_bytes(), bytes);
    }
}

#[cfg(feature = "resumable-gc")]
#[test]
fn owned_shard_release_preserves_surviving_answers_until_completion() {
    let mut index = DenseActive::new(ProbeMode::Mutable);
    let first = entry(101);
    let second = entry(102);
    let h0 = 0_u64;
    let h1 = 1_u64 << 58;
    for (key, hash, result) in [(first, h0, value(1)), (second, h1, value(2))] {
        index
            .try_reserve_for_metered(hash, 1)
            .0
            .or_invariant("reserve");
        index
            .try_insert_with_fingerprint(key, hash, result)
            .or_invariant("insert");
    }
    let mut cursor = 0;
    let before = index.allocated_bytes();
    let first_shard_bytes = index.tables[0].allocated_bytes();
    let mut zero = 0;
    assert!(!index.release_owned_shard(&mut cursor, &mut zero));
    assert_eq!(cursor, 0);
    assert_eq!(index.allocated_bytes(), before);
    let mut budget = 1;
    assert!(!index.release_owned_shard(&mut cursor, &mut budget));
    assert_eq!((cursor, budget), (1, 0));
    assert_eq!(before - index.allocated_bytes(), first_shard_bytes);
    assert_eq!(index.get_with_fingerprint(&first, h0), None);
    assert_eq!(index.get_with_fingerprint(&second, h1), Some(value(2)));
    assert_eq!(index.rows.len(), 2);
    assert_eq!(
        index.table_bytes,
        index
            .tables
            .iter()
            .map(ShapeHandleTable::allocated_bytes)
            .sum::<usize>()
    );
    // A normal insertion after cancellation must not disturb surviving rows.
    let fresh = entry(103);
    assert_eq!(
        index.try_insert_with_fingerprint(fresh, h0, value(3)),
        Err(ProbeReserveError::Full)
    );
    assert_eq!(index.rows.len(), 2);
    assert_eq!(index.get_with_fingerprint(&second, h1), Some(value(2)));
    index
        .try_reserve_for_metered(h0, 1)
        .0
        .or_invariant("reuse shard");
    index
        .try_insert_with_fingerprint(fresh, h0, value(3))
        .or_invariant("new answer");
    assert_eq!(index.get_with_fingerprint(&fresh, h0), Some(value(3)));
    assert_eq!(index.get_with_fingerprint(&second, h1), Some(value(2)));
    assert_eq!(
        index.table_bytes,
        index
            .tables
            .iter()
            .map(ShapeHandleTable::allocated_bytes)
            .sum::<usize>()
    );
    // Abandon and restart the owner cursor; every owned shard is released once.
    cursor = 0;
    let mut polls = 0;
    loop {
        let mut budget = 64;
        let done = index.release_owned_shard(&mut cursor, &mut budget);
        polls += 1;
        assert!(polls <= 3);
        assert_eq!(
            index.table_bytes,
            index
                .tables
                .iter()
                .map(ShapeHandleTable::allocated_bytes)
                .sum::<usize>()
        );
        if done {
            break;
        }
    }
    assert_eq!(cursor, SHARDS);
    assert_eq!(index.rows.len(), 0);
    assert_eq!(index.get_with_fingerprint(&second, h1), None);
    assert_eq!(index.get_with_fingerprint(&fresh, h0), None);
    assert!(index.release_owned_shard(&mut cursor, &mut 0));
    // A completely empty directory completes in one poll, not 64 polls.
    let mut empty = DenseActive::new(ProbeMode::Mutable);
    let mut empty_cursor = 0;
    let mut full = 64;
    assert!(empty.release_owned_shard(&mut empty_cursor, &mut full));
    assert_eq!((empty_cursor, full), (SHARDS, 63));
}
