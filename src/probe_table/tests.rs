use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::RequiredExt;

use super::{
    ControlGroup, Entry, ProbeKey, ProbeKeyEqualityReceipt, ProbeMode, ProbePrimitiveReceipt,
    ProbeReserveError, ProbeTable, tag,
};

#[test]
fn sliced_rebuild_resumes_across_colliding_groups() {
    let mut table = ProbeTable::with_capacity(ProbeMode::AppendOnly, 128);
    let mut reference = ProbeTable::with_capacity(ProbeMode::AppendOnly, 128);
    for key in 0_u64..80 {
        let mut cursor = table
            .begin_insert_slice(key, 0, key + 1)
            .or_invariant("reserved table");
        loop {
            let mut budget = 16;
            let result = table
                .insert_slice(&mut cursor, &mut budget)
                .or_invariant("table has space");
            assert_eq!(budget, 0);
            if let Some(previous) = result {
                assert_eq!(previous, None);
                break;
            }
        }
        let (inserted, expected_receipt) =
            reference.try_insert_with_fingerprint_metered(key, 0, key + 1);
        assert_eq!(inserted, Ok(None));
        assert_eq!(cursor.take_receipt(), expected_receipt);
    }
    for key in 0..80 {
        assert_eq!(table.get_with_fingerprint(&key, 0), Some(key + 1));
    }
    let mut cursor = table
        .begin_insert_slice(79, 0, 999)
        .or_invariant("reserved table");
    let previous = loop {
        let mut budget = 16;
        if let Some(previous) = table
            .insert_slice(&mut cursor, &mut budget)
            .or_invariant("table has space")
        {
            break previous;
        }
    };
    assert_eq!(previous, Some(80));
    assert_eq!(table.get_with_fingerprint(&79, 0), Some(80));
    let mut cursor = 0;
    loop {
        let mut budget = 16;
        if table.clear_slice(&mut cursor, &mut budget) {
            break;
        }
        assert_eq!(budget, 0);
    }
    assert_eq!(table.len(), 0);
    assert_eq!(table.get_with_fingerprint(&79, 0), None);
}

#[test]
fn reclamation_retain_crosses_slice_boundaries() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Mutable, 5000);
    for key in 0_u64..5000 {
        table.try_insert(key, key + 1).or_invariant("fixture fits");
    }
    let (retained, receipt, _) = table.retain_observed(|key, _| key % 3 == 0);
    assert!(retained);
    assert!(receipt.primitives.control_byte_compare > 4096);
    for key in 0_u64..5000 {
        assert_eq!(table.get(&key), (key % 3 == 0).then_some(key + 1));
    }
}

#[cfg(feature = "resumable-gc")]
#[test]
fn optional_and_mandatory_retention_charge_their_predicates() {
    let mut optional = ProbeTable::with_capacity(ProbeMode::Mutable, 32);
    let mut mandatory = ProbeTable::with_capacity(ProbeMode::Mutable, 32);
    for key in 0_u64..32 {
        optional
            .try_insert_with_fingerprint(key, 0, key)
            .or_invariant("optional insert");
        mandatory
            .try_insert_with_fingerprint(key, 0, key)
            .or_invariant("mandatory insert");
    }
    let mut optional_cursor = super::ProbeRetainCursor::default();
    let mut mandatory_cursor = super::ProbeRetainCursor::default();
    let mut optional_budget = 64;
    let mut mandatory_budget = 64;
    let mut revision = None;
    let (done, _, _) =
        optional.discard_gc_slice(&mut optional_cursor, &mut optional_budget, &mut revision);
    assert!(!done);
    let mut receipt = super::ProbeWorkReceipt::default();
    let mut checked = 0;
    assert!(!mandatory.retain_for_gc_bounded(
        &mut mandatory_cursor,
        &mut mandatory_budget,
        &mut receipt,
        |_, _| {
            checked += 1;
            true
        }
    ));
    assert_eq!((optional.len(), optional_budget), (30, 0));
    assert_eq!((checked, mandatory_budget), (1, 0));
}

#[cfg(feature = "resumable-gc")]
#[test]
fn bounded_retention_preserves_collision_chains_between_polls() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Mutable, 96);
    for key in 0_u64..96 {
        table
            .try_insert_with_fingerprint(key, 0, key + 1)
            .or_invariant("fixture fits");
    }
    let mut cursor = super::ProbeRetainCursor::default();
    let mut receipt = super::ProbeWorkReceipt::default();
    let mut polls = 0;
    loop {
        let mut budget = 64;
        let done = table.retain_for_gc_bounded(&mut cursor, &mut budget, &mut receipt, |key, _| {
            key % 2 == 0
        });
        assert!(budget <= 64);
        for key in (0_u64..96).step_by(2) {
            assert_eq!(table.get_with_fingerprint(&key, 0), Some(key + 1));
        }
        polls += 1;
        if done {
            break;
        }
        assert!(polls < 1000);
    }
    assert!(polls > 1);
    for key in 0_u64..96 {
        assert_eq!(
            table.get_with_fingerprint(&key, 0),
            (key % 2 == 0).then_some(key + 1)
        );
    }
}

#[cfg(feature = "resumable-gc")]
#[test]
fn optional_reclamation_rejects_mutated_cached_group() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Mutable, 32);
    for key in 0_u64..32 {
        table
            .try_insert_with_fingerprint(key, 0, key + 1)
            .or_invariant("fixture fits");
    }
    let mut cursor = super::ProbeRetainCursor::default();
    let mut revision = None;
    let mut budget = 64;
    let (done, _, released) = table.discard_gc_slice(&mut cursor, &mut budget, &mut revision);
    assert!(!done);
    assert_eq!(released, 0);
    table
        .try_insert_with_fingerprint(999, 0, 1000)
        .or_invariant("replacement inserts");
    let mut budget = 64;
    let (done, _, released) = table.discard_gc_slice(&mut cursor, &mut budget, &mut revision);
    assert!(done);
    assert_eq!(released, 0);
    assert_eq!(table.get_with_fingerprint(&999, 0), Some(1000));
    assert!(table.allocated_bytes() > 0);
}

#[cfg(feature = "resumable-gc")]
#[test]
fn bounded_retention_fails_closed_on_receipt_overflow() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Mutable, 8);
    table
        .try_insert_with_fingerprint(1_u64, 0, 2_u64)
        .or_invariant("fixture fits");
    let mut cursor = super::ProbeRetainCursor::default();
    let mut receipt = super::ProbeWorkReceipt::default();
    receipt.primitives.control_byte_compare = u128::MAX - 1;
    let mut budget = 64;
    let _ = table.retain_for_gc_bounded(&mut cursor, &mut budget, &mut receipt, |_, _| true);
    assert!(receipt.overflowed);
    assert_eq!(table.get_with_fingerprint(&1, 0), Some(2));
}

#[cfg(feature = "resumable-gc")]
#[test]
fn occupied_group_mask_matches_every_control_pattern() {
    for mask in 0_u32..=u32::from(u16::MAX) {
        let mut controls = [super::EMPTY; super::GROUP_WIDTH];
        for (lane, control) in controls.iter_mut().enumerate() {
            *control = if mask & (1 << lane) != 0 {
                u8::try_from(lane).or_invariant("lane")
            } else if lane % 2 == 0 {
                super::EMPTY
            } else {
                super::DELETED
            };
        }
        assert_eq!(
            super::ControlGroup(controls).occupied(),
            u16::try_from(mask).or_invariant("mask")
        );
    }
}

#[test]
fn empty_table_reserves_on_first_insert() {
    const EMPTY: ProbeTable<u64, u64> = ProbeTable::empty(ProbeMode::Scratch);
    let mut table = EMPTY;
    assert_eq!(table.capacity(), 0);
    assert_eq!(table.allocated_bytes(), 0);
    assert!(
        table
            .reservation_bytes(1)
            .or_invariant("first reservation fits")
            > 0
    );
    assert_eq!(table.try_insert(7, 11), Ok(None));
    assert_eq!(table.get(&7), Some(11));
    assert_eq!(table.reservation_bytes(1), Ok(0));
}

#[test]
fn metered_mutations_follow_table_state_and_report_predicate_gaps() {
    let mut table = ProbeTable::empty(ProbeMode::Scratch);
    let (result, inserted) =
        table.try_insert_with_fingerprint_metered(7_u64, 7_u64.fingerprint(), 11_u64);
    assert_eq!(result, Ok(None));
    assert!(inserted.allocator_calls > 0);
    let (result, replaced) = table.try_insert_with_fingerprint_metered(7, 7_u64.fingerprint(), 12);
    assert_eq!(result, Ok(Some(11)));
    assert!(replaced.full_key_confirmations > 0);
    assert!(replaced.key_equality_complete);
    let (result, missing) = table.remove_metered(&8);
    assert_eq!(result, None);
    assert!(missing.primitives.control_byte_compare > 0);
    let (result, removed) = table.remove_metered(&7);
    assert_eq!(result, Some(12));
    assert!(removed.full_key_confirmations > 0);
    assert_eq!(
        table
            .try_insert_with_fingerprint_metered(9, 9_u64.fingerprint(), 13)
            .0,
        Ok(None)
    );
    let (retained, receipt, _) = table.retain_observed(|_, _| false);
    assert!(retained);
    assert!(!receipt.key_equality_complete);
    assert_eq!(table.len(), 0);
}

#[test]
fn metered_mutations_match_unmetered_under_rehash_and_tombstones() {
    let mut metered = ProbeTable::empty(ProbeMode::Scratch);
    let mut reference = ProbeTable::empty(ProbeMode::Scratch);
    for step in 0_u64..500 {
        let key = (step * 37) % 73;
        if step % 3 == 0 {
            assert_eq!(metered.remove_metered(&key).0, reference.remove(&key));
        } else {
            assert_eq!(
                metered
                    .try_insert_with_fingerprint_metered(key, key.fingerprint(), step)
                    .0,
                reference.try_insert(key, step)
            );
        }
        for query in 0..73 {
            assert_eq!(metered.get(&query), reference.get(&query));
        }
    }
}

impl ProbeKey for u64 {
    fn fingerprint(&self) -> u64 {
        crate::hashing::mix64(*self)
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        ProbeKeyEqualityReceipt {
            equal: self == other,
            primitives: ProbePrimitiveReceipt {
                logical_compare: 1,
                word_load_64: 2,
                ..ProbePrimitiveReceipt::default()
            },
            complete: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UnknownEqualityKey(u64);

impl ProbeKey for UnknownEqualityKey {
    fn fingerprint(&self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FastPathKey(u64);

static FAST_PATH_RECEIPTS: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static REHASH_KEY_COMPARISONS: Cell<usize> = const { Cell::new(0) };
}

impl ProbeKey for FastPathKey {
    fn fingerprint(&self) -> u64 {
        self.0
    }

    fn equality_receipt(&self, _other: &Self) -> ProbeKeyEqualityReceipt {
        FAST_PATH_RECEIPTS.fetch_add(1, Ordering::Relaxed);
        ProbeKeyEqualityReceipt {
            equal: false,
            primitives: ProbePrimitiveReceipt::default(),
            complete: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct RehashKey(u64);

impl PartialEq for RehashKey {
    fn eq(&self, other: &Self) -> bool {
        REHASH_KEY_COMPARISONS.set(REHASH_KEY_COMPARISONS.get() + 1);
        self.0 == other.0
    }
}

impl Eq for RehashKey {}

#[test]
fn metered_construction_reports_owned_vec_calls_and_initialization() {
    let (table, receipt) =
        ProbeTable::<u64, u64>::try_with_capacity_metered(ProbeMode::Scratch, 17);
    let table = table.or_invariant("metered construction should succeed");

    assert_eq!(receipt.allocator_calls, 2);
    assert_eq!(receipt.allocated_bytes, table.allocated_bytes() as u128);
    assert_eq!(
        receipt.primitives.init_word,
        super::words_for_bytes(table.controls.len() * std::mem::size_of::<ControlGroup>())
    );
    assert!(!receipt.overflowed);
}

#[test]
fn metered_probe_separates_control_lanes_and_full_key_cost() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Scratch, 1);
    table.insert_with_fingerprint(9_u64, 7, 11_u64);

    let (value, receipt) = table.get_with_fingerprint_metered(&9, 7);
    assert_eq!(value, Some(11));
    assert_eq!(receipt.primitives.control_byte_compare, 16);
    assert_eq!(receipt.full_key_confirmations, 1);
    assert_eq!(receipt.primitives.logical_compare, 3);
    assert_eq!(receipt.primitives.word_load_64, 3);
    assert!(receipt.key_equality_complete);
    assert!(!receipt.overflowed);
}

#[test]
fn metered_probe_does_not_invent_full_key_work_after_fingerprint_mismatch() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Scratch, 1);
    let stored_fingerprint = 7_u64;
    let queried_fingerprint = stored_fingerprint | (1 << 8);
    table.insert_with_fingerprint(9_u64, stored_fingerprint, 11_u64);

    let (value, receipt) = table.get_with_fingerprint_metered(&9, queried_fingerprint);
    assert_eq!(value, None);
    assert_eq!(
        super::tag(stored_fingerprint),
        super::tag(queried_fingerprint)
    );
    assert_eq!(receipt.full_key_confirmations, 0);
    assert_eq!(receipt.primitives.control_byte_compare, 32);
    assert!(receipt.key_equality_complete);
}

#[test]
fn metered_probe_marks_default_key_equality_unknown() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Scratch, 1);
    table.insert(UnknownEqualityKey(9), 11_u64);

    let (value, receipt) = table.get_metered(&UnknownEqualityKey(9));
    assert_eq!(value, Some(11));
    assert_eq!(receipt.full_key_confirmations, 1);
    assert!(!receipt.key_equality_complete);
    assert_eq!(receipt.primitives.logical_compare, 2);
}

#[test]
fn metered_growth_reports_new_vecs_rehash_copies_and_insert_probes() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Scratch, 1);
    for key in 0..table.capacity() {
        let key = u64::try_from(key).or_invariant("test key exceeds u64");
        table.insert(key, key);
    }
    let copied_entries = table.len();

    let (result, receipt) = table.try_reserve_metered(1);
    result.or_invariant("metered growth should succeed");
    assert_eq!(receipt.allocator_calls, 2);
    assert_eq!(receipt.allocated_bytes, table.allocated_bytes() as u128);
    assert_eq!(
        receipt.primitives.copy_word,
        copied_entries as u128
            * super::words_for_bytes(std::mem::size_of::<super::Entry<u64, u64>>())
    );
    assert!(receipt.primitives.control_byte_compare > 0);
    assert!(!receipt.overflowed);
}

#[test]
fn bounded_collision_rehash_uses_known_unique_empty_search() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Scratch, 20);
    for key in 0..table.capacity() {
        let key = u64::try_from(key).or_invariant("test key exceeds u64");
        table.insert_with_fingerprint(RehashKey(key), 0, key);
    }
    let copied = table.len();
    REHASH_KEY_COMPARISONS.set(0);

    let (result, receipt) = table.try_reserve_metered_bounded(1, 4_096);

    result.or_invariant("bounded collision rehash should fit its incremental budget");
    assert_eq!(REHASH_KEY_COMPARISONS.get(), 0);
    assert_eq!(receipt.full_key_confirmations, 0);
    assert!(!receipt.key_equality_complete);
    assert_eq!(
        receipt.primitives.copy_word,
        copied as u128 * super::words_for_bytes(std::mem::size_of::<Entry<RehashKey, u64>>())
    );
    assert!(receipt.primitives.control_byte_compare > 16 * copied as u128);
}

#[test]
fn private_table_capacity_must_match_its_accounting_reservation() {
    assert_eq!(super::validate_owned_capacity(32, 32), Ok(()));
    for actual in [0, 31, 33, usize::MAX] {
        assert_eq!(
            super::validate_owned_capacity(actual, 32),
            Err(ProbeReserveError::Allocation)
        );
    }
}

#[test]
fn bounded_rehash_budget_failure_is_transactional_and_reports_partial_work() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Scratch, 1);
    for key in 0..table.capacity() {
        let key = u64::try_from(key).or_invariant("test key exceeds u64");
        table.insert_with_fingerprint(RehashKey(key), 0, key + 100);
    }
    let bytes_before = table.allocated_bytes();
    let capacity_before = table.capacity();
    let len_before = table.len();

    let (denied, empty_receipt) = table.try_reserve_metered_bounded(1, 0);
    assert_eq!(denied, Err(ProbeReserveError::WorkLimitExceeded));
    assert_eq!(empty_receipt.allocator_calls, 0);
    assert_eq!(empty_receipt.allocated_bytes, 0);
    assert_eq!(table.allocated_bytes(), bytes_before);

    let slots = table
        .rehash_slots_for(1)
        .or_invariant("bounded rehash slot calculation")
        .or_invariant("full table should require growth");
    let entry_words = super::words_for_bytes(std::mem::size_of::<Entry<RehashKey, u64>>());
    let source_slot_work = 7;
    let first_entry_budget =
        super::words_for_bytes(slots) + source_slot_work + 24 + 2 * entry_words;
    REHASH_KEY_COMPARISONS.set(0);
    let (denied, receipt) = table.try_reserve_metered_bounded(1, first_entry_budget);

    assert_eq!(denied, Err(ProbeReserveError::WorkLimitExceeded));
    assert_eq!(REHASH_KEY_COMPARISONS.get(), 0);
    assert_eq!(receipt.allocator_calls, 2);
    assert!(receipt.allocated_bytes > 0);
    assert_eq!(receipt.primitives.copy_word, entry_words);
    assert_eq!(
        receipt.primitives.init_word,
        super::words_for_bytes(slots) + entry_words
    );
    assert_eq!(table.allocated_bytes(), bytes_before);
    assert_eq!(table.capacity(), capacity_before);
    assert_eq!(table.len(), len_before);
    for key in 0..len_before {
        let key = u64::try_from(key).or_invariant("test key exceeds u64");
        assert_eq!(
            table.get_with_fingerprint(&RehashKey(key), 0),
            Some(key + 100)
        );
    }
}

#[test]
fn metered_probe_receipts_are_values_and_preserve_sync() {
    fn assert_sync<T: Sync>() {}
    assert_sync::<ProbeTable<u64, u64>>();
    assert_sync::<super::ProbeWorkReceipt>();
}

#[test]
fn unmetered_get_and_insert_do_not_execute_receipt_contracts() {
    FAST_PATH_RECEIPTS.store(0, Ordering::Relaxed);
    let mut table = ProbeTable::with_capacity(ProbeMode::Scratch, 1);
    assert_eq!(table.insert(FastPathKey(5), 9_u64), None);
    assert_eq!(table.get(&FastPathKey(5)), Some(9));
    assert_eq!(FAST_PATH_RECEIPTS.load(Ordering::Relaxed), 0);
}

#[test]
fn control_group_matches_all_equal_lanes() {
    let group = ControlGroup([3, 9, 3, 0, 3, 9, 7, 3, 1, 2, 3, 4, 5, 6, 3, 3]);
    assert_eq!(group.matching(3), 0b1100_0100_1001_0101);
    assert_eq!(group.matching(8), 0);
}

#[test]
fn swar_control_matching_matches_scalar_for_every_byte_value() {
    for needle in 0..=u8::MAX {
        let bytes = std::array::from_fn(|lane| {
            needle
                .wrapping_add(u8::try_from(lane).or_invariant("control lane exceeds u8"))
                .wrapping_sub(3)
        });
        let actual = ControlGroup(bytes).matching(needle);
        let expected = bytes.iter().enumerate().fold(0_u16, |mask, (lane, &byte)| {
            mask | (u16::from(byte == needle) << lane)
        });
        assert_eq!(
            actual, expected,
            "SWAR control match disagreed with scalar lanes needle={needle} bytes={bytes:?}"
        );
    }
}

#[test]
fn swar_control_matching_preserves_every_lane_mask() {
    for mask in 0..=u16::MAX {
        let controls = std::array::from_fn(|lane| if mask & (1 << lane) != 0 { 7 } else { 8 });
        assert_eq!(ControlGroup(controls).matching(7), mask, "mask={mask:#06x}");
    }
}

#[test]
fn saturated_control_groups_terminate_with_typed_full_result() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Scratch, 1);
    for index in 0..table.entries.len() {
        let key = u64::try_from(index).or_invariant("test slot exceeds u64");
        let fingerprint = key;
        table.entries[index].write(Entry {
            key,
            value: key,
            fingerprint,
        });
        table.set_control(index, tag(fingerprint));
    }
    table.len = table.entries.len();

    assert_eq!(table.get_with_fingerprint(&u64::MAX, u64::MAX), None);
    assert_eq!(
        table.insert_no_grow(u64::MAX, u64::MAX, 1),
        Err(ProbeReserveError::Full),
        "a table with no empty or deleted control byte must report Full"
    );
}

#[test]
fn collision_heavy_batch_lookup_checks_full_keys() {
    const N: usize = 32;
    let n = u64::try_from(N).or_invariant("test batch width exceeds u64");
    let mut table = ProbeTable::with_capacity(ProbeMode::AppendOnly, N);
    for key in 0..n {
        table.insert_with_fingerprint(key, 0xdead_beef, key * 11);
    }
    assert_eq!(table.get_with_fingerprint(&17, 0xdead_beef), Some(187));

    let keys = std::array::from_fn(|lane| {
        (u64::try_from(lane).or_invariant("test lane exceeds u64") * 7) % 41
    });
    let fingerprints = [0xdead_beef; N];
    let found = table.get_many_with_fingerprints(&keys, &fingerprints, 29);
    for lane in 0..29 {
        assert_eq!(found[lane], (keys[lane] < n).then_some(keys[lane] * 11));
    }
    assert!(found[29..].iter().all(Option::is_none));
}

#[test]
fn batch_lookup_matches_duplicate_full_keys_once_per_group() {
    const N: usize = 8;
    let fingerprint = 0xdead_beef_u64;
    let mut table = ProbeTable::with_capacity(ProbeMode::AppendOnly, N);
    table.insert_with_fingerprint(1, fingerprint, 11);
    table.insert_with_fingerprint(2, fingerprint, 22);
    table.insert_with_fingerprint(3, fingerprint, 33);

    let keys = [1, 1, 2, 2, 3, 3, 4, 4];
    let fingerprints = [fingerprint; N];
    let matched_queries = Cell::new(0);
    let found = table.get_many_with_fingerprints_using(
        &keys,
        &fingerprints,
        N,
        |controls, tags, active_lanes| {
            matched_queries.set(matched_queries.get() + active_lanes);
            super::match_control_groups_swar(controls, tags, active_lanes)
        },
    );

    assert_eq!(
        found,
        [
            Some(11),
            Some(11),
            Some(22),
            Some(22),
            Some(33),
            Some(33),
            None,
            None
        ]
    );
    assert_eq!(
        matched_queries.get(),
        4,
        "duplicate full keys were redundantly sent through the control matcher"
    );
}

#[test]
fn updating_at_growth_threshold_does_not_rehash() {
    for mode in [
        ProbeMode::AppendOnly,
        ProbeMode::RebuildOnGc,
        ProbeMode::Mutable,
        ProbeMode::Scratch,
    ] {
        let mut table = ProbeTable::with_capacity(mode, 1);
        for key in 0..table.capacity() {
            let key = u64::try_from(key).or_invariant("test key exceeds u64");
            assert_eq!(table.insert(key, key + 10), None);
        }
        let bytes_before = table.allocated_bytes();

        assert_eq!(table.insert(7, 700), Some(17));
        assert_eq!(table.get(&7), Some(700));
        assert_eq!(table.allocated_bytes(), bytes_before, "mode={mode:?}");
    }
}

#[test]
fn mutable_table_matches_hash_map_under_adversarial_operations() {
    #[cfg(miri)]
    const STEPS: u64 = 1_000;
    #[cfg(not(miri))]
    const STEPS: u64 = 40_000;
    let mut table = ProbeTable::with_capacity(ProbeMode::Mutable, 1);
    let mut expected = HashMap::new();
    let mut state = 0x1234_5678_9abc_def0_u64;

    for step in 0..STEPS {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let key = state % 997;
        let fingerprint = key & 7;
        match state >> 61 {
            0..=3 => {
                let value = state ^ step;
                assert_eq!(
                    table.insert_with_fingerprint(key, fingerprint, value),
                    expected.insert(key, value)
                );
            }
            4..=5 => assert_eq!(
                table.remove_with_fingerprint(&key, fingerprint),
                expected.remove(&key)
            ),
            6 => {
                let additional = usize::try_from((state >> 8) & 31)
                    .or_invariant("bounded reserve count exceeds usize");
                assert!(
                    table.try_reserve(additional).is_ok(),
                    "adversarial mutable-table reserve failed additional={additional}"
                );
            }
            _ => assert_eq!(
                table.get_with_fingerprint(&key, fingerprint),
                expected.get(&key).copied()
            ),
        }

        if step % 257 == 0 {
            assert_eq!(table.len(), expected.len());
            for (&key, &value) in &expected {
                assert_eq!(table.get_with_fingerprint(&key, key & 7), Some(value));
            }
        }
    }
}

#[test]
fn scratch_table_matches_hash_map_under_reuse_and_tombstones() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Scratch, 1);
    let mut expected = HashMap::new();
    for round in 0..64_u64 {
        for key in 0..97_u64 {
            let value = round * 100 + key;
            assert_eq!(table.insert(key, value), expected.insert(key, value));
        }
        for key in (round % 3..97_u64).step_by(3) {
            assert_eq!(table.remove(&key), expected.remove(&key));
        }
        for key in 0..97_u64 {
            assert_eq!(
                table.get(&key),
                expected.get(&key).copied(),
                "scratch lookup drifted after round={round} key={key}"
            );
        }
    }
}

#[test]
fn gc_filter_keeps_probe_storage_and_removes_dead_entries_in_place() {
    let mut table = ProbeTable::with_capacity(ProbeMode::RebuildOnGc, 128);
    for key in 0..96_u64 {
        table.insert(key, key * 3);
    }
    let bytes_before = table.allocated_bytes();
    table.retain_observed(|key, _| key % 3 == 0);
    assert_eq!(table.len(), 32);
    assert_eq!(table.allocated_bytes(), bytes_before);
    for key in 0..96_u64 {
        assert_eq!(table.get(&key), (key % 3 == 0).then_some(key * 3));
    }
}

#[test]
fn append_only_gc_tombstones_are_reused_without_rehash_allocation() {
    let mut table = ProbeTable::with_capacity(ProbeMode::AppendOnly, 64);
    let initial_capacity = table.capacity();
    for key in 0..initial_capacity {
        let key = u64::try_from(key).or_invariant("test key exceeds u64");
        table.insert(key, key);
    }
    let bytes_before = table.allocated_bytes();
    table.retain_for_gc_observed(|key, _| key % 2 == 0);

    for key in 0..initial_capacity / 2 {
        let key = u64::try_from(initial_capacity + key).or_invariant("test key exceeds u64");
        table.insert(key, key);
    }

    assert_eq!(
        table.allocated_bytes(),
        bytes_before,
        "mandatory append-only index rehashed instead of reusing GC tombstones"
    );
}

#[test]
fn fallible_reserve_rejects_capacity_overflow_without_mutation() {
    let mut table = ProbeTable::with_capacity(ProbeMode::AppendOnly, 16);
    table.insert(7_u64, 11_u64);
    let bytes_before = table.allocated_bytes();

    let result = table.try_reserve(usize::MAX);

    assert!(matches!(result, Err(ProbeReserveError::CapacityOverflow)));
    assert_eq!(table.get(&7), Some(11));
    assert_eq!(table.allocated_bytes(), bytes_before);
}

#[test]
fn rebuild_on_gc_filters_and_purges_without_losing_entries() {
    let mut table = ProbeTable::new(ProbeMode::RebuildOnGc);
    for key in 0..500_u64 {
        table.insert(key, key + 1);
    }
    table.retain_observed(|key, _| key % 3 == 0);
    assert_eq!(table.len(), 167);
    for key in 0..500_u64 {
        assert_eq!(table.get(&key), (key % 3 == 0).then_some(key + 1));
    }
    assert_eq!(table.iter().count(), table.len());
}

#[test]
fn clear_reuses_all_modes() {
    for mode in [
        ProbeMode::AppendOnly,
        ProbeMode::RebuildOnGc,
        ProbeMode::Mutable,
        ProbeMode::Scratch,
    ] {
        let mut table = ProbeTable::new(mode);
        table.insert(1_u64, 2_u64);
        assert_eq!(table.get(&1_u64), Some(2_u64));
        table.clear();
        assert_eq!(table.len(), 0);
        assert_eq!(table.insert(3_u64, 4_u64), None);
        assert_eq!(table.get(&3_u64), Some(4_u64));
    }
}

#[test]
fn released_optional_storage_is_empty_and_reallocates_lazily() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Mutable, 512);
    table.insert(1_u64, 2_u64);
    assert!(table.allocated_bytes() > 0);

    table.release_storage();
    assert_eq!(table.allocated_bytes(), 0);
    assert_eq!(table.get(&1), None);

    table.insert(3, 4);
    assert_eq!(table.get(&3), Some(4));
}

#[test]
fn append_only_rejects_removal_without_mutation() {
    let mut table = ProbeTable::new(ProbeMode::AppendOnly);
    table.insert(1_u64, 2_u64);
    assert_eq!(table.remove(&1), None);
    assert_eq!(table.get(&1), Some(2));
}

#[test]
fn append_only_rejects_filtered_rebuild_without_mutation() {
    let mut table = ProbeTable::<u64, u64>::new(ProbeMode::AppendOnly);
    table.insert(1, 2);
    assert!(!table.retain_observed(|_, _| false).0);
    assert_eq!(table.get(&1), Some(2));
}

#[test]
fn miri_probe_table_storage_lifecycle_preserves_initialized_slots() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Mutable, 1);
    for key in 0..128_u64 {
        table.insert_with_fingerprint(key, key & 3, key + 10);
    }
    for key in (0..128_u64).step_by(2) {
        assert_eq!(table.remove_with_fingerprint(&key, key & 3), Some(key + 10));
    }
    assert!(
        table.try_reserve(256).is_ok(),
        "Miri probe-table reserve failed"
    );
    let cloned = table.clone();
    for key in 0..128_u64 {
        let expected = (key % 2 == 1).then_some(key + 10);
        assert_eq!(table.get_with_fingerprint(&key, key & 3), expected);
        assert_eq!(cloned.get_with_fingerprint(&key, key & 3), expected);
    }
    table.clear();
    table.insert(900, 901);
    assert_eq!(table.get(&900), Some(901));
}

#[cfg(feature = "resumable-gc")]
#[test]
fn bounded_tombstone_cleanup_keeps_full_wrap_collisions() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Mutable, 40);
    for key in 0..40_u64 {
        table
            .try_insert_with_fingerprint(key, 3, key + 1)
            .or_invariant("insert");
    }
    let scan = |table: &mut ProbeTable<u64, u64>, remove_odd: bool| {
        let mut cursor = super::ProbeRetainCursor::default();
        loop {
            let mut budget = 64;
            let done = table.retain_for_gc_bounded(
                &mut cursor,
                &mut budget,
                &mut super::ProbeWorkReceipt::default(),
                |key, _| !remove_odd || key % 2 == 0,
            );
            for key in (0..40_u64).step_by(2) {
                assert_eq!(table.get_with_fingerprint(&key, 3), Some(key + 1));
            }
            if done {
                break;
            }
        }
    };
    scan(&mut table, true);
    let before = table.deleted;
    assert!(before > 0);
    scan(&mut table, false);
    assert!(table.deleted < before);
    assert!(
        table.deleted > 0,
        "full collision groups must keep tombstones"
    );
    let capacity = table.allocated_bytes();
    for key in 100..108_u64 {
        table
            .try_insert_with_fingerprint(key, 3, key + 1)
            .or_invariant("reuse");
    }
    assert_eq!(table.allocated_bytes(), capacity);
    for key in (0..40_u64).step_by(2) {
        assert_eq!(table.get_with_fingerprint(&key, 3), Some(key + 1));
    }
}

#[cfg(feature = "resumable-gc")]
#[test]
fn bounded_tombstone_cleanup_preserves_full_generic_table() {
    let mut table = ProbeTable::with_capacity(ProbeMode::Mutable, 40);
    let slots = table.controls.len() * super::GROUP_WIDTH;
    let keys = u64::try_from(slots).or_invariant("test capacity fits u64");
    for key in 0..keys {
        table
            .insert_known_unique_no_grow(Entry {
                key,
                value: key + 1,
                fingerprint: 3,
            })
            .or_invariant("fill table");
    }
    for remove_odd in [true, false] {
        let mut cursor = super::ProbeRetainCursor::default();
        loop {
            let mut budget = 64;
            let done = table.retain_for_gc_bounded(
                &mut cursor,
                &mut budget,
                &mut super::ProbeWorkReceipt::default(),
                |key, _| !remove_odd || key % 2 == 0,
            );
            for key in (0..keys).step_by(2) {
                assert_eq!(table.get_with_fingerprint(&key, 3), Some(key + 1));
            }
            if done {
                break;
            }
        }
    }
    assert_eq!(
        table.deleted,
        slots / 2,
        "no empty group can authorize cleanup"
    );
}
