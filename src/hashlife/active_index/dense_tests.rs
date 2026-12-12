//! Independent cross-page active-result and epoch-clear controls.
use super::*;
use crate::RequiredExt;
use crate::hashlife::{CanonicalShapeId, CanonicalStructKey, NodeId, PackedNodeKey, Symmetry};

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
    #[allow(dead_code)]
    struct Original {
        key: ActiveKey,
        fingerprint: u64,
        value: PackedSymmetryKey,
    }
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
