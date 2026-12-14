use super::{BOUNDARY_CELLS, BOUNDARY_LEN, H1Signature, InputRecord, WIDTH};
use crate::hashlife::future::decision::manager::DecisionWorkReceipt;
use crate::hashlife::work::PrimitiveWorkV1;
use crate::probe_table::{ProbePrimitiveReceipt, ProbeWorkReceipt};

// The shared bitwise Life core evaluates seven boolean operations for each of
// eight aligned neighbor words, then twelve boolean rule operations. Its nine
// explicit input-word reads are the remaining part of the old 77-op aggregate.
const BITWISE_CORE_BOOLEAN_WORK: u128 = 68;
const BITWISE_CORE_WORD_LOADS: u128 = 9;
const MAX_SIGNATURE_BUILD_WORK: usize = 1_314;
pub(super) const RECORD_SCAN_WORK: usize = 3;
pub(super) const MAX_SIGNATURE_COMPARISON_WORK: usize = 34;

pub(super) const fn initial_resolution_work_bound() -> usize {
    MAX_SIGNATURE_BUILD_WORK
}

pub(super) const fn max_resolution_work(record_count: usize) -> usize {
    MAX_SIGNATURE_BUILD_WORK + record_count * (RECORD_SCAN_WORK + MAX_SIGNATURE_COMPARISON_WORK)
}

pub(super) fn scan_records(
    records: &[InputRecord],
    bits: u64,
) -> (Option<super::CandidateClass>, PrimitiveWorkV1) {
    let mut work = PrimitiveWorkV1::default();
    for record in records {
        work.word_load_64 += 2;
        work.logical_compare += 1;
        if record.bits == bits {
            return (Some(record.class), work);
        }
    }
    (None, work)
}

pub(super) fn build_signature(bits: u64) -> (H1Signature, PrimitiveWorkV1) {
    let mut work = PrimitiveWorkV1 {
        logical_boolean: BITWISE_CORE_BOOLEAN_WORK,
        word_load_64: BITWISE_CORE_WORD_LOADS,
        ..PrimitiveWorkV1::default()
    };
    let next = crate::life::evolve_center_chunk_bitwise(&crate::memo::ChunkNeighborhood([
        0, 0, 0, 0, bits, 0, 0, 0, 0,
    ]));
    let mut next_interior = 0_u64;
    for row in 0..super::INTERIOR_WIDTH {
        let packed = (next >> ((row + 1) * WIDTH + 1)) & 0x3f;
        next_interior |= packed << (row * super::INTERIOR_WIDTH);
        work.logical_scalar_arithmetic += 2;
        work.logical_boolean += 2;
    }

    let mut boundary_truth = [0_u8; BOUNDARY_LEN];
    for (port, truth) in boundary_truth.iter_mut().enumerate() {
        let cell = usize::from(BOUNDARY_CELLS[port]);
        let internal = (bits & super::INTERIOR_NEIGHBOR_MASKS[port]).count_ones();
        work.logical_boolean += 1;
        work.logical_scalar_arithmetic += 1;

        let alive = bits & (1_u64 << cell) != 0;
        work.logical_scalar_arithmetic += 1;
        work.logical_boolean += 1;
        work.logical_compare += 1;

        let outside_neighbors = if is_corner(cell, &mut work) { 5 } else { 3 };
        for outside in 0..=outside_neighbors {
            work.logical_scalar_arithmetic += 1;
            let next_alive = conway(alive, internal + outside, &mut work);
            *truth |= u8::from(next_alive) << outside;
            work.logical_scalar_arithmetic += 1;
            work.logical_boolean += 1;
        }
    }
    work.logical_boolean += 1;
    let signature = H1Signature {
        current_border: bits & super::BORDER_MASK,
        next_interior,
        boundary_truth,
    };
    debug_assert!(
        work.checked_total()
            .is_some_and(|total| total <= MAX_SIGNATURE_BUILD_WORK as u128)
    );
    (signature, work)
}

pub(super) fn compare_signatures(
    left: &H1Signature,
    right: &H1Signature,
) -> (bool, PrimitiveWorkV1) {
    let mut work = PrimitiveWorkV1 {
        logical_compare: 1,
        word_load_64: 2,
        ..PrimitiveWorkV1::default()
    };
    if left.current_border != right.current_border {
        return (false, work);
    }
    work.logical_compare += 1;
    work.word_load_64 += 2;
    if left.next_interior != right.next_interior {
        return (false, work);
    }
    for (left_truth, right_truth) in left.boundary_truth.iter().zip(&right.boundary_truth) {
        work.logical_compare += 1;
        if left_truth != right_truth {
            return (false, work);
        }
    }
    (true, work)
}

pub(super) fn decision_receipt(primitives: PrimitiveWorkV1) -> DecisionWorkReceipt {
    ProbeWorkReceipt {
        primitives: ProbePrimitiveReceipt {
            logical_scalar_arithmetic: primitives.logical_scalar_arithmetic,
            logical_boolean: primitives.logical_boolean,
            logical_compare: primitives.logical_compare,
            word_load_64: primitives.word_load_64,
            word_store_64: primitives.word_store_64,
            control_byte_compare: primitives.control_byte_compare,
            init_word: primitives.init_word,
            copy_word: primitives.copy_word,
        },
        allocator_calls: 0,
        allocated_bytes: 0,
        full_key_confirmations: 0,
        key_equality_complete: true,
        overflowed: false,
    }
    .into()
}

fn is_corner(cell: usize, work: &mut PrimitiveWorkV1) -> bool {
    let x = cell % WIDTH;
    let y = cell / WIDTH;
    work.logical_scalar_arithmetic += 2;

    work.logical_compare += 1;
    work.logical_boolean += 1;
    let horizontal_edge = if x == 0 {
        true
    } else {
        work.logical_scalar_arithmetic += 1;
        work.logical_compare += 1;
        x + 1 == WIDTH
    };

    work.logical_boolean += 1;
    if !horizontal_edge {
        return false;
    }
    work.logical_compare += 1;
    work.logical_boolean += 1;
    if y == 0 {
        true
    } else {
        work.logical_scalar_arithmetic += 1;
        work.logical_compare += 1;
        y + 1 == WIDTH
    }
}

fn conway(alive: bool, neighbors: u32, work: &mut PrimitiveWorkV1) -> bool {
    work.logical_compare += 1;
    work.logical_boolean += 1;
    if neighbors == 3 {
        return true;
    }
    work.logical_boolean += 1;
    if !alive {
        return false;
    }
    work.logical_compare += 1;
    neighbors == 2
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_SIGNATURE_BUILD_WORK, MAX_SIGNATURE_COMPARISON_WORK, build_signature,
        compare_signatures,
    };

    #[test]
    fn signature_receipt_is_branch_sensitive_and_bounded() {
        let (_, empty) = build_signature(0);
        let (_, dense) = build_signature(u64::MAX);

        assert_eq!(empty.checked_total(), Some(1_174));
        assert_eq!(
            dense.checked_total(),
            Some(MAX_SIGNATURE_BUILD_WORK as u128)
        );
        assert!(dense.logical_compare > empty.logical_compare);
        assert!(dense.logical_boolean > empty.logical_boolean);
    }

    #[test]
    fn signature_comparison_receipt_stops_at_the_first_difference() {
        let (empty, _) = build_signature(0);
        let (dense, _) = build_signature(u64::MAX);
        let (equal, full) = compare_signatures(&empty, &empty);
        let (different, prefix) = compare_signatures(&empty, &dense);

        assert!(equal);
        assert!(!different);
        assert_eq!(
            full.checked_total(),
            Some(MAX_SIGNATURE_COMPARISON_WORK as u128)
        );
        assert_eq!(prefix.checked_total(), Some(3));
    }
}
