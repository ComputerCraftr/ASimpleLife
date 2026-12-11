//! Scalar-equivalent logical costs for production kernel contracts.
//!
//! Counts follow the scalar contract's evaluated operations, including
//! short-circuit behavior. `word_*_64` counts only explicit 64-bit data words;
//! `copy_word` covers one kernel result element even where that element is u32.

use super::contracts::{D4PrefixBatch, DedupBatch};
use crate::hashlife::work::PrimitiveWorkV1;

pub(super) fn output_presence(active_lanes: usize) -> PrimitiveWorkV1 {
    let lanes = active_lanes as u128;
    PrimitiveWorkV1 {
        logical_scalar_arithmetic: 9 * lanes,
        logical_boolean: 23 * lanes,
        logical_compare: 8 * lanes,
        word_load_64: 16 * lanes,
        ..PrimitiveWorkV1::default()
    }
}

pub(super) fn fingerprint(active_lanes: usize) -> PrimitiveWorkV1 {
    let lanes = active_lanes as u128;
    PrimitiveWorkV1 {
        logical_scalar_arithmetic: 9 * lanes,
        logical_boolean: 7 * lanes,
        word_load_64: 4 * lanes,
        word_store_64: lanes,
        init_word: lanes,
        ..PrimitiveWorkV1::default()
    }
}

pub(super) fn control_match(active_lanes: usize) -> PrimitiveWorkV1 {
    let lanes = active_lanes as u128;
    PrimitiveWorkV1 {
        logical_scalar_arithmetic: 16 * lanes,
        logical_boolean: 16 * lanes,
        control_byte_compare: 16 * lanes,
        ..PrimitiveWorkV1::default()
    }
}

pub(super) fn d4_candidate(active_lanes: usize) -> PrimitiveWorkV1 {
    PrimitiveWorkV1 {
        copy_word: 4 * active_lanes as u128,
        ..PrimitiveWorkV1::default()
    }
}

pub(super) fn d4_prefix(batch: &D4PrefixBatch) -> PrimitiveWorkV1 {
    let mut work = PrimitiveWorkV1::default();
    if batch.active_lanes == 0 {
        return work;
    }

    let mut winner = 0;
    for candidate in 1..batch.active_lanes {
        work.word_load_64 += 4;
        let candidate_key = [batch.words[0][candidate], batch.words[1][candidate]];
        let winner_key = [batch.words[0][winner], batch.words[1][winner]];
        let less = lexicographic_less(candidate_key, winner_key, &mut work);
        work.logical_boolean += 1; // `less || ...`
        let replace = if less {
            true
        } else {
            let equal = lexicographic_equal(candidate_key, winner_key, &mut work);
            work.logical_boolean += 1; // `equal && ...`
            if equal {
                work.logical_compare += 1;
                batch.transforms[candidate] < batch.transforms[winner]
            } else {
                false
            }
        };
        if replace {
            winner = candidate;
        }
    }

    for candidate in 0..batch.active_lanes {
        work.word_load_64 += 2;
        work.logical_compare += 1;
        work.logical_boolean += 1;
        if batch.words[0][candidate] == batch.words[0][winner] {
            work.word_load_64 += 2;
            work.logical_compare += 1;
            if batch.words[1][candidate] == batch.words[1][winner] {
                work.logical_scalar_arithmetic += 1;
                work.logical_boolean += 1;
            }
        }
    }

    // Mapping the packed tie mask back to the fixed eight-element D4 order.
    work.logical_scalar_arithmetic += 8;
    work.logical_boolean += 17;
    work.logical_compare += 8;
    if !batch.complete {
        work.logical_scalar_arithmetic += 1;
        work.logical_compare += 1;
    }
    work
}

fn lexicographic_less(candidate: [u64; 2], winner: [u64; 2], work: &mut PrimitiveWorkV1) -> bool {
    work.logical_compare += 1;
    if candidate[0] != winner[0] {
        candidate[0] < winner[0]
    } else {
        work.logical_compare += 1;
        candidate[1] < winner[1]
    }
}

fn lexicographic_equal(candidate: [u64; 2], winner: [u64; 2], work: &mut PrimitiveWorkV1) -> bool {
    work.logical_compare += 1;
    if candidate[0] != winner[0] {
        false
    } else {
        work.logical_compare += 1;
        candidate[1] == winner[1]
    }
}

pub(super) fn population(active_lanes: usize) -> PrimitiveWorkV1 {
    let lanes = active_lanes as u128;
    PrimitiveWorkV1 {
        logical_scalar_arithmetic: 16 * lanes,
        logical_boolean: 16 * lanes,
        logical_compare: 22 * lanes,
        word_load_64: 12 * lanes,
        word_store_64: 2 * lanes,
        init_word: 2 * lanes,
        ..PrimitiveWorkV1::default()
    }
}

pub(super) fn base_transition(active_lanes: usize) -> PrimitiveWorkV1 {
    let lanes = active_lanes as u128;
    PrimitiveWorkV1 {
        logical_scalar_arithmetic: 36 * lanes,
        logical_boolean: 48 * lanes,
        logical_compare: 44 * lanes,
        ..PrimitiveWorkV1::default()
    }
}

pub(super) fn dedup(batch: &DedupBatch) -> PrimitiveWorkV1 {
    let mut work = PrimitiveWorkV1::default();
    for lane in 0..batch.active_lanes {
        for previous in 0..lane {
            work.word_load_64 += 2;
            work.logical_compare += 1;
            work.logical_boolean += 1;
            if batch.fingerprints[lane] != batch.fingerprints[previous] {
                continue;
            }
            let mut equal = true;
            for words in &batch.words {
                work.word_load_64 += 2;
                work.logical_compare += 1;
                if words[lane] != words[previous] {
                    equal = false;
                    break;
                }
            }
            if equal {
                work.copy_word += 1;
                break;
            }
        }
    }
    work
}
