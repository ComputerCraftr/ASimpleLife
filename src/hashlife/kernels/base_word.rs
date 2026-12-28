use std::ops::{BitAnd, BitOr, BitXor, Not, Shl, Shr};

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use wide::u16x8;

use super::SIMD_BATCH_LANES;

// For each center bit, count the occupied cells in its inclusive 3×3 square.
// Horizontal shifts can wrap across rows only in the discarded outer columns.
#[inline(always)]
fn centered_word<T>(board: T, top: T, bottom: T) -> T
where
    T: Copy
        + BitAnd<Output = T>
        + BitOr<Output = T>
        + BitXor<Output = T>
        + Not<Output = T>
        + Shl<u32, Output = T>
        + Shr<u32, Output = T>,
{
    let left = board << 1;
    let right = board >> 1;
    let horizontal_xor = left ^ right;
    let horizontal_low = horizontal_xor ^ board;
    let horizontal_high = (left & right) | (horizontal_xor & board);

    let low_above = horizontal_low << 4;
    let low_below = horizontal_low >> 4;
    let low_xor = low_above ^ low_below;
    let low = low_xor ^ horizontal_low;
    let carry = (low_above & low_below) | (low_xor & horizontal_low);

    let high_above = horizontal_high << 4;
    let high_below = horizontal_high >> 4;
    let high_xor = high_above ^ high_below;
    let middle_without_carry = high_xor ^ horizontal_high;
    let middle = middle_without_carry ^ carry;
    let high =
        ((high_above & high_below) | (high_xor & horizontal_high)) ^ (middle_without_carry & carry);

    // Counts eight and nine wrap to zero and one, which are both dead.
    // Inclusive counts of three give birth or survival. Four requires a live center.
    let live = (low & middle & !high) | (!low & !middle & high & board);
    ((live >> 5) & top) | ((live >> 7) & bottom)
}

pub(super) fn scalar(
    neighborhoods: &[u16; SIMD_BATCH_LANES],
    active_lanes: usize,
) -> [u8; SIMD_BATCH_LANES] {
    let mut result = [0; SIMD_BATCH_LANES];
    for (output, &board) in result[..active_lanes].iter_mut().zip(neighborhoods) {
        *output = centered_word(board, 3, 12).to_le_bytes()[0];
    }
    result
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(always)]
pub(super) fn vector(
    neighborhoods: &[u16; SIMD_BATCH_LANES],
    active_lanes: usize,
) -> [u8; SIMD_BATCH_LANES] {
    let words = centered_word(
        u16x8::from_array(*neighborhoods),
        u16x8::splat(3),
        u16x8::splat(12),
    )
    .to_array();
    let mut result = [0; SIMD_BATCH_LANES];
    for (output, word) in result[..active_lanes].iter_mut().zip(words) {
        *output = word.to_le_bytes()[0];
    }
    result
}
