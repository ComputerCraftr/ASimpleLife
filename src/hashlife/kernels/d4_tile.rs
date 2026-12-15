//! Exact packed 8×8 D4 normalization; words are MSB-first Morton ordered.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hashlife) struct TileMinimum {
    pub(in crate::hashlife) word: u64,
    /// All minimizers in the engine's pullback `Symmetry::ALL` order.
    pub(in crate::hashlife) ties: u8,
}

const fn mask(shift: u32) -> u64 {
    let mut result = 0;
    let mut bit = 0;
    while bit < 64 {
        if bit & shift == 0 {
            result |= 1_u64 << bit;
        }
        bit += 1;
    }
    result
}

const fn transpose_mask(shift: u32) -> u64 {
    let mut result = 0;
    let mut bit = 0;
    while bit < 64 {
        if bit & (3 * shift) == shift {
            result |= 1_u64 << bit;
        }
        bit += 1;
    }
    result
}

#[inline]
fn swap(word: u64, shift: u32, mask: u64) -> u64 {
    let moved = (word ^ (word >> shift)) & mask;
    word ^ moved ^ (moved << shift)
}

#[inline]
fn mx(x: u64) -> u64 {
    swap(swap(swap(x, 1, mask(1)), 4, mask(4)), 16, mask(16))
}
#[inline]
pub(in crate::hashlife) fn transpose(x: u64) -> u64 {
    swap(
        swap(swap(x, 1, transpose_mask(1)), 4, transpose_mask(4)),
        16,
        transpose_mask(16),
    )
}

#[cfg(all(test, feature = "authoritative-d4"))]
/// Pull back a complete MSB-first 8×8 Morton corner without opening cells.
#[inline]
pub(in crate::hashlife) fn framed_corner(word: u64, frame: crate::hashlife::Symmetry) -> u64 {
    use crate::hashlife::Symmetry;
    match frame {
        Symmetry::Identity => word,
        Symmetry::Rotate90 => mx(transpose(word)).reverse_bits(),
        Symmetry::Rotate180 => word.reverse_bits(),
        Symmetry::Rotate270 => mx(transpose(word)),
        Symmetry::MirrorX => mx(word),
        Symmetry::MirrorXRotate90 => transpose(word).reverse_bits(),
        Symmetry::MirrorXRotate180 => mx(word).reverse_bits(),
        Symmetry::MirrorXRotate270 => transpose(word),
    }
}

const fn spread3(value: usize) -> usize {
    (value & 1) | ((value & 2) << 1) | ((value & 4) << 2)
}
const fn row_table() -> [u64; 256] {
    let mut table = [0; 256];
    let mut row = 0;
    while row < 256 {
        let mut x = 0;
        while x < 8 {
            if row & (1 << x) != 0 {
                table[row] |= 1_u64 << (21 - spread3(x));
            }
            x += 1;
        }
        row += 1;
    }
    table
}
const ROW_MORTON: [u64; 256] = row_table();

/// Row-major input has its northwest cell at bit zero.
pub(in crate::hashlife) fn row_major_to_morton(bits: u64) -> u64 {
    let mut result = 0;
    for y in 0..8 {
        let row = usize::from(bits.to_le_bytes()[y]);
        result |= ROW_MORTON[row] << (42 - 2 * spread3(y));
    }
    result
}

/// Expand each shallow Morton digit into a uniform square in the 8×8 tile.
/// Replication preserves unsigned order, orientations, and exact ties.
#[cfg(feature = "authoritative-d4")]
pub(in crate::hashlife) fn expand_shallow_morton(word: u64, level: u32) -> u64 {
    debug_assert!((1..=3).contains(&level));
    match level {
        1 => {
            let bits = word >> 60;
            let lanes = (bits & 1) | ((bits & 2) << 15) | ((bits & 4) << 30) | ((bits & 8) << 45);
            lanes * 0xffff
        }
        2 => {
            let bits = word >> 48;
            let bits = (bits | (bits << 24)) & 0x0000_00ff_0000_00ff;
            let bits = (bits | (bits << 12)) & 0x000f_000f_000f_000f;
            let bits = (bits | (bits << 6)) & 0x0303_0303_0303_0303;
            let lanes = (bits | (bits << 3)) & 0x1111_1111_1111_1111;
            lanes * 0xf
        }
        _ => word,
    }
}

pub(super) fn scalar(word: u64) -> TileMinimum {
    let t = transpose(word);
    let a = mx(word);
    let c = mx(t);
    // Prototype order is forward; swap quarter-turn labels for pullback.
    let words = [
        word,
        c.reverse_bits(),
        word.reverse_bits(),
        c,
        a,
        t.reverse_bits(),
        a.reverse_bits(),
        t,
    ];
    let mut minimum = u64::MAX;
    let mut ties = 0_u8;
    for (i, candidate) in words.into_iter().enumerate() {
        if candidate < minimum {
            minimum = candidate;
            ties = 0;
        }
        if candidate == minimum {
            ties |= 1 << i;
        }
    }
    TileMinimum {
        word: minimum,
        ties,
    }
}

/// Normalize a real input slice without touching the inactive output tail.
pub(super) fn normalize_scalar(input: &[u64], output: &mut [TileMinimum]) {
    assert!(output.len() >= input.len());
    for (word, result) in input.iter().zip(output) {
        *result = scalar(*word);
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) fn normalize_neon(input: &[u64], output: &mut [TileMinimum]) {
    assert!(output.len() >= input.len());
    let mut lane = 0;
    while lane + 1 < input.len() {
        // SAFETY: AArch64 guarantees NEON and the two-element slices are in bounds.
        let pair = unsafe { neon_pair([input[lane], input[lane + 1]]) };
        output[lane..lane + 2].copy_from_slice(&pair);
        lane += 2;
    }
    normalize_scalar(&input[lane..], &mut output[lane..]);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
/// # Safety
/// The CPU must support NEON; `input` supplies both initialized vector lanes.
unsafe fn neon_pair(input: [u64; 2]) -> [TileMinimum; 2] {
    use crate::RequiredExt;
    use std::arch::aarch64::{
        vandq_u64, vbslq_u64, vceqq_u64, vcgtq_u64, vdupq_n_u64, veorq_u64, vgetq_lane_u64,
        vld1q_u64, vorrq_u64, vrbitq_u8, vreinterpretq_u8_u64, vreinterpretq_u64_u8, vrev64q_u8,
        vshlq_n_u64, vshrq_n_u64,
    };
    macro_rules! sw {
        ($x:expr, $s:literal, $m:expr) => {{
            let t = vandq_u64(veorq_u64($x, vshrq_n_u64::<$s>($x)), vdupq_n_u64($m));
            veorq_u64(veorq_u64($x, t), vshlq_n_u64::<$s>(t))
        }};
    }
    macro_rules! mxv {
        ($x:expr) => {{
            let x = sw!($x, 1, mask(1));
            let x = sw!(x, 4, mask(4));
            sw!(x, 16, mask(16))
        }};
    }
    macro_rules! trv {
        ($x:expr) => {{
            let x = sw!($x, 1, transpose_mask(1));
            let x = sw!(x, 4, transpose_mask(4));
            sw!(x, 16, transpose_mask(16))
        }};
    }
    macro_rules! reverse {
        ($x:expr) => {
            vreinterpretq_u64_u8(vrev64q_u8(vrbitq_u8(vreinterpretq_u8_u64($x))))
        };
    }
    macro_rules! minv {
        ($a:expr, $b:expr) => {
            vbslq_u64(vcgtq_u64($a, $b), $b, $a)
        };
    }
    // SAFETY: `input` holds two valid initialized u64 values.
    let x = unsafe { vld1q_u64(input.as_ptr()) };
    let t = trv!(x);
    let a = mxv!(x);
    let c = mxv!(t);
    let words = [
        x,
        reverse!(c),
        reverse!(x),
        c,
        a,
        reverse!(t),
        reverse!(a),
        t,
    ];
    let minimum = minv!(
        minv!(minv!(words[0], words[1]), minv!(words[2], words[3])),
        minv!(minv!(words[4], words[5]), minv!(words[6], words[7]))
    );
    let mut ties = vdupq_n_u64(0);
    for (i, word) in words.into_iter().enumerate() {
        ties = vorrq_u64(
            ties,
            vandq_u64(vdupq_n_u64(1_u64 << i), vceqq_u64(minimum, word)),
        );
    }
    [
        TileMinimum {
            word: vgetq_lane_u64::<0>(minimum),
            ties: u8::try_from(vgetq_lane_u64::<0>(ties)).or_invariant("eight-bit tie mask"),
        },
        TileMinimum {
            word: vgetq_lane_u64::<1>(minimum),
            ties: u8::try_from(vgetq_lane_u64::<1>(ties)).or_invariant("eight-bit tie mask"),
        },
    ]
}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "aarch64")]
    use super::normalize_neon;
    use super::{TileMinimum, normalize_scalar, row_major_to_morton};
    #[cfg(feature = "authoritative-d4")]
    use super::{expand_shallow_morton, scalar};
    use crate::hashlife::Symmetry;

    fn index(x: usize, y: usize) -> usize {
        let mut result = 0;
        for bit in (0..3).rev() {
            result = (result << 2) | (((y >> bit) & 1) << 1) | ((x >> bit) & 1);
        }
        63 - result
    }
    fn oracle(word: u64) -> TileMinimum {
        let mut best = u64::MAX;
        let mut ties = 0;
        for (i, action) in Symmetry::ALL.into_iter().enumerate() {
            let mut candidate = 0;
            for y in 0..8 {
                for x in 0..8 {
                    let (sx, sy) = action.transform_coords(x, y, 7);
                    candidate |= ((word >> index(sx, sy)) & 1) << index(x, y);
                }
            }
            if candidate < best {
                best = candidate;
                ties = 0;
            }
            if candidate == best {
                ties |= 1 << i;
            }
        }
        TileMinimum { word: best, ties }
    }
    #[cfg(feature = "authoritative-d4")]
    #[test]
    fn expanded_shallow_words_match_coordinate_oracle_exhaustively() {
        for level in 1..=2_u32 {
            let side = 1_usize << level;
            let patterns = 1_u32 << (side * side);
            let scale = 8 / side;
            for bits in 0..patterns {
                let mut source = 0_u64;
                let mut expected = 0_u64;
                for y in 0..side {
                    for x in 0..side {
                        if bits & (1 << (y * side + x)) != 0 {
                            let mut morton = 0;
                            for bit in (0..level).rev() {
                                morton = (morton << 2) | (((y >> bit) & 1) << 1) | ((x >> bit) & 1);
                            }
                            source |= 1_u64 << (63 - morton);
                            for dy in 0..scale {
                                for dx in 0..scale {
                                    expected |= 1_u64 << index(x * scale + dx, y * scale + dy);
                                }
                            }
                        }
                    }
                }
                let expanded = expand_shallow_morton(source, level);
                assert_eq!(expanded, expected, "level={level} bits={bits:#x}");
                assert_eq!(
                    scalar(expanded),
                    oracle(expected),
                    "level={level} bits={bits:#x}"
                );
            }
        }
    }

    #[test]
    fn packed_scalar_and_native_match_coordinate_oracle_and_leave_tail() {
        let mut input = Vec::new();
        for bits in 0_u32..65536 {
            let mut word = 0;
            for y in 0..4 {
                for x in 0..4 {
                    if bits & (1 << (y * 4 + x)) != 0 {
                        word |= 1 << index(x, y);
                    }
                }
            }
            input.push(word);
        }
        input.extend([0, u64::MAX, 0x0123_4567_89ab_cdef]);
        let mut state = 77_u64;
        for _ in 0..4096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let morton = row_major_to_morton(state);
            for y in 0..8 {
                for x in 0..8 {
                    assert_eq!((morton >> index(x, y)) & 1, (state >> (8 * y + x)) & 1);
                }
            }
            input.push(morton);
        }
        let mut expected = vec![TileMinimum::default(); input.len() + 1];
        expected[input.len()] = TileMinimum { word: 3, ties: 7 };
        normalize_scalar(&input, &mut expected);
        for (word, actual) in input.iter().zip(&expected) {
            assert_eq!(*actual, oracle(*word));
        }
        assert_eq!(expected[input.len()], TileMinimum { word: 3, ties: 7 });
        #[cfg(target_arch = "aarch64")]
        {
            let mut actual = vec![TileMinimum::default(); input.len() + 1];
            actual[input.len()] = TileMinimum { word: 3, ties: 7 };
            normalize_neon(&input, &mut actual);
            assert_eq!(actual, expected);
        }
    }
}
