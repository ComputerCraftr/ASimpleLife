//! One packed 8×8 parent to its one-tick 4×4 center, without boundary counts.

use crate::RequiredExt;

pub(super) fn step(bits: u64) -> u16 {
    let left = (bits << 1) & 0xfefe_fefe_fefe_fefe;
    let right = (bits >> 1) & 0x7f7f_7f7f_7f7f_7f7f;
    let neighbors = [
        left,
        right,
        bits << 8,
        bits >> 8,
        left << 8,
        left >> 8,
        right << 8,
        right >> 8,
    ];
    let (mut one, mut two, mut four) = (0_u64, 0_u64, 0_u64);
    for n in neighbors {
        let carry = one & n;
        one ^= n;
        let carry2 = two & carry;
        two ^= carry;
        four ^= carry2;
    }
    // Eight neighbors wraps the three-bit count to zero, which cannot pass
    // the two-or-three rule; the omitted eighth bit cannot change the result.
    let next = !four & two & (one | bits);
    let rows = (next >> 18) & 0x0000_0000_0f0f_0f0f;
    let packed =
        (rows & 0x000f) | ((rows >> 4) & 0x00f0) | ((rows >> 8) & 0x0f00) | ((rows >> 12) & 0xf000);
    u16::try_from(packed).or_invariant("four masked nibbles fit u16")
}

/// Centered one-tick successor of four row-major 8×8 quadrants. Each window
/// contains the complete one-cell halo around one disjoint 4×4 output block.
pub(super) fn step_parent(words: [u64; 4]) -> u64 {
    let mut crop = 0_u64;
    for quadrant in 0..4 {
        let x_start = 2 + (quadrant % 2) * 4;
        let y_start = 2 + (quadrant / 2) * 4;
        let mut window = 0_u64;
        for y in 0..8 {
            let source_y = y_start + y;
            let row = (source_y % 8) * 8;
            let base = (source_y / 8) * 2;
            let left = (words[base] >> row) & 255;
            let right = (words[base + 1] >> row) & 255;
            window |= (((left | (right << 8)) >> x_start) & 255) << (y * 8);
        }
        let block = u64::from(step(window));
        for y in 0..4 {
            let row = (block >> (y * 4)) & 15;
            let dest = ((quadrant / 2) * 4 + y) * 8 + (quadrant % 2) * 4;
            crop |= row << dest;
        }
    }
    crop
}

#[cfg(test)]
mod tests {
    use super::{step, step_parent};
    use crate::RequiredExt;

    fn independent(bits: u64) -> u16 {
        let mut out = 0_u16;
        for y in 2_usize..6 {
            for x in 2_usize..6 {
                let mut n = 0;
                for dy in -1_i32..=1 {
                    for dx in -1_i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = usize::try_from(i32::try_from(x).or_invariant("small x") + dx)
                            .or_invariant("interior neighbor");
                        let ny = usize::try_from(i32::try_from(y).or_invariant("small y") + dy)
                            .or_invariant("interior neighbor");
                        n += u32::from(bits & (1_u64 << (ny * 8 + nx)) != 0);
                    }
                }
                if n == 3 || (n == 2 && bits & (1_u64 << (y * 8 + x)) != 0) {
                    out |= 1_u16 << ((y - 2) * 4 + x - 2);
                }
            }
        }
        out
    }

    fn independent_parent(words: [u64; 4]) -> u64 {
        let alive = |x: usize, y: usize| -> bool {
            words[(y / 8) * 2 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0
        };
        let mut crop = 0_u64;
        for y in 4_usize..12 {
            for x in 4_usize..12 {
                let mut count = 0;
                for ny in y - 1..=y + 1 {
                    for nx in x - 1..=x + 1 {
                        if nx != x || ny != y {
                            count += u32::from(alive(nx, ny));
                        }
                    }
                }
                if count == 3 || (count == 2 && alive(x, y)) {
                    crop |= 1_u64 << ((y - 4) * 8 + x - 4);
                }
            }
        }
        crop
    }

    #[test]
    fn overlapping_windows_match_independent_parent_life() {
        let mut state = 0x6a09_e667_f3bc_c909_u64;
        for i in 0..4_096 {
            let mut words = [0; 4];
            for word in &mut words {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *word = state;
            }
            if i == 0 {
                words = [0; 4];
            }
            if i == 1 {
                words = [u64::MAX; 4];
            }
            assert_eq!(step_parent(words), independent_parent(words), "{words:?}");
        }
    }

    #[test]
    fn packed_parent_matches_independent_life() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for i in 0..4_096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bits = match i {
                0 => 0,
                1 => u64::MAX,
                _ => state,
            };
            assert_eq!(step(bits), independent(bits), "{bits:016x}");
        }
    }
}
