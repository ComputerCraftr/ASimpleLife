//! Experimental replacement for the joined 16x16 path only.
//! The spatial jump also reuses two joined steps ahead of the two-tick crop.
//! The source-linked scalar proof covers the joined step and centered crop.
//! The separate checked explicit-exterior APIs remain in the baseline donor.

use crate::hashlife::kernels::scalar_h1;

const COL0: u64 = 0x0101_0101_0101_0101;
const COL7: u64 = 0x8080_8080_8080_8080;
const BORDER: u64 = 0xff81_8181_8181_81ff;

// Add seven parallel one-bit neighbor contributions, saturating each lane at
// four. `horizontal`, `vertical`, and `diagonal` are already seam-aligned.
fn joined_tile(tile: u64, horizontal: u64, vertical: u64, diagonal: u64) -> u64 {
    let h1 = scalar_h1(tile);
    let [mut a, mut b, mut c] = h1.counts;
    let neighbors = [
        horizontal,
        horizontal << 8,
        horizontal >> 8,
        vertical,
        (vertical << 1) & !COL0,
        (vertical >> 1) & !COL7,
        diagonal,
    ];
    for contribution in neighbors {
        let carry = a & contribution;
        a ^= contribution;
        let carry2 = b & carry;
        b ^= carry;
        c |= carry2;
        a &= !c;
        b &= !c;
    }
    h1.interior | (BORDER & !c & b & (a | h1.outer))
}

// The only exterior admitted here is the zero-filled 16x16 exterior. The
// requested center crop cannot depend on it in one or two Life steps.
fn joined_step(children: [u64; 4]) -> [u64; 4] {
    let [nw, ne, sw, se] = children;
    [
        joined_tile(nw, (ne & COL0) << 7, sw << 56, se << 63),
        joined_tile(ne, (nw & COL7) >> 7, se << 56, (sw & (1 << 7)) << 49),
        joined_tile(sw, (se & COL0) << 7, nw >> 56, (ne & (1 << 56)) >> 49),
        joined_tile(se, (sw & COL7) >> 7, ne >> 56, nw >> 63),
    ]
}

/// Experimental ABI-compatible candidate; unsupported horizons fail closed.
pub(super) fn separator_center_16_candidate(mut children: [u64; 4], ticks: u8) -> Option<u64> {
    if ticks != 1 && ticks != 2 {
        return None;
    }
    for _ in 0..ticks {
        children = joined_step(children);
    }
    let mut center = 0_u64;
    for y in 0..8 {
        let quadrant = (y / 4) * 2;
        let row = (y + 4) % 8;
        let left = (children[quadrant] >> (row * 8 + 4)) & 15;
        let right = (children[quadrant + 1] >> (row * 8)) & 15;
        center |= (left | (right << 4)) << (y * 8);
    }
    Some(center)
}

#[cfg(feature = "spatial-jump")]
pub(super) fn four_tick_center(words: [u64; 4]) -> Option<u64> {
    separator_center_16_candidate(joined_step(joined_step(words)), 2)
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "spatial-jump")]
    use super::four_tick_center;
    use super::{joined_tile, separator_center_16_candidate};

    fn get(tiles: [u64; 4], x: usize, y: usize) -> u64 {
        (tiles[(y / 8) * 2 + x / 8] >> ((y % 8) * 8 + x % 8)) & 1
    }

    fn put(tiles: &mut [u64; 4], x: usize, y: usize) {
        tiles[(y / 8) * 2 + x / 8] |= 1 << ((y % 8) * 8 + x % 8);
    }

    fn reference(mut tiles: [u64; 4], ticks: u8) -> u64 {
        for _ in 0..ticks {
            let mut next = [0; 4];
            for y in 0_usize..16 {
                for x in 0_usize..16 {
                    let mut count = 0;
                    for dy in -1_isize..=1 {
                        for dx in -1_isize..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            if let (Some(nx), Some(ny)) =
                                (x.checked_add_signed(dx), y.checked_add_signed(dy))
                                && nx < 16
                                && ny < 16
                            {
                                count += get(tiles, nx, ny);
                            }
                        }
                    }
                    if count == 3 || (count == 2 && get(tiles, x, y) != 0) {
                        put(&mut next, x, y);
                    }
                }
            }
            tiles = next;
        }
        let mut center = 0;
        for y in 0..8 {
            for x in 0..8 {
                center |= get(tiles, x + 4, y + 4) << (y * 8 + x);
            }
        }
        center
    }

    #[test]
    fn random_and_exhaustive_corner_against_grid() {
        let mut seed = 0x8273_41ac_92de_f105_u64;
        for _ in 0..1024 {
            let mut tiles = [0; 4];
            for tile in &mut tiles {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *tile = seed;
            }
            #[cfg(feature = "spatial-jump")]
            assert_eq!(four_tick_center(tiles), Some(reference(tiles, 4)));
            for ticks in 1..=2 {
                assert_eq!(
                    separator_center_16_candidate(tiles, ticks),
                    Some(reference(tiles, ticks))
                );
            }
        }
        for bits in 0..512_u16 {
            let mut tiles = [0; 4];
            for y in 0..3 {
                for x in 0..3 {
                    if bits & (1 << (y * 3 + x)) != 0 {
                        put(&mut tiles, x + 6, y + 6);
                    }
                }
            }
            #[cfg(feature = "spatial-jump")]
            assert_eq!(four_tick_center(tiles), Some(reference(tiles, 4)));
            for ticks in 1..=2 {
                assert_eq!(
                    separator_center_16_candidate(tiles, ticks),
                    Some(reference(tiles, ticks))
                );
            }
        }
        assert_eq!(separator_center_16_candidate([0; 4], 0), None);
        assert_eq!(separator_center_16_candidate([0; 4], 3), None);
    }

    #[test]
    fn omitting_diagonal_changes_a_corner_birth() {
        let nw = (1_u64 << 62) | (1_u64 << 55);
        let correct = joined_tile(nw, 0, 0, 1_u64 << 63);
        let wrong = joined_tile(nw, 0, 0, 0);
        assert_ne!(correct & (1_u64 << 63), 0);
        assert_eq!(wrong & (1_u64 << 63), 0);
        assert_ne!(
            separator_center_16_candidate([nw, 0, 0, 1], 1).map(|v| v & (1 << 27)),
            Some(0)
        );
    }
    #[test]
    fn all_d4_frames_match_original_and_grid() {
        let mut seed = 0x1f03_72aa_4108_4dd1_u64;
        for _ in 0..128 {
            let mut tiles = [0; 4];
            for tile in &mut tiles {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *tile = seed;
            }
            for reflection in [false, true] {
                for rotation in 0..4 {
                    let mut transformed = [0; 4];
                    for y in 0..16 {
                        for x in 0..16 {
                            let (mut xx, mut yy) = (if reflection { 15 - x } else { x }, y);
                            for _ in 0..rotation {
                                (xx, yy) = (15 - yy, xx);
                            }
                            if get(tiles, x, y) != 0 {
                                put(&mut transformed, xx, yy);
                            }
                        }
                    }
                    for ticks in 1..=2 {
                        let result = separator_center_16_candidate(transformed, ticks);
                        assert_eq!(result, Some(reference(transformed, ticks)));
                        assert_eq!(
                            result,
                            super::super::separator::separator_center_16(transformed, ticks)
                        );
                    }
                }
            }
        }
    }
}
