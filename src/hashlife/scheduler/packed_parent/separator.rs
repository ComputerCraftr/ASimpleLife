//! Bounded square-port join for four 8x8 Life tiles.
//!
//! The clockwise Chebyshev port geometry is an adaptation, not imported TSP
//! code. Port labels retain their exact positions; no minimization is applied.

use crate::hashlife::kernels::scalar_h1;

const BORDER: u64 = 0xff81_8181_8181_81ff;

/// Per tile step: 36 port validations, at most 28 * 8 port probes and
/// 28 * 8 saturated-count additions, plus one `scalar_h1` invocation.
/// This is a loop bound, not a complete work or dispatch cost model.
pub(super) const SEPARATOR_PORT_PROBES_PER_TILE_BOUND: usize = 28 * 8;

// Coordinates are in the 10x10 tile-plus-halo square. The perimeter starts
// at the northwest corner and runs clockwise without duplicating corners.
fn port_index(x: usize, y: usize) -> usize {
    if y == 0 {
        x
    } else if x == 9 {
        9 + y
    } else if y == 9 {
        27 - x
    } else {
        36 - y
    }
}

/// Adds explicit external neighbor counts to H1's local counts. Counts are
/// row-major, must be zero off the boundary, and are bounded by eight.
pub(super) fn separator_step_counts_8(tile: u64, width: u8, counts: [u8; 64]) -> Option<u64> {
    if width != 1 {
        return None;
    }
    let h1 = scalar_h1(tile);
    let [mut a, mut b, mut c] = h1.counts;
    for y in 0..8 {
        for x in 0..8 {
            let count = counts[y * 8 + x];
            if count > 8 {
                return None;
            }
            if x != 0 && x != 7 && y != 0 && y != 7 {
                if count != 0 {
                    return None;
                }
                continue;
            }
            let mask = 1_u64 << (y * 8 + x);
            for n in 0..8 {
                if n < count {
                    let carry = a & mask;
                    a ^= mask;
                    let carry2 = b & carry;
                    b ^= carry;
                    c |= carry2;
                    a &= !c;
                    b &= !c;
                }
            }
        }
    }
    Some(h1.interior | (BORDER & !c & b & (a | h1.outer)))
}

/// One synchronous step with a width-one clockwise exterior alive-bit ring,
/// including all four diagonal corners. Unsupported inputs fail closed.
pub(super) fn separator_step_8(tile: u64, width: u8, ports: [u8; 36]) -> Option<u64> {
    if width != 1 || ports.iter().any(|&bit| bit > 1) {
        return None;
    }
    let mut counts = [0_u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            if x != 0 && x != 7 && y != 0 && y != 7 {
                continue;
            }
            for dy in 0..3 {
                for dx in 0..3 {
                    if dx == 1 && dy == 1 {
                        continue;
                    }
                    let px = x + dx;
                    let py = y + dy;
                    if px != 0 && px != 9 && py != 0 && py != 9 {
                        continue;
                    }
                    counts[y * 8 + x] += ports[port_index(px, py)];
                }
            }
        }
    }
    separator_step_counts_8(tile, width, counts)
}

fn port_position(index: usize) -> (usize, usize) {
    if index < 10 {
        (index, 0)
    } else if index < 19 {
        (9, index - 9)
    } else if index < 28 {
        (27 - index, 9)
    } else {
        (0, 36 - index)
    }
}

fn joined_step(children: [u64; 4]) -> Option<[u64; 4]> {
    let mut next = [0_u64; 4];
    for quadrant in 0..4 {
        let ox = (quadrant % 2) * 8;
        let oy = (quadrant / 2) * 8;
        let mut ports = [0_u8; 36];
        for (index, port) in ports.iter_mut().enumerate() {
            let (px, py) = port_position(index);
            // Add one before subtracting so coordinates stay unsigned.
            let gx = ox + px;
            let gy = oy + py;
            if (1..=16).contains(&gx) && (1..=16).contains(&gy) {
                let x = gx - 1;
                let y = gy - 1;
                let source = crate::hashlife::tile_layout::slot(2, x, y);
                *port = ((children[source] >> crate::hashlife::tile_layout::bit(x, y)) & 1) as u8;
            }
        }
        next[quadrant] = separator_step_8(children[quadrant], 1, ports)?;
    }
    Some(next)
}

/// NW, NE, SW, SE row-major 8x8 inputs; centered row-major 8x8 output.
/// Only one or two ticks are admitted. The crop is at least four cells from
/// the 16x16 exterior, so its result is independent of the omitted exterior.
pub(super) fn separator_center_16(mut children: [u64; 4], ticks: u8) -> Option<u64> {
    if ticks != 1 && ticks != 2 {
        return None;
    }
    for _ in 0..ticks {
        children = joined_step(children)?;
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

#[cfg(test)]
mod tests {
    use super::{
        port_index, port_position, separator_center_16, separator_step_8, separator_step_counts_8,
    };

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
        let mut out = 0;
        for y in 0..8 {
            for x in 0..8 {
                out |= get(tiles, x + 4, y + 4) << (y * 8 + x);
            }
        }
        out
    }

    fn transform(tiles: [u64; 4], transform: usize) -> [u64; 4] {
        let mut out = [0; 4];
        for y in 0..16 {
            for x in 0..16 {
                if get(tiles, x, y) != 0 {
                    let (mut a, mut b) = if transform >= 4 { (15 - x, y) } else { (x, y) };
                    for _ in 0..transform % 4 {
                        (a, b) = (15 - b, a);
                    }
                    put(&mut out, a, b);
                }
            }
        }
        out
    }

    #[test]
    fn random_and_d4_against_independent_grid() {
        let mut seed = 0x8273_41ac_92de_f105_u64;
        for _ in 0..128 {
            let mut tiles = [0; 4];
            for tile in &mut tiles {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *tile = seed;
            }
            for d4 in 0..8 {
                let transformed = transform(tiles, d4);
                for ticks in 1..=2 {
                    assert_eq!(
                        separator_center_16(transformed, ticks),
                        Some(reference(transformed, ticks))
                    );
                }
            }
        }
    }

    #[test]
    fn exhaustive_neighborhood_at_four_way_corner() {
        for bits in 0..512_u16 {
            let mut tiles = [0; 4];
            for y in 0..3 {
                for x in 0..3 {
                    if bits & (1 << (y * 3 + x)) != 0 {
                        put(&mut tiles, x + 6, y + 6);
                    }
                }
            }
            for ticks in 1..=2 {
                assert_eq!(
                    separator_center_16(tiles, ticks),
                    Some(reference(tiles, ticks))
                );
            }
        }
    }

    #[test]
    fn diagonal_port_changes_a_birth_and_guards_fail_closed() {
        let mut tiles = [0; 4];
        put(&mut tiles, 6, 7);
        put(&mut tiles, 7, 6);
        put(&mut tiles, 8, 8);
        assert_eq!(
            separator_center_16(tiles, 1).map(|result| result & (1 << 27)),
            Some(1 << 27)
        );
        tiles[3] = 0;
        assert_eq!(
            separator_center_16(tiles, 1).map(|result| result & (1 << 27)),
            Some(0)
        );
        assert_eq!(separator_center_16(tiles, 0), None);
        assert_eq!(separator_center_16(tiles, 3), None);
        assert_eq!(separator_step_8(0, 0, [0; 36]), None);
        let mut bad = [0; 36];
        bad[0] = 2;
        assert_eq!(separator_step_8(0, 1, bad), None);
        let mut counts = [0; 64];
        counts[9] = 1;
        assert_eq!(separator_step_counts_8(0, 1, counts), None);
        counts[9] = 0;
        counts[0] = 9;
        assert_eq!(separator_step_counts_8(0, 1, counts), None);
    }

    #[test]
    fn exterior_northwest_diagonal_port_completes_birth() {
        let tile = (1_u64 << 1) | (1_u64 << 8);
        let mut ports = [0; 36];
        assert_eq!(
            separator_step_8(tile, 1, ports).map(|next| next & 1),
            Some(0)
        );
        ports[0] = 1;
        assert_eq!(
            separator_step_8(tile, 1, ports).map(|next| next & 1),
            Some(1)
        );
    }

    #[test]
    fn clockwise_port_labels_are_bijective() {
        for index in 0..36 {
            let (x, y) = port_position(index);
            assert_eq!(port_index(x, y), index);
        }
    }
}
