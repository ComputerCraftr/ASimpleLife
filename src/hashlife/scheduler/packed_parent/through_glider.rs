//! Exact four-channel, four-tick source sector in the centered crop.
//!
//! This authenticates all 1024 source cells. It is not a general glider
//! recognizer or an open-port/first-hit proof.

const PORTS: [(usize, usize); 4] = [(8, 8), (19, 8), (19, 19), (8, 19)];
const GLIDER: [(usize, usize); 5] = [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)];

fn put<const N: usize>(tiles: &mut [u64; N], side: usize, x: usize, y: usize) {
    tiles[(y / 8) * side + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
}

/// Accept exactly the 16 source masks, including the complete dead halo.
pub(super) fn solve(words: [u64; 16]) -> Option<([u64; 4], u8)> {
    let mut expected = [0_u64; 16];
    let mut crop = [0_u64; 4];
    let mut mask = 0_u8;
    for (i, (px, py)) in PORTS.into_iter().enumerate() {
        let marker_x = px + 1;
        let marker = words[(py / 8) * 4 + marker_x / 8] & (1_u64 << ((py % 8) * 8 + marker_x % 8));
        if marker == 0 {
            continue;
        }
        mask |= 1 << i;
        for (x, y) in GLIDER {
            put(&mut expected, 4, px + x, py + y);
            put(&mut crop, 2, px + x + 1 - 8, py + y + 1 - 8);
        }
    }
    (words == expected).then_some((crop, mask))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RequiredExt;
    use crate::bitgrid::BitGrid;

    #[test]
    fn centered_sector_matches_full_scalar_and_rejects_changed_halos() {
        for mask in 0_u8..16 {
            let mut words = [0_u64; 16];
            let mut cells = Vec::new();
            for (i, (px, py)) in PORTS.into_iter().enumerate() {
                if mask & (1 << i) == 0 {
                    continue;
                }
                for (x, y) in GLIDER {
                    put(&mut words, 4, px + x, py + y);
                    cells.push((
                        i64::try_from(px + x).or_invariant("x"),
                        i64::try_from(py + y).or_invariant("y"),
                    ));
                }
            }
            let (crop, actual_mask) = solve(words).or_invariant("authenticated sector");
            assert_eq!(actual_mask, mask);
            let mut grid = BitGrid::from_cells(&cells);
            for _ in 0..4 {
                grid = crate::life::step_grid(&grid);
            }
            assert_eq!(
                grid.population(),
                usize::try_from(mask.count_ones()).or_invariant("mask") * GLIDER.len()
            );
            for y in 0..32 {
                for x in 0..32 {
                    let in_crop = (8..24).contains(&x) && (8..24).contains(&y);
                    let expected = if in_crop {
                        let xx = x - 8;
                        let yy = y - 8;
                        crop[(yy / 8) * 2 + xx / 8] & (1_u64 << ((yy % 8) * 8 + xx % 8)) != 0
                    } else {
                        false
                    };
                    assert_eq!(
                        grid.get(
                            i64::try_from(x).or_invariant("x"),
                            i64::try_from(y).or_invariant("y")
                        ),
                        expected
                    );
                }
            }
            let mut bad = words;
            put(&mut bad, 4, 7, 7);
            assert!(solve(bad).is_none());
        }
    }

    #[test]
    fn sector_refuses_nonchannel_sources() {
        let acorn = [(1, 0), (3, 1), (0, 2), (1, 2), (4, 2), (5, 2), (6, 2)];
        let r_pentomino = [(1, 0), (2, 0), (0, 1), (1, 1), (1, 2)];
        for shape in [acorn.as_slice(), r_pentomino.as_slice()] {
            let mut words = [0_u64; 16];
            for &(x, y) in shape {
                put(&mut words, 4, 12 + x, 12 + y);
            }
            assert!(solve(words).is_none());
        }
        let mut rotated = [0_u64; 16];
        for (x, y) in GLIDER {
            put(&mut rotated, 4, 8 + 2 - y, 8 + x);
        }
        assert!(solve(rotated).is_none());
    }
}
