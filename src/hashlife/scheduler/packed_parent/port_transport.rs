//! Checked labelled local actions used by bounded source-side contraction.
//!
//! Actions retain physical direction labels, observer identity and forward
//! time. No lattice/group candidate is trusted without this local check.

const DIRECTIONS: [(i8, i8); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
];

// One 12-cycle of h(z) = (8z + 15)/(8z + 18) on the projective line
// over F23. Consecutive entries retain the three-sector lift of a
// four-channel chart rotation.
const ENCODED_CYCLE: [u8; 12] = [0, 20, 13, 17, 8, 22, 3, 19, 16, 15, 23, 1];

/// Validate the complete ordered labels and retain their sector. The four
/// returned indices name the actual guarded glider channels. No physical
/// adjacency or observer property follows from this decoding.
pub(super) fn encoded_chart(frame: [u8; 4]) -> Option<(u8, [u8; 4])> {
    let offset = ENCODED_CYCLE.iter().position(|&label| label == frame[0])?;
    if !(0..4).all(|i| frame[i] == ENCODED_CYCLE[(offset + i) % 12]) {
        return None;
    }
    let chart = std::array::from_fn(|i| u8::try_from((offset + i) % 4).unwrap_or(u8::MAX));
    Some((u8::try_from(offset).ok()?, chart))
}

fn action_direction(action: u8, direction: usize) -> Option<usize> {
    let (mut x, mut y) = *DIRECTIONS.get(direction)?;
    if action >= 8 {
        return None;
    }
    if action & 1 != 0 {
        x = -x;
    }
    for _ in 0..action / 2 {
        (x, y) = (-y, x);
    }
    DIRECTIONS.iter().position(|point| *point == (x, y))
}

pub(super) fn action(action: u8) -> Option<[u8; 8]> {
    let mut map = [0; 8];
    for (index, out) in map.iter_mut().enumerate() {
        *out = u8::try_from(action_direction(action, index)?).ok()?;
    }
    Some(map)
}

fn inverse(map: [u8; 8]) -> Option<[u8; 8]> {
    let mut result = [u8::MAX; 8];
    for (i, &target) in map.iter().enumerate() {
        let slot = result.get_mut(usize::from(target))?;
        if *slot != u8::MAX {
            return None;
        }
        *slot = u8::try_from(i).ok()?;
    }
    Some(result)
}

/// In coordinate-function order: g_R ∘ s ∘ g_L⁻¹. This checks only
/// the labelled neighbour permutation; callers must bind the center, time,
/// actual source, edge incidence and observer separately.
pub(super) fn transport(left: u8, seam: u8, right: u8) -> Option<[u8; 8]> {
    let left_inverse = inverse(action(left)?)?;
    let seam_map = action(seam)?;
    let right_map = action(right)?;
    let mut result = [0; 8];
    for (i, out) in result.iter_mut().enumerate() {
        *out = right_map[usize::from(seam_map[usize::from(left_inverse[i])])];
    }
    // Bijection preserves the neighbour count if the caller binds the center
    // and every direction to the corresponding local Life factor.
    inverse(result)?;
    Some(result)
}

/// Geometric precondition for a 24-label candidate, not a full certificate.
/// Labels enumerate clockwise boundary cells of [0,6]². The caller must also
/// bind source contents, edge incidence, time and observer ownership.
pub(super) fn check_seam_24(
    map: &[u8; 24],
    forward_time: bool,
    observer_from: usize,
    observer_to: usize,
) -> bool {
    if !forward_time
        || observer_from >= 24
        || observer_to >= 24
        || usize::from(map[observer_from]) != observer_to
    {
        return false;
    }
    let mut seen = [false; 24];
    for &target in map {
        let Some(slot) = seen.get_mut(usize::from(target)) else {
            return false;
        };
        if *slot {
            return false;
        }
        *slot = true;
    }
    let point = |i: usize| match i {
        0..=6 => (i, 0),
        7..=12 => (6, i - 6),
        13..=18 => (18 - i, 6),
        _ => (0, 24 - i),
    };
    // Require an actual square D4 action, not merely equal populations or
    // an abstract relabelling with the same aggregate distance histogram.
    let is_physical_action = (0..8_u8).any(|action| {
        (0..24).all(|i| {
            let (mut x, mut y) = point(i);
            if action & 1 != 0 {
                x = 6 - x;
            }
            for _ in 0..action / 2 {
                (x, y) = (6 - y, x);
            }
            (x, y) == point(usize::from(map[i]))
        })
    });
    if !is_physical_action {
        return false;
    }
    for a in 0..24 {
        for b in 0..24 {
            let (ax, ay) = point(a);
            let (bx, by) = point(b);
            let (cx, cy) = point(usize::from(map[a]));
            let (dx, dy) = point(usize::from(map[b]));
            if ax.abs_diff(bx).max(ay.abs_diff(by)) != cx.abs_diff(dx).max(cy.abs_diff(dy)) {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::check_seam_24;
    use crate::RequiredExt;

    // h(z)=(8z+15)/(8z+18), with infinity in slot 23. This is a
    // Golay-coordinate permutation; that alone does not make it physical.
    const H: [u8; 24] = [
        20, 0, 7, 19, 6, 18, 2, 5, 22, 14, 12, 9, 4, 17, 10, 23, 15, 8, 21, 16, 13, 11, 3, 1,
    ];
    const G: [u8; 24] = [
        13, 20, 5, 16, 2, 21, 7, 18, 3, 10, 4, 14, 6, 8, 12, 1, 23, 22, 11, 15, 17, 9, 19, 0,
    ];

    fn permute(word: u32, map: &[u8; 24]) -> u32 {
        (0..24).fold(0, |out, i| out | (((word >> i) & 1) << map[i]))
    }

    #[test]
    fn golay_root_is_not_a_physical_seam() {
        let identity = std::array::from_fn(|i| u8::try_from(i).or_invariant("label"));
        assert!(check_seam_24(&identity, true, 0, 0));
        assert!(!check_seam_24(&H, true, 0, 20));
        assert!(!check_seam_24(&identity, false, 0, 0));
        let mut power = identity;
        for order in 1..=12 {
            power = std::array::from_fn(|i| H[usize::from(power[i])]);
            if order == 2 {
                assert_eq!(power, G);
            }
            assert_eq!(power == identity, order == 12);
        }
        let mut words: Vec<u32> = (0..4096_u32)
            .map(|message| {
                let mut word = 0_u32;
                for i in 0..12 {
                    if message & (1 << i) != 0 {
                        word ^= 0xc75 << i;
                    }
                }
                word | ((word.count_ones() & 1) << 23)
            })
            .collect();
        words.sort_unstable();
        words.dedup();
        assert_eq!(words.len(), 4096);
        for word in &words {
            assert!(words.binary_search(&permute(*word, &H)).is_ok());
            assert!(words.binary_search(&permute(*word, &G)).is_ok());
        }
    }

    #[test]
    fn encoded_chart_retains_the_full_order_twelve_sector() {
        let mut frame = [0, 20, 13, 17];
        for offset in 0..12 {
            let (actual, chart) = super::encoded_chart(frame).or_invariant("encoded frame");
            assert_eq!(usize::from(actual), offset);
            assert_eq!(
                chart,
                std::array::from_fn(|i| u8::try_from((offset + i) % 4).or_invariant("channel"))
            );
            frame = frame.map(|label| H[usize::from(label)]);
        }
        assert_eq!(frame, [0, 20, 13, 17]);
        let mut bad = frame;
        bad.swap(1, 2);
        assert!(super::encoded_chart(bad).is_none());
        assert!(!check_seam_24(&H, true, 0, 20));
    }

    #[test]
    fn chart_labels_carry_cells_and_observer_weights() {
        // Chart relabelling is a separate disjoint-cone model, not a
        // physical lattice action. Each entire marked 5×5 chart is carried.
        fn center_after_two(mut cells: [bool; 25]) -> u8 {
            for _ in 0..2 {
                let mut next = [false; 25];
                for y in 1..4 {
                    for x in 1..4 {
                        let mut count = 0;
                        for dy in 0..3 {
                            for dx in 0..3 {
                                if dx != 1 || dy != 1 {
                                    count += usize::from(cells[(y + dy - 1) * 5 + x + dx - 1]);
                                }
                            }
                        }
                        next[y * 5 + x] = count == 3 || (count == 2 && cells[y * 5 + x]);
                    }
                }
                cells = next;
            }
            u8::from(cells[12])
        }
        let mut fixed_weight_mismatches = 0;
        for seed in 0..256_u32 {
            let charts: [[bool; 25]; 24] = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let mut value = seed.wrapping_add(
                        (u32::try_from(i).or_invariant("chart") + 1).wrapping_mul(0x9e37_79b9),
                    );
                    value ^= (u32::try_from(j).or_invariant("cell") + 1).wrapping_mul(0x85eb_ca6b);
                    value ^= value >> 16;
                    value = value.wrapping_mul(0x7feb_352d);
                    value ^= value >> 15;
                    value & 1 != 0
                })
            });
            let weights: [u8; 24] =
                std::array::from_fn(|i| u8::try_from((i * 7 + 3) % 25).or_invariant("weight"));
            let outputs = charts.map(center_after_two);
            let expected: u32 = outputs
                .iter()
                .zip(weights)
                .map(|(&b, w)| u32::from(b * w))
                .sum::<u32>()
                % 25;
            let mut map: [u8; 24] = std::array::from_fn(|i| u8::try_from(i).or_invariant("label"));
            let mut saw_fixed_mismatch = false;
            for _ in 0..12 {
                let mut moved_charts = [[false; 25]; 24];
                let mut moved_weights = [0_u8; 24];
                for i in 0..24 {
                    moved_charts[usize::from(map[i])] = charts[i];
                    moved_weights[usize::from(map[i])] = weights[i];
                }
                let actual = moved_charts.map(center_after_two);
                let carried = actual
                    .iter()
                    .zip(moved_weights)
                    .map(|(&b, w)| u32::from(b * w))
                    .sum::<u32>()
                    % 25;
                let fixed = actual
                    .iter()
                    .zip(weights)
                    .map(|(&b, w)| u32::from(b * w))
                    .sum::<u32>()
                    % 25;
                assert_eq!(carried, expected);
                saw_fixed_mismatch |= fixed != expected;
                map = std::array::from_fn(|i| H[usize::from(map[i])]);
            }
            fixed_weight_mismatches += usize::from(saw_fixed_mismatch);
        }
        assert!(fixed_weight_mismatches > 0);
    }
}
