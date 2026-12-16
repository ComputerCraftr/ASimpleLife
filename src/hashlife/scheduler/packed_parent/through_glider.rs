//! Exact four-channel, four- or eight-tick source sector in the centered crop.
//!
//! This authenticates all 1024 source cells. It is not a general glider
//! recognizer or an open-port/first-hit proof.

pub(in crate::hashlife) mod physical;

pub(in crate::hashlife) const PORTS: [(usize, usize); 4] = [(8, 8), (19, 8), (19, 19), (8, 19)];
pub(in crate::hashlife) const GLIDER: [(usize, usize); 5] =
    [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)];

/// Explicit two-interval difference observation. Frames relabel the four
/// chart coordinates; they do not rotate the physical Life source. A pair of
/// encoded frames carries ordered powers of the same 12-cycle. Each power
/// maps to its four-channel rotation and retains its full sector in the result.
#[derive(Clone, Copy, Debug)]
pub(in crate::hashlife) struct Demand {
    pub(in crate::hashlife) frames: [[u8; 4]; 2],
    pub(in crate::hashlife) covector: [i16; 4],
    pub(in crate::hashlife) modulus: u16,
    pub(in crate::hashlife) prior: u16,
    pub(in crate::hashlife) physical_seam: [u8; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) struct FirstHit {
    pub(in crate::hashlife) source_mask: u8,
    pub(in crate::hashlife) values: [u16; 2],
    pub(in crate::hashlife) no_hit_masks: [u16; 2],
    pub(in crate::hashlife) first_hit: Option<u8>,
    /// Ordered powers and their composition in the twelve-sector encoding.
    pub(in crate::hashlife) encoded_powers: Option<[u8; 3]>,
}

fn chart_is_dihedral(frame: [u8; 4]) -> bool {
    (0..4_u8).any(|rotation| {
        (0..4).all(|i| frame[i] == (u8::try_from(i).unwrap_or(u8::MAX) + rotation) % 4)
            || (0..4).all(|i| frame[i] == (rotation + 4 - u8::try_from(i).unwrap_or(u8::MAX)) % 4)
    })
}

fn chart_frame(frame: [u8; 4]) -> Option<[u8; 4]> {
    if chart_is_dihedral(frame) {
        Some(frame)
    } else {
        super::port_transport::encoded_chart(frame).map(|(_, chart)| chart)
    }
}

#[derive(Clone, Copy)]
struct Continuation {
    channels: u8,
    prior: u16,
}

fn apply_interval(state: Continuation, frame: [u8; 4], demand: Demand) -> Continuation {
    let mut channels = 0_u8;
    let mut observation = 0_i32;
    for (i, &source) in frame.iter().enumerate() {
        let value = (state.channels >> source) & 1;
        channels |= value << i;
        observation += i32::from(value) * i32::from(demand.covector[i]);
    }
    let prior = (i32::from(state.prior) + observation).rem_euclid(i32::from(demand.modulus));
    Continuation {
        channels,
        prior: u16::try_from(prior).unwrap_or(0),
    }
}

/// Authenticate the exact source and bounded two-interval observation before
/// any successor construction. Unsupported physical seams and marked
/// observers outside the difference-covector sector refuse.
pub(in crate::hashlife) fn authenticate_demand(words: [u64; 16], demand: Demand) -> Option<u8> {
    let encoded = demand.frames.map(super::port_transport::encoded_chart);
    if encoded[0].is_some() != encoded[1].is_some() {
        return None;
    }
    if demand.physical_seam != [0, 1, 2, 3]
        || demand.modulus < 2
        || demand.modulus > 256
        || !demand.modulus.is_power_of_two()
        || demand.prior == 0
        || demand.prior >= demand.modulus
        || demand
            .frames
            .into_iter()
            .any(|frame| chart_frame(frame).is_none())
        || demand
            .covector
            .iter()
            .map(|&v| i32::from(v))
            .sum::<i32>()
            .rem_euclid(i32::from(demand.modulus))
            != 0
    {
        return None;
    }
    authenticate(words)
}

pub(super) fn first_hit(words: [u64; 16], demand: Demand) -> Option<FirstHit> {
    let source_mask = authenticate_demand(words, demand)?;
    let frames = [
        chart_frame(demand.frames[0])?,
        chart_frame(demand.frames[1])?,
    ];
    let mut no_hit_masks = [0_u16; 2];
    let mut source_values = None;
    for mask in 0_u8..16 {
        let initial = Continuation {
            channels: mask,
            prior: demand.prior,
        };
        let first = apply_interval(initial, frames[0], demand);
        let second = if first.prior == 0 {
            no_hit_masks[0] |= 1_u16 << mask;
            let next = apply_interval(first, frames[1], demand);
            if next.prior == 0 {
                no_hit_masks[1] |= 1_u16 << mask;
            }
            Some(next.prior)
        } else {
            None
        };
        if mask == source_mask {
            // The receipt also exposes the second residue when the first
            // interval hit. Pull that independent observation through the
            // composed frame without admitting it to the no-hit continuation.
            let last = second.unwrap_or_else(|| {
                let composed = std::array::from_fn(|i| frames[0][usize::from(frames[1][i])]);
                apply_interval(
                    Continuation {
                        channels: mask,
                        prior: first.prior,
                    },
                    composed,
                    demand,
                )
                .prior
            });
            source_values = Some([first.prior, last]);
        }
    }
    let values = source_values?;
    Some(FirstHit {
        source_mask,
        values,
        no_hit_masks,
        first_hit: values
            .iter()
            .position(|&v| v != 0)
            .and_then(|v| u8::try_from(v).ok()),
        encoded_powers: match demand.frames.map(super::port_transport::encoded_chart) {
            [Some((a, _)), Some((b, _))] => Some([a, b, (a + b) % 12]),
            _ => None,
        },
    })
}

fn put<const N: usize>(tiles: &mut [u64; N], side: usize, x: usize, y: usize) {
    tiles[crate::hashlife::tile_layout::slot(side, x, y)] |=
        1_u64 << crate::hashlife::tile_layout::bit(x, y);
}

/// Accept exactly the 16 source masks, including the complete dead halo.
fn authenticate(words: [u64; 16]) -> Option<u8> {
    let mut expected = [0_u64; 16];
    let mut mask = 0_u8;
    for (i, (px, py)) in PORTS.into_iter().enumerate() {
        let marker_x = px + 1;
        let marker = words[crate::hashlife::tile_layout::slot(4, marker_x, py)]
            & (1_u64 << crate::hashlife::tile_layout::bit(marker_x, py));
        if marker == 0 {
            continue;
        }
        mask |= 1 << i;
        for (x, y) in GLIDER {
            put(&mut expected, 4, px + x, py + y);
        }
    }
    (words == expected).then_some(mask)
}

pub(in crate::hashlife) fn solve(words: [u64; 16], ticks: u8) -> Option<([u64; 4], u8)> {
    let shift = match ticks {
        4 => 1,
        8 => 2,
        _ => return None,
    };
    let mask = authenticate(words)?;
    let mut crop = [0_u64; 4];
    for (i, (px, py)) in PORTS.into_iter().enumerate() {
        if mask & (1 << i) == 0 {
            continue;
        }
        for (x, y) in GLIDER {
            put(&mut crop, 2, px + x + shift - 8, py + y + shift - 8);
        }
    }
    Some((crop, mask))
}

#[cfg(test)]
mod tests {
    use super::super::{HashLifeEngine, NodeId, tile_node};
    use super::{
        Continuation, Demand, GLIDER, PORTS, apply_interval, first_hit, physical, put, solve,
    };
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
            for ticks in [4, 8] {
                let (crop, actual_mask) = solve(words, ticks).or_invariant("authenticated sector");
                assert_eq!(actual_mask, mask);
                let mut grid = BitGrid::from_cells(&cells);
                for _ in 0..ticks {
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
            }
            let mut bad = words;
            put(&mut bad, 4, 7, 7);
            assert!(solve(bad, 4).is_none());
            assert!(solve(bad, 8).is_none());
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
            assert!(solve(words, 4).is_none());
        }
        let mut rotated = [0_u64; 16];
        for (x, y) in GLIDER {
            put(&mut rotated, 4, 8 + 2 - y, 8 + x);
        }
        assert!(solve(rotated, 4).is_none());
    }

    #[test]
    fn ordered_demand_restricts_no_hit_and_rejects_unbound_marks() {
        let mut source = [0_u64; 16];
        for (x, y) in GLIDER {
            put(&mut source, 4, 8 + x, 8 + y);
        }
        let demand = Demand {
            frames: [[3, 0, 1, 2], [1, 0, 3, 2]],
            covector: [1, -1, 0, 0],
            modulus: 2,
            prior: 1,
            physical_seam: [0, 1, 2, 3],
        };
        let forward = first_hit(source, demand).or_invariant("source-bound forward demand");
        let mut reversed = demand;
        reversed.frames.swap(0, 1);
        let reverse = first_hit(source, reversed).or_invariant("source-bound reverse demand");
        assert_eq!(
            (forward.source_mask, forward.values, forward.first_hit),
            (1, [0, 1], Some(1))
        );
        assert_eq!((reverse.values, reverse.first_hit), ([0, 0], None));
        assert_ne!(forward.no_hit_masks[1], reverse.no_hit_masks[1]);
        // Reverse must start from the raw inlet universe, rather than from
        // the forward no-hit restriction. Both orders retain the same prior.
        let raw_reverse = reverse.no_hit_masks[0];
        let filtered_reverse = raw_reverse & forward.no_hit_masks[0];
        assert_eq!(forward.no_hit_masks[0], 0x55aa);
        assert_eq!(raw_reverse, 0x6666);
        assert_eq!(filtered_reverse, 0x4422);
        assert_eq!(raw_reverse & !forward.no_hit_masks[0], 0x2244);
        let mut wrong = demand;
        wrong.physical_seam.swap(0, 1);
        assert!(first_hit(source, wrong).is_none());
        wrong = demand;
        wrong.covector = [1, 0, 0, 0];
        assert!(first_hit(source, wrong).is_none());
        wrong = demand;
        wrong.prior = 0;
        assert!(first_hit(source, wrong).is_none());
        wrong = demand;
        wrong.frames[0] = [0, 1, 3, 2];
        assert!(first_hit(source, wrong).is_none());
        let mut bad = source;
        put(&mut bad, 4, 7, 7);
        assert!(first_hit(bad, demand).is_none());

        // Sum-zero weights do not identify Boolean complements modulo eight.
        let mut complement = [0_u64; 16];
        for (px, py) in PORTS.into_iter().skip(1) {
            for (x, y) in GLIDER {
                put(&mut complement, 4, px + x, py + y);
            }
        }
        let mut mod8 = demand;
        mod8.frames = [[0, 1, 2, 3], [0, 1, 2, 3]];
        mod8.modulus = 8;
        let left = first_hit(source, mod8).or_invariant("source mask one");
        let right = first_hit(complement, mod8).or_invariant("complement source");
        assert_eq!((left.values[0], right.values[0]), (2, 0));
        assert_ne!(left.source_mask, right.source_mask);
    }

    #[test]
    fn encoded_sector_does_not_authorize_a_different_physical_placement() {
        let mut source = [0_u64; 16];
        let mut displaced = [0_u64; 16];
        for (x, y) in GLIDER {
            put(&mut source, 4, 8 + x, 8 + y);
            put(&mut displaced, 4, 9 + x, 8 + y);
        }
        let base = Demand {
            frames: [[0, 20, 13, 17]; 2],
            covector: [1, -1, 0, 0],
            modulus: 4,
            prior: 1,
            physical_seam: [0, 1, 2, 3],
        };
        let mut sector_four = base;
        sector_four.frames = [[8, 22, 3, 19]; 2];
        let zero = first_hit(source, base).or_invariant("sector zero admitted");
        let four = first_hit(source, sector_four).or_invariant("sector four admitted");
        assert_eq!(
            (
                zero.source_mask,
                zero.values,
                zero.no_hit_masks,
                zero.first_hit
            ),
            (
                four.source_mask,
                four.values,
                four.no_hit_masks,
                four.first_hit
            )
        );
        assert_eq!(zero.encoded_powers, Some([0, 0, 0]));
        assert_eq!(four.encoded_powers, Some([4, 4, 8]));
        assert!(first_hit(displaced, base).is_none());
        assert!(first_hit(displaced, sector_four).is_none());
        sector_four.physical_seam.swap(0, 1);
        assert!(first_hit(source, sector_four).is_none());
    }

    #[test]
    fn composed_receipt_carries_prior_and_rejects_reflected_placement() {
        let mut source = [0_u64; 16];
        let mut reflected = [0_u64; 16];
        for (x, y) in GLIDER {
            put(&mut source, 4, 8 + x, 8 + y);
            put(&mut reflected, 4, 8 + 2 - x, 8 + y);
        }
        let demand = Demand {
            frames: [[1, 2, 3, 0], [0, 3, 2, 1]],
            covector: [1, -1, 0, 0],
            modulus: 8,
            prior: 1,
            physical_seam: [0, 1, 2, 3],
        };
        let receipt = first_hit(source, demand).or_invariant("source-bound demand");
        assert_eq!((receipt.values, receipt.first_hit), ([1, 0], Some(0)));
        let first = apply_interval(
            Continuation {
                channels: 1,
                prior: 1,
            },
            demand.frames[0],
            demand,
        );
        assert_eq!((first.channels, first.prior), (8, 1));
        let correct = apply_interval(first, demand.frames[1], demand);
        assert_eq!((correct.channels, correct.prior), (2, 0));
        let wrong_order = apply_interval(
            Continuation {
                channels: 1,
                prior: first.prior,
            },
            [3, 2, 1, 0],
            demand,
        );
        assert_eq!((wrong_order.channels, wrong_order.prior), (8, 1));
        let wrong_prior = apply_interval(
            Continuation {
                channels: first.channels,
                prior: 0,
            },
            demand.frames[1],
            demand,
        );
        assert_ne!(wrong_prior.prior, correct.prior);
        let mut reversed = demand;
        reversed.frames.swap(0, 1);
        let reverse_receipt = first_hit(source, reversed).or_invariant("reverse-order demand");
        assert_eq!(
            (reverse_receipt.values, reverse_receipt.first_hit),
            ([2, 2], Some(0))
        );
        assert!(first_hit(reflected, demand).is_none());
        let mut wrong_frame = demand;
        wrong_frame.frames[1] = [0, 1, 3, 2];
        assert!(first_hit(source, wrong_frame).is_none());
        let mut wrong_seam = demand;
        wrong_seam.physical_seam.swap(0, 1);
        assert!(first_hit(source, wrong_seam).is_none());
    }

    #[test]
    fn all_chart_pairs_match_independent_ordered_no_hit_reference() {
        let charts: [[u8; 4]; 8] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let value = if i < 4 { (j + i) % 4 } else { (i + 4 - j) % 4 };
                u8::try_from(value).or_invariant("chart")
            })
        });
        let reference = |mask: u8, frames: [[u8; 4]; 2]| {
            let mut values = [0_u16; 2];
            let mut labels: [i32; 4] = std::array::from_fn(|i| i32::from((mask >> i) & 1));
            let mut prior = 1_i32;
            for step in 0..2 {
                let old = labels;
                for i in 0..4 {
                    labels[i] = old[usize::from(frames[step][i])];
                }
                prior = (prior + labels[0] - labels[1]).rem_euclid(4);
                values[step] = u16::try_from(prior).or_invariant("residue");
            }
            values
        };
        for left in charts {
            for right in charts {
                let frames = [left, right];
                let demand = Demand {
                    frames,
                    covector: [1, -1, 0, 0],
                    modulus: 4,
                    prior: 1,
                    physical_seam: [0, 1, 2, 3],
                };
                let mut expected_no_hit = [0_u16; 2];
                for candidate in 0_u8..16 {
                    let values = reference(candidate, frames);
                    if values[0] == 0 {
                        expected_no_hit[0] |= 1 << candidate;
                        if values[1] == 0 {
                            expected_no_hit[1] |= 1 << candidate;
                        }
                    }
                }
                for mask in 0_u8..16 {
                    let mut words = [0_u64; 16];
                    for (i, (px, py)) in PORTS.into_iter().enumerate() {
                        if mask & (1 << i) != 0 {
                            for (x, y) in GLIDER {
                                put(&mut words, 4, px + x, py + y);
                            }
                        }
                    }
                    let hit = first_hit(words, demand).or_invariant("admitted source");
                    let expected = reference(mask, frames);
                    assert_eq!(hit.values, expected);
                    assert_eq!(hit.no_hit_masks, expected_no_hit);
                    assert_eq!(
                        hit.first_hit,
                        expected
                            .iter()
                            .position(|&v| v != 0)
                            .and_then(|i| u8::try_from(i).ok())
                    );
                }
            }
        }
    }

    #[test]
    fn encoded_channels_preserve_ordered_observations_and_sector() {
        let cycle = [0_u8, 20, 13, 17, 8, 22, 3, 19, 16, 15, 23, 1];
        for first in 0..12 {
            for second in 0..12 {
                let encoded =
                    [first, second].map(|offset| std::array::from_fn(|i| cycle[(offset + i) % 12]));
                let plain = [first, second].map(|offset| {
                    std::array::from_fn(|i| u8::try_from((offset + i) % 4).or_invariant("chart"))
                });
                for mask in 0_u8..16 {
                    let mut words = [0_u64; 16];
                    for (i, (px, py)) in PORTS.into_iter().enumerate() {
                        if mask & (1 << i) != 0 {
                            for (x, y) in GLIDER {
                                put(&mut words, 4, px + x, py + y);
                            }
                        }
                    }
                    let demand = Demand {
                        frames: encoded,
                        covector: [1, -1, 0, 0],
                        modulus: 4,
                        prior: 1,
                        physical_seam: [0, 1, 2, 3],
                    };
                    let mut reference = demand;
                    reference.frames = plain;
                    let hit = first_hit(words, demand).or_invariant("encoded hit");
                    let expected = first_hit(words, reference).or_invariant("physical chart hit");
                    assert_eq!(
                        (hit.source_mask, hit.values, hit.no_hit_masks, hit.first_hit),
                        (
                            expected.source_mask,
                            expected.values,
                            expected.no_hit_masks,
                            expected.first_hit
                        )
                    );
                    assert_eq!(
                        hit.encoded_powers,
                        Some([
                            u8::try_from(first).or_invariant("first offset"),
                            u8::try_from(second).or_invariant("second offset"),
                            u8::try_from((first + second) % 12).or_invariant("composition"),
                        ])
                    );
                    assert_eq!(
                        usize::from(
                            super::super::port_transport::encoded_chart(encoded[0])
                                .or_invariant("retained first sector")
                                .0
                        ),
                        first
                    );
                    assert_eq!(
                        usize::from(
                            super::super::port_transport::encoded_chart(encoded[1])
                                .or_invariant("retained second sector")
                                .0
                        ),
                        second
                    );
                }
            }
        }
    }

    #[test]
    fn bounded_receiving_projection_preserves_mod25_torsion() {
        // This control checks the 125-class receiving quotient for the
        // certified update Y' = Y + K + 5YK. The Life demand above uses
        // powers of two and does not assume this separate mod-25 guard.
        for a in 0_u32..25 {
            for b in 0_u32..5 {
                for high_b in 0_u32..5 {
                    for lower in [0_u32, 1, 7, 24] {
                        let y = [[a, b + 5 * high_b], [lower, 17]];
                        for encoded in 0_u32..16 {
                            let k = [
                                [encoded & 1, (encoded >> 1) & 1],
                                [(encoded >> 2) & 1, (encoded >> 3) & 1],
                            ];
                            let full = std::array::from_fn::<_, 2, _>(|row| {
                                std::array::from_fn::<_, 2, _>(|column| {
                                    (y[row][column]
                                        + k[row][column]
                                        + 5 * (y[row][0] * k[0][column] + y[row][1] * k[1][column]))
                                        % 25
                                })
                            });
                            let projected_a = (a + k[0][0] + 5 * (a * k[0][0] + b * k[1][0])) % 25;
                            let projected_b = (b + k[0][1]) % 5;
                            assert_eq!((full[0][0], full[0][1] % 5), (projected_a, projected_b));
                        }
                    }
                }
                // The current observation distinguishes a, and the E10
                // continuation distinguishes each remaining b modulo five.
                assert_eq!((a + 5 * b) % 25, (a + 5 * (b + 5)) % 25);
                for other_b in 0..5 {
                    if other_b != b {
                        assert_ne!((a + 5 * b) % 25, (a + 5 * other_b) % 25);
                    }
                }
            }
        }
        // A valid transported mark that sees the other row defeats the
        // top-row projection unless the guard retains or excludes it.
        let left = [[3, 2], [0, 0]];
        let right = [[3, 2], [1, 0]];
        assert_eq!(left[0], right[0]);
        assert_ne!(left[1][0], right[1][0]);
    }

    #[test]
    fn eight_tick_source_action_precedes_future_and_matches_scalar() {
        use super::super::deep_constraint::POISON_DEEP_OPEN;
        use crate::hashlife::future::{DEEP_TARGET_SOLVED, DEEP_TARGET_THROUGH, POISON_DEEP_KEY};
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                POISON_DEEP_KEY.with(|slot| slot.set(None));
                POISON_DEEP_OPEN.with(|slot| slot.set(false));
            }
        }
        let mut words = [0_u64; 16];
        let mut cells = Vec::new();
        for (px, py) in PORTS {
            for (x, y) in GLIDER {
                put(&mut words, 4, px + x, py + y);
                cells.push((
                    i64::try_from(px + x).or_invariant("x"),
                    i64::try_from(py + y).or_invariant("y"),
                ));
            }
        }
        let mut expected = BitGrid::from_cells(&cells);
        for _ in 0..8 {
            expected = crate::life::step_grid(&expected);
        }
        let mut engine = HashLifeEngine {
            symmetry_gate_override: Some((0, 0)),
            ..HashLifeEngine::default()
        };
        engine.future_state.experimental.h2_empty_guard = false;
        engine
            .future_state
            .experimental
            .constraint_separator
            .enabled = true;
        engine
            .future_state
            .experimental
            .constraint_separator
            .through_sector = true;
        let tiles = words.map(|bits| tile_node(&mut engine, bits, 8));
        let children: [NodeId; 4] = std::array::from_fn(|i| {
            let x = (i % 2) * 2;
            let y = (i / 2) * 2;
            engine.join(
                tiles[y * 4 + x],
                tiles[y * 4 + x + 1],
                tiles[(y + 1) * 4 + x],
                tiles[(y + 1) * 4 + x + 1],
            )
        });
        let root = engine.join(children[0], children[1], children[2], children[3]);
        let key = engine.canonical_jump_probe((root, 3)).key;
        let reset = Reset;
        DEEP_TARGET_SOLVED.with(|slot| slot.set(false));
        DEEP_TARGET_THROUGH.with(|slot| slot.set(false));
        POISON_DEEP_KEY.with(|slot| slot.set(Some(key)));
        POISON_DEEP_OPEN.with(|slot| slot.set(true));
        let demand = Demand {
            frames: [[3, 0, 1, 2], [1, 0, 3, 2]],
            covector: [1, -1, 0, 0],
            modulus: 2,
            prior: 1,
            physical_seam: [0, 1, 2, 3],
        };
        let (hit, used_masks) = engine
            .try_through_first_hit(root, demand)
            .or_invariant("source-bound demand");
        assert_eq!(
            (hit.source_mask, hit.values, hit.first_hit),
            (15, [1, 1], Some(0))
        );
        engine.advance_cancellation = Some([
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        ]);
        assert!(engine.try_through_first_hit(root, demand).is_none());
        assert_eq!(
            engine.take_allocation_failure(),
            Some(crate::hashlife::EngineAllocationFailure::Cancelled)
        );
        engine.advance_cancellation = None;
        engine.begin_allocation_transaction(u128::MAX);
        assert_eq!(
            engine.try_through_first_hit(root, demand),
            Some((hit, used_masks))
        );
        let mut physical_demand = demand;
        physical_demand.physical_seam = [1, 2, 3, 0];
        let physical_hit = physical::first_hit(words, physical_demand)
            .or_invariant("physical source-bound demand");
        assert_eq!(
            engine.try_through_first_hit(root, physical_demand),
            Some((physical_hit, false))
        );
        engine.advance_cancellation = Some([
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        ]);
        assert!(
            engine
                .try_through_first_hit(root, physical_demand)
                .is_none()
        );
        assert_eq!(
            engine.take_allocation_failure(),
            Some(crate::hashlife::EngineAllocationFailure::Cancelled)
        );
        engine.advance_cancellation = None;
        engine.begin_allocation_transaction(u128::MAX);
        assert_eq!(
            engine.try_through_first_hit(root, physical_demand),
            Some((physical_hit, false))
        );
        // Exercise the real scheduler publication boundary with a cancelled
        // token, then retry against the independently evolved board below.
        engine.advance_cancellation = Some([
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        ]);
        assert_eq!(engine.advance_pow2(root, 3), engine.dead_leaf);
        assert_eq!(
            engine.take_allocation_failure(),
            Some(crate::hashlife::EngineAllocationFailure::Cancelled)
        );
        assert!(engine.active_jump_results.get(&key).is_none());
        assert!(engine.result_caches.jump.get(&key).is_none());
        assert!(!DEEP_TARGET_THROUGH.with(|slot| slot.get()));
        engine.advance_cancellation = None;
        engine.begin_allocation_transaction(u128::MAX);
        let actual = engine.advance_pow2(root, 3);
        drop(reset);
        assert!(DEEP_TARGET_SOLVED.with(|slot| slot.get()));
        assert!(DEEP_TARGET_THROUGH.with(|slot| slot.get()));
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    engine.node_cell_alive(actual, 0, 0, x, y),
                    expected.get(x + 8, y + 8)
                );
            }
        }
    }

    #[test]
    fn eight_tick_cache_frames_survive_only_the_current_epoch() {
        use crate::hashlife::Symmetry;
        // `transform_node` consumes the output-to-input quadrant permutation;
        // this independent table maps each input coordinate to its output.
        let physical_point = |action, x: usize, y: usize, max: usize| match action {
            Symmetry::Identity => (x, y),
            Symmetry::Rotate90 => (y, max - x),
            Symmetry::Rotate180 => (max - x, max - y),
            Symmetry::Rotate270 => (max - y, x),
            Symmetry::MirrorX => (max - x, y),
            Symmetry::MirrorXRotate90 => (max - y, max - x),
            Symmetry::MirrorXRotate180 => (x, max - y),
            Symmetry::MirrorXRotate270 => (y, x),
        };
        let mut words = [0_u64; 16];
        let mut cells = Vec::new();
        for (x, y) in GLIDER {
            put(&mut words, 4, 8 + x, 8 + y);
            cells.push((
                i64::try_from(8 + x).or_invariant("x"),
                i64::try_from(8 + y).or_invariant("y"),
            ));
        }
        let source = BitGrid::from_cells(&cells);
        let mut literal = source.clone();
        for _ in 0..8 {
            literal = crate::life::step_grid(&literal);
        }
        let mut engine = HashLifeEngine::with_symmetry_gate_for_tests(u32::MAX, u64::MAX);
        engine.future_state.experimental.h2_empty_guard = false;
        engine
            .future_state
            .experimental
            .constraint_separator
            .enabled = true;
        engine
            .future_state
            .experimental
            .constraint_separator
            .through_sector = true;
        let tiles = words.map(|bits| tile_node(&mut engine, bits, 8));
        let children: [NodeId; 4] = std::array::from_fn(|i| {
            let x = (i % 2) * 2;
            let y = (i / 2) * 2;
            engine.join(
                tiles[y * 4 + x],
                tiles[y * 4 + x + 1],
                tiles[(y + 1) * 4 + x],
                tiles[(y + 1) * 4 + x + 1],
            )
        });
        let root = engine.join(children[0], children[1], children[2], children[3]);
        let variants = Symmetry::ALL.map(|action| engine.transform_node(root, action));
        for (action, variant) in Symmetry::ALL.into_iter().zip(variants) {
            for y in 0..32 {
                for x in 0..32 {
                    let (tx, ty) = physical_point(action, x, y, 31);
                    assert_eq!(
                        engine.node_cell_alive(
                            variant,
                            0,
                            0,
                            i64::try_from(tx).or_invariant("tx"),
                            i64::try_from(ty).or_invariant("ty")
                        ),
                        source.get(
                            i64::try_from(x).or_invariant("x"),
                            i64::try_from(y).or_invariant("y")
                        ),
                        "source frame {action:?} ({x},{y})"
                    );
                }
            }
        }
        engine.begin_allocation_transaction(u128::MAX);
        let result = engine.advance_pow2(root, 3);
        assert!(!engine.allocation_failed());
        assert!(
            engine
                .stats
                .scheduler
                .constraint_separator
                .through_sector_hits
                > 0
        );
        engine.insert_jump_result((root, 3), result);
        let hits = engine
            .stats
            .scheduler
            .constraint_separator
            .through_sector_hits;
        let mut wrong_frame_differs = false;
        for (action, variant) in Symmetry::ALL.into_iter().zip(variants) {
            #[cfg(feature = "authoritative-d4")]
            let owned = engine
                .try_owned_exact_jump_hit((variant, 3))
                .or_invariant("authoritative owned hit")
                .or_invariant("owned hit materialized");
            let actual = engine
                .cached_jump_result((variant, 3))
                .or_invariant("framed cache hit");
            #[cfg(feature = "authoritative-d4")]
            assert_eq!(actual, owned);
            assert_eq!(
                engine
                    .stats
                    .scheduler
                    .constraint_separator
                    .through_sector_hits,
                hits
            );
            for y in 0..16 {
                for x in 0..16 {
                    let (tx, ty) = physical_point(action, x, y, 15);
                    let expected = literal.get(
                        i64::try_from(x + 8).or_invariant("x"),
                        i64::try_from(y + 8).or_invariant("y"),
                    );
                    assert_eq!(
                        engine.node_cell_alive(
                            actual,
                            0,
                            0,
                            i64::try_from(tx).or_invariant("tx"),
                            i64::try_from(ty).or_invariant("ty")
                        ),
                        expected,
                        "{action:?} ({x},{y})"
                    );
                    if action == Symmetry::Rotate90 {
                        wrong_frame_differs |= engine.node_cell_alive(
                            actual,
                            0,
                            0,
                            i64::try_from(x).or_invariant("x"),
                            i64::try_from(y).or_invariant("y"),
                        ) != literal.get(
                            i64::try_from(x + 8).or_invariant("x"),
                            i64::try_from(y + 8).or_invariant("y"),
                        );
                    }
                }
            }
        }
        assert!(
            wrong_frame_differs,
            "fixture must reject an untransported crop"
        );
        assert_eq!(engine.take_allocation_failure(), None);
        engine.record_retained_root(root);
        let epoch = engine.arena_epoch;
        engine.mark_live_nodes();
        engine.compact_marked_nodes();
        assert!(engine.arena_epoch > epoch);
        assert_eq!(engine.result_caches.jump.len(), 0);
        let current_root = engine.retained_roots[0];
        engine.begin_allocation_transaction(u128::MAX);
        let refreshed = engine.advance_pow2(current_root, 3);
        assert!(!engine.allocation_failed());
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    engine.node_cell_alive(refreshed, 0, 0, x, y),
                    literal.get(x + 8, y + 8)
                );
            }
        }
    }
    #[test]
    fn rejected_seam_or_prior_never_acquires_source_words() {
        use super::super::faq_four_tick::POISON_FAQ_PACKED;
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                POISON_FAQ_PACKED.with(|poison| poison.set(false));
            }
        }
        let mut engine = HashLifeEngine::default();
        engine
            .future_state
            .experimental
            .constraint_separator
            .enabled = true;
        engine
            .future_state
            .experimental
            .constraint_separator
            .through_sector = true;
        let root = engine.empty(5);
        let demand = Demand {
            frames: [[0, 1, 2, 3], [0, 1, 2, 3]],
            covector: [1, -1, 0, 0],
            modulus: 8,
            prior: 1,
            physical_seam: [0, 1, 2, 3],
        };
        let mut bad_seam = demand;
        bad_seam.physical_seam.swap(0, 1);
        let mut zero_prior = demand;
        zero_prior.prior = 0;
        let mut high_prior = demand;
        high_prior.prior = high_prior.modulus;
        let mut zero_modulus = demand;
        zero_modulus.modulus = 0;
        let reset = Reset;
        POISON_FAQ_PACKED.with(|poison| poison.set(true));
        for bad in [bad_seam, zero_prior, high_prior, zero_modulus] {
            assert!(engine.try_through_first_hit(root, bad).is_none());
        }
        drop(reset);
        assert!(engine.try_through_first_hit(root, demand).is_some());
        let mut scalar_demand = demand;
        scalar_demand.modulus = 4;
        assert!(matches!(
            engine.try_through_first_hit(root, scalar_demand),
            Some((_, false))
        ));
    }
}
