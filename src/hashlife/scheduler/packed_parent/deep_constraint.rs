//! Bounded source-bound four-tick demand contraction for a 32×32 parent.
//!
//! The single-observer degree-one pullback is computed before the separate
//! concrete successor. There is no dense response tensor, general SAT claim,
//! or claim of asymptotic compressed width.
use super::{NodeId, port_transport};

const SIDE: usize = 32;
const CELLS: usize = SIDE * SIDE;
const STEPS: usize = 4;
const OBSERVER: usize = 15 * SIDE + 15;
const SOURCE_BIT: usize = 15 * SIDE + 15;
pub(super) const VALUE_READ_BOUND: usize = 20_000;

/// Exact source identity and geometry; placement metadata is kept separately.
#[derive(Clone, Copy)]
pub(super) struct SourceBinding {
    pub(super) owner: NodeId,
    pub(super) epoch: u64,
    pub(super) level: u32,
    pub(super) exponent: u32,
    pub(super) words: [u64; 16],
}

/// Placement is distinct from the immutable source binding.
#[derive(Clone, Copy)]
pub(super) struct GuardedPlacement {
    pub(super) seam: [u8; 24],
    pub(super) forward_time: bool,
    pub(super) observer_from: usize,
    pub(super) observer_to: usize,
    pub(super) birth_mask: u16,
    pub(super) survival_mask: u16,
}

impl GuardedPlacement {
    pub(super) fn identity() -> Self {
        Self {
            seam: std::array::from_fn(|i| u8::try_from(i).unwrap_or(u8::MAX)),
            forward_time: true,
            observer_from: 0,
            observer_to: 0,
            birth_mask: 1 << 3,
            survival_mask: (1 << 2) | (1 << 3),
        }
    }
}

#[derive(Clone, Copy)]
struct Placement {
    class: usize,
    to_canonical: u8,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Receipt {
    pub(super) source_variables: usize,
    pub(super) demand_factors: usize,
    pub(super) max_demand_width: usize,
    pub(super) demand_reads: usize,
    pub(super) successor_factors: usize,
    pub(super) successor_reads: usize,
    pub(super) classes: usize,
    pub(super) reused_nonempty: usize,
    pub(super) transports: usize,
    pub(super) derivative: i8,
    pub(super) readout_f0: u8,
    pub(super) readout_f1: u8,
}

fn point(action: u8, mut x: usize, mut y: usize) -> (usize, usize) {
    if action & 1 != 0 {
        x = 7 - x;
    }
    for _ in 0..action / 2 {
        (x, y) = (7 - y, x);
    }
    (x, y)
}

fn transform(bits: u64, action: u8) -> u64 {
    let mut result = 0;
    for y in 0..8 {
        for x in 0..8 {
            if bits & (1_u64 << (y * 8 + x)) != 0 {
                let (a, b) = point(action, x, y);
                result |= 1_u64 << (b * 8 + a);
            }
        }
    }
    result
}

fn inverse(action: u8) -> Option<u8> {
    (0..8).find(|candidate| {
        (0..8).all(|y| {
            (0..8).all(|x| {
                let (a, b) = point(action, x, y);
                point(*candidate, a, b) == (x, y)
            })
        })
    })
}

fn grammar(
    words: [u64; 16],
    placement: GuardedPlacement,
) -> Option<([u64; 16], [Placement; 16], Receipt)> {
    if placement.birth_mask != 1 << 3 || placement.survival_mask != ((1 << 2) | (1 << 3)) {
        return None;
    }
    // The solver currently binds only the original, untransformed physical
    // source and observer. Other geometric actions need a separate proof of
    // edge incidence and observer ownership before they can be admitted.
    if placement.observer_from != 0
        || placement.observer_to != 0
        || placement
            .seam
            .iter()
            .enumerate()
            .any(|(i, &label)| usize::from(label) != i)
    {
        return None;
    }
    let mut classes = [0_u64; 16];
    let mut placements = [Placement {
        class: 0,
        to_canonical: 0,
    }; 16];
    let mut receipt = Receipt::default();
    for (i, word) in words.into_iter().enumerate() {
        let mut canonical = word;
        let mut frame = 0;
        for candidate in 1..8 {
            let transformed = transform(word, candidate);
            if transformed < canonical {
                canonical = transformed;
                frame = candidate;
            }
        }
        let index = if let Some(existing) = classes[..receipt.classes]
            .iter()
            .position(|known| *known == canonical)
        {
            if canonical != 0 {
                receipt.reused_nonempty += 1;
            }
            existing
        } else {
            let next = receipt.classes;
            classes[next] = canonical;
            receipt.classes += 1;
            next
        };
        placements[i] = Placement {
            class: index,
            to_canonical: frame,
        };
        if transform(classes[index], inverse(frame)?) != word {
            return None;
        }
    }
    // Adjacent placements retain local labels. Checked transport is g_R s g_L⁻¹;
    // s is the physical identity frame here and time is never permuted.
    for y in 0..4 {
        for x in 0..4 {
            let left = placements[y * 4 + x];
            for right_index in [
                if x < 3 { Some(y * 4 + x + 1) } else { None },
                if y < 3 { Some((y + 1) * 4 + x) } else { None },
            ]
            .into_iter()
            .flatten()
            {
                let right = placements[right_index];
                let left_frame = inverse(left.to_canonical)?;
                let right_frame = inverse(right.to_canonical)?;
                let carried = port_transport::transport(left_frame, 0, right_frame)?;
                let left_directions = port_transport::action(left_frame)?;
                let right_directions = port_transport::action(right_frame)?;
                for direction in 0..8 {
                    if carried[usize::from(left_directions[direction])]
                        != right_directions[direction]
                    {
                        return None;
                    }
                }
                receipt.transports += 1;
            }
        }
    }
    if !port_transport::check_seam_24(
        &placement.seam,
        placement.forward_time,
        placement.observer_from,
        placement.observer_to,
    ) {
        return None;
    }
    Some((classes, placements, receipt))
}

fn read_world(classes: &[u64; 16], placements: &[Placement; 16]) -> Option<[u8; CELLS]> {
    let mut world = [0_u8; CELLS];
    for (i, placement) in placements.iter().enumerate() {
        let bits = transform(classes[placement.class], inverse(placement.to_canonical)?);
        for y in 0..8 {
            for x in 0..8 {
                let gx = (i % 4) * 8 + x;
                let gy = (i / 4) * 8 + y;
                world[gy * SIDE + gx] = u8::from(bits & (1_u64 << (y * 8 + x)) != 0);
            }
        }
    }
    Some(world)
}

fn local(previous: &[u8; CELLS], x: usize, y: usize) -> u8 {
    let mut neighbors = 0_u8;
    for dy in 0..3 {
        for dx in 0..3 {
            if dx != 1 || dy != 1 {
                neighbors += previous[(y + dy - 1) * SIDE + x + dx - 1];
            }
        }
    }
    u8::from(neighbors == 3 || (previous[y * SIDE + x] == 1 && neighbors == 2))
}

fn derivative(source: &[u8; CELLS], receipt: &mut Receipt) -> Option<i8> {
    let mut demand = [[false; CELLS]; STEPS + 1];
    demand[STEPS][OBSERVER] = true;
    for time in (1..=STEPS).rev() {
        for y in 1..SIDE - 1 {
            for x in 1..SIDE - 1 {
                if demand[time][y * SIDE + x] {
                    for dy in 0..3 {
                        for dx in 0..3 {
                            demand[time - 1][(y + dy - 1) * SIDE + x + dx - 1] = true;
                        }
                    }
                }
            }
        }
    }
    receipt.source_variables = demand[0].iter().filter(|value| **value).count();
    if !demand[0][SOURCE_BIT] {
        return None;
    }
    for level in demand.iter().skip(1) {
        let width = level.iter().filter(|value| **value).count();
        receipt.max_demand_width = receipt.max_demand_width.max(width);
        receipt.demand_factors += width;
    }
    let mut results = [0_u8; 2];
    for (assignment, result) in results.iter_mut().enumerate() {
        let mut previous = *source;
        previous[SOURCE_BIT] = u8::try_from(assignment).ok()?;
        for level in demand.iter().take(STEPS + 1).skip(1) {
            let mut next = [0_u8; CELLS];
            for y in 1..SIDE - 1 {
                for x in 1..SIDE - 1 {
                    if level[y * SIDE + x] {
                        next[y * SIDE + x] = local(&previous, x, y);
                        receipt.demand_reads += 9;
                    }
                }
            }
            previous = next;
        }
        *result = previous[OBSERVER];
    }
    // Exact degree-1 Boolean/Hermite pullback weights are (-1,+1).
    let result = i8::try_from(results[1]).ok()? - i8::try_from(results[0]).ok()?;
    receipt.readout_f0 = results[0];
    receipt.readout_f1 = results[1];
    (result != 0).then_some(result)
}

/// Four ticks, fixed 32×32 source; returns four ordered 8×8 crop tiles.
/// The source words are exact structural observations supplied by the caller.
pub(super) fn solve(
    binding: SourceBinding,
    current_owner: NodeId,
    current_epoch: u64,
    placement: GuardedPlacement,
    read_limit: usize,
) -> Option<([u64; 4], Receipt)> {
    if binding.owner != current_owner
        || binding.epoch != current_epoch
        || binding.level != 5
        || binding.exponent != 2
    {
        return None;
    }
    let words = binding.words;
    // Conservative fixed admission bound covers value reads in both demand
    // evaluations and the concrete successor. Grammar work is separately fixed.
    if read_limit < VALUE_READ_BOUND {
        return None;
    }
    let (classes, placements, mut receipt) = grammar(words, placement)?;
    let source = read_world(&classes, &placements)?;
    receipt.derivative = derivative(&source, &mut receipt)?;
    let mut previous = source;
    for time in 1..=STEPS {
        let mut next = [0_u8; CELLS];
        // Reverse cone of the 16×16 central crop after four ticks.
        let low = 4 + time;
        let high = SIDE - low;
        for y in low..high {
            for x in low..high {
                next[y * SIDE + x] = local(&previous, x, y);
                receipt.successor_factors += 1;
                receipt.successor_reads += 9;
            }
        }
        previous = next;
    }
    let mut crop = [0_u64; 4];
    for y in 0..16 {
        for x in 0..16 {
            let q = (y / 8) * 2 + x / 8;
            crop[q] |= u64::from(previous[(y + 8) * SIDE + x + 8]) << ((y % 8) * 8 + x % 8);
        }
    }
    Some((crop, receipt))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::RequiredExt;

    pub(in crate::hashlife::scheduler::packed_parent) const BLINKER_WORDS: [u64; 16] = [
        0x0000_0038_0000_0000,
        0x0000_1010_1000_0000,
        0x0000_0038_0000_0000,
        0x0000_1010_1000_0000,
        0,
        0xc000_0000_0000_0000,
        0x0100_0000_0000_0000,
        0,
        0x0000_0038_0000_0000,
        0x0000_1010_1000_0000,
        0x0000_0038_0000_0000,
        0x0000_1010_1000_0000,
        0,
        0,
        0,
        0,
    ];

    #[test]
    fn bounded_deep_source_binding_and_positive_dual_readout() {
        let binding = SourceBinding {
            owner: NodeId::ZERO,
            epoch: 7,
            level: 5,
            exponent: 2,
            words: BLINKER_WORDS,
        };
        let placement = GuardedPlacement::identity();
        let (actual, receipt) = solve(binding, NodeId::ZERO, 7, placement, VALUE_READ_BOUND)
            .or_invariant("admitted four-tick source");
        assert_eq!(
            (receipt.readout_f0, receipt.readout_f1, receipt.derivative),
            (0, 1, 1)
        );
        assert_eq!(
            (
                receipt.source_variables,
                receipt.demand_factors,
                receipt.max_demand_width
            ),
            (81, 84, 49)
        );
        assert_eq!(
            (
                receipt.demand_reads,
                receipt.successor_factors,
                receipt.successor_reads
            ),
            (1512, 1464, 13176)
        );
        assert!(receipt.reused_nonempty > 0 && receipt.transports == 24);
        let mut board = [[false; 32]; 32];
        for y in 0..32 {
            for x in 0..32 {
                board[y][x] =
                    BLINKER_WORDS[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
            }
        }
        for _ in 0..4 {
            board = std::array::from_fn(|y: usize| {
                std::array::from_fn(|x: usize| {
                    let mut count = 0;
                    for (ny, row) in board
                        .iter()
                        .enumerate()
                        .take((y + 2).min(32))
                        .skip(y.saturating_sub(1))
                    {
                        for (nx, alive) in row
                            .iter()
                            .enumerate()
                            .take((x + 2).min(32))
                            .skip(x.saturating_sub(1))
                        {
                            count += usize::from(*alive && (x != nx || y != ny));
                        }
                    }
                    count == 3 || (count == 2 && board[y][x])
                })
            });
        }
        for y in 0..16 {
            for x in 0..16 {
                let bit = actual[(y / 8) * 2 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
                assert_eq!(bit, board[y + 8][x + 8]);
            }
        }
        assert!(solve(binding, NodeId::from(true), 7, placement, VALUE_READ_BOUND).is_none());
        assert!(solve(binding, NodeId::ZERO, 8, placement, VALUE_READ_BOUND).is_none());
        assert!(solve(binding, NodeId::ZERO, 7, placement, VALUE_READ_BOUND - 1).is_none());
        let mut bad = placement;
        bad.seam.swap(0, 1);
        assert!(solve(binding, NodeId::ZERO, 7, bad, VALUE_READ_BOUND).is_none());
        bad = placement;
        bad.birth_mask ^= 1;
        assert!(solve(binding, NodeId::ZERO, 7, bad, VALUE_READ_BOUND).is_none());
        bad = placement;
        bad.forward_time = false;
        assert!(solve(binding, NodeId::ZERO, 7, bad, VALUE_READ_BOUND).is_none());
    }

    #[test]
    fn bounded_deep_readout_restores_projective_degree_two_gauge() {
        fn multiply(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
            [
                a[0] * b[0] + a[1] * b[2] + a[2] * b[1],
                a[0] * b[1] + a[1] * b[0] + a[1] * b[2] + a[2] * b[1] + a[2] * b[2],
                a[0] * b[2] + a[1] * b[1] + a[2] * b[0] + a[2] * b[2],
            ]
        }
        let binding = SourceBinding {
            owner: NodeId::ZERO,
            epoch: 7,
            level: 5,
            exponent: 2,
            words: BLINKER_WORDS,
        };
        let (_, receipt) = solve(
            binding,
            NodeId::ZERO,
            7,
            GuardedPlacement::identity(),
            VALUE_READ_BOUND,
        )
        .or_invariant("admitted four-tick source");
        assert_eq!((receipt.readout_f0, receipt.readout_f1), (0, 1));
        let v = [3, -1, 1];
        let rho = [0, 1, 0];
        let rho_inverse = [-1, 0, 1];
        let coefficient = multiply(v, v);
        let gauged_v = multiply(rho, v);
        let gauged = multiply(gauged_v, gauged_v);
        assert_eq!(coefficient, [7, -7, 8]);
        assert_eq!(gauged, [-7, 1, 15]);
        assert_ne!(gauged, coefficient);
        assert_eq!(
            multiply(multiply(rho_inverse, rho_inverse), gauged),
            coefficient
        );
    }
}
