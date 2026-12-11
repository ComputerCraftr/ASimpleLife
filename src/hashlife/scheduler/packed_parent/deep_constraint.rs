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

#[cfg(test)]
std::thread_local! {
    pub(in crate::hashlife) static WATCH_ALIAS_WORDS: std::cell::Cell<Option<[[u64; 16]; 16]>> = const { std::cell::Cell::new(None) };
    pub(in crate::hashlife) static WATCH_ALIAS_TRANSPOSE_HITS: std::cell::Cell<u16> = const { std::cell::Cell::new(0) };
    pub(in crate::hashlife) static WATCH_ALIAS_HITS: std::cell::Cell<u16> = const { std::cell::Cell::new(0) };
    pub(in crate::hashlife) static WATCH_DEEP_WORDS: std::cell::Cell<Option<[u64; 16]>> = const { std::cell::Cell::new(None) };
    pub(in crate::hashlife) static WATCH_DEEP_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(in crate::hashlife) static POISON_WATCHED_OPEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(in crate::hashlife) static WATCH_DEEP_MISSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(in crate::hashlife) static WATCH_DEEP_TRANSPOSE_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(in crate::hashlife) static POISON_DEEP_OPEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// One bounded, full-source/full-crop entry; contains no arena handles.
/// Every lookup first checks the implicit contract: level 5, exponent 2,
/// standard Life, forward time, identity seam and the fixed observer. The
/// only nonidentity transport is diagonal transpose, which fixes that mark.
/// Entries are pure values and remain valid if later output materialization
/// is cancelled or denied; epoch mismatch prevents reuse across arena GC.
#[derive(Clone, Copy, Debug)]
pub(in crate::hashlife) struct Memo {
    epoch: u64,
    words: [u64; 16],
    crop: [u64; 4],
    derivative: i8,
}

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
    pub(super) normalized_pair: bool,
    pub(super) memo_hit: bool,
    pub(super) transposed_hit: bool,
}

pub(super) fn transpose_words<const N: usize>(words: [u64; N], tiles_per_side: usize) -> [u64; N] {
    let mut result = [0_u64; N];
    for tile_y in 0..tiles_per_side {
        for tile_x in 0..tiles_per_side {
            let word = words[tile_y * tiles_per_side + tile_x];
            let mut transposed = 0_u64;
            for y in 0..8 {
                for x in 0..8 {
                    transposed |= ((word >> (y * 8 + x)) & 1) << (x * 8 + y);
                }
            }
            result[tile_x * tiles_per_side + tile_y] = transposed;
        }
    }
    result
}

// Four disjoint radius-two guards, checked against the unmodified source.
// Each checked live center dies, as do all other affected targets. The fixed
// derivative mark is outside all four supports. At most 100 packed bits are
// read, separately from the factor-value read budget.
fn normalize_guarded_corners(words: [u64; 16]) -> ([u64; 16], bool) {
    let bit = |x: usize, y: usize| -> bool {
        words[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0
    };
    let mut result = words;
    let mut removed = 0;
    for (cx, cy) in [(11_usize, 11_usize), (19, 11), (11, 19), (19, 19)] {
        if !bit(cx, cy) {
            continue;
        }
        let mut other = 0;
        let mut occupied_inner = false;
        for y in cy - 2..=cy + 2 {
            for x in cx - 2..=cx + 2 {
                if (x, y) == (cx, cy) || !bit(x, y) {
                    continue;
                }
                occupied_inner |= x.abs_diff(cx) <= 1 && y.abs_diff(cy) <= 1;
                other += 1;
            }
        }
        if !occupied_inner && other <= 1 {
            result[(cy / 8) * 4 + cx / 8] &= !(1_u64 << ((cy % 8) * 8 + cx % 8));
            removed += 1;
        }
    }
    // Existing pair receipt counts only sources with at least two removals.
    (result, removed >= 2)
}

// Remove two isolated source corners only after checking their complete
// radius-two neighbourhood in the actual 32×32 source. Each live corner dies;
// every other affected target is initially dead with at most two neighbours.
// Thus both sources are equal after one Life tick. The fixed derivative bit
// (15,15) is outside both guards.
// Each orientation reads at most 50 packed bits; the two-orientation fixed
// precheck is separate from VALUE_READ_BOUND's factor-value reads.
#[cfg(test)]
fn normalize_isolated_pair(mut words: [u64; 16]) -> ([u64; 16], bool) {
    let bit = |x: usize, y: usize| -> bool {
        words[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0
    };
    for (cx, cy) in [(11_usize, 11_usize), (19, 11)] {
        if !bit(cx, cy) {
            return (words, false);
        }
        let mut other = 0;
        for y in cy - 2..=cy + 2 {
            for x in cx - 2..=cx + 2 {
                if (x, y) == (cx, cy) || !bit(x, y) {
                    continue;
                }
                if x.abs_diff(cx) <= 1 && y.abs_diff(cy) <= 1 {
                    return (words, false);
                }
                other += 1;
            }
        }
        if other > 1 {
            return (words, false);
        }
    }
    for (x, y) in [(11_usize, 11_usize), (19, 11)] {
        words[(y / 8) * 4 + x / 8] &= !(1_u64 << ((y % 8) * 8 + x % 8));
    }
    (words, true)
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

fn valid_placement(placement: GuardedPlacement) -> bool {
    if placement.birth_mask != 1 << 3 || placement.survival_mask != ((1 << 2) | (1 << 3)) {
        return false;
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
        return false;
    }
    port_transport::check_seam_24(
        &placement.seam,
        placement.forward_time,
        placement.observer_from,
        placement.observer_to,
    )
}

fn grammar(
    words: [u64; 16],
    placement: GuardedPlacement,
) -> Option<([u64; 16], [Placement; 16], Receipt)> {
    if !valid_placement(placement) {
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
#[cfg(test)]
pub(super) fn solve(
    binding: SourceBinding,
    current_owner: NodeId,
    current_epoch: u64,
    placement: GuardedPlacement,
    read_limit: usize,
) -> Option<([u64; 4], Receipt)> {
    solve_with_memo(
        binding,
        current_owner,
        current_epoch,
        placement,
        read_limit,
        &mut None,
    )
}

pub(super) fn solve_with_memo(
    binding: SourceBinding,
    current_owner: NodeId,
    current_epoch: u64,
    placement: GuardedPlacement,
    read_limit: usize,
    memo: &mut Option<Memo>,
) -> Option<([u64; 4], Receipt)> {
    if binding.owner != current_owner
        || binding.epoch != current_epoch
        || binding.level != 5
        || binding.exponent != 2
    {
        return None;
    }
    // Conservative fixed admission bound covers value reads in both demand
    // evaluations and the concrete successor. Grammar work is separately fixed.
    if read_limit < VALUE_READ_BOUND {
        return None;
    }
    if !valid_placement(placement) {
        return None;
    }
    let (words, normalized_pair) = normalize_guarded_corners(binding.words);
    if let Some((entry, transposed)) = memo.as_ref().and_then(|entry| {
        if entry.epoch != current_epoch {
            None
        } else if entry.words == words {
            Some((entry, false))
        } else if entry.words == transpose_words(words, 4) {
            Some((entry, true))
        } else {
            None
        }
    }) {
        #[cfg(test)]
        WATCH_ALIAS_WORDS.with(|slot| {
            if let Some(words) = slot.get() {
                for (i, candidate) in words.into_iter().enumerate() {
                    if candidate == binding.words {
                        WATCH_ALIAS_HITS.with(|hits| hits.set(hits.get() | (1_u16 << i)));
                        if transposed {
                            WATCH_ALIAS_TRANSPOSE_HITS
                                .with(|hits| hits.set(hits.get() | (1_u16 << i)));
                        }
                    }
                }
            }
        });
        #[cfg(test)]
        WATCH_DEEP_WORDS.with(|slot| {
            if slot.get() == Some(binding.words) {
                WATCH_DEEP_HITS.with(|n| n.set(n.get() + 1));
                if transposed {
                    WATCH_DEEP_TRANSPOSE_HITS.with(|n| n.set(n.get() + 1));
                }
            }
        });
        return Some((
            if transposed {
                transpose_words(entry.crop, 2)
            } else {
                entry.crop
            },
            Receipt {
                normalized_pair,
                memo_hit: true,
                transposed_hit: transposed,
                derivative: entry.derivative,
                ..Receipt::default()
            },
        ));
    }
    #[cfg(test)]
    WATCH_DEEP_WORDS.with(|slot| {
        if slot.get() == Some(binding.words) {
            WATCH_DEEP_MISSES.with(|n| n.set(n.get() + 1));
            POISON_WATCHED_OPEN
                .with(|p| assert!(!p.get(), "watched deep grammar opening was poisoned"));
        }
    });
    #[cfg(test)]
    POISON_DEEP_OPEN.with(|flag| assert!(!flag.get(), "deep grammar opening was poisoned"));
    let (classes, placements, mut receipt) = grammar(words, placement)?;
    receipt.normalized_pair = normalized_pair;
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
    *memo = Some(Memo {
        epoch: current_epoch,
        words,
        crop,
        derivative: receipt.derivative,
    });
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
    fn four_corner_aliases_preserve_full_next_state_in_every_port_context() {
        let base = [13_usize, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
        let ports = [(2, 1), (6, 1), (2, 4), (6, 4), (2, 7), (6, 7)];
        let corners = [(11, 11), (19, 11), (11, 19), (19, 19)];
        let set = |words: &mut [u64; 16], x: usize, y: usize| {
            words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        };
        let mut baseline = None;
        for context in 0..64 {
            for mask in 0..16 {
                let mut words = [0_u64; 16];
                for i in base {
                    set(&mut words, 11 + i % 9, 11 + i / 9);
                }
                for (i, (x, y)) in ports.into_iter().enumerate() {
                    if context & (1 << i) != 0 {
                        set(&mut words, 11 + x, 11 + y);
                    }
                }
                for (i, (x, y)) in corners.into_iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        set(&mut words, x, y);
                    }
                }
                let (normalized, _) = normalize_guarded_corners(words);
                if context == 0 {
                    if let Some(first) = baseline {
                        assert_eq!(normalized, first);
                    } else {
                        baseline = Some(normalized);
                    }
                }
                for marked in 0..2 {
                    let board = |tiles: [u64; 16]| -> [u8; CELLS] {
                        std::array::from_fn(|i| {
                            let x = i % SIDE;
                            let y = i / SIDE;
                            if i == SOURCE_BIT {
                                return marked;
                            }
                            u8::from(
                                tiles[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0,
                            )
                        })
                    };
                    let original = board(words);
                    let replacement = board(normalized);
                    for y in 1..SIDE - 1 {
                        for x in 1..SIDE - 1 {
                            assert_eq!(local(&original, x, y), local(&replacement, x, y));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn isolated_source_pair_is_exact_for_all_contexts_and_rejects_bad_halo() {
        let base = [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
        let ports = [(2, 1), (6, 1), (2, 4), (6, 4), (2, 7), (6, 7)];
        let set = |words: &mut [u64; 16], x: usize, y: usize| {
            words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        };
        for context in 0..64 {
            let mut words = [0_u64; 16];
            for i in base {
                set(&mut words, 11 + i % 9, 11 + i / 9);
            }
            for (i, (x, y)) in ports.into_iter().enumerate() {
                if context & (1 << i) != 0 {
                    set(&mut words, 11 + x, 11 + y);
                }
            }
            let (normalized, changed) = normalize_isolated_pair(words);
            assert!(changed);
            let mut transpose_memo = None;
            let mut transpose_binding = SourceBinding {
                owner: NodeId::ZERO,
                epoch: 7,
                level: 5,
                exponent: 2,
                words,
            };
            let first = solve_with_memo(
                transpose_binding,
                NodeId::ZERO,
                7,
                GuardedPlacement::identity(),
                VALUE_READ_BOUND,
                &mut transpose_memo,
            );
            transpose_binding.words = transpose_words(normalized, 4);
            let direct = solve(
                transpose_binding,
                NodeId::ZERO,
                7,
                GuardedPlacement::identity(),
                VALUE_READ_BOUND,
            );
            let transported = solve_with_memo(
                transpose_binding,
                NodeId::ZERO,
                7,
                GuardedPlacement::identity(),
                VALUE_READ_BOUND,
                &mut transpose_memo,
            );
            assert_eq!(first.is_some(), direct.is_some());
            assert_eq!(direct.is_some(), transported.is_some());
            if let (Some((expected, _)), Some((actual, receipt))) = (direct, transported) {
                assert_eq!(actual, expected);
                assert!(receipt.memo_hit && receipt.transposed_hit);
            }
            for (first_words, second_words) in [(words, normalized), (normalized, words)] {
                let mut memo = None;
                let mut binding = SourceBinding {
                    owner: NodeId::ZERO,
                    epoch: 7,
                    level: 5,
                    exponent: 2,
                    words: first_words,
                };
                let first = solve_with_memo(
                    binding,
                    NodeId::ZERO,
                    7,
                    GuardedPlacement::identity(),
                    VALUE_READ_BOUND,
                    &mut memo,
                );
                binding.words = second_words;
                let second = solve_with_memo(
                    binding,
                    NodeId::ZERO,
                    7,
                    GuardedPlacement::identity(),
                    VALUE_READ_BOUND,
                    &mut memo,
                );
                assert_eq!(first.is_some(), second.is_some());
                if let (Some((left, first_receipt)), Some((right, second_receipt))) =
                    (first, second)
                {
                    assert!(!first_receipt.memo_hit);
                    assert!(second_receipt.memo_hit);
                    assert_eq!(left, right);
                } else {
                    assert!(memo.is_none());
                }
            }
            if [0, 3, 5, 10, 16, 19].contains(&context) {
                let mut memo = None;
                let mut binding = SourceBinding {
                    owner: NodeId::ZERO,
                    epoch: 7,
                    level: 5,
                    exponent: 2,
                    words,
                };
                let (first, first_receipt) = solve_with_memo(
                    binding,
                    NodeId::ZERO,
                    7,
                    GuardedPlacement::identity(),
                    VALUE_READ_BOUND,
                    &mut memo,
                )
                .or_invariant("donor admission");
                assert!(!first_receipt.memo_hit);
                binding.words = normalized;
                let (second, second_receipt) = solve_with_memo(
                    binding,
                    NodeId::ZERO,
                    7,
                    GuardedPlacement::identity(),
                    VALUE_READ_BOUND,
                    &mut memo,
                )
                .or_invariant("normalized donor");
                assert!(second_receipt.memo_hit);
                assert_eq!(first, second);
                let mut opposed = GuardedPlacement::identity();
                opposed.seam.swap(0, 1);
                assert!(
                    solve_with_memo(
                        binding,
                        NodeId::ZERO,
                        7,
                        opposed,
                        VALUE_READ_BOUND,
                        &mut memo
                    )
                    .is_none()
                );
                let mut backward = GuardedPlacement::identity();
                backward.forward_time = false;
                let mut observer = GuardedPlacement::identity();
                observer.observer_to = 1;
                let mut observer_outside = GuardedPlacement::identity();
                observer_outside.observer_from = 24;
                let mut rule = GuardedPlacement::identity();
                rule.birth_mask ^= 1;
                let mut survival = GuardedPlacement::identity();
                survival.survival_mask ^= 1;
                let mut duplicate = GuardedPlacement::identity();
                duplicate.seam[1] = 0;
                let mut outside = GuardedPlacement::identity();
                outside.seam[0] = 24;
                for invalid in [
                    backward,
                    observer,
                    observer_outside,
                    rule,
                    survival,
                    duplicate,
                    outside,
                ] {
                    assert!(
                        solve_with_memo(
                            binding,
                            NodeId::ZERO,
                            7,
                            invalid,
                            VALUE_READ_BOUND,
                            &mut memo
                        )
                        .is_none()
                    );
                }
                assert!(
                    solve_with_memo(
                        binding,
                        NodeId::from(true),
                        7,
                        GuardedPlacement::identity(),
                        VALUE_READ_BOUND,
                        &mut memo
                    )
                    .is_none()
                );
                assert!(
                    solve_with_memo(
                        binding,
                        NodeId::ZERO,
                        8,
                        GuardedPlacement::identity(),
                        VALUE_READ_BOUND,
                        &mut memo
                    )
                    .is_none()
                );
                assert!(
                    solve_with_memo(
                        binding,
                        NodeId::ZERO,
                        7,
                        GuardedPlacement::identity(),
                        VALUE_READ_BOUND - 1,
                        &mut memo
                    )
                    .is_none()
                );
                binding.epoch = 8;
                let (_, stale_receipt) = solve_with_memo(
                    binding,
                    NodeId::ZERO,
                    8,
                    GuardedPlacement::identity(),
                    VALUE_READ_BOUND,
                    &mut memo,
                )
                .or_invariant("epoch miss");
                assert!(!stale_receipt.memo_hit);
            }
            for marked in 0..2 {
                let board = |tiles: [u64; 16]| -> [u8; CELLS] {
                    std::array::from_fn(|i| {
                        let x = i % SIDE;
                        let y = i / SIDE;
                        if i == SOURCE_BIT {
                            return marked;
                        }
                        u8::from(tiles[(y / 8) * 4 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0)
                    })
                };
                let original = board(words);
                let replacement = board(normalized);
                for y in 1..SIDE - 1 {
                    for x in 1..SIDE - 1 {
                        assert_eq!(local(&original, x, y), local(&replacement, x, y));
                    }
                }
            }
            let mut bad = words;
            set(&mut bad, 13, 11);
            set(&mut bad, 13, 12);
            assert!(!normalize_isolated_pair(bad).1);
            assert_eq!(normalize_isolated_pair(bad).0, bad);
            let mut bad_normalized = normalized;
            set(&mut bad_normalized, 13, 11);
            set(&mut bad_normalized, 13, 12);
            assert_ne!(
                normalize_isolated_pair(bad).0,
                normalize_isolated_pair(bad_normalized).0
            );
        }
    }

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
