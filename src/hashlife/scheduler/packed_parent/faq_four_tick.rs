//! Fixed-width, demand-pruned two-mark Life continuation over six inlets.
//! The 64 lanes are Boolean contexts, not full successor tiles. Each retained
//! local factor is in the backward cone of a demanded mark at tick 2 or 4.

use super::deep_constraint::faq_ai::point;
use crate::bitgrid::Coord;
use crate::hashlife::NodeId;

#[cfg(test)]
thread_local! {
    pub(in crate::hashlife) static POISON_FAQ_PACKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(in crate::hashlife) const FIXED_SOURCE_READS: usize = 93;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Demand {
    pub frame: u8,
    pub seam: [u8; 6],
    pub marks: [(u8, u8); 2],
    pub weights: [u8; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Response {
    pub forward: [u8; 64],
    pub reverse: [u8; 64],
    pub coefficients: [[u8; 2]; 64],
    pub source_reads: usize,
    pub factors: usize,
    pub work_bound: usize,
    pub cache_hit: bool,
}

/// One exact immutable source and demand. The epoch tracks compaction.
/// The slot generation detects recycling within the same epoch.
#[derive(Clone, Copy, Debug)]
pub(in crate::hashlife) struct Memo {
    pub(in crate::hashlife) owner: NodeId,
    pub(in crate::hashlife) owner_generation: u32,
    pub(in crate::hashlife) epoch: u64,
    pub(in crate::hashlife) generation: u64,
    pub(in crate::hashlife) source_origin: (Coord, Coord),
    pub(in crate::hashlife) chart_origin: (Coord, Coord),
    pub(in crate::hashlife) demand: Demand,
    pub(in crate::hashlife) response: Response,
}

fn next_cell(center: u64, neighbours: [u64; 8]) -> u64 {
    let (mut one, mut two, mut four, mut eight) = (0, 0, 0, 0);
    for n in neighbours {
        let carry1 = one & n;
        one ^= n;
        let carry2 = two & carry1;
        two ^= carry1;
        let carry3 = four & carry2;
        four ^= carry2;
        eight ^= carry3;
    }
    let two_or_three = two & !four & !eight;
    (two_or_three & one) | (two_or_three & center)
}

/// Reuse the proved lane circuit for the low sixteen assignment bits.
#[cfg(feature = "experimental-future")]
pub(in crate::hashlife) fn next_cell_16(center: u16, neighbours: [u16; 8]) -> u16 {
    let bytes = next_cell(u64::from(center), neighbours.map(u64::from)).to_le_bytes();
    u16::from_le_bytes([bytes[0], bytes[1]])
}

fn marked_coefficient(sum: u16) -> u8 {
    let weight = u32::from(sum);
    u8::try_from((weight * weight.saturating_sub(1) / 2) % 25).unwrap_or(0)
}

fn trace(coefficients: [u8; 2]) -> u8 {
    let (mut a, mut b) = (1_u16, 2_u16);
    for (i, c) in coefficients.into_iter().enumerate() {
        (a, b) = ((a * u16::from(c) + b) % 25, a);
        if a == 3 {
            return u8::try_from(i + 1).unwrap_or(0);
        }
    }
    0
}

pub(in crate::hashlife) fn valid_chart(demand: Demand) -> bool {
    demand.seam == [0, 1, 2, 3, 4, 5]
        && point(demand.frame, (6, 7)) == Some(demand.marks[0])
        && point(demand.frame, (8, 7)) == Some(demand.marks[1])
}

/// Source observations stay in packed assignment lanes. The optional
/// latent replaces one physical source read before the Life factors run.
pub(super) struct Observations {
    pub(super) values: [[u64; 2]; 2],
    pub(super) source_reads: usize,
    pub(super) factors: usize,
    pub(super) work_bound: usize,
}

pub(super) fn observe<F: FnMut(u8, u8) -> bool>(
    demand: Demand,
    budget: usize,
    port_masks: [u64; 6],
    latent: Option<((u8, u8), u64)>,
    mut read: F,
) -> Option<Observations> {
    const MARKS: [(u8, u8); 2] = [(6, 7), (8, 7)];
    const PORTS: [(u8, u8); 6] = [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)];
    if !valid_chart(demand) {
        return None;
    }
    let mut required = [[false; 256]; 5];
    for tick in [2, 4] {
        for (x, y) in MARKS {
            required[tick][usize::from(y) * 16 + usize::from(x)] = true;
        }
    }
    for tick in (1..=4).rev() {
        for y in 1..15 {
            for x in 1..15 {
                if required[tick][y * 16 + x] {
                    for dy in 0..3 {
                        for dx in 0..3 {
                            required[tick - 1][(y + dy - 1) * 16 + x + dx - 1] = true;
                        }
                    }
                }
            }
        }
    }
    let source_reads = required[0].iter().filter(|&&v| v).count();
    if source_reads.checked_sub(PORTS.len())? != FIXED_SOURCE_READS {
        return None;
    }
    if let Some((position, _)) = latent
        && (position.0 >= 16
            || position.1 >= 16
            || !required[0][usize::from(position.1) * 16 + usize::from(position.0)]
            || PORTS.contains(&position))
    {
        return None;
    }
    let fixed_reads = FIXED_SOURCE_READS.checked_sub(usize::from(latent.is_some()))?;
    let factors: usize = required[1..]
        .iter()
        .map(|row| row.iter().filter(|&&v| v).count())
        .sum();
    // Bound both backward support propagation and forward neighbour work,
    // context-mask construction, ordered observations, and array scans.
    let work = source_reads
        .checked_add(factors.checked_mul(18)?)?
        .checked_add(6 * 64 + 64 * 32 + 5 * 256 * 2)?;
    if work > budget {
        return None;
    }
    let mut current = [0_u64; 256];
    for (i, &needed) in required[0].iter().enumerate() {
        if !needed {
            continue;
        }
        let x = u8::try_from(i % 16).ok()?;
        let y = u8::try_from(i / 16).ok()?;
        if let Some(port) = PORTS.iter().position(|p| *p == (x, y)) {
            current[i] = port_masks[port];
        } else if let Some((_, mask)) = latent.filter(|(position, _)| *position == (x, y)) {
            current[i] = mask;
        } else {
            let (px, py) = point(demand.frame, (x, y))?;
            current[i] = if read(px, py) { u64::MAX } else { 0 };
        }
    }
    let mut observations = [[0_u64; 2]; 2];
    for tick in 1..=4 {
        let mut next = [0_u64; 256];
        for y in 1..15 {
            for x in 1..15 {
                if !required[tick][y * 16 + x] {
                    continue;
                }
                let mut neighbours = [0_u64; 8];
                let mut n = 0;
                for dy in 0..3 {
                    for dx in 0..3 {
                        if (dx, dy) != (1, 1) {
                            neighbours[n] = current[(y + dy - 1) * 16 + x + dx - 1];
                            n += 1;
                        }
                    }
                }
                next[y * 16 + x] = next_cell(current[y * 16 + x], neighbours);
            }
        }
        if tick == 2 || tick == 4 {
            for (i, (x, y)) in MARKS.into_iter().enumerate() {
                observations[tick / 2 - 1][i] = next[usize::from(y) * 16 + usize::from(x)];
            }
        }
        current = next;
    }
    Some(Observations {
        values: observations,
        source_reads: fixed_reads,
        factors,
        work_bound: work,
    })
}

/// `read` observes physical chart coordinates from one immutable owner. The
/// guard and total factor budget are checked before any source read.
pub(in crate::hashlife) fn solve<F: FnMut(u8, u8) -> bool>(
    demand: Demand,
    budget: usize,
    read: F,
) -> Option<Response> {
    if !valid_chart(demand) {
        return None;
    }
    let port_masks = std::array::from_fn(|port| {
        (0_u8..64).fold(0_u64, |mask, assignment| {
            mask | (u64::from(assignment & (1 << port) != 0) << assignment)
        })
    });
    let Observations {
        values: observations,
        source_reads,
        factors,
        work_bound: work,
    } = observe(demand, budget, port_masks, None, read)?;
    let mut out = Response {
        forward: [255; 64],
        reverse: [255; 64],
        coefficients: [[0; 2]; 64],
        source_reads,
        factors,
        work_bound: work,
        cache_hit: false,
    };
    for assignment in 0_u8..64 {
        if !(2..=4).contains(&assignment.count_ones()) {
            continue;
        }
        let pair = std::array::from_fn(|time| {
            marked_coefficient(super::deep_constraint::monge_four_tick::completion_cost(
                observations[time],
                demand.weights,
                usize::from(assignment),
            ))
        });
        out.coefficients[usize::from(assignment)] = pair;
        out.forward[usize::from(assignment)] = trace(pair);
        out.reverse[usize::from(assignment)] = trace([pair[1], pair[0]]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::{Demand, point, solve};
    use crate::RequiredExt;

    #[test]
    fn faq_four_tick_transports_physical_chart_and_rejects_wrong_frame_without_reads() {
        let live = [0_usize, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
        let demand = Demand {
            frame: 0,
            seam: [0, 1, 2, 3, 4, 5],
            marks: [(6, 7), (8, 7)],
            weights: [2, 5],
        };
        let base = solve(demand, 10_000, |x, y| {
            live.iter()
                .any(|i| (usize::from(x), usize::from(y)) == (3 + i % 9, 3 + i / 9))
        })
        .or_invariant("base chart");
        for frame in 0..8 {
            let mut rotated = demand;
            rotated.frame = frame;
            rotated.marks = [(6, 7), (8, 7)].map(|p| point(frame, p).or_invariant("frame"));
            let physical = live.map(|i| {
                point(
                    frame,
                    (
                        u8::try_from(3 + i % 9).or_invariant("x"),
                        u8::try_from(3 + i / 9).or_invariant("y"),
                    ),
                )
                .or_invariant("point")
            });
            let out = solve(rotated, 10_000, |x, y| physical.contains(&(x, y)))
                .or_invariant("transported chart");
            assert_eq!(
                (out.coefficients, out.forward, out.reverse),
                (base.coefficients, base.forward, base.reverse)
            );
            let mut wrong = rotated;
            wrong.marks.swap(0, 1);
            let mut reads = 0;
            assert!(
                solve(wrong, 10_000, |_, _| {
                    reads += 1;
                    false
                })
                .is_none()
            );
            assert_eq!(reads, 0);
        }
    }
}
