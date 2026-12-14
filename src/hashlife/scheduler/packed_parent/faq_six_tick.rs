//! Bounded twelve-port marked Life query. This is an opt-in experiment.
//!
//! A conservative ternary pass proves which ports can affect all six sampled
//! cells. Remaining assignments are evaluated in 64-context Boolean lanes.
//! This is a bounded chart, not a general future-equivalence certificate.

use crate::RequiredExt;

const SIDE: usize = 24;
const CELLS: usize = SIDE * SIDE;
const STEPS: usize = 6;
const PORTS: [(u8, u8); 12] = [
    (10, 10),
    (11, 11),
    (12, 12),
    (10, 12),
    (11, 10),
    (12, 10),
    (15, 10),
    (15, 11),
    (16, 10),
    (16, 11),
    (16, 12),
    (17, 11),
];
const MARKS: [(u8, u8); 2] = [(10, 11), (12, 11)];
const UNK: u8 = 2;

/// Guarded physical chart, inlet order, marked covector and incoming recurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Demand {
    pub frame: u8,
    pub seam: [u8; 12],
    pub marks: [(u8, u8); 2],
    pub weights: [u8; 2],
    pub prior: [u8; 2],
}

/// Exact readout for one physical inlet assignment, in inlet bit order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub cells: [[bool; 2]; 3],
    pub coefficients: [u8; 3],
    pub forward: Option<u8>,
    pub reverse: Option<u8>,
}

/// Work includes the conservative source acquisition, not only reduced lanes.
#[derive(Debug)]
pub struct Response {
    values: Vec<Outcome>,
    pub active_ports: u16,
    pub source_reads: usize,
    pub abstract_updates: usize,
    pub lane_gates: usize,
    pub work_bound: usize,
    /// Peak reserved storage for the result buffer during the query.
    pub buffer_bytes: usize,
}

impl Response {
    /// Read the exact result for a twelve-bit physical inlet assignment.
    pub fn outcome(&self, assignment: usize) -> Option<Outcome> {
        if assignment >= 4096 {
            return None;
        }
        if self.active_ports == 0x0fff {
            return self.values.get(assignment).copied();
        }
        let (mut compact, mut bit) = (0, 0);
        for port in 0..12 {
            if self.active_ports & (1 << port) != 0 {
                compact |= ((assignment >> port) & 1) << bit;
                bit += 1;
            }
        }
        self.values.get(compact).copied()
    }

    /// Iterate in complete physical inlet order without expanding the result.
    pub fn outcomes(&self) -> impl ExactSizeIterator<Item = Outcome> + '_ {
        (0..4096).map(|assignment| self.outcome(assignment).or_invariant("valid packed result"))
    }
}

fn point(frame: u8, (x, y): (u8, u8)) -> Option<(u8, u8)> {
    if x >= 24 || y >= 24 {
        return None;
    }
    let symmetry = crate::symmetry::D4Symmetry::ALL.get(usize::from(frame))?;
    let (x, y) = symmetry.transform_coords(usize::from(x), usize::from(y), SIDE - 1);
    Some((u8::try_from(x).ok()?, u8::try_from(y).ok()?))
}

fn index((x, y): (u8, u8)) -> usize {
    usize::from(y) * SIDE + usize::from(x)
}

fn visit_neighbors(i: usize, mut f: impl FnMut(usize)) {
    let x = i % SIDE;
    let y = i / SIDE;
    for ny in y.saturating_sub(1)..=(y + 1).min(SIDE - 1) {
        for nx in x.saturating_sub(1)..=(x + 1).min(SIDE - 1) {
            if nx != x || ny != y {
                f(ny * SIDE + nx);
            }
        }
    }
}

// Exact image of the Cartesian product of ternary inputs; the interval may
// include impossible correlated counts, so this can lose precision, never soundness.
fn abstract_cell(center: u8, low: u8, high: u8) -> u8 {
    let mut outcomes = 0_u8;
    for n in low..=high {
        for c in 0..=1 {
            if center != UNK && center != c {
                continue;
            }
            let live = n == 3 || n == 2 && c == 1;
            outcomes |= if live { 2 } else { 1 };
        }
    }
    match outcomes {
        1 => 0,
        2 => 1,
        _ => UNK,
    }
}

pub(in crate::hashlife) fn packed_cell(center: u64, neighbors: &[u64; 8]) -> u64 {
    let (mut one, mut two, mut four, mut eight) = (0, 0, 0, 0);
    for &v in neighbors {
        let carry = one & v;
        one ^= v;
        let c2 = two & carry;
        two ^= carry;
        let c3 = four & c2;
        four ^= c2;
        eight ^= c3;
    }
    two & !four & !eight & (one | center)
}

fn trace(values: [u8; 3], prior: [u8; 2], reverse: bool) -> Option<u8> {
    let (mut a, mut b) = (u16::from(prior[0]), u16::from(prior[1]));
    for i in 0..3 {
        let c = values[if reverse { 2 - i } else { i }];
        (a, b) = ((a * u16::from(c) + b) % 25, a);
        if a == 3 {
            return Some([2, 4, 6][i]);
        }
    }
    None
}

pub(in crate::hashlife) fn valid_chart(demand: Demand) -> bool {
    demand.seam == std::array::from_fn(|i| u8::try_from(i).unwrap_or(u8::MAX))
        && demand.frame < 8
        && demand.prior.into_iter().all(|x| x < 25)
        && demand.marks == MARKS.map(|p| point(demand.frame, p).unwrap_or((u8::MAX, u8::MAX)))
}

pub(in crate::hashlife) fn solve<F: FnMut(Option<(u8, u8)>) -> Option<bool>>(
    demand: Demand,
    budget: usize,
    reduce: bool,
    mut reduced: Vec<Outcome>,
    mut read: F,
) -> Option<Response> {
    if !valid_chart(demand) {
        return None;
    }
    let mut required = [[false; CELLS]; STEPS + 1];
    for t in [2, 4, 6] {
        for mark in MARKS {
            required[t][index(mark)] = true;
        }
    }
    for t in (1..=STEPS).rev() {
        for i in 0..CELLS {
            if required[t][i] {
                required[t - 1][i] = true;
                visit_neighbors(i, |j| required[t - 1][j] = true);
            }
        }
    }
    let abstract_updates = required[1..]
        .iter()
        .map(|r| r.iter().filter(|&&b| b).count())
        .sum::<usize>();
    let source_reads = required[0]
        .iter()
        .enumerate()
        .filter(|&(i, &b)| b && !PORTS.iter().any(|&p| index(p) == i))
        .count();
    // Charge the full acquisition and worst-case baseline before touching source.
    let upper = abstract_updates
        .checked_mul(10)?
        .checked_add(source_reads)?
        .checked_add(64_usize.checked_mul(abstract_updates.checked_mul(10)?.checked_add(CELLS)?)?)?
        .checked_add(4096 * 512)?;
    if upper > budget {
        return None;
    }
    let mut abstract_values = [[0_u8; CELLS]; STEPS + 1];
    let mut dependencies = [[0_u16; CELLS]; STEPS + 1];
    for i in 0..CELLS {
        if required[0][i] {
            if let Some(p) = PORTS.iter().position(|&p| index(p) == i) {
                abstract_values[0][i] = UNK;
                dependencies[0][i] = 1 << p;
            } else {
                let coord = (u8::try_from(i % SIDE).ok()?, u8::try_from(i / SIDE).ok()?);
                let (x, y) = point(demand.frame, coord)?;
                abstract_values[0][i] = u8::from(read(Some((x, y)))?);
            }
        }
    }
    for t in 1..=STEPS {
        read(None)?;
        for i in 0..CELLS {
            if required[t][i] {
                let (mut low, mut high, mut dep) = (0_u8, 0_u8, dependencies[t - 1][i]);
                visit_neighbors(i, |j| {
                    low += u8::from(abstract_values[t - 1][j] == 1);
                    high += u8::from(abstract_values[t - 1][j] != 0);
                    dep |= dependencies[t - 1][j];
                });
                let value = abstract_cell(abstract_values[t - 1][i], low, high);
                abstract_values[t][i] = value;
                dependencies[t][i] = if value == UNK { dep } else { 0 };
            }
        }
    }
    let mut active = 0_u16;
    for t in [2, 4, 6] {
        for mark in MARKS {
            active |= dependencies[t][index(mark)];
        }
    }
    if !reduce {
        active = (1 << 12) - 1;
    }
    let mut port_storage = [0_usize; 12];
    let mut port_count = 0;
    for port in 0..12 {
        if active & (1 << port) != 0 {
            port_storage[port_count] = port;
            port_count += 1;
        }
    }
    let ports = &port_storage[..port_count];
    let assignments = 1_usize << port_count;
    let mut needed = [[false; CELLS]; STEPS + 1];
    for t in [2, 4, 6] {
        for mark in MARKS {
            needed[t][index(mark)] = true;
        }
    }
    for t in (1..=STEPS).rev() {
        for i in 0..CELLS {
            if needed[t][i] && abstract_values[t][i] == UNK {
                needed[t - 1][i] = true;
                visit_neighbors(i, |j| needed[t - 1][j] = true);
            }
        }
    }
    if reduced.capacity() < assignments {
        return None;
    }
    let buffer_bytes = reduced
        .capacity()
        .checked_mul(std::mem::size_of::<Outcome>())?;
    let mut lane_gates = 0;
    for base in (0..assignments).step_by(64) {
        read(None)?;
        let mut state = [0_u64; CELLS];
        for i in 0..CELLS {
            if needed[0][i] {
                if let Some(p) = PORTS.iter().position(|&p| index(p) == i) {
                    if let Some(bit) = ports.iter().position(|&x| x == p) {
                        for lane in 0..64 {
                            if base + lane < assignments && ((base + lane) >> bit) & 1 != 0 {
                                state[i] |= 1 << lane;
                            }
                        }
                    }
                } else if abstract_values[0][i] == 1 {
                    state[i] = u64::MAX;
                }
            }
        }
        let mut words = [[0_u64; 2]; 3];
        for t in 1..=STEPS {
            let mut next = [0_u64; CELLS];
            for i in 0..CELLS {
                if needed[t][i] {
                    if abstract_values[t][i] != UNK {
                        next[i] = if abstract_values[t][i] == 1 {
                            u64::MAX
                        } else {
                            0
                        };
                        continue;
                    }
                    let mut neighbors = [0_u64; 8];
                    let mut n = 0;
                    visit_neighbors(i, |j| {
                        neighbors[n] = state[j];
                        n += 1;
                    });
                    next[i] = packed_cell(state[i], &neighbors);
                    lane_gates += 1;
                }
            }
            if t % 2 == 0 {
                words[t / 2 - 1] = MARKS.map(|p| next[index(p)]);
            }
            state = next;
        }
        for lane in 0..64 {
            if base + lane >= assignments {
                break;
            }
            let cells = words.map(|row| row.map(|w| w & (1 << lane) != 0));
            let coefficients = cells.map(|row| {
                let sum = u32::from(row[0]) * u32::from(demand.weights[0])
                    + u32::from(row[1]) * u32::from(demand.weights[1]);
                u8::try_from((sum * sum.saturating_sub(1) / 2) % 25).unwrap_or(0)
            });
            reduced.push(Outcome {
                cells,
                coefficients,
                forward: trace(coefficients, demand.prior, false),
                reverse: trace(coefficients, demand.prior, true),
            });
        }
    }

    read(None)?;
    Some(Response {
        values: reduced,
        active_ports: active,
        source_reads,
        abstract_updates,
        lane_gates,
        work_bound: upper,
        buffer_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        CELLS, Demand, MARKS, Outcome, PORTS, Response, SIDE, UNK, abstract_cell, index, point,
        solve, trace, visit_neighbors,
    };
    use crate::RequiredExt;

    fn test_solve<F: FnMut(u8, u8) -> bool>(
        demand: Demand,
        budget: usize,
        reduce: bool,
        mut read: F,
    ) -> Option<Response> {
        solve(demand, budget, reduce, Vec::with_capacity(4096), |point| {
            Some(point.is_some_and(|(x, y)| read(x, y)))
        })
    }

    fn demand(frame: u8) -> Demand {
        Demand {
            frame,
            seam: std::array::from_fn(|i| u8::try_from(i).unwrap_or(255)),
            marks: MARKS.map(|p| point(frame, p).unwrap_or((255, 255))),
            weights: [3, 7],
            prior: [1, 2],
        }
    }

    fn literal(board: &[bool; CELLS], assignment: usize, request: Demand) -> Outcome {
        let mut state = *board;
        for (port, &p) in PORTS.iter().enumerate() {
            state[index(p)] = assignment & (1 << port) != 0;
        }
        let mut cells = [[false; 2]; 3];
        for tick in 1..=6 {
            let mut next = [false; CELLS];
            for i in 0..CELLS {
                let mut n = 0;
                visit_neighbors(i, |j| n += usize::from(state[j]));
                next[i] = n == 3 || n == 2 && state[i];
            }
            if tick % 2 == 0 {
                cells[tick / 2 - 1] = MARKS.map(|p| next[index(p)]);
            }
            state = next;
        }
        let coefficients = cells.map(|row| {
            let sum = u32::from(row[0]) * u32::from(request.weights[0])
                + u32::from(row[1]) * u32::from(request.weights[1]);
            u8::try_from((sum * sum.saturating_sub(1) / 2) % 25).unwrap_or(0)
        });
        Outcome {
            cells,
            coefficients,
            forward: trace(coefficients, request.prior, false),
            reverse: trace(coefficients, request.prior, true),
        }
    }

    #[test]
    fn ternary_transfer_never_excludes_a_concrete_life_outcome() {
        for pattern in 0..3_usize.pow(9) {
            let mut values = [0_u8; 9];
            let mut number = pattern;
            for v in &mut values {
                *v = u8::try_from(number % 3).unwrap_or(0);
                number /= 3;
            }
            let low = u8::try_from(values[1..].iter().filter(|&&v| v == 1).count())
                .or_invariant("eight neighbors");
            let high = u8::try_from(values[1..].iter().filter(|&&v| v != 0).count())
                .or_invariant("eight neighbors");
            let abstract_result = abstract_cell(values[0], low, high);
            for bits in 0..512 {
                if values
                    .iter()
                    .enumerate()
                    .any(|(i, &v)| v != UNK && usize::from(v) != (bits >> i) & 1)
                {
                    continue;
                }
                let n = (bits >> 1).count_ones();
                let c = bits & 1 != 0;
                let concrete = u8::from(n == 3 || n == 2 && c);
                assert!(abstract_result == UNK || abstract_result == concrete);
            }
        }
    }

    #[test]
    fn twelve_port_dense_and_saturated_charts_keep_all_results_exact() {
        let mut seed = 98127_u32;
        let mut dense = [false; CELLS];
        for cell in &mut dense {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *cell = (seed >> 5) % 10 < 4;
        }
        for board in [dense, [true; CELLS]] {
            let request = demand(0);
            let full = test_solve(request, 10_000_000, false, |x, y| board[index((x, y))])
                .or_invariant("bounded test fixture");
            let reduced = test_solve(request, 10_000_000, true, |x, y| board[index((x, y))])
                .or_invariant("bounded test fixture");
            assert!(full.outcomes().eq(reduced.outcomes()));
            for assignment in [0, 17, 2048, 4095] {
                assert_eq!(
                    reduced
                        .outcome(assignment)
                        .or_invariant("bounded test fixture"),
                    literal(&board, assignment, request)
                );
            }
        }
    }

    #[test]
    fn twelve_port_reduction_matches_full_lanes_scalar_and_refusals() {
        // Deterministic mixed chart: the second sample of the donor's
        // independently reproduced sparse fixture stream.
        let mut seed = 89127_u32;
        let mut board = [false; CELLS];
        for _ in 0..2 {
            for (i, cell) in board.iter_mut().enumerate() {
                let (x, y) = (i % SIDE, i / SIDE);
                *cell = if (14..=22).contains(&x) && (4..=19).contains(&y) {
                    true
                } else {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 5) % 10 < 2
                };
            }
        }
        let base = demand(0);
        let solve_board = |request, reduce| {
            test_solve(request, 10_000_000, reduce, |x, y| board[index((x, y))])
                .or_invariant("bounded test fixture")
        };
        let full = solve_board(base, false);
        let reduced = solve_board(base, true);
        assert!(full.outcomes().eq(reduced.outcomes()));
        assert!((2..12).contains(&reduced.active_ports.count_ones()));
        assert!(reduced.lane_gates < full.lane_gates);
        // Refuse after propagation has started; no partial response escapes.
        let mut polls = 0;
        let cancelled = solve(base, 10_000_000, false, Vec::with_capacity(4096), |point| {
            if let Some((x, y)) = point {
                return Some(board[index((x, y))]);
            }
            polls += 1;
            (polls < 10).then_some(false)
        });
        assert!(cancelled.is_none());
        assert_eq!(polls, 10);
        for port in 0..12 {
            if reduced.active_ports & (1 << port) == 0 {
                for assignment in 0..4096 {
                    assert_eq!(
                        full.outcome(assignment),
                        full.outcome(assignment ^ (1 << port))
                    );
                }
            }
        }
        for n in 0..128 {
            let assignment = (n * 37) % 4096;
            assert_eq!(
                reduced
                    .outcome(assignment)
                    .or_invariant("bounded test fixture"),
                literal(&board, assignment, base)
            );
        }
        let heavy = Demand {
            weights: [255, 255],
            ..base
        };
        let max_weights = solve_board(heavy, true);
        for assignment in [0, 1, 255, 4095] {
            assert_eq!(
                max_weights
                    .outcome(assignment)
                    .or_invariant("bounded test fixture"),
                literal(&board, assignment, heavy)
            );
        }
        let mut invalid = base;
        invalid.seam.swap(0, 1);
        let mut reads = 0;
        assert!(
            test_solve(invalid, 10_000_000, true, |_, _| {
                reads += 1;
                false
            })
            .is_none()
        );
        assert_eq!(reads, 0);
        let mut budget_reads = 0;
        assert!(
            test_solve(base, 1, true, |_, _| {
                budget_reads += 1;
                false
            })
            .is_none()
        );
        assert_eq!(budget_reads, 0);
        invalid = base;
        invalid.marks.swap(0, 1);
        assert!(test_solve(invalid, 10_000_000, true, |_, _| false).is_none());
        invalid = base;
        invalid.prior = [25, 0];
        assert!(test_solve(invalid, 10_000_000, true, |_, _| false).is_none());
        for frame in 0..8 {
            let request = demand(frame);
            let mut physical = [false; CELLS];
            for y in 0_u8..24 {
                for x in 0_u8..24 {
                    let p = (x, y);
                    physical[index(point(frame, p).or_invariant("bounded test fixture"))] =
                        board[index(p)];
                }
            }
            let observed = test_solve(request, 10_000_000, true, |x, y| physical[index((x, y))])
                .or_invariant("bounded test fixture");
            assert!(observed.outcomes().eq(reduced.outcomes()));
        }
        assert_ne!(trace([0, 0, 0], [1, 2], false), Some(2));
    }
}
