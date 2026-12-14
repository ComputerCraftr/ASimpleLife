#[cfg(any(test, feature = "experimental-future"))]
use crate::RequiredExt;
#[cfg(any(test, feature = "experimental-future"))]
use std::ops::RangeInclusive;

#[cfg(any(test, feature = "experimental-future"))]
const INLETS_PER_SIDE: usize = 3;
#[cfg(any(test, feature = "experimental-future"))]
const CHOICES_PER_SIDE: usize = 1 << INLETS_PER_SIDE;
#[cfg(any(test, feature = "experimental-future"))]
const PREFIX_SIDE: usize = INLETS_PER_SIDE + 2;
#[cfg(any(test, feature = "experimental-future"))]
const PREFIX_SIZE: usize = PREFIX_SIDE * PREFIX_SIDE * PREFIX_SIDE;

#[cfg(any(test, feature = "experimental-future"))]
type Counts = [i16; 3];

/// An ordered, explicitly demanded one-tick observation. `frame` transports
/// the whole physical source chart; the seam preserves the six inlet labels.
#[derive(Clone, Copy)]
#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) struct Demand {
    pub(in crate::hashlife) frame: u8,
    pub(in crate::hashlife) seam: [u8; 6],
    pub(in crate::hashlife) marks: [(u8, u8); 2],
    pub(in crate::hashlife) weights: [u8; 2],
    pub(in crate::hashlife) live_range: [i16; 2],
}

pub(in crate::hashlife) fn point(frame: u8, (mut x, mut y): (u8, u8)) -> Option<(u8, u8)> {
    if frame >= 8 {
        return None;
    }
    if frame & 1 != 0 {
        x = 15 - x;
    }
    for _ in 0..frame / 2 {
        (x, y) = (15 - y, x);
    }
    Some((x, y))
}

/// Bind each receiver and inlet to its physical support before examining the
/// source. Exactly six fixed cells cover both 3x3 receiver neighborhoods;
/// inlet cells are variables, so their present values are deliberately unused.
#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) fn bind<F: FnMut(u8, u8) -> bool>(
    demand: Demand,
    read: F,
) -> Option<Readout> {
    let seam = source_binding(demand, read)?;
    degree_two(
        seam,
        demand.live_range[0],
        demand.live_range[1],
        demand.weights,
    )
}

#[cfg(any(test, feature = "experimental-future"))]
pub(super) fn source_binding<F: FnMut(u8, u8) -> bool>(
    demand: Demand,
    mut read: F,
) -> Option<MarkedSeam> {
    const MARKS: [(u8, u8); 2] = [(7, 7), (8, 7)];
    const INLETS: [(u8, u8); 6] = [(6, 6), (7, 6), (7, 8), (8, 6), (8, 8), (9, 7)];
    const FIXED: [(u8, u8); 6] = [(9, 6), (6, 7), (7, 7), (8, 7), (6, 8), (9, 8)];
    if demand.seam != [0, 1, 2, 3, 4, 5]
        || demand.marks
            != [
                point(demand.frame, MARKS[0])?,
                point(demand.frame, MARKS[1])?,
            ]
        || !(0..=6).contains(&demand.live_range[0])
        || !(demand.live_range[0]..=6).contains(&demand.live_range[1])
    {
        return None;
    }
    let fixed = FIXED.map(|p| {
        let (x, y) = point(demand.frame, p).or_invariant("validated frame");
        read(x, y)
    });
    let incidence = |(x, y): (u8, u8)| MARKS.map(|(u, v)| x.abs_diff(u).max(y.abs_diff(v)) == 1);
    let seam = MarkedSeam {
        west: InletBag([
            incidence(INLETS[0]),
            incidence(INLETS[1]),
            incidence(INLETS[2]),
        ]),
        east: InletBag([
            incidence(INLETS[3]),
            incidence(INLETS[4]),
            incidence(INLETS[5]),
        ]),
        centers_alive: [fixed[2], fixed[3]],
        fixed_neighbor_counts: MARKS.map(|(u, v)| {
            i16::try_from(
                FIXED
                    .into_iter()
                    .zip(fixed)
                    .filter(|&((x, y), alive)| alive && x.abs_diff(u).max(y.abs_diff(v)) == 1)
                    .count(),
            )
            .or_invariant("six fixed cells")
        }),
    };
    Some(seam)
}

/// One receiver flag per physical inlet. The third coordinate of each bag
/// row counts the active inlets once, even when an inlet reaches both marks.
#[derive(Clone, Copy)]
#[cfg(any(test, feature = "experimental-future"))]
pub(super) struct InletBag(pub(super) [[bool; 2]; INLETS_PER_SIDE]);

#[cfg(any(test, feature = "experimental-future"))]
impl InletBag {
    fn rows(self) -> [Counts; CHOICES_PER_SIDE] {
        std::array::from_fn(|assignment| {
            let mut counts = [0; 3];
            for (port, incidence) in self.0.into_iter().enumerate() {
                if assignment & (1 << port) != 0 {
                    counts[0] += i16::from(incidence[0]);
                    counts[1] += i16::from(incidence[1]);
                    counts[2] += 1;
                }
            }
            counts
        })
    }
}

#[cfg(any(test, feature = "experimental-future"))]
struct CountPrefix([u16; PREFIX_SIZE]);

#[cfg(any(test, feature = "experimental-future"))]
impl CountPrefix {
    fn new(rows: [Counts; CHOICES_PER_SIDE]) -> Self {
        let mut prefix = [0_u16; PREFIX_SIZE];
        for row in rows {
            let coordinate =
                row.map(|x| usize::try_from(x + 1).or_invariant("nonnegative prefix coordinate"));
            prefix[Self::index(coordinate)] += 1;
        }
        for stride in [1, PREFIX_SIDE, PREFIX_SIDE * PREFIX_SIDE] {
            for z in 1..PREFIX_SIDE {
                for y in 1..PREFIX_SIDE {
                    for x in 1..PREFIX_SIDE {
                        let index = Self::index([x, y, z]);
                        prefix[index] += prefix[index - stride];
                    }
                }
            }
        }
        Self(prefix)
    }

    fn index([x, y, z]: [usize; 3]) -> usize {
        x + PREFIX_SIDE * (y + PREFIX_SIDE * z)
    }

    fn contract(&self, bounds: [RangeInclusive<i16>; 3]) -> (u16, usize) {
        let min = std::array::from_fn::<_, 3, _>(|i| (*bounds[i].start()).max(0));
        let max = std::array::from_fn::<_, 3, _>(|i| (*bounds[i].end()).min(3));
        if (0..3).any(|i| min[i] > max[i]) {
            return (0, 0);
        }
        let volume = (0_u8..8).fold(0_i16, |sum, corner| {
            let coordinate = std::array::from_fn(|i| {
                let value = if corner & (1 << i) == 0 {
                    max[i] + 1
                } else {
                    min[i]
                };
                usize::try_from(value).or_invariant("bounded range coordinate")
            });
            let count = i16::try_from(self.0[Self::index(coordinate)])
                .or_invariant("at most eight assignments");
            if corner.count_ones().is_multiple_of(2) {
                sum + count
            } else {
                sum - count
            }
        });
        (
            u16::try_from(volume).or_invariant("nonnegative box count"),
            1,
        )
    }
}

/// The finite sum-product instance enters with the physical receiver
/// incidences and the exact contributions of the fixed cells.
#[derive(Clone, Copy)]
#[cfg(any(test, feature = "experimental-future"))]
pub(super) struct MarkedSeam {
    pub(super) west: InletBag,
    pub(super) east: InletBag,
    pub(super) centers_alive: [bool; 2],
    pub(super) fixed_neighbor_counts: [i16; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) struct Readout {
    pub(in crate::hashlife) coefficient: u64,
    pub(in crate::hashlife) output_counts: [u16; 4],
    pub(in crate::hashlife) range_queries: usize,
}

/// The ranges are disjoint within each output branch. A dead mark is the
/// complement of its birth or survival interval, not a second independent
/// count query with overlapping cases.
#[cfg(any(test, feature = "experimental-future"))]
fn allowed_neighbor_counts(center: bool, next: bool) -> &'static [(i16, i16)] {
    match (center, next) {
        (true, true) => &[(2, 3)],
        (false, true) => &[(3, 3)],
        (true, false) => &[(0, 1), (4, 8)],
        (false, false) => &[(0, 2), (4, 8)],
    }
}

/// Eliminate west inlet variables with one bounded dominance table and
/// pull back the degree-two marked coefficient. Only the four observed
/// output pairs survive the elimination.
#[cfg(any(test, feature = "experimental-future"))]
pub(super) fn degree_two(
    seam: MarkedSeam,
    min_live: i16,
    max_live: i16,
    weights: [u8; 2],
) -> Option<Readout> {
    if !(0..=6).contains(&min_live)
        || !(min_live..=6).contains(&max_live)
        || seam
            .fixed_neighbor_counts
            .iter()
            .any(|n| !(0..=8).contains(n))
    {
        return None;
    }
    let west = seam.west.rows();
    let east = seam.east.rows();
    for mark in 0..2 {
        let maximum = seam.fixed_neighbor_counts[mark]
            + west[CHOICES_PER_SIDE - 1][mark]
            + east[CHOICES_PER_SIDE - 1][mark];
        if maximum > 8 {
            return None;
        }
    }
    let prefix = CountPrefix::new(west);
    let mut range_queries = 0;
    let mut coefficient = 0;
    let mut output_counts = [0_u16; 4];
    for (output, count) in output_counts.iter_mut().enumerate() {
        let bits = [output & 2 != 0, output & 1 != 0];
        let west_mark = allowed_neighbor_counts(seam.centers_alive[0], bits[0]);
        let east_mark = allowed_neighbor_counts(seam.centers_alive[1], bits[1]);
        for [west, east, live] in east {
            let shifts = [
                west + seam.fixed_neighbor_counts[0],
                east + seam.fixed_neighbor_counts[1],
            ];
            for &(a, b) in west_mark {
                for &(c, d) in east_mark {
                    let (ways, queries) = prefix.contract([
                        (a - shifts[0])..=(b - shifts[0]),
                        (c - shifts[1])..=(d - shifts[1]),
                        (min_live - live)..=(max_live - live),
                    ]);
                    *count += ways;
                    range_queries += queries;
                }
            }
        }
        let weight =
            u64::from(bits[0]) * u64::from(weights[0]) + u64::from(bits[1]) * u64::from(weights[1]);
        coefficient += u64::from(*count) * weight * weight.saturating_sub(1) / 2;
    }
    Some(Readout {
        coefficient,
        output_counts,
        range_queries,
    })
}

#[cfg(test)]
mod tests {
    use super::{Demand, InletBag, MarkedSeam, Readout, bind, degree_two, point};
    use crate::RequiredExt;

    #[test]
    fn faq_source_binding_reads_only_fixed_cells_in_transported_chart() {
        for frame in 0..8 {
            let demand = Demand {
                frame,
                seam: [0, 1, 2, 3, 4, 5],
                marks: [
                    point(frame, (7, 7)).or_invariant("mark"),
                    point(frame, (8, 7)).or_invariant("mark"),
                ],
                weights: [4, 7],
                live_range: [2, 4],
            };
            let fixed = [(7, 7), (6, 7), (9, 8)].map(|p| point(frame, p).or_invariant("fixed"));
            let mut reads = Vec::new();
            let result = bind(demand, |x, y| {
                reads.push((x, y));
                fixed.contains(&(x, y))
            })
            .or_invariant("admitted seam");
            assert_eq!(
                (result.output_counts, result.coefficient),
                ([25, 0, 20, 5], 395)
            );
            reads.sort_unstable();
            reads.dedup();
            assert_eq!(reads.len(), 6);
            let mut wrong = demand;
            wrong.seam.swap(0, 1);
            let mut invalid_reads = 0;
            assert!(
                bind(wrong, |_, _| {
                    invalid_reads += 1;
                    false
                })
                .is_none()
            );
            assert_eq!(invalid_reads, 0);
            wrong = demand;
            wrong.marks.swap(0, 1);
            assert!(
                bind(wrong, |_, _| {
                    invalid_reads += 1;
                    false
                })
                .is_none()
            );
            assert_eq!(invalid_reads, 0);
        }
    }

    #[test]
    fn faq_ai_preserves_both_receivers_across_a_mixed_physical_seam() {
        let marks = [(7_i16, 7_i16), (8, 7)];
        let fixed = [(7_i16, 7_i16), (6, 7), (9, 8)];
        let west = [(6_i16, 6_i16), (7, 6), (7, 8)];
        let east = [(8_i16, 6_i16), (8, 8), (9, 7)];
        let incidence =
            |(x, y): (i16, i16)| marks.map(|(u, v)| x.abs_diff(u).max(y.abs_diff(v)) == 1);
        let seam = MarkedSeam {
            west: InletBag(west.map(incidence)),
            east: InletBag(east.map(incidence)),
            centers_alive: marks.map(|mark| fixed.contains(&mark)),
            fixed_neighbor_counts: marks.map(|mark| {
                let count = fixed
                    .iter()
                    .filter(|&&(x, y)| x.abs_diff(mark.0).max(y.abs_diff(mark.1)) == 1)
                    .count();
                i16::try_from(count).or_invariant("fixture neighbor count fits")
            }),
        };
        let mut literal = [0_u16; 4];
        for input in 0_u8..64 {
            if !(2..=4).contains(&input.count_ones()) {
                continue;
            }
            let mut board = [[false; 16]; 16];
            for (x, y) in fixed.into_iter().chain(
                west.into_iter()
                    .chain(east)
                    .enumerate()
                    .filter_map(|(i, port)| (input & (1 << i) != 0).then_some(port)),
            ) {
                board[usize::try_from(y).or_invariant("fixture row fits")]
                    [usize::try_from(x).or_invariant("fixture column fits")] = true;
            }
            let output = marks.map(|(x, y)| {
                let x = usize::try_from(x).or_invariant("fixture column fits");
                let y = usize::try_from(y).or_invariant("fixture row fits");
                let mut count = 0;
                for dy in 0..3 {
                    for dx in 0..3 {
                        if (dx, dy) != (1, 1) {
                            count += u8::from(board[y + dy - 1][x + dx - 1]);
                        }
                    }
                }
                usize::from(count == 3 || (count == 2 && board[y][x]))
            });
            literal[output[0] * 2 + output[1]] += 1;
        }
        assert_eq!(literal, [25, 0, 20, 5]);
        assert_eq!(
            degree_two(seam, 2, 4, [4, 7]),
            Some(Readout {
                coefficient: 395,
                output_counts: literal,
                range_queries: 31,
            })
        );
    }
}
