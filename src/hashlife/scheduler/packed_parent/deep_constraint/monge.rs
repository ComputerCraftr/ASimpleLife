//! A source-bound, one-tick minimum over a four-inlet Life seam.
//! Rows and columns are physical inlet assignments in binary order.
#[cfg(any(test, feature = "experimental-future"))]
use super::faq_ai::{self, Demand, MarkedSeam};

#[cfg(any(test, feature = "experimental-future"))]
const PORT_MASKS: [u16; 6] = [0xf0f0, 0xaaaa, 0xcccc, 0, 0, 0xff00];

#[cfg(any(test, feature = "experimental-future"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) struct Minimum {
    pub(in crate::hashlife) cost: u16,
    pub(in crate::hashlife) witnesses: u16,
    pub(in crate::hashlife) row_minima: [u8; 4],
    pub(in crate::hashlife) probes: usize,
    pub(in crate::hashlife) certified: bool,
}

#[cfg(any(test, feature = "experimental-future"))]
fn add(planes: &mut [u16; 4], input: u16) {
    let mut carry = input;
    for plane in planes {
        let next = *plane & carry;
        *plane ^= carry;
        carry = next;
    }
}

#[cfg(any(test, feature = "experimental-future"))]
fn source_factors(seam: MarkedSeam) -> [u16; 2] {
    std::array::from_fn(|mark| {
        let mut planes = [0_u16; 4];
        for _ in 0..seam.fixed_neighbor_counts[mark] {
            add(&mut planes, u16::MAX);
        }
        for (input, incidence) in PORT_MASKS
            .into_iter()
            .zip(seam.west.0.into_iter().chain(seam.east.0))
        {
            if incidence[mark] {
                add(&mut planes, input);
            }
        }
        let two_or_three = planes[1] & !planes[2] & !planes[3];
        let alive = if seam.centers_alive[mark] {
            u16::MAX
        } else {
            0
        };
        two_or_three & (planes[0] | alive)
    })
}

#[cfg(any(test, feature = "experimental-future"))]
fn cost(factors: [u16; 2], weights: [u8; 2], row: usize, col: usize) -> u16 {
    let bit = row * 4 + col;
    ((factors[0] >> bit) & 1) * u16::from(weights[0])
        + ((factors[1] >> bit) & 1) * u16::from(weights[1])
}

/// Certify every adjacent square on the exact physical response factors.
/// The dense 4x4 cost chart is never constructed.
pub(super) fn certify<F: Fn(usize, usize) -> u16>(cost: &F) -> bool {
    for row in 0..3 {
        for col in 0..3 {
            let diagonal = cost(row, col) + cost(row + 1, col + 1);
            let crossed = cost(row, col + 1) + cost(row + 1, col);
            if diagonal > crossed {
                return false;
            }
        }
    }
    true
}

/// Visit the four rows in divide-and-conquer order. The leftmost minimizing
/// columns of a certified chart are nondecreasing, so each result narrows the
/// column range of its neighboring rows.
pub(super) fn row_minima<F: Fn(usize, usize) -> u16>(
    cost: &F,
    probes: &mut usize,
    certified: bool,
) -> [u8; 4] {
    let mut row_minimum = |row, first: u8, last| {
        let mut best = first;
        let mut best_cost = cost(row, usize::from(first));
        *probes += 1;
        for col in first + 1..=last {
            let candidate = cost(row, usize::from(col));
            *probes += 1;
            if candidate < best_cost {
                best = col;
                best_cost = candidate;
            }
        }
        best
    };
    if !certified {
        return [
            row_minimum(0, 0, 3),
            row_minimum(1, 0, 3),
            row_minimum(2, 0, 3),
            row_minimum(3, 0, 3),
        ];
    }
    let third = row_minimum(2, 0, 3);
    let second = row_minimum(1, 0, third);
    let first = row_minimum(0, 0, second);
    let fourth = row_minimum(3, third, 3);
    [first, second, third, fourth]
}

#[cfg(any(test, feature = "experimental-future"))]
/// Exact guarded Monge contraction for cost-only demands. Inputs 3 and 4
/// are fixed dead. Other guards and witness semantics use the exact route.
pub(in crate::hashlife) fn solve<F: FnMut(u8, u8) -> bool>(
    demand: Demand,
    read: F,
) -> Option<Minimum> {
    if demand.live_range != [0, 6] {
        return None;
    }
    let factors = source_factors(faq_ai::source_binding(demand, read)?);
    let evaluate = |row, col| cost(factors, demand.weights, row, col);
    let certified = certify(&evaluate);
    let mut probes = 0;
    let rows = row_minima(&evaluate, &mut probes, certified);
    let minimum = rows
        .into_iter()
        .enumerate()
        .map(|(row, col)| cost(factors, demand.weights, row, usize::from(col)))
        .min()?;
    // Recover every minimizing assignment from the two receiver factors.
    // This preserves ties without another sixteen-cell response table.
    let mut witnesses = 0;
    for output in 0..4 {
        let output_cost = u16::from(output & 2 != 0) * u16::from(demand.weights[0])
            + u16::from(output & 1 != 0) * u16::from(demand.weights[1]);
        if output_cost == minimum {
            let left = if output & 2 != 0 {
                factors[0]
            } else {
                !factors[0]
            };
            let right = if output & 1 != 0 {
                factors[1]
            } else {
                !factors[1]
            };
            witnesses |= left & right;
        }
    }
    Some(Minimum {
        cost: minimum,
        witnesses,
        row_minima: rows,
        probes,
        certified,
    })
}

#[cfg(test)]
mod tests {
    use super::{Demand, certify, cost, faq_ai, solve, source_factors};
    use crate::RequiredExt;

    #[test]
    fn rejects_two_inlet_birth_monge_obstruction() {
        // The dead receiver has one fixed live neighbour. The two variable
        // neighbours at (6,6) and (7,6) form the exact birth table
        // [[0, 0], [0, 1]] with positive curvature.
        let demand = Demand {
            frame: 0,
            seam: [0, 1, 2, 3, 4, 5],
            marks: [(7, 7), (8, 7)],
            weights: [1, 0],
            live_range: [0, 6],
        };
        let seam = faq_ai::source_binding(demand, |x, y| (x, y) == (6, 7))
            .or_invariant("the physical seam is valid");
        let factors = source_factors(seam);
        assert_eq!(
            [
                cost(factors, demand.weights, 0, 0),
                cost(factors, demand.weights, 0, 1),
                cost(factors, demand.weights, 1, 0),
                cost(factors, demand.weights, 1, 1)
            ],
            [0, 0, 0, 1]
        );
        assert!(!certify(&|row, col| cost(
            factors,
            demand.weights,
            row,
            col
        )));
    }

    #[test]
    fn monge_minima_preserve_exact_ties() {
        let demand = Demand {
            frame: 0,
            seam: [0, 1, 2, 3, 4, 5],
            marks: [(7, 7), (8, 7)],
            weights: [3, 5],
            live_range: [0, 6],
        };
        let result = solve(demand, |x, y| [(7, 7), (8, 7)].contains(&(x, y)))
            .or_invariant("the fixture is Monge");
        assert_eq!(result.cost, 0);
        assert_eq!(result.witnesses, (1 << 0) | (1 << 15));
        assert_eq!(result.row_minima, [0, 0, 3, 3]);
        assert!(result.probes < 16);
    }
}
