//! Four-tick Life seam minima with one latent initial cell.
#[cfg(any(test, feature = "experimental-future"))]
use super::super::faq_four_tick::{self, Demand};

#[derive(Clone, Copy)]
#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) struct CostDemand {
    pub(in crate::hashlife) chart: Demand,
    pub(in crate::hashlife) rows: [u8; 4],
    pub(in crate::hashlife) columns: [u8; 4],
    pub(in crate::hashlife) carry_sector: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) struct CostResult {
    pub(in crate::hashlife) min_cost: u16,
    /// Two latent winner bits per natural physical row/column assignment.
    pub(in crate::hashlife) witnesses: u32,
    /// Tick-two and tick-four receiver outputs for both latent completions.
    pub(in crate::hashlife) factors: [[u64; 2]; 2],
    pub(in crate::hashlife) row_minima: [u8; 4],
    pub(in crate::hashlife) probes: usize,
    pub(in crate::hashlife) source_reads: usize,
    pub(in crate::hashlife) life_factors: usize,
    pub(in crate::hashlife) work_bound: usize,
    pub(in crate::hashlife) carry_minors: Option<[i16; 2]>,
    pub(in crate::hashlife) certified: bool,
}

#[cfg(any(test, feature = "experimental-future"))]
fn valid_order(order: [u8; 4]) -> bool {
    let mut used = 0_u8;
    for item in order {
        if item >= 4 || used & (1 << item) != 0 {
            return false;
        }
        used |= 1 << item;
    }
    true
}

#[cfg(any(test, feature = "experimental-future"))]
fn lane(row: usize, column: usize, latent: usize) -> usize {
    (row * 4 + column) * 2 + latent
}

#[cfg(test)]
pub(in crate::hashlife) mod completion_audit {
    use std::cell::Cell;
    std::thread_local! { static CALLS: Cell<usize> = const { Cell::new(0) }; }
    pub(super) fn count() {
        CALLS.with(|n| n.set(n.get() + 1));
    }
    pub(in crate::hashlife) fn take() -> usize {
        CALLS.with(|n| n.replace(0))
    }
}

pub(in crate::hashlife::scheduler::packed_parent) fn completion_cost(
    factors: [u64; 2],
    weights: [u8; 2],
    index: usize,
) -> u16 {
    #[cfg(test)]
    completion_audit::count();
    u16::from((factors[0] >> index) & 1 != 0) * u16::from(weights[0])
        + u16::from((factors[1] >> index) & 1 != 0) * u16::from(weights[1])
}

#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) fn solve<F: FnMut(u8, u8) -> bool>(
    demand: CostDemand,
    guarded: bool,
    budget: usize,
    read: F,
) -> Option<CostResult> {
    if !valid_order(demand.rows) || !valid_order(demand.columns) {
        return None;
    }
    if demand.carry_sector {
        if demand.rows != [0, 1, 2, 3] || demand.columns != [0, 1, 2, 3] {
            return None;
        }
        let ports = [u64::MAX, 0, 0b1100, 0b1010, 0, u64::MAX];
        let observation = faq_four_tick::observe(demand.chart, budget, ports, None, read)?;
        let values = observation.values.map(|row| row.map(|mask| mask & 0xf));
        let mut result = summarize_carry(demand, values, guarded)
            .or_else(|| summarize_carry(demand, values, false))?;
        result.source_reads = observation.source_reads;
        result.life_factors = observation.factors;
        result.work_bound = observation.work_bound;
        return Some(result);
    }
    // Each lane is [row:2 | column:2 | latent:1]. A set bit enables
    // that inlet for the corresponding lane. The last two ports stay dead.
    let ports = [0xff00_ff00_u64, 0xcccc_cccc, 0xffff_0000, 0xf0f0_f0f0, 0, 0];
    let latent = 0xaaaa_aaaa_u64;
    let observation =
        faq_four_tick::observe(demand.chart, budget, ports, Some(((6, 6), latent)), read)?;
    let values = observation
        .values
        .map(|row| row.map(|mask| mask & u64::from(u32::MAX)));
    let mut result =
        summarize(demand, values, guarded).or_else(|| summarize(demand, values, false))?;
    result.source_reads = observation.source_reads;
    result.life_factors = observation.factors;
    result.work_bound = observation.work_bound;
    Some(result)
}

#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) fn exact_result(
    demand: CostDemand,
    factors: [[u64; 2]; 2],
) -> Option<CostResult> {
    if demand.carry_sector {
        summarize_carry(demand, factors, false)
    } else {
        summarize(demand, factors, false)
    }
}

#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) fn summarize_carry(
    demand: CostDemand,
    factors: [[u64; 2]; 2],
    require_monge: bool,
) -> Option<CostResult> {
    if demand.rows != [0, 1, 2, 3] || demand.columns != [0, 1, 2, 3] {
        return None;
    }
    let weights = demand.chart.weights;
    let minor = |time: usize| {
        let cost = |i| i16::try_from(completion_cost(factors[time], weights, i)).ok();
        Some(cost(0)? + cost(3)? - cost(1)? - cost(2)?)
    };
    let minors = [minor(0)?, minor(1)?];
    if require_monge && minors[1] > 0 {
        return None;
    }
    let costs = std::array::from_fn::<_, 4, _>(|i| completion_cost(factors[1], weights, i));
    let minimum = *costs.iter().min()?;
    let witnesses = costs
        .into_iter()
        .enumerate()
        .fold(0_u32, |mask, (index, cost)| {
            mask | (u32::from(cost == minimum) << index)
        });
    Some(CostResult {
        min_cost: minimum,
        witnesses,
        factors,
        row_minima: [0; 4],
        probes: 4,
        source_reads: 0,
        life_factors: 0,
        work_bound: 0,
        carry_minors: Some(minors),
        certified: require_monge,
    })
}

#[cfg(any(test, feature = "experimental-future"))]
fn eliminate(first: u16, second: u16) -> (u16, bool, bool) {
    (first.min(second), first <= second, second <= first)
}

#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) fn summarize(
    demand: CostDemand,
    factors: [[u64; 2]; 2],
    require_monge: bool,
) -> Option<CostResult> {
    if !valid_order(demand.rows) || !valid_order(demand.columns) {
        return None;
    }
    let output = factors[1];
    let weights = demand.chart.weights;
    let cell = |row: usize, col: usize| {
        let a = usize::from(demand.rows[row]);
        let b = usize::from(demand.columns[col]);
        eliminate(
            completion_cost(output, weights, lane(a, b, 0)),
            completion_cost(output, weights, lane(a, b, 1)),
        )
        .0
    };
    let mut probes = 0;
    if require_monge && !super::monge::certify(&cell) {
        return None;
    }
    let rows = super::monge::row_minima(&cell, &mut probes, require_monge);
    let minimum = rows
        .into_iter()
        .enumerate()
        .map(|(row, col)| cell(row, usize::from(col)))
        .min()?;
    let mut witnesses = 0_u32;
    for a in 0..4 {
        for b in 0..4 {
            let first = completion_cost(output, weights, lane(a, b, 0));
            let second = completion_cost(output, weights, lane(a, b, 1));
            let (_, left, right) = eliminate(first, second);
            if left {
                witnesses |= 1 << lane(a, b, 0);
            }
            if right {
                witnesses |= 1 << lane(a, b, 1);
            }
        }
    }
    Some(CostResult {
        min_cost: minimum,
        witnesses,
        factors,
        row_minima: rows.map(|index| demand.columns[usize::from(index)]),
        probes,
        source_reads: 0,
        life_factors: 0,
        work_bound: 0,
        carry_minors: None,
        certified: require_monge,
    })
}

#[cfg(test)]
mod tests {
    use super::{CostDemand, Demand, completion_audit, completion_cost, eliminate, lane, solve};
    use crate::RequiredExt;

    #[test]
    fn four_tick_attribution_covers_guard_scan_and_pair_witnesses() {
        let live = [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
        let mut source = [[false; 16]; 16];
        for index in live {
            source[3 + index / 9][3 + index % 9] = true;
        }
        let chart = Demand {
            frame: 0,
            seam: [0, 1, 2, 3, 4, 5],
            marks: [(6, 7), (8, 7)],
            weights: [3, 5],
        };
        for (
            rows,
            columns,
            certified,
            guard_expected,
            scan_expected,
            probes_expected,
            total_expected,
        ) in [
            ([1, 0, 2, 3], [1, 3, 2, 0], true, 72, 20, 10, 132),
            ([0, 1, 2, 3], [0, 1, 2, 3], false, 32, 32, 16, 104),
        ] {
            let demand = CostDemand {
                chart,
                rows,
                columns,
                carry_sector: false,
            };
            let mut reads = 0;
            completion_audit::take();
            let result = solve(demand, true, 10_000, |x, y| {
                reads += 1;
                source[usize::from(y)][usize::from(x)]
            })
            .or_invariant("four-tick audit fixture");
            let total = completion_audit::take();
            assert_eq!(
                (reads, result.source_reads, result.life_factors),
                (92, 92, 115)
            );
            assert_eq!(result.factors[1], [0xcc12_0345, 0x6112_4105]);
            assert_eq!(result.witnesses, 0x9eed_beba);
            assert_eq!(result.certified, certified);
            assert_eq!(result.probes, probes_expected);
            assert_eq!(total, total_expected);
            let cell = |row: usize, col: usize| {
                let a = usize::from(rows[row]);
                let b = usize::from(columns[col]);
                eliminate(
                    completion_cost(result.factors[1], chart.weights, lane(a, b, 0)),
                    completion_cost(result.factors[1], chart.weights, lane(a, b, 1)),
                )
                .0
            };
            assert_eq!(super::super::monge::certify(&cell), certified);
            let guard = completion_audit::take();
            let mut probes = 0;
            let minima = super::super::monge::row_minima(&cell, &mut probes, certified);
            let scan = completion_audit::take();
            let selected = minima
                .into_iter()
                .enumerate()
                .map(|(row, col)| cell(row, usize::from(col)))
                .min();
            let rereads = completion_audit::take();
            assert_eq!(selected, Some(result.min_cost));
            assert_eq!(
                (guard, scan, rereads, probes),
                (guard_expected, scan_expected, 8, probes_expected)
            );
            assert_eq!(total - guard - scan - rereads, 32, "all-pair witnesses");
            eprintln!(
                "certified={certified} source_reads={reads} life_factors={} guard={guard} scan={scan} rereads={rereads} witnesses={} total={total}",
                result.life_factors,
                total - guard - scan - rereads
            );
        }
        let invalid = CostDemand {
            chart,
            rows: [0, 0, 2, 3],
            columns: [0, 1, 2, 3],
            carry_sector: false,
        };
        let mut reads = 0;
        completion_audit::take();
        assert!(
            solve(invalid, true, 10_000, |_, _| {
                reads += 1;
                false
            })
            .is_none()
        );
        assert_eq!((reads, completion_audit::take()), (0, 0));
    }

    #[test]
    fn recorded_carry_fixture_matches_both_latent_completions() {
        let live = [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
        let mut source = [[false; 16]; 16];
        for index in live {
            source[3 + index / 9][3 + index % 9] = true;
        }
        let demand = CostDemand {
            chart: Demand {
                frame: 0,
                seam: [0, 1, 2, 3, 4, 5],
                marks: [(6, 7), (8, 7)],
                weights: [3, 5],
            },
            rows: [1, 0, 2, 3],
            columns: [1, 3, 2, 0],
            carry_sector: false,
        };
        let result = solve(demand, true, 10_000, |x, y| {
            source[usize::from(y)][usize::from(x)]
        })
        .or_invariant("the relabeled fixture is Monge");
        let expected = [
            [[8, 0], [8, 0], [0, 0], [3, 0]],
            [[8, 3], [0, 0], [0, 0], [5, 0]],
            [[0, 8], [0, 0], [8, 0], [0, 0]],
            [[5, 0], [3, 3], [0, 5], [8, 3]],
        ];
        for (a, row) in expected.into_iter().enumerate() {
            for (b, pair) in row.into_iter().enumerate() {
                for (z, value) in pair.into_iter().enumerate() {
                    assert_eq!(
                        completion_cost(result.factors[1], demand.chart.weights, lane(a, b, z)),
                        value
                    );
                }
                let winners = (result.witnesses >> lane(a, b, 0)) & 3;
                assert_eq!(
                    winners,
                    if pair[0] < pair[1] {
                        1
                    } else if pair[1] < pair[0] {
                        2
                    } else {
                        3
                    }
                );
            }
        }
        assert_eq!(result.min_cost, 0);
        assert_eq!(result.source_reads, 92);
        assert!(result.probes < 16);
        let natural = CostDemand {
            rows: [0, 1, 2, 3],
            columns: [0, 1, 2, 3],
            ..demand
        };
        assert!(
            solve(natural, true, 10_000, |x, y| source[usize::from(y)]
                [usize::from(x)])
            .is_some_and(|result| !result.certified)
        );
        let wrong = CostDemand {
            rows: [0, 0, 2, 3],
            ..demand
        };
        let mut reads = 0;
        assert!(
            solve(wrong, true, 10_000, |_, _| {
                reads += 1;
                false
            })
            .is_none()
        );
        assert_eq!(reads, 0);
    }
}

#[cfg(test)]
mod carry_projection {
    use super::{
        CostDemand, Demand, completion_cost, exact_result, faq_four_tick, lane, summarize,
    };
    use crate::hashlife::scheduler::packed_parent::deep_constraint::faq_ai::point;

    #[test]
    fn check_monge_after_eliminating_the_carry() -> Result<(), &'static str> {
        for frame in 0..8 {
            let transform = |p| point(frame, p);
            let live = [(5, 4), (9, 10), (9, 6), (10, 6), (6, 7), (8, 7)].map(transform);
            let chart = Demand {
                frame,
                seam: [0, 1, 2, 3, 4, 5],
                marks: [
                    transform((6, 7)).ok_or("left")?,
                    transform((8, 7)).ok_or("right")?,
                ],
                weights: [2, 5],
            };
            // Duplicate the two physical labels along each axis of the
            // four-row scanner. The low lane bit chooses the latent cell.
            let masks = [u64::MAX, 0, 0xffff_0000, 0xf0f0_f0f0, 0, u64::MAX];
            let factors = faq_four_tick::observe(
                chart,
                10_000,
                masks,
                Some(((6, 8), 0xaaaa_aaaa)),
                |x, y| live.contains(&Some((x, y))),
            )
            .ok_or("missing observation")?
            .values;
            let cost = |r, c, z| completion_cost(factors[1], chart.weights, lane(r, c, z));
            for (z, expected) in [[0, 5, 0, 5], [0, 0, 5, 2]].into_iter().enumerate() {
                assert_eq!(
                    [cost(0, 0, z), cost(0, 2, z), cost(2, 0, z), cost(2, 2, z)],
                    expected
                );
                assert!(super::super::monge::certify(&|r, c| cost(r, c, z)));
            }
            let demand = CostDemand {
                chart,
                rows: [0, 1, 2, 3],
                columns: [0, 1, 2, 3],
                carry_sector: false,
            };
            assert!(summarize(demand, factors, true).is_none());
            let exact = exact_result(demand, factors).ok_or("fallback")?;
            assert_eq!(exact.min_cost, 0);
            assert_eq!(exact.probes, 16);
            for r in 0..4 {
                for c in 0..4 {
                    let i = (r / 2) * 2 + c / 2;
                    assert_eq!(cost(r, c, 0).min(cost(r, c, 1)), [0, 0, 0, 2][i]);
                    assert_eq!((exact.witnesses >> lane(r, c, 0)) & 3, [3, 2, 1, 2][i]);
                }
            }
            let reordered = CostDemand {
                columns: [2, 3, 0, 1],
                ..demand
            };
            let fast = summarize(reordered, factors, true).ok_or("reordered certificate")?;
            let slow = exact_result(reordered, factors).ok_or("exact reorder")?;
            assert_eq!(fast.row_minima, slow.row_minima);
            assert_eq!(fast.witnesses, exact.witnesses);
            assert_eq!(fast.min_cost, exact.min_cost);
        }
        Ok(())
    }
}

#[cfg(test)]
mod packed_witness_controls {
    use super::completion_cost;

    // Diagnostic only: rank equal weighted costs equally, then compare both
    // latent lanes in each physical row/column pair in parallel.
    fn packed_pair_witnesses(factors: [u32; 2], weights: [u8; 2]) -> u32 {
        let costs = [
            0,
            u16::from(weights[0]),
            u16::from(weights[1]),
            u16::from(weights[0]) + u16::from(weights[1]),
        ];
        let ranks = costs.map(|cost| {
            let mut count = 0_u8;
            for (i, other) in costs.iter().enumerate() {
                if *other < cost && !costs[..i].contains(other) {
                    count += 1;
                }
            }
            count
        });
        let [a, b] = factors;
        let classes = [!a & !b, a & !b, !a & b, a & b];
        let mut low = 0_u32;
        let mut high = 0_u32;
        for i in 0..4 {
            if ranks[i] & 1 != 0 {
                low |= classes[i];
            }
            if ranks[i] & 2 != 0 {
                high |= classes[i];
            }
        }
        let even = 0x5555_5555_u32;
        let (lh, rh) = (high & even, (high >> 1) & even);
        let (ll, rl) = (low & even, (low >> 1) & even);
        let equal_high = !(lh ^ rh);
        let less = (!lh & rh) | (equal_high & !ll & rl);
        let greater = (lh & !rh) | (equal_high & ll & !rl);
        (even & !greater) | ((even & !less) << 1)
    }

    #[test]
    fn packed_ranks_keep_every_pair_winner_and_tie() {
        for weights in [[0, 0], [0, 5], [5, 0], [3, 5], [5, 3], [5, 5], [255, 255]] {
            for mut state in 0..2048_u32 {
                state = state.wrapping_mul(0x9e37_79b9).wrapping_add(0x85eb_ca6b);
                let factors = [state, state.rotate_left(13) ^ 0xa5a5_5a5a];
                let mut expected = 0_u32;
                for pair in 0..16 {
                    let a = completion_cost(factors.map(u64::from), weights, pair * 2);
                    let b = completion_cost(factors.map(u64::from), weights, pair * 2 + 1);
                    expected |= u32::from(a <= b) << (pair * 2);
                    expected |= u32::from(b <= a) << (pair * 2 + 1);
                }
                assert_eq!(packed_pair_witnesses(factors, weights), expected);
            }
        }
        let fixture = [0xcc12_0345, 0x6112_4105];
        assert_eq!(packed_pair_witnesses(fixture, [3, 5]), 0x9eed_beba);
        let minimum = (0..32)
            .map(|i| completion_cost(fixture.map(u64::from), [3, 5], i))
            .min()
            .unwrap_or(u16::MAX);
        let global = (0..32).fold(0_u32, |mask, i| {
            mask | (u32::from(completion_cost(fixture.map(u64::from), [3, 5], i) == minimum) << i)
        });
        assert_eq!(global, 0x12ed_bcba);
        assert_ne!(global, packed_pair_witnesses(fixture, [3, 5]));
    }
}
