//! Four-tick minimum queries with physical port labels.
use super::HashLifeSession;
use crate::bitgrid::Coord;
use crate::hashlife::scheduler::packed_parent::{
    deep_constraint::{faq_ai::point, monge_four_tick::CostDemand},
    faq_four_tick::Demand,
};

/// The fixed source cell at (6,8) is always read in the chart's frame.
#[derive(Clone, Copy, Debug)]
pub enum CostSector {
    /// Vary the middle two ports. The other four are 1,0,0,1 in order.
    Carry,
    /// Minimize over the latent cell at (6,6). Two ordered 2-bit
    /// inlets select ports (0,2) and (1,3), low bit first. Ports 4,5 are dead.
    Latent { rows: [u8; 4], columns: [u8; 4] },
}

/// Physical world coordinates of a labelled 16 by 16 separator. Ports in
/// local order are (5,4),(9,4),(5,7),(9,7),(5,10),(9,10). Marks are
/// (6,7),(8,7). All eight coordinates must share one rigid frame.
#[derive(Clone, Copy, Debug)]
pub struct CostChart {
    pub origin: (Coord, Coord),
    pub ports: [(Coord, Coord); 6],
    pub marks: [(Coord, Coord); 2],
    pub weights: [u8; 2],
    pub sector: CostSector,
}

/// Exact minimum and all local witnesses, regardless of the search schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FourTickCost {
    pub minimum: u16,
    /// Carry uses four global minimizer bits. Latent uses bits 2*(4*r+c)
    /// and 2*(4*r+c)+1 for the tied or unique winners at each natural (r,c).
    pub witnesses: u32,
    /// First minimizing column label for each row in requested order.
    pub row_minima: Option<[u8; 4]>,
    /// Signed adjacent differences at ticks two and four for carry demands.
    pub carry_minors: Option<[i16; 2]>,
    pub certified: bool,
    pub source_reads: usize,
    pub work_bound: usize,
}

impl CostChart {
    fn physical_frame(self) -> Option<u8> {
        const PORTS: [(u8, u8); 6] = [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)];
        const MARKS: [(u8, u8); 2] = [(6, 7), (8, 7)];
        let (x, y) = self.origin;
        x.checked_add(15)?;
        y.checked_add(15)?;
        (0..8).find(|&f| {
            let physical = |p| point(f, p).map(|(a, b)| (x + Coord::from(a), y + Coord::from(b)));
            PORTS.map(physical) == self.ports.map(Some)
                && MARKS.map(physical) == self.marks.map(Some)
        })
    }

    fn bind(self) -> Option<CostDemand> {
        let frame = self.physical_frame()?;
        let (rows, columns, carry_sector) = match self.sector {
            CostSector::Carry => ([0, 1, 2, 3], [0, 1, 2, 3], true),
            CostSector::Latent { rows, columns } => (rows, columns, false),
        };
        Some(CostDemand {
            chart: Demand {
                frame,
                seam: [0, 1, 2, 3, 4, 5],
                marks: [point(frame, (6, 7))?, point(frame, (8, 7))?],
                weights: self.weights,
            },
            rows,
            columns,
            carry_sector,
        })
    }
}

impl HashLifeSession {
    /// Read the minimum weighted Life response after four ticks from the
    /// current source. A failed curvature test uses the exact full scan on
    /// the same factors. Invalid placement, budget denial, or cancellation
    /// returns None without advancing or changing the board.
    pub fn four_tick_cost(&mut self, chart: CostChart, budget: usize) -> Option<FourTickCost> {
        let demand = chart.bind()?;
        let value = self.try_monge_four_tick(true, true, chart.origin, demand, budget)?;
        Some(FourTickCost::report(value, demand))
    }

    /// Acquire fresh source factors and scan every inlet pair directly.
    pub fn four_tick_cost_direct(
        &mut self,
        chart: CostChart,
        budget: usize,
    ) -> Option<FourTickCost> {
        let demand = chart.bind()?;
        let value = self.try_monge_four_tick(true, false, chart.origin, demand, budget)?;
        Some(FourTickCost::report(value, demand))
    }

    /// Borrow this board for repeated cost queries. Only the first query
    /// opens the source. Drop the binding before editing or advancing.
    pub fn cost_parent(&mut self) -> CostParent<'_> {
        CostParent {
            session: self,
            bound: None,
        }
    }
}

impl FourTickCost {
    fn report(
        value: crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::CostResult,
        demand: CostDemand,
    ) -> Self {
        Self {
            minimum: value.min_cost,
            witnesses: value.witnesses,
            row_minima: (!demand.carry_sector).then_some(value.row_minima),
            carry_minors: value.carry_minors,
            certified: value.certified,
            source_reads: value.source_reads,
            work_bound: value.work_bound,
        }
    }
}

/// A single authenticated response bound to an exclusive session borrow.
/// Each lane keeps both marked bits so new weights and orders are legal.
pub struct CostParent<'a> {
    session: &'a mut HashLifeSession,
    bound: Option<BoundResponse>,
}

// A comparison after eliminating the latent bit uses differences of
// at most two copies of each weight. Its only positive breakpoints
// are a/b = 1/2, 1 and 2. Keep equality and both axes separate.
fn weight_class([x, y]: [u8; 2]) -> usize {
    let a = u16::from(x);
    let b = u16::from(y);
    if a == 0 && b == 0 {
        0
    } else if a == 0 {
        1
    } else if b == 0 {
        2
    } else if 2 * a < b {
        3
    } else if 2 * a == b {
        4
    } else if a < b {
        5
    } else if a == b {
        6
    } else if a < 2 * b {
        7
    } else if a == 2 * b {
        8
    } else {
        9
    }
}

fn values([a, b]: [u8; 2]) -> [u16; 4] {
    [0, u16::from(a), u16::from(b), u16::from(a) + u16::from(b)]
}

// One fixed order per binding. Cache actual winners after the guard or
// its exact fallback. A numeric minimum cannot be reused across weights.
#[derive(Clone, Copy)]
struct Winners {
    witnesses: u32,
    rows: [u8; 4],
    selector: u8,
    certified: bool,
}

#[derive(Default)]
struct Orders {
    rows: [u8; 4],
    columns: [u8; 4],
    entries: [Option<Winners>; 10],
}

impl Orders {
    fn lookup(&self, demand: CostDemand) -> Option<FourTickCost> {
        if self.rows != demand.rows || self.columns != demand.columns {
            return None;
        }
        let weights = demand.chart.weights;
        let entry = self.entries[weight_class(weights)]?;
        Some(FourTickCost {
            minimum: *values(weights).get(usize::from(entry.selector))?,
            witnesses: entry.witnesses,
            row_minima: Some(entry.rows),
            certified: entry.certified,
            source_reads: 0,
            work_bound: 0,
            carry_minors: None,
        })
    }

    fn record(&mut self, demand: CostDemand, result: FourTickCost) {
        let weights = demand.chart.weights;
        let Some(rows) = result.row_minima else {
            return;
        };
        let Some(selector) = values(weights)
            .iter()
            .position(|v| *v == result.minimum)
            .and_then(|i| u8::try_from(i).ok())
        else {
            return;
        };
        if self.rows != demand.rows || self.columns != demand.columns {
            self.rows = demand.rows;
            self.columns = demand.columns;
            self.entries.fill(None);
        }
        self.entries[weight_class(weights)] = Some(Winners {
            witnesses: result.witnesses,
            rows,
            selector,
            certified: result.certified,
        });
    }
}

struct BoundResponse {
    orders: Orders,
    root: super::NodeId,
    epoch: u64,
    origin: (Coord, Coord),
    frame: u8,
    carry: bool,
    factors: [[u64; 2]; 2],
}

impl BoundResponse {
    fn matches(
        &self,
        root: super::NodeId,
        epoch: u64,
        origin: (Coord, Coord),
        frame: u8,
        carry: bool,
    ) -> bool {
        self.root == root
            && self.epoch == epoch
            && self.origin == origin
            && self.frame == frame
            && self.carry == carry
    }
}

impl CostParent<'_> {
    /// Read a chart with a source-acquisition budget. A hit consumes no
    /// acquisition work. A different frame, placement or sector is refused.
    /// Set `guarded` to attempt a Monge scan with exact fallback.
    pub fn query(
        &mut self,
        chart: CostChart,
        budget: usize,
        guarded: bool,
    ) -> Option<FourTickCost> {
        use crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick as cost;
        let demand = chart.bind()?;
        let root = self.session.current_root?;
        let epoch = self.session.engine.arena_epoch;
        if self.session.engine.poll_advance_cancellation() {
            return None;
        }
        let value = if let Some(b) = &self.bound {
            if !b.matches(
                root,
                epoch,
                chart.origin,
                demand.chart.frame,
                demand.carry_sector,
            ) {
                return None;
            }
            if guarded
                && !b.carry
                && let Some(answer) = b.orders.lookup(demand)
            {
                return (!self.session.engine.poll_advance_cancellation()).then_some(answer);
            }
            if guarded {
                let scan = if b.carry {
                    cost::summarize_carry
                } else {
                    cost::summarize
                };
                scan(demand, b.factors, true).or_else(|| cost::exact_result(demand, b.factors))?
            } else {
                cost::exact_result(demand, b.factors)?
            }
        } else {
            self.session
                .try_monge_four_tick(true, guarded, chart.origin, demand, budget)?
        };
        if self.session.engine.poll_advance_cancellation()
            || self.session.engine.arena_epoch != epoch
            || self.session.current_root != Some(root)
        {
            return None;
        }
        if self.bound.is_none() {
            self.bound = Some(BoundResponse {
                orders: Orders::default(),
                root,
                epoch,
                origin: chart.origin,
                frame: demand.chart.frame,
                carry: demand.carry_sector,
                factors: value.factors,
            });
        }
        let result = FourTickCost::report(value, demand);
        if guarded && !demand.carry_sector {
            self.bound.as_mut()?.orders.record(demand, result);
        }
        Some(result)
    }
}

#[cfg(all(test, feature = "packed-leaf"))]
#[test]
fn retained_cost_does_not_reopen_source_or_accept_stale_binding() -> Result<(), String> {
    use crate::hashlife::{
        node::CELL_READS,
        scheduler::packed_parent::deep_constraint::monge_four_tick::completion_audit,
    };
    let live = [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
    let board = crate::bitgrid::BitGrid::from_cells(&live.map(|i| (3 + i % 9, 3 + i / 9)));
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&board)
        .map_err(|e| format!("{e:?}"))?;
    let mut parent = session.cost_parent();
    let mut chart = CostChart {
        origin: (0, 0),
        ports: [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)],
        marks: [(6, 7), (8, 7)],
        weights: [3, 5],
        sector: CostSector::Latent {
            rows: [1, 0, 2, 3],
            columns: [1, 3, 2, 0],
        },
    };
    CELL_READS.set(0);
    completion_audit::take();
    for (guarded, reads, costs) in [
        (false, 92, 72),
        (false, 0, 72),
        (true, 0, 132),
        (true, 0, 0),
        (false, 0, 72),
    ] {
        let result = parent.query(chart, 10000, guarded).ok_or("valid parent")?;
        assert_eq!(result.witnesses, 0x9eed_beba);
        assert_eq!(
            (CELL_READS.replace(0), completion_audit::take()),
            (reads, costs)
        );
    }
    chart.sector = CostSector::Latent {
        rows: [0, 1, 2, 3],
        columns: [0, 1, 2, 3],
    };
    let fallback = parent.query(chart, 0, true).ok_or("exact fallback")?;
    assert!(!fallback.certified);
    assert_eq!((CELL_READS.replace(0), completion_audit::take()), (0, 104));
    assert_eq!(parent.query(chart, 0, true), Some(fallback));
    assert_eq!((CELL_READS.replace(0), completion_audit::take()), (0, 0));
    let b = parent.bound.as_mut().ok_or("binding")?;
    b.epoch = b.epoch.wrapping_add(1);
    assert!(parent.query(chart, 10000, true).is_none());
    assert!(parent.query(chart, 10000, false).is_none());
    let b = parent.bound.as_mut().ok_or("binding")?;
    b.epoch = parent.session.engine.arena_epoch;
    b.root = super::NodeId::ZERO;
    assert!(parent.query(chart, 10000, true).is_none());
    assert!(parent.query(chart, 10000, false).is_none());
    assert_eq!(CELL_READS.get(), 0);
    Ok(())
}

#[cfg(all(test, feature = "packed-leaf"))]
#[test]
fn retained_carry_binds_physical_frame_and_keeps_distinguishing_outputs() -> Result<(), String> {
    use crate::hashlife::node::CELL_READS;

    let fixed = [
        (8, 6),
        (4, 6),
        (3, 6),
        (5, 5),
        (8, 8),
        (9, 9),
        (8, 7),
        (6, 6),
        (9, 6),
    ];
    let first = [
        (3, 3),
        (3, 4),
        (8, 4),
        (7, 5),
        (8, 5),
        (9, 5),
        (4, 6),
        (5, 6),
        (4, 7),
        (5, 7),
        (11, 8),
        (3, 9),
        (5, 9),
        (8, 9),
        (10, 9),
        (6, 10),
        (9, 10),
        (4, 11),
        (5, 11),
        (10, 11),
    ];
    let second = [
        (7, 3),
        (10, 3),
        (7, 4),
        (11, 4),
        (3, 6),
        (11, 6),
        (3, 7),
        (7, 7),
        (8, 7),
        (9, 7),
        (8, 8),
        (9, 9),
        (6, 10),
        (10, 10),
        (11, 10),
        (3, 11),
        (5, 11),
        (11, 11),
    ];
    let cases = [
        (fixed.to_vec(), 0_u16, 4_u32, [5, 2, 0, 2]),
        (
            fixed.into_iter().chain([(6, 8)]).collect(),
            2,
            8,
            [7, 7, 7, 2],
        ),
        (first.to_vec(), 0, 5, [0, 5, 0, 5]),
        (second.to_vec(), 0, 5, [0, 2, 0, 2]),
    ];
    for frame in 0..8 {
        for (points, minimum, witnesses, costs) in &cases {
            let transform = |p| {
                point(frame, p)
                    .map(|(x, y)| (i64::from(x), i64::from(y)))
                    .ok_or("frame")
            };
            let cells = points
                .iter()
                .copied()
                .map(transform)
                .collect::<Result<Vec<_>, _>>()?;
            let board = crate::bitgrid::BitGrid::from_cells(&cells);
            let mut session = HashLifeSession::new();
            session
                .try_load_grid(&board)
                .map_err(|e| format!("{e:?}"))?;
            let ports = [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)]
                .map(|p| transform(p).unwrap_or((-1, -1)));
            let marks = [(6, 7), (8, 7)].map(|p| transform(p).unwrap_or((-1, -1)));
            let chart = CostChart {
                origin: (0, 0),
                ports,
                marks,
                weights: [2, 5],
                sector: CostSector::Carry,
            };
            let mut parent = session.cost_parent();
            let first_query = parent.query(chart, 10000, true).ok_or("physical chart")?;
            assert_eq!(
                (first_query.minimum, first_query.witnesses),
                (*minimum, *witnesses)
            );
            let factors = parent.bound.as_ref().ok_or("retained owner")?.factors[1];
            let observed = std::array::from_fn::<_, 4, _>(|lane| {
                2 * u16::from((factors[0] >> lane) & 1 != 0)
                    + 5 * u16::from((factors[1] >> lane) & 1 != 0)
            });
            assert_eq!(observed, *costs, "frame {frame}");
            CELL_READS.set(0);
            let repeated = parent.query(chart, 0, true).ok_or("retained query")?;
            assert_eq!(
                (repeated.minimum, repeated.witnesses),
                (*minimum, *witnesses)
            );
            assert_eq!(CELL_READS.get(), 0, "reopened target on frame {frame}");
            let mut displaced = chart;
            displaced.origin.0 += 1;
            displaced.ports.iter_mut().for_each(|p| p.0 += 1);
            displaced.marks.iter_mut().for_each(|p| p.0 += 1);
            assert!(parent.query(displaced, 10000, true).is_none());
            let other = (frame + 1) % 8;
            let rotate = |p| {
                point(other, p)
                    .map(|(x, y)| (i64::from(x), i64::from(y)))
                    .unwrap_or((-1, -1))
            };
            let mut wrong_frame = chart;
            wrong_frame.ports = [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)].map(rotate);
            wrong_frame.marks = [(6, 7), (8, 7)].map(rotate);
            assert!(parent.query(wrong_frame, 10000, true).is_none());
            assert_eq!(CELL_READS.get(), 0, "refusal read source on frame {frame}");
        }
    }
    Ok(())
}
