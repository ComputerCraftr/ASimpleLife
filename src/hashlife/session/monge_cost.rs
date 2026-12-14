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
        let value = self.try_monge_four_tick(true, chart.origin, demand, budget)?;
        Some(FourTickCost {
            minimum: value.min_cost,
            witnesses: value.witnesses,
            row_minima: (!demand.carry_sector).then_some(value.row_minima),
            carry_minors: value.carry_minors,
            certified: value.certified,
            source_reads: value.source_reads,
            work_bound: value.work_bound,
        })
    }
}
