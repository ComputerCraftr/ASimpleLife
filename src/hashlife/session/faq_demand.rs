//! Experimental explicitly requested marked continuation; no ordinary advance
//! or full successor is implied by this bounded response.
use super::HashLifeSession;
use crate::bitgrid::Coord;
use crate::hashlife::scheduler::packed_parent::faq_four_tick::{self, Demand, Memo, Response};

#[cfg(test)]
thread_local! {
    pub(in crate::hashlife) static POISON_FAQ_SOURCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl HashLifeSession {
    /// A four-tick minimum over ordered seam states and one latent cell.
    pub(in crate::hashlife) fn try_monge_four_tick(
        &mut self,
        enabled: bool,
        guarded: bool,
        origin: (Coord, Coord),
        demand: crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::CostDemand,
        budget: usize,
    ) -> Option<
        crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::CostResult,
    > {
        #[cfg(any(test, feature = "experimental-future"))]
        let limit = self
            .engine
            .future_state
            .experimental
            .constraint_separator
            .read_limit;
        #[cfg(not(any(test, feature = "experimental-future")))]
        let limit = usize::MAX;
        if !enabled || budget > limit || self.engine.poll_advance_cancellation() {
            return None;
        }
        origin.0.checked_add(15)?;
        origin.1.checked_add(15)?;
        let root = self.current_root?;
        let epoch = self.engine.arena_epoch;
        let reads = if demand.carry_sector {
            93_usize
        } else {
            92_usize
        };
        let node_work = reads.checked_mul(
            usize::try_from(self.engine.node_columns.level(root))
                .ok()?
                .checked_add(1)?,
        )?;
        let remaining = budget.checked_sub(node_work)?;
        #[cfg(all(feature = "authoritative-d4", not(feature = "pressure-short-prefix")))]
        let periodic = guarded
            .then(|| self.periodic_source_16(root, origin))
            .flatten();
        #[cfg(all(
            feature = "authoritative-d4",
            feature = "packed-leaf",
            not(feature = "pressure-short-prefix")
        ))]
        let packed_geometry = guarded
            && periodic.is_none()
            && origin == (self.current_origin_x, self.current_origin_y)
            && matches!(self.engine.node_columns.level(root), 4 | 5);
        let reader = |x, y| {
            self.engine.node_cell_alive(
                root,
                self.current_origin_x,
                self.current_origin_y,
                origin.0 + Coord::from(x),
                origin.1 + Coord::from(y),
            )
        };
        #[cfg(all(feature = "authoritative-d4", not(feature = "pressure-short-prefix")))]
        let mut result = if let Some(words) = periodic {
            crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::solve(
                demand,
                guarded,
                remaining,
                |x, y| super::periodic_source::read_periodic_16(words, x, y),
            )
        } else {
            #[cfg(feature = "packed-leaf")]
            if packed_geometry {
                let mut packed = None;
                crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::solve(
                    demand,
                    guarded,
                    remaining,
                    |x, y| {
                        let words = *packed.get_or_insert_with(|| {
                            super::periodic_source::packed_source_16(self, root)
                        });
                        super::periodic_source::read_packed_16(words, x, y)
                    },
                )
            } else {
                crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::solve(
                    demand, guarded, remaining, reader,
                )
            }
            #[cfg(not(feature = "packed-leaf"))]
            crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::solve(
                demand, guarded, remaining, reader,
            )
        }?;
        #[cfg(not(all(feature = "authoritative-d4", not(feature = "pressure-short-prefix"))))]
        let mut result =
            crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::solve(
                demand, guarded, remaining, reader,
            )?;
        result.work_bound = result.work_bound.checked_add(node_work)?;
        if self.engine.arena_epoch != epoch || self.engine.poll_advance_cancellation() {
            return None;
        }
        Some(result)
    }

    /// A minimum over a fixed four-inlet physical source chart.
    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) fn try_monge_marked_seam(
        &mut self,
        origin: (Coord, Coord),
        demand: crate::hashlife::scheduler::packed_parent::deep_constraint::faq_ai::Demand,
    ) -> Option<crate::hashlife::scheduler::packed_parent::deep_constraint::monge::Minimum> {
        let options = &self.engine.future_state.experimental.constraint_separator;
        if !options.monge_marked || self.engine.poll_advance_cancellation() {
            return None;
        }
        origin.0.checked_add(15)?;
        origin.1.checked_add(15)?;
        let root = self.current_root?;
        let source_work = 6_usize.checked_mul(
            usize::try_from(self.engine.node_columns.level(root))
                .ok()?
                .checked_add(1)?,
        )?;
        if source_work
            > self
                .engine
                .future_state
                .experimental
                .constraint_separator
                .read_limit
        {
            return None;
        }
        let epoch = self.engine.arena_epoch;
        let result = crate::hashlife::scheduler::packed_parent::deep_constraint::monge::solve(
            demand,
            |x, y| {
                self.engine.node_cell_alive(
                    root,
                    self.current_origin_x,
                    self.current_origin_y,
                    origin.0 + Coord::from(x),
                    origin.1 + Coord::from(y),
                )
            },
        )?;
        if self.engine.arena_epoch != epoch || self.engine.poll_advance_cancellation() {
            return None;
        }
        Some(result)
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(in crate::hashlife) fn try_faq_four_tick(
        &mut self,
        origin: (Coord, Coord),
        demand: Demand,
        budget: usize,
    ) -> Option<Response> {
        let options = &mut self.engine.future_state.experimental.constraint_separator;
        let enabled = options.faq_marked;
        let read_limit = options.read_limit;
        let mut memo = options.faq_memo.take();
        let result =
            self.try_faq_four_tick_core(origin, demand, budget, &mut memo, enabled, read_limit);
        self.engine
            .future_state
            .experimental
            .constraint_separator
            .faq_memo = memo;
        result
    }

    pub(in crate::hashlife) fn try_faq_four_tick_core(
        &mut self,
        origin: (Coord, Coord),
        demand: Demand,
        budget: usize,
        slot: &mut Option<Memo>,
        enabled: bool,
        read_limit: usize,
    ) -> Option<Response> {
        if !enabled || budget > read_limit || self.engine.poll_advance_cancellation() {
            return None;
        }
        origin.0.checked_add(15)?;
        origin.1.checked_add(15)?;
        let root = self.current_root?;
        let epoch = self.engine.arena_epoch;
        if budget == 0 {
            return None;
        }
        let source_origin = (self.current_origin_x, self.current_origin_y);
        #[cfg(feature = "resumable-gc")]
        let owner_generation = self.engine.node_columns.slot_generation(root);
        #[cfg(not(feature = "resumable-gc"))]
        let owner_generation = 0_u32;
        let memo = *slot;
        if let Some(memo) = memo
            && memo.owner == root
            && memo.owner_generation == owner_generation
            && memo.epoch == epoch
            && memo.generation == self.current_generation
            && memo.source_origin == source_origin
            && memo.chart_origin == origin
            && memo.demand == demand
        {
            if self.engine.poll_advance_cancellation() {
                return None;
            }
            let mut result = memo.response;
            result.source_reads = 0;
            result.factors = 0;
            result.work_bound = 1;
            result.cache_hit = true;
            return Some(result);
        }
        // The fixed cone has 93 non-port source sites. Each lookup can visit
        // at most one node per level in the current source root.
        let node_visit_bound = faq_four_tick::FIXED_SOURCE_READS
            .checked_mul(usize::try_from(self.engine.node_columns.level(root)).ok()?)?;
        let factor_budget = budget.checked_sub(node_visit_bound)?;
        let mut result = faq_four_tick::solve(demand, factor_budget, |x, y| {
            #[cfg(test)]
            POISON_FAQ_SOURCE
                .with(|poison| assert!(!poison.get(), "FAQ source acquisition was poisoned"));
            self.engine.node_cell_alive(
                root,
                self.current_origin_x,
                self.current_origin_y,
                origin.0 + Coord::from(x),
                origin.1 + Coord::from(y),
            )
        })?;
        result.work_bound = result.work_bound.checked_add(node_visit_bound)?;
        if self.engine.arena_epoch != epoch || self.engine.poll_advance_cancellation() {
            return None;
        }
        *slot = Some(faq_four_tick::Memo {
            owner: root,
            owner_generation,
            epoch,
            generation: self.current_generation,
            source_origin,
            chart_origin: origin,
            demand,
            response: result,
        });
        Some(result)
    }
}

/// A bounded, explicit four-tick marked query over one borrowed session.
/// The borrow prevents changing the universe between queries; its local memo
/// is discarded when the context is dropped. It does not advance Life.
pub struct MarkedFourTick<'a> {
    session: &'a mut HashLifeSession,
    memo: Option<Memo>,
    alias: Option<((Coord, Coord), Demand)>,
}

impl HashLifeSession {
    /// Begin a sequence of explicit marked queries on the current universe.
    pub fn marked_four_tick(&mut self) -> MarkedFourTick<'_> {
        MarkedFourTick {
            session: self,
            memo: None,
            alias: None,
        }
    }
}

impl MarkedFourTick<'_> {
    /// Certify a second placement for this context's current packed response.
    /// First call [Self::query] on the primary placement with sufficient budget.
    /// This checks every guarded inlet, coefficient and ordered hit on the
    /// second source. The two placements can use different physical frames.
    /// On success returns the work charged for certification. A refusal leaves
    /// the previous binding intact. A fresh packed query replaces both keys.
    /// No relation between later generations or unmarked cells is implied.
    pub fn bind_equivalent(
        &mut self,
        origin: (Coord, Coord),
        demand: Demand,
        budget: usize,
    ) -> Option<usize> {
        let primary = self.memo.as_ref()?;
        if primary.demand.weights != demand.weights || !faq_four_tick::valid_chart(demand) {
            return None;
        }
        // Two coefficients and two chronological witnesses per lane.
        let comparison = 4 * primary.response.coefficients.len();
        let candidate = self.session.try_faq_four_tick_core(
            origin,
            demand,
            budget.checked_sub(comparison)?,
            &mut None,
            true,
            usize::MAX,
        )?;
        if primary.response.coefficients != candidate.coefficients
            || primary.response.forward != candidate.forward
            || primary.response.reverse != candidate.reverse
            || self.session.engine.poll_advance_cancellation()
        {
            return None;
        }
        self.alias = Some((origin, demand));
        Some(candidate.work_bound + comparison)
    }

    /// Compute both ordered traces and coefficients for all 64 inlet lanes.
    /// Invalid geometry, missing input, overflow and cancellation return None.
    /// A rejected fast-path work budget uses the exact scalar chart fallback;
    /// the budget does not bound that fallback's total work.
    pub fn query(
        &mut self,
        origin: (Coord, Coord),
        demand: Demand,
        budget: usize,
    ) -> Option<Response> {
        origin.0.checked_add(15)?;
        origin.1.checked_add(15)?;
        if !faq_four_tick::valid_chart(demand) {
            return None;
        }
        let epoch = self.session.engine.arena_epoch;
        if self.alias == Some((origin, demand))
            && let Some(memo) = &mut self.memo
        {
            self.alias = Some((memo.chart_origin, memo.demand));
            memo.chart_origin = origin;
            memo.demand = demand;
        }
        if let Some(result) = self.session.try_faq_four_tick_core(
            origin,
            demand,
            budget,
            &mut self.memo,
            true,
            usize::MAX,
        ) {
            if !result.cache_hit {
                self.alias = None;
            }
            return Some(result);
        }
        if self.session.engine.arena_epoch != epoch
            || self.session.engine.poll_advance_cancellation()
        {
            return None;
        }
        let words = sample_chart(self.session, origin).ok()?;
        let result = literal(words, demand)?;
        if self.session.engine.arena_epoch != epoch
            || self.session.engine.poll_advance_cancellation()
        {
            return None;
        }
        Some(result)
    }
}

// Independent scalar baseline over the complete local board for each legal
// assignment. It does not use the cone evaluator or its intermediate masks.
pub(in crate::hashlife) fn literal(words: [u64; 4], demand: Demand) -> Option<Response> {
    if demand.frame >= 8 || demand.seam != [0, 1, 2, 3, 4, 5] {
        return None;
    }
    let transform = |(mut x, mut y): (usize, usize)| {
        if demand.frame & 1 != 0 {
            x = 15 - x;
        }
        for _ in 0..demand.frame / 2 {
            (x, y) = (15 - y, x);
        }
        (x, y)
    };
    let marks = [(6, 7), (8, 7)].map(transform);
    if demand.marks
        != marks.map(|(x, y)| {
            (
                u8::try_from(x).unwrap_or(255),
                u8::try_from(y).unwrap_or(255),
            )
        })
    {
        return None;
    }
    let ports = [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)].map(transform);
    let mut output = Response {
        forward: [255; 64],
        reverse: [255; 64],
        coefficients: [[0; 2]; 64],
        source_reads: 0,
        factors: 0,
        work_bound: 0,
        cache_hit: false,
    };
    for assignment in 0_u8..64 {
        if !(2..=4).contains(&assignment.count_ones()) {
            continue;
        }
        let mut board = [[false; 16]; 16];
        for (y, row) in board.iter_mut().enumerate() {
            for (x, cell) in row.iter_mut().enumerate() {
                *cell = words[crate::hashlife::tile_layout::slot(2, x, y)]
                    & (1_u64 << crate::hashlife::tile_layout::bit(x, y))
                    != 0;
            }
        }
        for (i, (x, y)) in ports.into_iter().enumerate() {
            board[y][x] = assignment & (1 << i) != 0;
        }
        let mut pair = [0_u8; 2];
        for tick in 1..=4 {
            let mut next = [[false; 16]; 16];
            for y in 1..15 {
                for x in 1..15 {
                    let mut n = 0;
                    for dy in 0..3 {
                        for dx in 0..3 {
                            if (dx, dy) != (1, 1) {
                                n += u8::from(board[y + dy - 1][x + dx - 1]);
                            }
                        }
                    }
                    next[y][x] = n == 3 || (n == 2 && board[y][x]);
                }
            }
            board = next;
            if tick == 2 || tick == 4 {
                let weight: u32 = marks
                    .into_iter()
                    .zip(demand.weights)
                    .map(|((x, y), w)| u32::from(board[y][x]) * u32::from(w))
                    .sum();
                pair[tick / 2 - 1] =
                    u8::try_from((weight * weight.saturating_sub(1) / 2) % 25).ok()?;
            }
        }
        let run = |cs: [u8; 2]| {
            let mut row = [1_u16, 2_u16];
            for (i, c) in cs.into_iter().enumerate() {
                row = [(row[0] * u16::from(c) + row[1]) % 25, row[0]];
                if row[0] == 3 {
                    return u8::try_from(i + 1).unwrap_or(0);
                }
            }
            0
        };
        output.coefficients[usize::from(assignment)] = pair;
        output.forward[usize::from(assignment)] = run(pair);
        output.reverse[usize::from(assignment)] = run([pair[1], pair[0]]);
    }
    Some(output)
}

pub(in crate::hashlife) fn sample_chart(
    session: &HashLifeSession,
    origin: (i64, i64),
) -> Result<[u64; 4], String> {
    let mut words = [0_u64; 4];
    for y in 0..16_usize {
        for x in 0..16_usize {
            let px = origin
                .0
                .checked_add(i64::try_from(x).map_err(|_| "chart x")?)
                .ok_or("chart x")?;
            let py = origin
                .1
                .checked_add(i64::try_from(y).map_err(|_| "chart y")?)
                .ok_or("chart y")?;
            if session
                .sample_cell(px, py)
                .ok_or("chart source unavailable")?
            {
                words[crate::hashlife::tile_layout::slot(2, x, y)] |=
                    1_u64 << crate::hashlife::tile_layout::bit(x, y);
            }
        }
    }
    Ok(words)
}

#[cfg(test)]
mod tests;
