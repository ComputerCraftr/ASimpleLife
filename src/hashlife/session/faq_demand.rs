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
    #[cfg(any(test, feature = "experimental-future"))]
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
        let options = &self.engine.future_state.experimental.constraint_separator;
        if !enabled || budget > options.read_limit || self.engine.poll_advance_cancellation() {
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
        #[cfg(all(
            feature = "experimental-future",
            feature = "authoritative-d4",
            not(feature = "pressure-short-prefix")
        ))]
        let periodic = guarded
            .then(|| self.periodic_source_16(root, origin))
            .flatten();
        #[cfg(all(
            feature = "experimental-future",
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
        #[cfg(all(
            feature = "experimental-future",
            feature = "authoritative-d4",
            not(feature = "pressure-short-prefix")
        ))]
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
        #[cfg(not(all(
            feature = "experimental-future",
            feature = "authoritative-d4",
            not(feature = "pressure-short-prefix")
        )))]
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
                *cell = words[(y / 8) * 2 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0;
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
            let px = origin.0 + i64::try_from(x).map_err(|_| "chart x")?;
            let py = origin.1 + i64::try_from(y).map_err(|_| "chart y")?;
            if session
                .sample_cell(px, py)
                .ok_or("chart source unavailable")?
            {
                words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
            }
        }
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::{Demand, HashLifeSession, POISON_FAQ_SOURCE, Response};
    use crate::RequiredExt;
    use crate::bitgrid::BitGrid;
    use crate::hashlife::future::POISON_FUTURE_ACQUISITION;
    use crate::hashlife::scheduler::POISON_DEPENDENCY_EXPANSION;
    use crate::hashlife::scheduler::packed_parent::deep_constraint::POISON_DEEP_OPEN;
    use crate::hashlife::scheduler::packed_parent::faq_four_tick::POISON_FAQ_PACKED;
    use crate::hashlife::scheduler::packed_parent::tile_node;

    #[test]
    fn monge_demand_refuses_cancellation_and_source_budget_then_retries() {
        let mut session = HashLifeSession::default();
        session
            .try_load_grid(&BitGrid::from_cells(&[(7, 7), (8, 7)]))
            .or_invariant("fixture loads");
        session
            .engine
            .future_state
            .experimental
            .constraint_separator
            .monge_marked = true;
        let demand = crate::hashlife::scheduler::packed_parent::deep_constraint::faq_ai::Demand {
            frame: 0,
            seam: [0, 1, 2, 3, 4, 5],
            marks: [(7, 7), (8, 7)],
            weights: [3, 5],
            live_range: [0, 6],
        };
        session
            .engine
            .future_state
            .experimental
            .constraint_separator
            .read_limit = 0;
        assert!(session.try_monge_marked_seam((0, 0), demand).is_none());
        session
            .engine
            .future_state
            .experimental
            .constraint_separator
            .read_limit = usize::MAX;
        let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        session.engine.advance_cancellation = Some([cancelled.clone(), cancelled]);
        assert!(session.try_monge_marked_seam((0, 0), demand).is_none());
        session.engine.advance_cancellation = None;
        let _ = session.engine.take_allocation_failure();
        assert!(
            session
                .try_monge_marked_seam((0, 0), demand)
                .is_some_and(|r| r.certified)
        );
        assert_eq!(session.generation(), 0);
    }

    #[test]
    fn faq_four_tick_session_matches_literal_ordered_witnesses_without_opening_children()
    -> Result<(), String> {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                POISON_FUTURE_ACQUISITION.with(|v| v.set(false));
                POISON_DEPENDENCY_EXPANSION.with(|v| v.set(false));
                POISON_FAQ_PACKED.with(|v| v.set(false));
                POISON_DEEP_OPEN.with(|v| v.set(false));
                POISON_FAQ_SOURCE.with(|v| v.set(false));
            }
        }
        let live = [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
        let ports = [(5_usize, 4_usize), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)];
        let mut grid = BitGrid::empty();
        for i in live {
            grid.set(3 + i % 9, 3 + i / 9, true);
        }
        let mut session = HashLifeSession::default();
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("load: {e:?}"))?;
        session
            .engine
            .future_state
            .experimental
            .constraint_separator
            .faq_marked = true;
        let demand = Demand {
            frame: 0,
            seam: [0, 1, 2, 3, 4, 5],
            marks: [(6, 7), (8, 7)],
            weights: [2, 5],
        };
        let reset = Reset;
        POISON_FUTURE_ACQUISITION.with(|v| v.set(true));
        POISON_DEPENDENCY_EXPANSION.with(|v| v.set(true));
        POISON_FAQ_PACKED.with(|v| v.set(true));
        POISON_DEEP_OPEN.with(|v| v.set(true));
        {
            let mut q = session.marked_four_tick();
            q.query((32, 0), demand, 20_000).ok_or("empty primary")?;
            q.bind_equivalent((64, 0), demand, 20_000)
                .ok_or("empty alias")?;
            POISON_FAQ_SOURCE.with(|flag| flag.set(true));
            for x in [64, 32, 64] {
                assert!(q.query((x, 0), demand, 1).is_some_and(|r| r.cache_hit));
            }
            POISON_FAQ_SOURCE.with(|flag| flag.set(false));
        }
        let result = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("four tick refused")?;
        POISON_FAQ_SOURCE.with(|flag| flag.set(true));
        let cached = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("warm hit refused")?;
        assert!(cached.cache_hit);
        assert_eq!((cached.source_reads, cached.factors), (0, 0));
        POISON_FAQ_SOURCE.with(|flag| flag.set(false));
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        session.engine.advance_cancellation = Some([cancel.clone(), cancel]);
        assert!(session.try_faq_four_tick((0, 0), demand, 10_000).is_none());
        session.engine.advance_cancellation = None;
        let _ = session.engine.take_allocation_failure();
        assert!(
            session
                .try_faq_four_tick((0, 0), demand, 10_000)
                .is_some_and(|hit| hit.cache_hit)
        );
        let mut forward_counts = [0; 3];
        let mut reverse_counts = [0; 3];
        for assignment in 0_u8..64 {
            if !(2..=4).contains(&assignment.count_ones()) {
                continue;
            }
            let mut board = [[false; 16]; 16];
            for i in live {
                board[usize::try_from(3 + i / 9).map_err(|_| "row")?]
                    [usize::try_from(3 + i % 9).map_err(|_| "column")?] = true;
            }
            for (i, (x, y)) in ports.into_iter().enumerate() {
                board[y][x] = assignment & (1 << i) != 0;
            }
            let mut expected = [0_u8; 2];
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
                    let weight = 2 * u16::from(board[7][6]) + 5 * u16::from(board[7][8]);
                    expected[tick / 2 - 1] =
                        u8::try_from((weight * weight.saturating_sub(1) / 2) % 25)
                            .map_err(|_| "coefficient")?;
                }
            }
            assert_eq!(result.coefficients[usize::from(assignment)], expected);
            let trace = |cs: [u8; 2]| {
                let (mut a, mut b) = (1_u16, 2_u16);
                for (i, c) in cs.into_iter().enumerate() {
                    (a, b) = ((a * u16::from(c) + b) % 25, a);
                    if a == 3 {
                        return i + 1;
                    }
                }
                0
            };
            let forward = trace(expected);
            let reverse = trace([expected[1], expected[0]]);
            assert_eq!(
                usize::from(result.forward[usize::from(assignment)]),
                forward
            );
            assert_eq!(
                usize::from(result.reverse[usize::from(assignment)]),
                reverse
            );
            forward_counts[forward] += 1;
            reverse_counts[reverse] += 1;
        }
        assert_eq!(forward_counts, [36, 14, 0]);
        assert_eq!(reverse_counts, [34, 8, 8]);
        assert_eq!(result.coefficients[5], [1, 10]);
        let mut wrong = demand;
        wrong.seam.swap(0, 1);
        assert!(session.try_faq_four_tick((0, 0), wrong, 10_000).is_none());
        wrong = demand;
        wrong.marks.swap(0, 1);
        assert!(session.try_faq_four_tick((0, 0), wrong, 10_000).is_none());
        assert!(session.try_faq_four_tick((0, 0), demand, 0).is_none());
        drop(reset);
        grid.set(4, 4, true);
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("reload: {e:?}"))?;
        let changed = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("reloaded demand refused")?;
        assert!(!changed.cache_hit);
        assert_eq!(changed.source_reads, 93);
        Ok(())
    }

    #[test]
    fn faq_memo_does_not_survive_a_real_compacting_epoch() -> Result<(), String> {
        let mut grid = BitGrid::empty();
        grid.set(3, 3, true);
        grid.set(7, 4, true);
        let mut session = HashLifeSession::default();
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("load: {e:?}"))?;
        session
            .engine
            .future_state
            .experimental
            .constraint_separator
            .faq_marked = true;
        let demand = Demand {
            frame: 0,
            seam: [0, 1, 2, 3, 4, 5],
            marks: [(6, 7), (8, 7)],
            weights: [2, 5],
        };
        let first = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("cold demand")?;
        assert!(!first.cache_hit);
        for bits in 1..128 {
            let _ = tile_node(&mut session.engine, bits, 8);
        }
        let epoch = session.engine.arena_epoch;
        // Set pressure against mandatory storage so cache shedding alone cannot suffice.
        session.engine.release_optional_cache_storage();
        session.limits.soft_memory_bytes = 0;
        session.limits.hard_memory_bytes = session.allocated_bytes();
        session.collect_before_allocation();
        assert!(session.engine.arena_epoch > epoch, "fixture must compact");
        let after = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("post-GC demand")?;
        assert!(!after.cache_hit);
        assert_eq!(
            (first.coefficients, first.forward, first.reverse),
            (after.coefficients, after.forward, after.reverse)
        );
        Ok(())
    }

    // Independent scalar oracle, including the rejected-lane sentinels and
    // both chronological traces. The only board reads come from the public
    // session; no optimized factor or memo table enters this oracle.
    fn assert_all_faq_lanes(
        session: &HashLifeSession,
        demand: Demand,
        result: &Response,
    ) -> Result<(), String> {
        let ports = [(5_usize, 4_usize), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)];
        let mut initial = [[false; 16]; 16];
        for (y, row) in initial.iter_mut().enumerate() {
            for (x, cell) in row.iter_mut().enumerate() {
                *cell = session
                    .sample_cell(
                        i64::try_from(x).map_err(|e| e.to_string())?,
                        i64::try_from(y).map_err(|e| e.to_string())?,
                    )
                    .ok_or("missing root")?;
            }
        }
        for assignment in 0_u8..64 {
            let k = usize::from(assignment);
            if !(2..=4).contains(&assignment.count_ones()) {
                assert_eq!(
                    (result.coefficients[k], result.forward[k], result.reverse[k]),
                    ([0, 0], 255, 255)
                );
                continue;
            }
            let mut board = initial;
            for (i, (x, y)) in ports.into_iter().enumerate() {
                board[y][x] = assignment & (1 << i) != 0;
            }
            let mut pair = [0_u8; 2];
            for tick in 1..=4 {
                let mut next = [[false; 16]; 16];
                for y in 1..15 {
                    for x in 1..15 {
                        let mut n = 0_u8;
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
                    let total = u16::from(demand.weights[0]) * u16::from(board[7][6])
                        + u16::from(demand.weights[1]) * u16::from(board[7][8]);
                    pair[tick / 2 - 1] = u8::try_from((total * total.saturating_sub(1) / 2) % 25)
                        .map_err(|e| e.to_string())?;
                }
            }
            let trace = |cs: [u8; 2]| {
                let (mut a, mut b) = (1_u16, 2_u16);
                for (i, c) in cs.into_iter().enumerate() {
                    (a, b) = ((a * u16::from(c) + b) % 25, a);
                    if a == 3 {
                        return u8::try_from(i + 1).unwrap_or(0);
                    }
                }
                0
            };
            assert_eq!(result.coefficients[k], pair, "coefficient lane {k}");
            assert_eq!(result.forward[k], trace(pair), "forward lane {k}");
            assert_eq!(
                result.reverse[k],
                trace([pair[1], pair[0]]),
                "reverse lane {k}"
            );
        }
        Ok(())
    }

    #[test]
    fn faq_warm_memo_revalidates_on_reload_advance_snapshot_and_cancel() -> Result<(), String> {
        let live = [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76];
        let mut grid = BitGrid::empty();
        for i in live {
            grid.set(3 + i % 9, 3 + i / 9, true);
        }
        let mut session = HashLifeSession::default();
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("load: {e:?}"))?;
        session
            .engine
            .future_state
            .experimental
            .constraint_separator
            .faq_marked = true;
        let demand = Demand {
            frame: 0,
            seam: [0, 1, 2, 3, 4, 5],
            marks: [(6, 7), (8, 7)],
            weights: [2, 5],
        };
        let first = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("first")?;
        assert!(!first.cache_hit);
        assert_all_faq_lanes(&session, demand, &first)?;
        let warm = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("warm")?;
        assert!(warm.cache_hit);
        assert_eq!(
            (warm.source_reads, warm.factors, warm.work_bound),
            (0, 0, 1)
        );
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        session.engine.advance_cancellation = Some([flag.clone(), flag]);
        assert!(session.try_faq_four_tick((0, 0), demand, 10_000).is_none());
        session.engine.advance_cancellation = None;
        let _ = session.engine.take_allocation_failure();
        let retry = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("cancel retry")?;
        assert!(retry.cache_hit);
        assert_all_faq_lanes(&session, demand, &retry)?;
        let mut bytes = Vec::new();
        assert!(
            session
                .write_binary_snapshot(&mut bytes)
                .map_err(|e| format!("save: {e:?}"))?
        );
        session
            .try_load_grid(&BitGrid::empty())
            .map_err(|e| format!("replace: {e:?}"))?;
        let empty = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("empty")?;
        assert!(!empty.cache_hit);
        assert_all_faq_lanes(&session, demand, &empty)?;
        assert_ne!(
            (first.coefficients, first.forward, first.reverse),
            (empty.coefficients, empty.forward, empty.reverse),
            "negative must distinguish sources"
        );
        session
            .load_binary_snapshot_reader(bytes.as_slice())
            .map_err(|e| format!("reload: {e:?}"))?;
        let restored = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("restore")?;
        assert!(!restored.cache_hit);
        assert_eq!(
            (first.coefficients, first.forward, first.reverse),
            (restored.coefficients, restored.forward, restored.reverse)
        );
        assert_all_faq_lanes(&session, demand, &restored)?;
        session
            .advance_root(1)
            .map_err(|e| format!("advance: {e:?}"))?;
        let evolved = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("after advance")?;
        assert!(!evolved.cache_hit);
        assert_all_faq_lanes(&session, demand, &evolved)?;
        Ok(())
    }

    // Reclaims the actual owner and requires the identical numeric slot to be
    // allocated again. Preserve whatever memo the real reclamation leaves; a
    // surviving weak entry must never authenticate different reused contents.
    #[cfg(feature = "resumable-gc")]
    #[test]
    fn faq_recycled_owner_slot_cannot_accept_stale_memo() -> Result<(), String> {
        let mut session = HashLifeSession::default();
        // Only the parent changes. Both children remain live, so that
        // the next join can claim the old root slot after its children.
        let board = |mask: u8| {
            let mut grid = BitGrid::empty();
            for q in 0..4 {
                if mask & (1 << q) != 0 {
                    for (x, y) in [(0, 0), (7, 7), (6, 6), (5, 6), (6, 7), (7, 6)] {
                        grid.set(x + 8 * (q % 2), y + 8 * (q / 2), true);
                    }
                }
            }
            grid
        };
        session
            .try_load_grid(&board(9))
            .map_err(|e| format!("load: {e:?}"))?;
        session
            .engine
            .future_state
            .experimental
            .constraint_separator
            .faq_marked = true;
        let demand = Demand {
            frame: 0,
            seam: [0, 1, 2, 3, 4, 5],
            marks: [(6, 7), (8, 7)],
            weights: [2, 5],
        };
        let first = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("first")?;
        let stale = session
            .engine
            .future_state
            .experimental
            .constraint_separator
            .faq_memo
            .ok_or("memo")?;
        let old = stale.owner;
        let old_epoch = session.engine.arena_epoch;
        let generation = session.engine.node_columns.slot_generation(old);
        session
            .try_load_grid(&board(11))
            .map_err(|e| format!("retain: {e:?}"))?;
        session
            .engine
            .maybe_garbage_collect_with_budget("root_changed", u128::MAX);
        let memo_survived = session
            .engine
            .future_state
            .experimental
            .constraint_separator
            .faq_memo
            .is_some();
        session
            .try_load_grid(&board(6))
            .map_err(|e| format!("replace: {e:?}"))?;
        assert_eq!(session.current_root, Some(old));
        assert_ne!(generation, session.engine.node_columns.slot_generation(old));
        assert_eq!(old_epoch, session.engine.arena_epoch);
        let fresh = session
            .try_faq_four_tick((0, 0), demand, 10_000)
            .ok_or("reused owner")?;
        assert!(
            !fresh.cache_hit,
            "stale owner reused: memo_survived={memo_survived}, old_epoch={old_epoch}, current_epoch={}",
            session.engine.arena_epoch
        );
        assert_eq!(fresh.source_reads, 93);
        assert_all_faq_lanes(&session, demand, &fresh)?;
        assert_ne!(
            (first.coefficients, first.forward, first.reverse),
            (fresh.coefficients, fresh.forward, fresh.reverse),
            "reuse fixture must distinguish old contents"
        );
        Ok(())
    }
}
