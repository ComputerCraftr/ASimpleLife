//! Bounded, source-authenticated open actions for six-tick parent charts.
//!
//! Each 15×13 chart has two marks at (6,6), (8,6). Their six-tick
//! dependency cones can reach the chart boundaries. All boundary cells are
//! bound to the source except the declared variable ports.
use super::HashLifeSession;
use crate::bitgrid::Coord;
use crate::hashlife::NodeId;
use crate::hashlife::scheduler::packed_parent::faq_six_tick::packed_cell;
use crate::symmetry::D4Symmetry;
use std::sync::atomic::{AtomicU64, Ordering};

const WIDTH: usize = 15;
const HEIGHT: usize = 13;
const CELLS: usize = WIDTH * HEIGHT;
const PORTS: [(usize, usize); 6] = [(6, 5), (6, 6), (7, 5), (8, 7), (0, 6), (14, 6)];
const MARKS: [(usize, usize); 2] = [(6, 6), (8, 6)];
const ACTIONS: usize = 8;
static NEXT_CONTEXT: AtomicU64 = AtomicU64::new(1);

/// An opaque action bound to exactly one borrowed query context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarkedParentHandle {
    context: u64,
    slot: u8,
}

/// Both local assignments share exactly one physical boundary cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarkedParentRequest {
    pub private: [u8; 2],
    pub outer: [bool; 2],
    pub shared: bool,
    pub weights: [[u8; 2]; 2],
    pub prior: [u8; 2],
}

/// The two charts' exact marked outputs and ordered mod-25 recurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarkedParentResult {
    pub cells: [[[bool; 2]; 3]; 2],
    /// Tick-major order; at each tick the left action precedes the right.
    pub coefficients: [u8; 6],
    /// First matching event, numbered 1–6; reverse uses the reversed sequence.
    pub forward: Option<u8>,
    pub reverse: Option<u8>,
    /// Final recurrence states after all six events, even after a hit.
    pub forward_final: [u8; 2],
    pub reverse_final: [u8; 2],
    pub bind_source_reads: usize,
    pub join_source_reads: usize,
    pub work: usize,
    pub reuses: usize,
}

/// Four charts in row-major order with two horizontal and four vertical seam bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarkedGridRequest {
    pub private: [u8; 4],
    pub outer: [[bool; 2]; 2],
    pub horizontal: [bool; 2],
    /// Per column, in the upper chart's left-to-right local boundary order.
    pub vertical: [[bool; 2]; 2],
    pub weights: [[u8; 2]; 4],
    pub prior: [u8; 2],
}

/// Exact four-chart outputs; events are time-major and then row-major.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarkedGridResult {
    pub cells: [[[bool; 2]; 3]; 4],
    pub coefficients: [u8; 12],
    pub forward: Option<u8>,
    pub reverse: Option<u8>,
    pub forward_final: [u8; 2],
    pub reverse_final: [u8; 2],
    pub bind_source_reads: usize,
    pub join_source_reads: usize,
    pub work: usize,
    pub reuses: usize,
}

#[derive(Clone, Copy)]
pub(super) struct ParentAction {
    pub(super) cases: [[[bool; 2]; 3]; 64],
    /// Fixed west/east boundary bits in local y order, excluding seam center.
    pub(super) west_east: [u16; 2],
    owner: NodeId,
    epoch: u64,
    generation: u64,
    source_origin: (Coord, Coord),
    chart_origin: (Coord, Coord),
    pub(super) frame: u8,
    vertical: Option<[[bool; 2]; 2]>,
    reads: usize,
    work: usize,
}

/// Immutable actions live only as long as this exclusive session borrow.
pub struct MarkedParent<'a> {
    pub(super) session: &'a mut HashLifeSession,
    pub(super) cancelled: Option<&'a (dyn Fn() -> bool + Sync)>,
    context: u64,
    actions: [Option<ParentAction>; ACTIONS],
}

impl HashLifeSession {
    /// Begin a bounded parent-chart query without advancing the universe.
    pub fn marked_parent(&mut self) -> Option<MarkedParent<'_>> {
        self.parent_query(None)
    }

    /// Check for cancellation during acquisition, between contraction batches
    /// and before publishing each action or result. Return `None` for an
    /// interrupted operation. A later call can retry after the signal clears.
    /// The predicate should be cheap and must not panic.
    pub fn marked_parent_cancellable<'a>(
        &'a mut self,
        cancelled: &'a (dyn Fn() -> bool + Sync),
    ) -> Option<MarkedParent<'a>> {
        self.parent_query(Some(cancelled))
    }

    fn parent_query<'a>(
        &'a mut self,
        cancelled: Option<&'a (dyn Fn() -> bool + Sync)>,
    ) -> Option<MarkedParent<'a>> {
        let context = NEXT_CONTEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .ok()?;
        Some(MarkedParent {
            session: self,
            cancelled,
            context,
            actions: [None; ACTIONS],
        })
    }
}

fn physical(frame: u8, (x, y): (usize, usize)) -> Option<(usize, usize)> {
    if x >= WIDTH || y >= HEIGHT {
        return None;
    }
    Some(match *D4Symmetry::ALL.get(usize::from(frame))? {
        D4Symmetry::Identity => (x, y),
        D4Symmetry::Rotate90 => (HEIGHT - 1 - y, x),
        D4Symmetry::Rotate180 => (WIDTH - 1 - x, HEIGHT - 1 - y),
        D4Symmetry::Rotate270 => (y, WIDTH - 1 - x),
        D4Symmetry::MirrorX => (WIDTH - 1 - x, y),
        D4Symmetry::MirrorXRotate90 => (HEIGHT - 1 - y, WIDTH - 1 - x),
        D4Symmetry::MirrorXRotate180 => (x, HEIGHT - 1 - y),
        D4Symmetry::MirrorXRotate270 => (y, x),
    })
}

fn world(origin: (Coord, Coord), frame: u8, point: (usize, usize)) -> Option<(Coord, Coord)> {
    let (x, y) = physical(frame, point)?;
    Some((
        origin.0.checked_add(Coord::try_from(x).ok()?)?,
        origin.1.checked_add(Coord::try_from(y).ok()?)?,
    ))
}

fn neighbors(i: usize, mut f: impl FnMut(usize)) {
    let (x, y) = (i % WIDTH, i / WIDTH);
    for yy in y.saturating_sub(1)..=(y + 1).min(HEIGHT - 1) {
        for xx in x.saturating_sub(1)..=(x + 1).min(WIDTH - 1) {
            if xx != x || yy != y {
                f(yy * WIDTH + xx);
            }
        }
    }
}

impl MarkedParent<'_> {
    pub(super) fn poll(&mut self) -> bool {
        self.session.engine.poll_advance_cancellation()
            || self.cancelled.is_some_and(|check| check())
    }

    fn build(
        &mut self,
        origin: (Coord, Coord),
        frame: u8,
        vertical: Option<[[bool; 2]; 2]>,
        budget: usize,
    ) -> Option<ParentAction> {
        if self.poll() {
            return None;
        }
        // Check every corner before touching the source, including overflow.
        for p in [
            (0, 0),
            (WIDTH - 1, 0),
            (0, HEIGHT - 1),
            (WIDTH - 1, HEIGHT - 1),
        ] {
            world(origin, frame, p)?;
        }
        let owner = self.session.current_root?;
        let epoch = self.session.engine.arena_epoch;
        let generation = self.session.current_generation;
        let source_origin = (self.session.current_origin_x, self.session.current_origin_y);
        let level = usize::try_from(self.session.engine.node_columns.level(owner)).ok()?;
        let work = CELLS
            .checked_mul(level.checked_add(1)?)?
            .checked_add(CELLS.checked_mul(6 * 12)?)?
            .checked_add(64 * 6)?;
        if work > budget {
            return None;
        }
        let mut required = [[false; CELLS]; 7];
        for t in [2, 4, 6] {
            for (x, y) in MARKS {
                required[t][y * WIDTH + x] = true;
            }
        }
        for t in (1..=6).rev() {
            for i in 0..CELLS {
                if required[t][i] {
                    required[t - 1][i] = true;
                    neighbors(i, |j| required[t - 1][j] = true);
                }
            }
        }
        let mut current = [0_u64; CELLS];
        let mut west_east = [0_u16; 2];
        let mut reads = 0;
        for i in 0..CELLS {
            if required[0][i] {
                if self.poll() {
                    return None;
                }
                let point = (i % WIDTH, i / WIDTH);
                if let Some(port) = PORTS.iter().position(|&p| p == point) {
                    let mut word = 0_u64;
                    for assignment in 0..64 {
                        if assignment & (1 << port) != 0 {
                            word |= 1_u64 << assignment;
                        }
                    }
                    current[i] = word;
                } else if let Some((edge, bit)) = [(6, 0), (8, 0), (6, 12), (8, 12)]
                    .iter()
                    .position(|&p| p == point)
                    .map(|i| (i / 2, i % 2))
                    && let Some(values) = vertical
                {
                    current[i] = if values[edge][bit] { u64::MAX } else { 0 };
                } else {
                    let (x, y) = world(origin, frame, point)?;
                    let alive = self.session.engine.node_cell_alive(
                        owner,
                        source_origin.0,
                        source_origin.1,
                        x,
                        y,
                    );
                    current[i] = if alive { u64::MAX } else { 0 };
                    if alive && point.1 != 6 && (point.0 == 0 || point.0 == WIDTH - 1) {
                        let side = usize::from(point.0 == WIDTH - 1);
                        west_east[side] |= 1_u16 << point.1;
                    }
                    reads += 1;
                }
            }
        }
        let mut marks = [[0_u64; 2]; 3];
        for t in 1..=6 {
            if self.poll() {
                return None;
            }
            let mut next = [0_u64; CELLS];
            for i in 0..CELLS {
                if required[t][i] {
                    let mut values = [0_u64; 8];
                    let mut n = 0;
                    neighbors(i, |j| {
                        values[n] = current[j];
                        n += 1;
                    });
                    next[i] = packed_cell(current[i], &values);
                }
            }
            if t % 2 == 0 {
                marks[t / 2 - 1] = MARKS.map(|(x, y)| next[y * WIDTH + x]);
            }
            current = next;
        }
        if self.session.engine.arena_epoch != epoch
            || self.session.current_root != Some(owner)
            || self.session.current_generation != generation
            || self.poll()
        {
            return None;
        }
        let cases = std::array::from_fn(|assignment| {
            marks.map(|row| row.map(|word| word & (1_u64 << assignment) != 0))
        });
        if self.poll() {
            return None;
        }
        Some(ParentAction {
            cases,
            west_east,
            owner,
            epoch,
            generation,
            source_origin,
            chart_origin: origin,
            frame,
            vertical,
            reads,
            work,
        })
    }

    /// Authenticate one chart from the current source. A rejected bind has no effect.
    pub fn bind(
        &mut self,
        origin: (Coord, Coord),
        frame: u8,
        budget: usize,
    ) -> Option<MarkedParentHandle> {
        let slot = self.actions.iter().position(Option::is_none)?;
        let action = self.build(origin, frame, None, budget)?;
        self.actions[slot] = Some(action);
        Some(MarkedParentHandle {
            context: self.context,
            slot: u8::try_from(slot).ok()?,
        })
    }

    /// Bind explicit top and bottom two-bit seams without reading those cells.
    pub fn bind_vertical(
        &mut self,
        origin: (Coord, Coord),
        frame: u8,
        vertical: [[bool; 2]; 2],
        budget: usize,
    ) -> Option<MarkedParentHandle> {
        let slot = self.actions.iter().position(Option::is_none)?;
        let action = self.build(origin, frame, Some(vertical), budget)?;
        self.actions[slot] = Some(action);
        Some(MarkedParentHandle {
            context: self.context,
            slot: u8::try_from(slot).ok()?,
        })
    }

    pub(super) fn checked_action(&mut self, handle: MarkedParentHandle) -> Option<ParentAction> {
        if handle.context != self.context || self.poll() {
            return None;
        }
        let action = self
            .actions
            .get(usize::from(handle.slot))
            .copied()
            .flatten()?;
        if self.session.current_root != Some(action.owner)
            || self.session.engine.arena_epoch != action.epoch
            || self.session.current_generation != action.generation
            || (self.session.current_origin_x, self.session.current_origin_y)
                != action.source_origin
        {
            return None;
        }
        Some(action)
    }

    /// Compose previously authenticated child actions without reading source cells.
    pub fn join(
        &mut self,
        left: MarkedParentHandle,
        right: MarkedParentHandle,
        request: MarkedParentRequest,
        budget: usize,
    ) -> Option<MarkedParentResult> {
        let left = self.checked_action(left)?;
        let right = self.checked_action(right)?;
        let result = compose(left, right, request, budget, false)?;
        if self.poll() {
            return None;
        }
        Some(result)
    }

    /// Join four source-bound charts after checking every physical shared seam.
    pub fn join_grid(
        &mut self,
        handles: [MarkedParentHandle; 4],
        request: MarkedGridRequest,
        budget: usize,
    ) -> Option<MarkedGridResult> {
        let actions = [
            self.checked_action(handles[0])?,
            self.checked_action(handles[1])?,
            self.checked_action(handles[2])?,
            self.checked_action(handles[3])?,
        ];
        let result = compose_grid(actions, request, budget)?;
        if self.poll() {
            return None;
        }
        Some(result)
    }

    /// Independent acquisition baseline for the same physical pair.
    pub fn direct(
        &mut self,
        left_origin: (Coord, Coord),
        left_frame: u8,
        right_origin: (Coord, Coord),
        right_frame: u8,
        request: MarkedParentRequest,
        budget: usize,
    ) -> Option<MarkedParentResult> {
        if budget < 96
            || request.prior.into_iter().any(|p| p >= 25)
            || request.private.into_iter().any(|p| p >= 16)
        {
            return None;
        }
        geometry_placements(left_origin, left_frame, right_origin, right_frame)?;
        let left = self.build(left_origin, left_frame, None, budget)?;
        let remaining = budget.checked_sub(left.work)?;
        let right = self.build(right_origin, right_frame, None, remaining)?;
        let remaining = remaining.checked_sub(right.work)?;
        let result = compose(left, right, request, remaining, true)?;
        if self.poll() {
            return None;
        }
        Some(result)
    }
}

pub(super) fn geometry(left: ParentAction, right: ParentAction) -> Option<()> {
    geometry_placements(
        left.chart_origin,
        left.frame,
        right.chart_origin,
        right.frame,
    )?;
    let left_top = world(left.chart_origin, left.frame, (14, 0))?;
    let right_top = world(right.chart_origin, right.frame, (0, 0))?;
    let right_bottom = world(right.chart_origin, right.frame, (0, HEIGHT - 1))?;
    let right_boundary = if left_top == right_top {
        right.west_east[0]
    } else if left_top == right_bottom {
        right.west_east[0].reverse_bits() >> (u16::BITS as usize - HEIGHT)
    } else {
        return None;
    };
    if left.west_east[1] != right_boundary {
        return None;
    }
    Some(())
}

fn geometry_placements(
    left: (Coord, Coord),
    left_frame: u8,
    right: (Coord, Coord),
    right_frame: u8,
) -> Option<()> {
    let l = world(left, left_frame, (14, 6))?;
    let r = world(right, right_frame, (0, 6))?;
    let li = world(left, left_frame, (13, 6))?;
    let ri = world(right, right_frame, (1, 6))?;
    if l != r
        || i128::from(li.0) + i128::from(ri.0) != 2 * i128::from(l.0)
        || i128::from(li.1) + i128::from(ri.1) != 2 * i128::from(l.1)
    {
        return None;
    }
    Some(())
}

fn vertical_geometry(top: ParentAction, bottom: ParentAction, seam: [bool; 2]) -> Option<()> {
    let top_values = top.vertical?[1];
    let bottom_values = bottom.vertical?[0];
    let mut matched = [false; 2];
    for (i, x) in [6, 8].into_iter().enumerate() {
        let at = world(top.chart_origin, top.frame, (x, 12))?;
        let inside = world(top.chart_origin, top.frame, (x, 11))?;
        let mut found = None;
        for (j, bx) in [6, 8].into_iter().enumerate() {
            if world(bottom.chart_origin, bottom.frame, (bx, 0))? == at {
                let other_inside = world(bottom.chart_origin, bottom.frame, (bx, 1))?;
                if i128::from(inside.0) + i128::from(other_inside.0) != 2 * i128::from(at.0)
                    || i128::from(inside.1) + i128::from(other_inside.1) != 2 * i128::from(at.1)
                {
                    return None;
                }
                found = Some(j);
            }
        }
        let j = found?;
        if matched[j] || top_values[i] != seam[i] || bottom_values[j] != seam[i] {
            return None;
        }
        matched[j] = true;
    }
    Some(())
}

fn compose_grid(
    actions: [ParentAction; 4],
    request: MarkedGridRequest,
    budget: usize,
) -> Option<MarkedGridResult> {
    const WORK: usize = 192;
    if budget < WORK
        || request.prior.into_iter().any(|p| p >= 25)
        || request.private.into_iter().any(|p| p >= 16)
    {
        return None;
    }
    let mut reversed = [false; 2];
    for row in 0..2 {
        let left = actions[row * 2];
        let right = actions[row * 2 + 1];
        if geometry(left, right).is_none() {
            geometry(right, left)?;
            reversed[row] = true;
        }
    }
    vertical_geometry(actions[0], actions[2], request.vertical[0])?;
    vertical_geometry(actions[1], actions[3], request.vertical[1])?;
    let cells: [[[bool; 2]; 3]; 4] = std::array::from_fn(|i| {
        let row = i / 2;
        let (west, east) = match (i % 2 == 0, reversed[row]) {
            (true, false) => (request.outer[row][0], request.horizontal[row]),
            (false, false) => (request.horizontal[row], request.outer[row][1]),
            (true, true) => (request.horizontal[row], request.outer[row][0]),
            (false, true) => (request.outer[row][1], request.horizontal[row]),
        };
        let index =
            usize::from(request.private[i]) | (usize::from(west) << 4) | (usize::from(east) << 5);
        actions[i].cases[index]
    });
    let coefficients = std::array::from_fn(|event| {
        let side = event % 4;
        let tick = event / 4;
        let sum = u32::from(cells[side][tick][0]) * u32::from(request.weights[side][0])
            + u32::from(cells[side][tick][1]) * u32::from(request.weights[side][1]);
        u8::try_from((sum * sum.saturating_sub(1) / 2) % 25).unwrap_or(0)
    });
    let (forward, forward_final) = ordered(coefficients, request.prior, false);
    let (reverse, reverse_final) = ordered(coefficients, request.prior, true);
    let reads = actions
        .into_iter()
        .try_fold(0_usize, |sum, action| sum.checked_add(action.reads))?;
    Some(MarkedGridResult {
        cells,
        coefficients,
        forward,
        reverse,
        forward_final,
        reverse_final,
        bind_source_reads: reads,
        join_source_reads: 0,
        work: WORK,
        reuses: 4,
    })
}

fn ordered<const N: usize>(
    coefficients: [u8; N],
    prior: [u8; 2],
    reverse: bool,
) -> (Option<u8>, [u8; 2]) {
    let (mut a, mut b) = (u16::from(prior[0]), u16::from(prior[1]));
    let mut first = None;
    for i in 0..N {
        let coefficient = coefficients[if reverse { N - 1 - i } else { i }];
        (a, b) = ((a * u16::from(coefficient) + b) % 25, a);
        if a == 3 && first.is_none() {
            first = u8::try_from(i + 1).ok();
        }
    }
    (
        first,
        [u8::try_from(a).unwrap_or(0), u8::try_from(b).unwrap_or(0)],
    )
}

fn compose(
    left: ParentAction,
    right: ParentAction,
    request: MarkedParentRequest,
    budget: usize,
    direct: bool,
) -> Option<MarkedParentResult> {
    const JOIN_WORK: usize = 96;
    if budget < JOIN_WORK
        || request.prior.into_iter().any(|p| p >= 25)
        || request.private.into_iter().any(|v| v >= 16)
    {
        return None;
    }
    geometry(left, right)?;
    let index = |private: u8, west: bool, east: bool| {
        usize::from(private) | (usize::from(west) << 4) | (usize::from(east) << 5)
    };
    let cells = [
        left.cases[index(request.private[0], request.outer[0], request.shared)],
        right.cases[index(request.private[1], request.shared, request.outer[1])],
    ];
    let coefficients = std::array::from_fn(|event| {
        let side = event % 2;
        let tick = event / 2;
        let sum = u32::from(cells[side][tick][0]) * u32::from(request.weights[side][0])
            + u32::from(cells[side][tick][1]) * u32::from(request.weights[side][1]);
        u8::try_from((sum * sum.saturating_sub(1) / 2) % 25).unwrap_or(0)
    });
    let (forward, forward_final) = ordered(coefficients, request.prior, false);
    let (reverse, reverse_final) = ordered(coefficients, request.prior, true);
    let reads = left.reads.checked_add(right.reads)?;
    Some(MarkedParentResult {
        cells,
        coefficients,
        forward,
        reverse,
        forward_final,
        reverse_final,
        bind_source_reads: if direct { 0 } else { reads },
        join_source_reads: if direct { reads } else { 0 },
        work: if direct {
            JOIN_WORK.checked_add(left.work)?.checked_add(right.work)?
        } else {
            JOIN_WORK
        },
        reuses: if direct { 0 } else { 2 },
    })
}
