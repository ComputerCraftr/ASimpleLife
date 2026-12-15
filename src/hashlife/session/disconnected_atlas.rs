//! A bounded, source-bound marked readout on twelve disjoint planar cones.
//!
//! This is an experimental observation, not a successor or a periodic seam.
use super::HashLifeSession;
use crate::bitgrid::Coord;

const COUNT: usize = 12;
const SIDE: usize = 7;
const READS: usize = COUNT * SIDE * SIDE;

/// A source-authenticated collection of twelve one-tick center marks.
/// The exclusive borrow prevents the session from advancing or being replaced.
pub struct DisconnectedAtlas<'a> {
    session: &'a mut HashLifeSession,
    marks: [bool; COUNT],
    epoch: u64,
    source_reads: usize,
    cancelled: Option<&'a dyn Fn() -> bool>,
}

/// Ordered, transported marks and observer weights in physical chart order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisconnectedAtlasReadout {
    pub marks: [bool; COUNT],
    pub weights: [u8; COUNT],
    pub forward_first: Option<u8>,
    pub reverse_first: Option<u8>,
    pub forward_final: u8,
    pub reverse_final: u8,
    /// Source cells read during the admission pass.
    pub admission_source_reads: usize,
    /// Source cells read by this reuse.
    pub reuse_source_reads: usize,
}

fn atlas_border(x: usize, y: usize) -> bool {
    x == 0 || y == 0 || x == SIDE - 1 || y == SIDE - 1
}

fn atlas_life(alive: bool, neighbors: usize) -> bool {
    neighbors == 3 || (neighbors == 2 && alive)
}

impl HashLifeSession {
    /// Bind the 4×3 array of 7×7 charts at `origin`. Each entire perimeter
    /// must be dead. Only the twelve center cells after one Life tick are
    /// observed; the full successor and exterior are not cached.
    pub fn disconnected_atlas(
        &mut self,
        origin: (Coord, Coord),
        budget: usize,
    ) -> Option<DisconnectedAtlas<'_>> {
        self.bind_disconnected_atlas(origin, budget, None)
    }

    /// As `disconnected_atlas`, polling a caller-supplied cancellation check
    /// during admission and every readout.
    pub fn disconnected_atlas_cancellable<'a>(
        &'a mut self,
        origin: (Coord, Coord),
        budget: usize,
        cancelled: &'a dyn Fn() -> bool,
    ) -> Option<DisconnectedAtlas<'a>> {
        self.bind_disconnected_atlas(origin, budget, Some(cancelled))
    }

    fn bind_disconnected_atlas<'a>(
        &'a mut self,
        origin: (Coord, Coord),
        budget: usize,
        cancelled: Option<&'a dyn Fn() -> bool>,
    ) -> Option<DisconnectedAtlas<'a>> {
        origin.0.checked_add(27)?;
        origin.1.checked_add(20)?;
        let root = self.current_root?;
        let epoch = self.engine.arena_epoch;
        let level = usize::try_from(self.engine.node_columns.level(root)).ok()?;
        let work = READS
            .checked_mul(level.checked_add(1)?)?
            .checked_add(12 * 9)?;
        if work > budget
            || cancelled.is_some_and(|check| check())
            || self.engine.poll_advance_cancellation()
        {
            return None;
        }
        let mut marks = [false; COUNT];
        let mut source_reads = 0;
        for (chart, mark) in marks.iter_mut().enumerate() {
            let ox = origin
                .0
                .checked_add(Coord::try_from((chart % 4) * SIDE).ok()?)?;
            let oy = origin
                .1
                .checked_add(Coord::try_from((chart / 4) * SIDE).ok()?)?;
            let mut live = [[false; SIDE]; SIDE];
            for (y, row) in live.iter_mut().enumerate() {
                if cancelled.is_some_and(|check| check()) || self.engine.poll_advance_cancellation()
                {
                    return None;
                }
                for (x, cell) in row.iter_mut().enumerate() {
                    *cell = self.engine.node_cell_alive(
                        root,
                        self.current_origin_x,
                        self.current_origin_y,
                        ox.checked_add(Coord::try_from(x).ok()?)?,
                        oy.checked_add(Coord::try_from(y).ok()?)?,
                    );
                    source_reads += 1;
                    if *cell && atlas_border(x, y) {
                        return None;
                    }
                }
            }
            let mut neighbors = 0;
            for (y, row) in live.iter().enumerate().skip(2).take(3) {
                for (x, &cell) in row.iter().enumerate().skip(2).take(3) {
                    if x != 3 || y != 3 {
                        neighbors += usize::from(cell);
                    }
                }
            }
            *mark = atlas_life(live[3][3], neighbors);
        }
        if self.engine.arena_epoch != epoch
            || self.current_root != Some(root)
            || cancelled.is_some_and(|check| check())
            || self.engine.poll_advance_cancellation()
        {
            return None;
        }
        Some(DisconnectedAtlas {
            session: self,
            marks,
            epoch,
            source_reads,
            cancelled,
        })
    }
}

fn atlas_destination(source: usize, shift: u8) -> usize {
    (source + usize::from(shift)) % COUNT
}

fn atlas_step(value: u8, mark: bool, weight: u8) -> u8 {
    (value + if mark { weight } else { 0 }) % 8
}

fn atlas_trace(
    marks: [bool; COUNT],
    weights: [u8; COUNT],
    prior: u8,
    reverse: bool,
) -> (Option<u8>, u8) {
    let mut value = prior;
    let mut first = None;
    for t in 0..COUNT {
        let i = if reverse { COUNT - 1 - t } else { t };
        value = atlas_step(value, marks[i], weights[i]);
        if value != 0 && first.is_none() {
            first = u8::try_from(t + 1).ok();
        }
    }
    (first, value)
}

impl DisconnectedAtlas<'_> {
    /// Relabel complete charts cyclically, carrying the observer weights with
    /// them. Event order is the destination chart order; reverse is its exact
    /// reverse, not reverse Life evolution. Returns None for an invalid shift,
    /// weight, prior, cancellation, or invalidated source epoch.
    pub fn readout(
        &mut self,
        shift: u8,
        weights: [u8; COUNT],
        prior: u8,
    ) -> Option<DisconnectedAtlasReadout> {
        if usize::from(shift) >= COUNT
            || prior >= 8
            || weights.iter().any(|&w| w >= 8)
            || self.session.engine.arena_epoch != self.epoch
            || self.cancelled.is_some_and(|check| check())
            || self.session.engine.poll_advance_cancellation()
        {
            return None;
        }
        let mut marks = [false; COUNT];
        let mut carried = [0; COUNT];
        for (source, (&mark, &weight)) in self.marks.iter().zip(&weights).enumerate() {
            let dest = atlas_destination(source, shift);
            marks[dest] = mark;
            carried[dest] = weight;
        }
        let (forward_first, forward_final) = atlas_trace(marks, carried, prior, false);
        let (reverse_first, reverse_final) = atlas_trace(marks, carried, prior, true);
        if self.cancelled.is_some_and(|check| check())
            || self.session.engine.poll_advance_cancellation()
        {
            return None;
        }
        Some(DisconnectedAtlasReadout {
            marks,
            weights: carried,
            forward_first,
            reverse_first,
            forward_final,
            reverse_final,
            admission_source_reads: self.source_reads,
            reuse_source_reads: 0,
        })
    }
}

#[cfg(all(test, feature = "packed-leaf"))]
mod tests {
    use super::HashLifeSession;
    use crate::bitgrid::BitGrid;
    use crate::hashlife::node::CELL_READS;

    #[test]
    fn reuse_never_reads_source_cells() -> Result<(), String> {
        let mut grid = BitGrid::empty();
        grid.set(3, 3, true);
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&grid)
            .map_err(|e| format!("load: {e:?}"))?;
        CELL_READS.set(0);
        assert_eq!(session.sample_cell(3, 3), Some(true));
        assert!(
            CELL_READS.replace(0) > 0,
            "probe must detect a real source read"
        );
        {
            let mut atlas = session
                .disconnected_atlas((0, 0), 1_000_000)
                .ok_or("bind")?;
            assert_eq!(CELL_READS.replace(0), 588);
            for shift in 0..12 {
                let result = atlas.readout(shift, [1; 12], 1).ok_or("readout")?;
                assert_eq!(result.admission_source_reads, 588);
                assert_eq!(result.reuse_source_reads, 0);
                assert_eq!(CELL_READS.get(), 0, "reuse reopened the source");
            }
        }
        assert_eq!(session.sample_cell(3, 3), Some(true));
        assert!(CELL_READS.get() > 0, "probe remains active after reuse");
        Ok(())
    }
}
