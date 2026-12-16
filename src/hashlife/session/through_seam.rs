//! Bounded public access to the authenticated two-interval physical seam.
use super::HashLifeSession;
use crate::bitgrid::Coord;
use crate::hashlife::scheduler::packed_parent::through_glider::{self, physical};

/// An explicit marked observation on four glider channels in a 32×32 chart.
///
/// `frames` are ordered label charts. `physical_seam` separately maps each
/// patch center to its destination between the two four-tick intervals.
/// Encoded charts do not authorize arbitrary physical port permutations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThroughSeamDemand {
    pub frames: [[u8; 4]; 2],
    pub covector: [i16; 4],
    pub modulus: u16,
    pub prior: u16,
    pub physical_seam: [u8; 4],
}

/// An authenticated observation, without advancing or changing the session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThroughSeamResponse {
    pub source_mask: u8,
    pub values: [u16; 2],
    /// Masks surviving the first and both zero-residue restrictions.
    pub no_hit_masks: [u16; 2],
    /// The first nonzero residue, as zero-based interval index.
    pub first_hit: Option<u8>,
    pub encoded_powers: Option<[u8; 3]>,
    /// The physically transported centered 16×16 crop after eight ticks,
    /// in row-major 8×8 tiles. Bit 0 is the tile's northwest cell.
    pub crop: [u64; 4],
    /// Source cells read and the work units charged before observation.
    pub source_reads: usize,
    pub work_bound: usize,
}

// The successful helper reads each cell exactly once, in row-major order.
// Any failed read returns no packed chart and exposes no partial result.
fn sample_words(mut read: impl FnMut(usize, usize) -> Option<bool>) -> Option<[u64; 16]> {
    let mut words = [0_u64; 16];
    for y in 0_usize..32 {
        for x in 0_usize..32 {
            if read(x, y)? {
                words[crate::hashlife::tile_layout::slot(4, x, y)] |=
                    1_u64 << crate::hashlife::tile_layout::bit(x, y);
            }
        }
    }
    Some(words)
}

fn checked_work(origin: (Coord, Coord), depth: usize, budget: usize) -> Option<usize> {
    origin.0.checked_add(31)?;
    origin.1.checked_add(31)?;
    let work = 1024_usize
        .checked_mul(depth.checked_add(1)?)?
        .checked_add(4096)?;
    (budget >= work).then_some(work)
}

impl HashLifeSession {
    /// Observe two ordered four-tick intervals on an authenticated source.
    ///
    /// The query reads the complete 32×32 chart rooted at `origin`, accepts
    /// only the supported four-glider sector and square D4 seams, and applies
    /// the seam between intervals. The returned crop is the centered eight-tick
    /// result after transport. It does not modify or advance the universe.
    /// It returns `None` for an unsupported source or demand, insufficient
    /// budget, coordinate overflow, cancellation, or an unloaded session.
    pub fn through_seam_query(
        &mut self,
        origin: (Coord, Coord),
        demand: ThroughSeamDemand,
        budget: usize,
    ) -> Option<ThroughSeamResponse> {
        self.through_seam_query_cancellable(origin, demand, budget, || false)
    }

    /// As [`Self::through_seam_query`], with cancellation polled while reading.
    /// Cancellation never publishes a partial observation; a later query can retry.
    pub fn through_seam_query_cancellable(
        &mut self,
        origin: (Coord, Coord),
        demand: ThroughSeamDemand,
        budget: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Option<ThroughSeamResponse> {
        let root = self.current_root?;
        let epoch = self.engine.arena_epoch;
        if cancelled() || self.engine.poll_advance_cancellation() {
            return None;
        }
        let physical = physical::admit_seam(demand.physical_seam)?;
        let depth = usize::try_from(self.engine.node_columns.level(root)).ok()?;
        let work = checked_work(origin, depth, budget)?;
        let words = sample_words(|x, y| {
            if x == 0 && y % 2 == 0 && (cancelled() || self.engine.poll_advance_cancellation()) {
                return None;
            }
            let px = origin.0.checked_add(Coord::try_from(x).ok()?)?;
            let py = origin.1.checked_add(Coord::try_from(y).ok()?)?;
            Some(self.engine.node_cell_alive(
                root,
                self.current_origin_x,
                self.current_origin_y,
                px,
                py,
            ))
        })?;
        let hit = physical::first_hit(
            words,
            through_glider::Demand {
                frames: demand.frames,
                covector: demand.covector,
                modulus: demand.modulus,
                prior: demand.prior,
                physical_seam: demand.physical_seam,
            },
        )?;
        // Life commutes with the authenticated square action. Compute the
        // exact eight-tick centered sector crop, then transport its cells.
        let (unframed_crop, source_mask) = through_glider::solve(words, 8)?;
        if source_mask != hit.source_mask {
            return None;
        }
        let mut crop = [0_u64; 4];
        for y in 0_usize..16 {
            for x in 0_usize..16 {
                let tile = crate::hashlife::tile_layout::slot(2, x, y);
                let bit = crate::hashlife::tile_layout::bit(x, y);
                if unframed_crop[tile] & (1_u64 << bit) != 0 {
                    let (tx, ty) = physical.action.transform_coords(x, y, 15);
                    crop[crate::hashlife::tile_layout::slot(2, tx, ty)] |=
                        1_u64 << crate::hashlife::tile_layout::bit(tx, ty);
                }
            }
        }
        if self.engine.arena_epoch != epoch
            || self.current_root != Some(root)
            || cancelled()
            || self.engine.poll_advance_cancellation()
        {
            return None;
        }
        Some(ThroughSeamResponse {
            source_mask: hit.source_mask,
            values: hit.values,
            no_hit_masks: hit.no_hit_masks,
            first_hit: hit.first_hit,
            encoded_powers: hit.encoded_powers,
            crop,
            source_reads: 1024,
            work_bound: work,
        })
    }
}
