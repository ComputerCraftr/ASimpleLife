//! Bounded independent cell oracle, deliberately outside measured engine work.

use super::BitGrid;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

// The largest frozen tile workload is 256x256. Even its fully live state
// has at most this many cells; the neighbor map is bounded by eight times it.
pub(super) const MAX_CELLS: usize = 65_536;
const MAX_CELL_VISITS: usize = 16 * 1024 * 1024;

pub(super) fn evolve(mut grid: BitGrid, generations: u64) -> Result<BitGrid, String> {
    let mut visits = 0_usize;
    let mut counts = HashMap::<(i64, i64), u8>::new();
    for _ in 0..generations {
        let population = grid.population();
        visits = visits
            .checked_add(population)
            .ok_or("oracle work overflow")?;
        if population > MAX_CELLS || visits > MAX_CELL_VISITS {
            return Err("independent oracle resource limit".into());
        }
        counts.clear();
        // Every candidate is a neighbor of a live cell. Reserve the complete
        // frontier before insertion; neither an unbounded memo nor Life kernels
        // participate in this reference transition.
        counts
            .try_reserve(population * 8)
            .map_err(|_| "oracle allocation")?;
        for (x, y) in grid.live_cells() {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let neighbor = (
                        x.checked_add(dx).ok_or("oracle coordinate overflow")?,
                        y.checked_add(dy).ok_or("oracle coordinate overflow")?,
                    );
                    *counts.entry(neighbor).or_default() += 1;
                }
            }
        }
        let mut next = BitGrid::try_with_chunk_capacity(counts.len().min(MAX_CELLS))
            .map_err(|_| "oracle grid allocation")?;
        for (&(x, y), &neighbors) in &counts {
            if neighbors == 3 || (neighbors == 2 && grid.get(x, y)) {
                if next.population() == MAX_CELLS {
                    return Err("independent oracle population limit".into());
                }
                // At most one occupied chunk per accepted live cell, so the
                // preallocated output table cannot need implicit growth.
                next.set(x, y, true);
            }
        }
        grid = next;
    }
    if grid.population() > MAX_CELLS {
        return Err("independent oracle population limit".into());
    }
    Ok(grid)
}

pub(super) fn exact_digest(grid: &BitGrid) -> String {
    let mut cells = grid.live_cells();
    cells.sort_unstable();
    let mut digest = Sha256::new();
    for (x, y) in cells {
        digest.update(x.to_le_bytes());
        digest.update(y.to_le_bytes());
    }
    super::digest(&digest.finalize())
}

#[cfg(test)]
mod tests {
    use super::{BitGrid, evolve};

    #[test]
    fn independent_step_has_infinite_dead_exterior_and_no_wrapping() -> Result<(), String> {
        let grid = BitGrid::from_cells(&[(-1, 0), (0, 0), (1, 0)]);
        assert_eq!(
            evolve(grid.clone(), 1)?,
            BitGrid::from_cells(&[(0, -1), (0, 0), (0, 1)])
        );
        assert_eq!(evolve(grid.clone(), 2)?, grid);
        assert!(evolve(BitGrid::from_cells(&[(i64::MAX, 0)]), 1).is_err());
        Ok(())
    }
}
