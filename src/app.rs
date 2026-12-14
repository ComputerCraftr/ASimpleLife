use crate::bitgrid::BitGrid;
use crate::cli::Config;
use crate::generators::{pattern_by_name, random_cells};

pub fn initial_grid(config: &Config) -> Result<BitGrid, String> {
    if config.pattern == "random" {
        if config.width == 0 || config.height == 0 {
            return Err("random source dimensions must be greater than zero".into());
        }
        // Reserve the worst-case chunk footprint before drawing any cells.
        // Every chunk covers at most 64 RNG draws, including sparse edges.
        let width = config.width - config.width.div_ceil(3);
        if width == 0 {
            return Ok(BitGrid::empty());
        }
        let side = usize::try_from(crate::bitgrid::CHUNK_SIZE).map_err(|_| "invalid chunk size")?;
        let chunks = width
            .div_ceil(side)
            .checked_mul(config.height.div_ceil(side))
            .filter(|count| *count <= crate::legacy_life::MAX_CHUNKS)
            .ok_or("random source exceeds the chunk limit; reduce --width or --height")?;
        let width = i64::try_from(width).map_err(|_| "random source width overflow")?;
        let height = i64::try_from(config.height).map_err(|_| "random source height overflow")?;
        let mut grid = BitGrid::try_with_chunk_capacity(chunks)
            .map_err(|_| "cannot allocate the random source grid")?;
        for (x, y) in random_cells(width, height, 37, config.seed) {
            grid.try_add_live_cell(x, y, chunks)?;
        }
        return Ok(grid);
    }

    pattern_by_name(&config.pattern)
        .ok_or_else(|| format!("unknown Life seed {:?}", config.pattern))
}
