use crate::bitgrid::BitGrid;
use crate::cli::Config;
use crate::generators::{pattern_by_name, random_soup};

pub fn initial_grid(config: &Config) -> Result<BitGrid, String> {
    if config.pattern == "random" {
        if config.width == 0 || config.height == 0 {
            return Err("random source dimensions must be greater than zero".into());
        }
        let width = i64::try_from(config.width)
            .map_err(|_| "configured width exceeds the Life coordinate domain")?;
        let height = i64::try_from(config.height)
            .map_err(|_| "configured height exceeds the Life coordinate domain")?;
        return Ok(random_soup(
            width.saturating_mul(2) / 3,
            height,
            37,
            config.seed,
        ));
    }

    pattern_by_name(&config.pattern)
        .ok_or_else(|| format!("unknown Life seed {:?}", config.pattern))
}
