//! A finite closed family on four 8×8 tiles. Each tile is empty, a central
//! block, or a central blinker. The two blinker phases are a GF(2) basis on
//! which a tick swaps the coefficients. That swap has minimal polynomial
//! x² + 1. Blocks and empty tiles are fixed, so the same polynomial annihilates
//! every admitted four-tile action.

use wide::u64x4;

#[cfg(test)]
mod algebra;
#[cfg(test)]
mod tests;

// Include both orientations at all four central cells. This makes membership
// independent of which D4 frame the structural scheduler chooses.
const PHASES: [(u64, u64); 10] = {
    let mut pairs = [(0, 0); 10];
    let block = (1 << 27) | (1 << 28) | (1 << 35) | (1 << 36);
    pairs[1] = (block, block);
    let mut i = 0;
    while i < 4 {
        let center = 27 + i % 2 + (i / 2) * 8;
        let horizontal = 0b111 << (center - 1);
        let vertical = (1 | (1 << 8) | (1 << 16)) << (center - 8);
        pairs[2 + 2 * i] = (horizontal, vertical);
        pairs[3 + 2 * i] = (vertical, horizontal);
        i += 1;
    }
    pairs
};

fn advance_scalar(tiles: [u64; 4], odd: bool) -> Option<[u64; 4]> {
    let mut powered = tiles;
    for tile in &mut powered {
        let &(_, alternate) = PHASES.iter().find(|(current, _)| current == tile)?;
        if odd {
            *tile = alternate;
        }
    }
    Some(powered)
}

fn advance_packed(tiles: [u64; 4], odd: bool) -> Option<[u64; 4]> {
    let lanes = u64x4::from_array(tiles);
    let mut admitted = u64x4::ZERO;
    let mut alternate = u64x4::ZERO;
    for (current, next) in PHASES {
        let matches = lanes.simd_eq(u64x4::splat(current));
        admitted |= matches;
        if odd {
            alternate |= matches & u64x4::splat(next);
        }
    }
    admitted
        .all()
        .then(|| if odd { alternate.to_array() } else { tiles })
}

/// Reduce x to the requested power modulo x² + 1, then apply the resulting
/// identity or exchange directly. Membership and powering require no replay.
fn powered_tiles(tiles: [u64; 4], ticks: u64, scalar: bool) -> Option<[u64; 4]> {
    let odd = ticks & 1 != 0;
    if scalar {
        advance_scalar(tiles, odd)
    } else {
        advance_packed(tiles, odd)
    }
}

/// The largest admissible time cone reaches the edge of the input. Longer
/// horizons would require a separate exterior contract even for this family.
pub(super) fn centered_crop(tiles: [u64; 4], ticks: u64, scalar: bool) -> Option<u64> {
    if !(1..=4).contains(&ticks) {
        return None;
    }
    let powered = powered_tiles(tiles, ticks, scalar)?;
    let mut crop = 0;
    for y in 0..8 {
        let quadrant = (y / 4) * 2;
        let row_shift = ((y + 4) % 8) * 8;
        let left = (powered[quadrant] >> (row_shift + 4)) & 15;
        let right = (powered[quadrant + 1] >> row_shift) & 15;
        crop |= (left | (right << 4)) << (y * 8);
    }
    Some(crop)
}
