//! Bounded 8-by-8 Morton address, northwest first.

/// Interleave an admitted 8-by-8 coordinate as `y2 x2 y1 x1 y0 x0`.
pub(super) const fn morton3(x: usize, y: usize) -> Option<usize> {
    if x >= 8 || y >= 8 {
        return None;
    }
    Some(
        (((y >> 2) & 1) * 2 + ((x >> 2) & 1)) * 16
            + (((y >> 1) & 1) * 2 + ((x >> 1) & 1)) * 4
            + (y & 1) * 2
            + (x & 1),
    )
}

/// Select a periodic source word and its checked Morton address.
#[cfg(any(
    test,
    all(feature = "authoritative-d4", not(feature = "pressure-short-prefix"))
))]
pub(super) const fn periodic_slot(level: u32, x: usize, y: usize) -> Option<(usize, usize)> {
    let x = x % 16;
    let mut y = y % 16;
    if level == 4 {
        y %= 8;
    } else if y >= 8 {
        y = 15 - y;
    }
    let Some(offset) = morton3(x & 7, y) else {
        return None;
    };
    Some((x >> 3, offset))
}

#[cfg(test)]
mod tests {
    use super::{morton3, periodic_slot};

    #[test]
    fn morton3_matches_independent_digit_oracle() {
        for y in 0..8 {
            for x in 0..8 {
                let mut expected = 0;
                for bit in (0..3).rev() {
                    expected = 4 * expected + 2 * ((y >> bit) & 1) + ((x >> bit) & 1);
                }
                assert_eq!(morton3(x, y), Some(expected));
            }
        }
    }

    #[test]
    fn bounds_and_periodic_address_match_independent_reference() {
        assert_eq!(morton3(8, 0), None);
        assert_eq!(morton3(0, 8), None);
        for level in [4, 5] {
            for y in 0..64 {
                for x in 0..64 {
                    let xx = x % 16;
                    let yy = y % 16;
                    let yy = if level == 4 { yy % 8 } else { yy.min(15 - yy) };
                    let mut address = 0;
                    for bit in (0..3).rev() {
                        address = 4 * address + 2 * ((yy >> bit) & 1) + ((xx >> bit) & 1);
                    }
                    assert_eq!(periodic_slot(level, x, y), Some((xx / 8, address)));
                }
            }
        }
    }
}
