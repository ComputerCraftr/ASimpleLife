//! Bounded 8-by-8 Morton address, northwest first.

/// Interleave the low three coordinate bits as `y2 x2 y1 x1 y0 x0`.
pub(super) const fn morton3(x: usize, y: usize) -> usize {
    (((y >> 2) & 1) * 2 + ((x >> 2) & 1)) * 16
        + (((y >> 1) & 1) * 2 + ((x >> 1) & 1)) * 4
        + (y & 1) * 2
        + (x & 1)
}

#[cfg(test)]
mod tests {
    use super::morton3;

    #[test]
    fn morton3_matches_independent_digit_oracle() {
        for y in 0..8 {
            for x in 0..8 {
                let mut expected = 0;
                for bit in (0..3).rev() {
                    expected = 4 * expected + 2 * ((y >> bit) & 1) + ((x >> bit) & 1);
                }
                assert_eq!(morton3(x, y), expected);
            }
        }
    }
}
