//! Row-major squares of 8×8 words. The bit at the northwest corner is the LSB.
//! Callers supply chart-local coordinates after applying the physical frame.

// The input is local to a square of side × side words. Check both axes
// separately so an out-of-chart x cannot alias the following row.
pub(super) const fn slot(side: usize, x: usize, y: usize) -> usize {
    assert!(side > 0 && side <= usize::MAX / side && x / 8 < side && y / 8 < side);
    (y / 8) * side + x / 8
}

pub(super) const fn bit(x: usize, y: usize) -> usize {
    (y % 8) * 8 + x % 8
}

// The caller checks membership on the perimeter, including both corners.
// last is the largest coordinate of the square including its halo.
pub(super) const fn perimeter(last: usize, x: usize, y: usize) -> usize {
    if y == 0 {
        x
    } else if x == last {
        last + y
    } else if y == last {
        3 * last - x
    } else {
        4 * last - y
    }
}
