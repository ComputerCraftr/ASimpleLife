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
