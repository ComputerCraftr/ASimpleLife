//! Independent finite coefficient check for the public two-chart query.
use super::marked_parent_support::{board, expected};
use a_simple_life::hashlife::HashLifeSession;

fn binomial(n: u64, k: usize) -> u64 {
    let mut value = 1_u64;
    for i in 1..=k {
        let i = u64::try_from(i).unwrap_or(u64::MAX);
        if i > n {
            return 0;
        }
        value = value * (n + 1 - i) / i;
    }
    value
}

// Make both ends of the first child sensitive to the inlet. The usual
// sparse first chart gives the same live-count histogram on all four lanes.
fn interacting_board(
    private: [u8; 2],
    outer: [bool; 2],
    shared: bool,
) -> a_simple_life::bitgrid::BitGrid {
    let mut grid = board(private, outer, shared);
    for x in 1..14 {
        for y in 0..13 {
            if ![(6, 5), (6, 6), (7, 5), (8, 7)].contains(&(x, y)) {
                grid.set(x, y, (x * 13 + y * 19 + x * y * 7 + 1) % 31 < 8);
            }
        }
    }
    grid
}

/// Enumerate the two private 4-bit choices and the one genuinely shared bit.
/// Each exterior pair has 512 assignments. This scalar oracle evolves the
/// 29×13 parent directly; it never reads a cached chart or a polynomial jet.
fn scalar_pair_coefficients(
    make: impl Fn([u8; 2], [bool; 2], bool) -> a_simple_life::bitgrid::BitGrid,
) -> [[u64; 4]; 5] {
    let mut coefficients = [[0_u64; 4]; 5];
    for left in [false, true] {
        for right in [false, true] {
            let entry = usize::from(left) * 2 + usize::from(right);
            for shared in [false, true] {
                for a in 0_u8..16 {
                    for b in 0_u8..16 {
                        let state = make([a, b], [left, right], shared);
                        let result = expected(&state, [[1, 1]; 2], [1, 2]);
                        let live: u64 = result
                            .cells
                            .iter()
                            .flat_map(|chart| chart[2])
                            .map(u64::from)
                            .sum();
                        for (order, row) in coefficients.iter_mut().enumerate() {
                            row[entry] += binomial(live, order);
                        }
                    }
                }
            }
        }
    }
    coefficients
}

/// Independent integer DP over the scalar pair table. Matrix indices retain
/// physical left-to-right order; the middle boundary is summed exactly once.
/// Reduction is only performed after multiplication in GF(65537).
fn repeated_scalar_coefficients(pair: &[[u64; 4]; 5], pairs: usize) -> Vec<[u64; 4]> {
    const MODULUS: u64 = 65_537;
    let mut current = vec![[1, 0, 0, 1]];
    for _ in 0..pairs {
        let mut next = vec![[0_u64; 4]; current.len() + 4];
        for (degree, matrix) in current.iter().enumerate() {
            for (additional, factor) in pair.iter().enumerate() {
                for row in 0..2 {
                    for column in 0..2 {
                        for shared in 0..2 {
                            let index = 2 * row + column;
                            next[degree + additional][index] = (next[degree + additional][index]
                                + matrix[2 * row + shared] * factor[2 * shared + column])
                                % MODULUS;
                        }
                    }
                }
            }
        }
        current = next;
    }
    current
}

#[test]
fn public_pair_coefficients_match_exhaustive_scalar_parent() -> Result<(), String> {
    let source = board([0, 0], [false, false], false);
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&source)
        .map_err(|e| format!("load: {e:?}"))?;
    let mut query = session.marked_parent().ok_or("parent context")?;
    let left = query.bind((0, 0), 0, 100_000).ok_or("left bind")?;
    let right = query.bind((14, 0), 0, 100_000).ok_or("right bind")?;
    let wrong = query.bind((15, 0), 0, 100_000).ok_or("misaligned bind")?;
    let expected = scalar_pair_coefficients(board);
    for (order, exact) in expected.iter().enumerate() {
        assert!(exact.iter().all(|&value| value <= 512 * 6));
        assert_eq!(
            query.pair_tick_six_coefficient([left, right], order),
            Some(*exact),
            "degree {order}"
        );
    }
    assert_eq!(expected[0], [512; 4]);
    assert!(query.pair_tick_six_coefficient([left, right], 5).is_none());
    assert!(query.pair_tick_six_coefficient([left, wrong], 0).is_none());

    Ok(())
}

#[test]
fn public_repeated_pair_matches_asymmetric_scalar_tables() -> Result<(), String> {
    let source = interacting_board([0, 0], [false, false], false);
    let mut session = HashLifeSession::new();
    session
        .try_load_grid(&source)
        .map_err(|e| format!("load: {e:?}"))?;
    let mut query = session.marked_parent().ok_or("parent context")?;
    let left = query.bind((0, 0), 0, 100_000).ok_or("left bind")?;
    let right = query.bind((14, 0), 0, 100_000).ok_or("right bind")?;
    let expected = scalar_pair_coefficients(interacting_board);
    // These are repeated *open actions* constructed from the heterogeneous
    // source pair, not a claim that 128 physical copies exist on this board.
    // The 128/256/512 orders exercise the projected high-order branch against
    // scalar physical tick-six tables followed by independent integer DP.
    let repeated = repeated_scalar_coefficients(&expected, 128);
    assert_ne!(
        repeated[128][1], repeated[128][2],
        "swapped inlet lanes must be distinguishable"
    );
    assert_ne!(
        repeated[512], [0; 4],
        "the leading coefficient must be exercised"
    );
    for order in [128, 256, 512] {
        assert_eq!(
            query.repeated_pair_coefficient([left, right], 128, order, true),
            Some(repeated[order]),
            "projected order {order}"
        );
        assert_eq!(
            query.repeated_pair_coefficient([left, right], 128, order, false),
            Some(repeated[order]),
            "direct order {order}"
        );
    }
    Ok(())
}
