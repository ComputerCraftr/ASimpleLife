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

/// Enumerate the two private 4-bit choices and the one genuinely shared bit.
/// Each exterior pair has 512 assignments. This scalar oracle evolves the
/// 29×13 parent directly; it never reads a cached chart or a polynomial jet.
fn scalar_pair_coefficients() -> [[u64; 4]; 5] {
    let mut coefficients = [[0_u64; 4]; 5];
    for left in [false, true] {
        for right in [false, true] {
            let entry = usize::from(left) * 2 + usize::from(right);
            for shared in [false, true] {
                for a in 0_u8..16 {
                    for b in 0_u8..16 {
                        let state = board([a, b], [left, right], shared);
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
    let expected = scalar_pair_coefficients();
    for (order, exact) in expected.iter().enumerate() {
        assert!(
            exact
                .iter()
                .all(|&value| value <= 512 * 6)
        );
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
