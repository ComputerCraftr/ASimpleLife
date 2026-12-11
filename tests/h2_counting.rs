//! Bounded offline check of one shared integer wire; this is not a solver.

fn mask(bits: u32) -> u128 {
    (1_u128 << bits) - 1
}

// Coefficients of Q_s(1 + 2z), retaining p + v + j bits at degree j.
fn wire_jet(l: usize, s: isize, p: u32, v: u32) -> Vec<u128> {
    let mut jet = vec![1_u128];
    let l = isize::try_from(l).expect("small fixture");
    for r in -l..l {
        if r == s {
            continue;
        }
        let mut next = vec![0; jet.len() + 1];
        for (j, &coefficient) in jet.iter().enumerate() {
            let width = p + v + u32::try_from(j).expect("small degree");
            let modulus = 1_i128 << width;
            let constant = u128::try_from(
                (1_i128 - i128::try_from(r).expect("small root")).rem_euclid(modulus),
            )
            .expect("nonnegative residue");
            next[j] = (next[j] + coefficient * constant) & mask(width);
            next[j + 1] = (next[j + 1] + 2 * coefficient) & mask(width + 1);
        }
        jet = next;
    }
    jet
}

fn derivative(l: usize) -> i128 {
    let l = isize::try_from(l).expect("small fixture");
    (-l..l)
        .filter(|&r| r != 0)
        .map(|r| -(i128::try_from(r).expect("small root")))
        .product()
}

// A direct packed factor representation: bit x records a Boolean weight.
fn direct(left: &[u64], right: &[u64]) -> u64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn recover(left: &[u64], right: &[u64], p: u32) -> Option<u64> {
    let l = left.len();
    assert_eq!(l, right.len());
    assert!((2..=4).contains(&l));
    let bound: u128 = u128::from(left.iter().sum::<u64>()) * u128::from(right.iter().sum::<u64>());
    if p == 0 || p > 32 || (1_u128 << p) <= bound {
        return None;
    }
    let d = derivative(l);
    let v = d.unsigned_abs().trailing_zeros();
    let degree = 2 * l - 1;
    let jets: Vec<_> = (-(isize::try_from(l).expect("small width") - 1)
        ..=(isize::try_from(l).expect("small width") - 1))
        .map(|s| wire_jet(l, s, p, v))
        .collect();
    let mut sum = vec![0_u128; degree + 1];
    for (x, &a) in left.iter().enumerate() {
        for (y, &b) in right.iter().enumerate() {
            let s =
                isize::try_from(y).expect("small index") - isize::try_from(x).expect("small index");
            let jet = &jets[usize::try_from(s + isize::try_from(l).expect("small width") - 1)
                .expect("jet index")];
            for (j, &coefficient) in jet.iter().enumerate() {
                let width = p + v + u32::try_from(j).expect("small degree");
                sum[j] = (sum[j] + u128::from(a) * u128::from(b) * coefficient) & mask(width);
            }
        }
    }
    // Each coefficient has its known 2^j factor. Evaluate at T-1 = -1.
    let modulus_mask = mask(p + v);
    let mut value = 0_u128;
    for (j, coefficient) in sum.into_iter().enumerate() {
        assert_eq!(
            coefficient & mask(u32::try_from(j).expect("small degree")),
            0
        );
        let term = coefficient >> j;
        value = if j % 2 == 0 {
            value.wrapping_add(term) & modulus_mask
        } else {
            value.wrapping_sub(term) & modulus_mask
        };
    }
    assert_eq!(value & mask(v), 0);
    let odd = u128::try_from((d >> v).rem_euclid(1_i128 << p)).expect("nonnegative odd residue");
    let mut inverse = 1_u128;
    for _ in 0..7 {
        inverse = inverse.wrapping_mul(2_u128.wrapping_sub(odd.wrapping_mul(inverse)));
    }
    Some(u64::try_from(((value >> v) * (inverse & mask(p))) & mask(p)).expect("p <= 32"))
}

fn bits(value: usize, l: usize) -> Vec<u64> {
    (0..l)
        .map(|x| u64::try_from((value >> x) & 1).expect("bit"))
        .collect()
}

#[test]
fn exhaustive_boolean_factors_match_for_each_small_wire() {
    for l in 2..=4 {
        for a in 0..1 << l {
            for b in 0..1 << l {
                let left = bits(a, l);
                let right = bits(b, l);
                let packed = u64::from((a & b).count_ones());
                assert_eq!(direct(&left, &right), packed);
                assert_eq!(
                    recover(&left, &right, 5),
                    Some(packed),
                    "L={l}, a={a}, b={b}"
                );
            }
        }
    }
}

#[test]
fn weighted_factors_and_zero_residue_alias_are_checked() {
    for l in 2..=4 {
        let left: Vec<_> = (0..l)
            .map(|x| u64::try_from(x + 1).expect("small"))
            .collect();
        let right: Vec<_> = (0..l)
            .map(|x| u64::try_from(2 * x + 1).expect("small"))
            .collect();
        assert_eq!(recover(&left, &right, 8), Some(direct(&left, &right)));
    }
    // The nonzero count 4 aliases zero modulo 4: insufficient precision is rejected.
    assert_eq!(direct(&[4, 0], &[1, 0]), 4);
    assert_eq!(recover(&[4, 0], &[1, 0], 2), None);
    assert_eq!(recover(&[4, 0], &[1, 0], 3), Some(4));
}
