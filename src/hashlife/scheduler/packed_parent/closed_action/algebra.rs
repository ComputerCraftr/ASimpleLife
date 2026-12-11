//! Bounded polynomial and Hermite readout used to qualify closed actions.
//! All coefficients are in GF(2). Bit i is the coefficient of x^i.

#[derive(Clone, Copy)]
struct Modulus(u32);

impl Modulus {
    fn new(bits: u32) -> Option<Self> {
        (bits >= 2).then_some(Self(bits))
    }

    fn reduce(self, value: u64) -> u32 {
        quotient_remainder(value, self).1
    }

    fn multiply(self, left: u32, right: u32) -> u32 {
        self.reduce(polynomial_product(left, right))
    }

    fn power_x(self, mut exponent: u64) -> u32 {
        let mut base = self.reduce(2);
        let mut result = 1;
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = self.multiply(result, base);
            }
            exponent >>= 1;
            if exponent != 0 {
                base = self.multiply(base, base);
            }
        }
        result
    }

    fn inverse(self, value: u32) -> Option<u32> {
        let (mut a, mut b) = (self.0, self.reduce(u64::from(value)));
        let (mut left, mut right) = (0, 1);
        while let Some(divisor) = Modulus::new(b) {
            let (quotient, remainder) = quotient_remainder(u64::from(a), divisor);
            let quotient = u32::try_from(quotient).ok()?;
            (a, b) = (b, remainder);
            (left, right) = (right, left ^ self.multiply(quotient, right));
        }
        match b {
            0 => (a == 1).then_some(left),
            1 => Some(right),
            _ => None,
        }
    }
}

fn polynomial_product(left: u32, mut right: u32) -> u64 {
    let mut product = 0;
    while right != 0 {
        let bit = right.trailing_zeros();
        product ^= u64::from(left) << bit;
        right &= right - 1;
    }
    product
}

fn quotient_remainder(mut value: u64, modulus: Modulus) -> (u64, u32) {
    let divisor = u64::from(modulus.0);
    let mut quotient = 0;
    while value.leading_zeros() <= divisor.leading_zeros() {
        let shift = divisor.leading_zeros() - value.leading_zeros();
        value ^= divisor << shift;
        quotient ^= 1 << shift;
    }
    // The degree of the remainder is strictly below the u32 divisor degree.
    (
        quotient,
        crate::RequiredExt::or_invariant(u32::try_from(value), "GF(2) remainder"),
    )
}

struct CrtReadout {
    modulus: Modulus,
    basis: [u32; 3],
}

impl CrtReadout {
    fn new(factors: [Modulus; 3]) -> Option<Self> {
        let mut product = 1_u32;
        for factor in factors {
            product = u32::try_from(polynomial_product(product, factor.0)).ok()?;
        }
        let modulus = Modulus::new(product)?;
        let mut basis = [0; 3];
        for (weight, factor) in basis.iter_mut().zip(factors) {
            let (quotient, remainder) = quotient_remainder(u64::from(product), factor);
            if remainder != 0 {
                return None;
            }
            let quotient = u32::try_from(quotient).ok()?;
            *weight = modulus.multiply(quotient, factor.inverse(quotient)?);
        }
        Some(Self { modulus, basis })
    }

    fn combine(&self, residues: [u32; 3]) -> u32 {
        self.basis
            .into_iter()
            .zip(residues)
            .fold(0, |value, (basis, residue)| {
                value ^ self.modulus.multiply(basis, residue)
            })
    }
}

// Lucas's theorem supplies the coefficients of (1 + z)^exponent mod z^order.
// Horner substitution z = x + 1 converts the jet to the x basis.
fn repeated_unit_readout(exponent: u64, order: u32) -> u32 {
    (0..order).rev().fold(0, |jet, k| {
        (jet ^ (jet << 1)) ^ u32::from(u64::from(k) & !exponent == 0)
    })
}

// In GF(4), basis x corresponds to nimber 2 and x² = x + 1. The
// four elements use the same coefficient bits in either representation.
const NIM_PRODUCT: [[usize; 4]; 4] = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]];

fn nimber_four_readout(mut exponent: u64) -> u32 {
    let mut value = 1;
    let mut base = 2;
    while exponent != 0 {
        if exponent & 1 != 0 {
            value = NIM_PRODUCT[value][base];
        }
        exponent >>= 1;
        base = NIM_PRODUCT[base][base];
    }
    [0, 1, 2, 3][value]
}

const NILPOTENT_ORDER: u32 = 14;
const UNIT_ORDER: u32 = 2;
const FACTORS: [Modulus; 3] = [
    Modulus(1 << NILPOTENT_ORDER),
    Modulus(0b101), // (x + 1)^2
    Modulus(0b111), // x² + x + 1
];

fn hermite_power(readout: &CrtReadout, exponent: u64) -> u32 {
    let nilpotent = if exponent < u64::from(NILPOTENT_ORDER) {
        1 << exponent
    } else {
        0
    };
    readout.combine([
        nilpotent,
        repeated_unit_readout(exponent, UNIT_ORDER),
        nimber_four_readout(exponent),
    ])
}

#[test]
fn powered_block_blinker_actions_agree_with_polynomial_reduction() {
    for ticks in (0..128).chain([1 << 62, (1 << 62) + 1, u64::MAX]) {
        let phase = Modulus(0b101).power_x(ticks);
        for (word, alternate) in super::PHASES {
            let expected = if phase == 1 { word } else { alternate };
            assert!(matches!(phase, 1 | 2));
            assert_eq!(
                super::powered_tiles([word; 4], ticks, false),
                Some([expected; 4])
            );
            assert_eq!(
                super::powered_tiles([word; 4], ticks, true),
                Some([expected; 4])
            );
        }
    }
}

#[test]
fn hermite_crt_and_nimber_readout_match_exact_polynomial_power() {
    use crate::RequiredExt;

    let readout = CrtReadout::new(FACTORS).or_invariant("pairwise coprime factors");
    assert!(CrtReadout::new([FACTORS[0]; 3]).is_none());
    for ticks in (0..512).chain([1 << 62, (1 << 62) + 7, u64::MAX - 1, u64::MAX]) {
        let expected = readout.modulus.power_x(ticks);
        assert_eq!(hermite_power(&readout, ticks), expected);
        assert_eq!(nimber_four_readout(ticks), FACTORS[2].power_x(ticks));
    }
    for order in 1..16_u32 {
        let factor = (0..order).fold(1, |power, _| power ^ (power << 1));
        let modulus = Modulus::new(factor).or_invariant("repeated linear factor");
        for ticks in [0, 1, 3, 29, 65_537, u64::MAX] {
            assert_eq!(repeated_unit_readout(ticks, order), modulus.power_x(ticks));
        }
    }
}

#[test]
fn measure_closed_polynomial_readouts_when_requested() {
    use crate::RequiredExt;
    use std::{hint::black_box, time::Instant};

    if std::env::var_os("ASL_MEASURE_CLOSED_POLYNOMIAL").is_none() {
        return;
    }
    let readout = CrtReadout::new(FACTORS).or_invariant("CRT plan");
    let timings: [(&str, &dyn Fn(u64) -> u32); 4] = [
        ("ordinary-gf2", &|n| readout.modulus.power_x(n)),
        ("hermite-crt", &|n| hermite_power(&readout, n)),
        ("gf4-polynomial", &|n| FACTORS[2].power_x(n)),
        ("gf4-nimber", &nimber_four_readout),
    ];
    for pass in 0..7 {
        for offset in 0..timings.len() {
            let index = if pass % 2 == 0 {
                offset
            } else {
                timings.len() - 1 - offset
            };
            let (name, power) = timings[index];
            let start = Instant::now();
            let mut digest = 0;
            for i in 0..20_000_u64 {
                digest ^= black_box(power(black_box(i.wrapping_mul(0x9e37_79b9_7f4a_7c15))));
            }
            println!(
                "pass={pass} readout={name} nanos={} digest={digest}",
                start.elapsed().as_nanos()
            );
        }
    }
}
