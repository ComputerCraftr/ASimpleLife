//! Bounded two-wire Cauchy packets for a four-port joint discrepancy.
//!
//! This primitive assumes the caller has authenticated the four independent
//! unary port factors and every remaining fixed receiver. It is not a general
//! Life miter encoder or a certificate of that assumption.

const Q: usize = 12;
const MODULUS: i128 = 1 << 39;
const RECOVERY_SCALE: i128 = 1 << 34;
type Jet = [i128; Q];

pub(in crate::hashlife) mod correlated;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::hashlife) struct Ports {
    pub left: [[bool; 2]; 4],
    pub right: [[bool; 2]; 4],
    pub fixed_disagreement: bool,
}

fn add(a: i128, b: i128) -> i128 {
    (a + b).rem_euclid(MODULUS)
}
fn mul(a: i128, b: i128) -> i128 {
    (a * b).rem_euclid(MODULUS)
}
struct Budget<'a, F> {
    left: usize,
    used: usize,
    cancel: &'a mut F,
}
impl<F: FnMut() -> bool> Budget<'_, F> {
    fn charge(&mut self) -> Option<()> {
        if self.left == 0 || (self.cancel)() {
            return None;
        }
        self.left -= 1;
        self.used = self.used.checked_add(1)?;
        Some(())
    }
}
fn product<F: FnMut() -> bool>(a: &Jet, b: &Jet, budget: &mut Budget<'_, F>) -> Option<Jet> {
    let mut c = [0; Q];
    for i in 0..Q {
        for j in 0..Q - i {
            budget.charge()?;
            if a[i].trailing_zeros() + b[j].trailing_zeros() < 39 {
                c[i + j] = add(c[i + j], mul(a[i], b[j]));
            }
        }
    }
    Some(c)
}
fn wire<F: FnMut() -> bool>(
    t: i128,
    x: usize,
    y: usize,
    budget: &mut Budget<'_, F>,
) -> Option<Jet> {
    // C(T) = (T+2)(T+1)T(T-1), C'(0) = -2.
    let difference = y as i128 - x as i128;
    let mut p = [0_i128; Q];
    p[0] = 1;
    for q in [-2_i128, -1, 0, 1] {
        if q == difference {
            continue;
        }
        let mut next = [0; Q];
        for i in 0..Q {
            budget.charge()?;
            next[i] += p[i] * (t - q);
            if i + 1 < Q {
                next[i + 1] += 4 * p[i];
            }
        }
        p = next;
    }
    for value in &mut p {
        budget.charge()?;
        if *value % 2 != 0 {
            return None;
        }
        *value = (-*value / 2).rem_euclid(MODULUS);
    }
    Some(p)
}
// Coefficients of squarefree x0,x1 monomials, ordered by bit mask.
type Factor = [Jet; 4];
fn is_zero<F: FnMut() -> bool>(jet: &Jet, budget: &mut Budget<'_, F>) -> Option<bool> {
    for value in jet {
        budget.charge()?;
        if *value != 0 {
            return Some(false);
        }
    }
    Some(true)
}
fn combine<F: FnMut() -> bool>(
    a: &Factor,
    b: &Factor,
    budget: &mut Budget<'_, F>,
) -> Option<Factor> {
    let mut out = [[0; Q]; 4];
    for i in 0..4 {
        for j in 0..4 {
            budget.charge()?;
            if is_zero(&a[i], budget)? || is_zero(&b[j], budget)? {
                continue;
            }
            let term = product(&a[i], &b[j], budget)?;
            for (dst, value) in out[i | j].iter_mut().zip(term) {
                budget.charge()?;
                *dst = add(*dst, value);
            }
        }
    }
    Some(out)
}
fn row_factor<F: FnMut() -> bool>(
    ports: &Ports,
    packet: usize,
    row: usize,
    t: i128,
    budget: &mut Budget<'_, F>,
) -> Option<Factor> {
    let left = ports.left[packet * 2 + row];
    let right = ports.right[packet * 2 + row];
    let e00 = i128::from(left[0] == right[0]);
    let e01 = i128::from(left[0] == right[1]);
    let e10 = i128::from(left[1] == right[0]);
    let e11 = i128::from(left[1] == right[1]);
    let mut base = [[0; Q]; 4];
    base[0][0] = e00;
    base[1 << row][0] = add(e01, -e00);
    let mut delta = [[0; Q]; 4];
    delta[0][0] = add(e10, -e00);
    delta[1 << row][0] = add(add(e11, -e01), -delta[0][0]);
    let mut linear = [[0; Q]; 4];
    for col in 0..2 {
        linear[1 << col] = wire(t, row, col, budget)?;
    }
    let term = combine(&delta, &linear, budget)?;
    for i in 0..4 {
        for j in 0..Q {
            budget.charge()?;
            base[i][j] = add(base[i][j], term[i][j]);
        }
    }
    Some(base)
}
// Evaluate the bounded binary grouping tree bottom-up without a call stack.
fn group<F: FnMut() -> bool>(rows: &[Factor], budget: &mut Budget<'_, F>) -> Option<Factor> {
    budget.charge()?;
    match rows {
        [] => {
            let mut identity = [[0; Q]; 4];
            identity[0][0] = 1;
            Some(identity)
        }
        [one] => Some(*one),
        [left, right] => combine(left, right, budget),
        _ => None,
    }
}
fn packet<F: FnMut() -> bool>(
    ports: &Ports,
    packet: usize,
    t: i128,
    budget: &mut Budget<'_, F>,
) -> Option<Jet> {
    let rows = [
        row_factor(ports, packet, 0, t, budget)?,
        row_factor(ports, packet, 1, t, budget)?,
    ];
    let factor = group(&rows, budget)?;
    let mut total = [0; Q];
    for (mask, jet) in factor.iter().enumerate() {
        // Sum the squarefree monomial over the two Boolean wires.
        let multiplicity = 1_i128 << (2 - mask.count_ones());
        for (dst, value) in total.iter_mut().zip(jet) {
            budget.charge()?;
            *dst = add(*dst, mul(*value, multiplicity));
        }
    }
    Some(total)
}
fn jets<F: FnMut() -> bool>(ports: &Ports, t: i128, budget: &mut Budget<'_, F>) -> Option<Jet> {
    budget.charge()?;
    if ports.fixed_disagreement {
        let mut out = [0; Q];
        out[0] = 16;
        return Some(out);
    }
    let left = packet(ports, 0, t, budget)?;
    let right = packet(ports, 1, t, budget)?;
    let same = product(&left, &right, budget)?;
    let mut out = [0; Q];
    for i in 0..Q {
        budget.charge()?;
        out[i] = (-same[i]).rem_euclid(MODULUS);
    }
    out[0] = add(out[0], 16);
    Some(out)
}
fn weight<F: FnMut() -> bool>(j: usize, budget: &mut Budget<'_, F>) -> Option<i128> {
    let mut binomial = 1_i128;
    let mut sum = 0;
    for k in 0..=(11 - j) {
        budget.charge()?;
        if k > 0 {
            binomial = binomial * (11 + k) as i128 / k as i128;
        }
        sum += binomial * (1_i128 << k) * (1_i128 << (2 * (11 - j - k)));
    }
    Some(sum)
}
#[derive(Clone, Copy)]
pub(in crate::hashlife) struct Certificate {
    ports: Ports,
    pub count: u8,
    pub work: usize,
}

/// Bounded contraction. Source-factor authentication is the caller's contract.
pub(in crate::hashlife) fn analyze<F: FnMut() -> bool>(
    ports: &Ports,
    precision: u8,
    work: usize,
    mut cancel: F,
) -> Option<Certificate> {
    if precision != 39 {
        return None;
    }
    let mut budget = Budget {
        left: work,
        used: 0,
        cancel: &mut cancel,
    };
    let minus = jets(ports, -1, &mut budget)?;
    let plus = jets(ports, 1, &mut budget)?;
    let mut total = 0;
    for j in 0..Q {
        budget.charge()?;
        let term = if j % 2 == 0 {
            add(minus[j], plus[j])
        } else {
            add(minus[j], -plus[j])
        };
        total = add(total, mul(weight(j, &mut budget)?, term));
    }
    if total % RECOVERY_SCALE != 0 {
        return None;
    }
    let count = u8::try_from(total / RECOVERY_SCALE).ok()?;
    if count > 16 {
        return None;
    }
    Some(Certificate {
        ports: *ports,
        count,
        work: budget.used,
    })
}
#[derive(Debug, PartialEq, Eq)]
pub(in crate::hashlife) struct VerificationReport {
    pub valid: bool,
    pub work: usize,
}
/// Independent exact product check, over the same immutable port factors.
pub(in crate::hashlife) fn verify<F: FnMut() -> bool>(
    ports: &Ports,
    cert: &Certificate,
    work: usize,
    mut cancel: F,
) -> Option<VerificationReport> {
    let mut budget = Budget {
        left: work,
        used: 0,
        cancel: &mut cancel,
    };
    budget.charge()?;
    if cert.ports != *ports {
        return Some(VerificationReport {
            valid: false,
            work: budget.used,
        });
    }
    let mut equal = 1_u8;
    for i in 0..4 {
        budget.charge()?;
        let choices = u8::from(ports.left[i][0] == ports.right[i][0])
            + u8::from(ports.left[i][1] == ports.right[i][1]);
        equal = equal.checked_mul(choices)?;
    }
    let exact = if ports.fixed_disagreement {
        16
    } else {
        16 - equal
    };
    Some(VerificationReport {
        valid: cert.count == exact,
        work: budget.used,
    })
}
#[cfg(test)]
fn count<F: FnMut() -> bool>(ports: &Ports, precision: u8, work: usize, cancel: F) -> Option<u8> {
    let cert = analyze(ports, precision, work, cancel)?;
    verify(ports, &cert, 5, || false)?
        .valid
        .then_some(cert.count)
}

#[cfg(test)]
mod tests {
    use super::{Ports, VerificationReport, analyze, count, verify};

    #[test]
    fn joint_packets_match_literal_assignments_and_reject_bad_precision() {
        let mut seed = 17_u32;
        for case in 0..512 {
            let mut ports = Ports {
                left: [[false; 2]; 4],
                right: [[false; 2]; 4],
                fixed_disagreement: case % 19 == 0,
            };
            for side in [&mut ports.left, &mut ports.right] {
                for port in side {
                    for bit in port {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        *bit = seed >> 31 != 0;
                    }
                }
            }
            let literal = (0..16)
                .filter(|&assignment| {
                    ports.fixed_disagreement
                        || (0..4).any(|i| {
                            ports.left[i][(assignment >> i) & 1]
                                != ports.right[i][(assignment >> i) & 1]
                        })
                })
                .count();
            assert_eq!(
                count(&ports, 39, 100_000, || false).map(usize::from),
                Some(literal),
                "case {case}"
            );
            assert_eq!(count(&ports, 5, 100_000, || false), None);
            assert_eq!(count(&ports, 39, 0, || false), None);
            assert_eq!(count(&ports, 39, 100_000, || true), None);
        }
    }
    #[test]
    fn equal_marginals_do_not_authenticate_a_shared_port() {
        let mut ports = Ports {
            left: [[false, false]; 4],
            right: [[false, false]; 4],
            fixed_disagreement: false,
        };
        ports.left[0] = [false, true];
        ports.right[0] = [true, false];
        assert_eq!(count(&ports, 39, 100_000, || false), Some(16));
        ports.right[0] = [false, false];
        assert_eq!(count(&ports, 39, 100_000, || false), Some(8));
        ports.right[0] = [false, true];
        assert_eq!(count(&ports, 39, 100_000, || false), Some(0));
        assert_eq!(count(&ports, 5, 100_000, || false), None);
    }
    #[test]
    fn independent_certificate_checks_scope_budget_and_cancellation() -> Result<(), String> {
        let ports = Ports {
            left: [[false, true]; 4],
            right: [[false, true]; 4],
            fixed_disagreement: false,
        };
        let cert = analyze(&ports, 39, 100_000, || false).ok_or("bounded packet refused")?;
        assert!(cert.work > 0);
        assert_eq!(
            verify(&ports, &cert, 5, || false),
            Some(VerificationReport {
                valid: true,
                work: 5
            })
        );
        assert_eq!(verify(&ports, &cert, 4, || false), None);
        let mut bad_count = cert;
        bad_count.count = 16;
        assert_eq!(
            verify(&ports, &bad_count, 5, || false),
            Some(VerificationReport {
                valid: false,
                work: 5
            })
        );
        let mut wrong_source = ports;
        wrong_source.left[0][0] = true;
        assert_eq!(
            verify(&wrong_source, &cert, 5, || false),
            Some(VerificationReport {
                valid: false,
                work: 1
            })
        );
        assert!(analyze(&ports, 39, cert.work - 1, || false).is_none());
        let mut ticks = 0;
        assert!(
            analyze(&ports, 39, 100_000, || {
                ticks += 1;
                ticks == 20
            })
            .is_none()
        );
        Ok(())
    }
}
