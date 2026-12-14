//! Bounded joint factor over two shared bits and two receiver outputs.
//!
//! The four entries are the local receiver factor, not a table over all four
//! exterior bits. Caller-authenticated incidence and fixed outputs are required.
use super::{
    Budget, Factor, Jet, MODULUS, Ports, Q, RECOVERY_SCALE, add, combine, mul, packet, product,
    weight, wire,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::hashlife) struct CorrelatedPorts {
    /// Ordered receiver-output pair, indexed by bit0 + 2*bit1.
    pub left: [[bool; 2]; 4],
    pub right: [[bool; 2]; 4],
    /// Remaining independent shared bits each affect one disjoint receiver.
    pub unary_left: [[bool; 2]; 2],
    pub unary_right: [[bool; 2]; 2],
    pub fixed_disagreement: bool,
}

fn constant(value: i128) -> Factor {
    let mut out = [[0; Q]; 4];
    out[0][0] = value.rem_euclid(MODULUS);
    out
}
fn add_factor<F: FnMut() -> bool>(
    a: &mut Factor,
    b: &Factor,
    scale: i128,
    budget: &mut Budget<'_, F>,
) -> Option<()> {
    for i in 0..4 {
        for j in 0..Q {
            budget.charge()?;
            a[i][j] = add(a[i][j], mul(b[i][j], scale));
        }
    }
    Some(())
}
fn coefficients(table: [bool; 4]) -> [i128; 4] {
    let v = table.map(|x| i128::from(u8::from(x)));
    [v[0], v[1] - v[0], v[2] - v[0], v[3] - v[1] - v[2] + v[0]]
}
// Multilinear extension of one local two-input Boolean factor. The two
// variables may be replaced by Cauchy wire polynomials or left as X wires.
fn factor<F: FnMut() -> bool>(
    table: [bool; 4],
    vars: &[Factor; 2],
    budget: &mut Budget<'_, F>,
) -> Option<Factor> {
    budget.charge()?;
    let c = coefficients(table);
    let mut out = constant(c[0]);
    add_factor(&mut out, &vars[0], c[1], budget)?;
    add_factor(&mut out, &vars[1], c[2], budget)?;
    if c[3] != 0 {
        let cross = combine(&vars[0], &vars[1], budget)?;
        add_factor(&mut out, &cross, c[3], budget)?;
    }
    Some(out)
}
fn correlated_packet<F: FnMut() -> bool>(
    ports: &CorrelatedPorts,
    t: i128,
    budget: &mut Budget<'_, F>,
) -> Option<Jet> {
    let mut x = [[[0; Q]; 4]; 2];
    x[0][1][0] = 1;
    x[1][2][0] = 1;
    let mut y = [[[0; Q]; 4]; 2];
    for (row, row_factor) in y.iter_mut().enumerate() {
        for col in 0..2 {
            row_factor[1 << col] = wire(t, row, col, budget)?;
        }
    }
    // Preserve the joint two-output label. Sum indicator products for the
    // four possible labels, rather than multiplying receiver marginals.
    let mut equal = constant(0);
    for label in 0..4 {
        budget.charge()?;
        let observed = [label & 1 != 0, label & 2 != 0];
        let left_indicator = ports.left.map(|out| out == observed);
        let right_indicator = ports.right.map(|out| out == observed);
        let left = factor(left_indicator, &y, budget)?;
        let right = factor(right_indicator, &x, budget)?;
        let term = combine(&left, &right, budget)?;
        add_factor(&mut equal, &term, 1, budget)?;
    }
    let mut out = [0; Q];
    for (mask, jet) in equal.iter().enumerate() {
        let multiplicity = 1_i128 << (2 - mask.count_ones());
        for (dst, v) in out.iter_mut().zip(jet) {
            budget.charge()?;
            *dst = add(*dst, mul(*v, multiplicity));
        }
    }
    Some(out)
}
fn jets<F: FnMut() -> bool>(
    ports: &CorrelatedPorts,
    t: i128,
    budget: &mut Budget<'_, F>,
) -> Option<Jet> {
    budget.charge()?;
    if ports.fixed_disagreement {
        let mut out = [0; Q];
        out[0] = 16;
        return Some(out);
    }
    let mut unary = Ports {
        left: [[false; 2]; 4],
        right: [[false; 2]; 4],
        fixed_disagreement: false,
    };
    unary.left[2..].copy_from_slice(&ports.unary_left);
    unary.right[2..].copy_from_slice(&ports.unary_right);
    let a = correlated_packet(ports, t, budget)?;
    let b = packet(&unary, 1, t, budget)?;
    let same = product(&a, &b, budget)?;
    let mut out = [0; Q];
    for i in 0..Q {
        budget.charge()?;
        out[i] = (-same[i]).rem_euclid(MODULUS);
    }
    out[0] = add(out[0], 16);
    Some(out)
}
#[derive(Clone, Copy)]
pub(in crate::hashlife) struct Certificate {
    ports: CorrelatedPorts,
    pub count: u8,
    pub work: usize,
}
#[derive(Debug, PartialEq, Eq)]
pub(in crate::hashlife) struct Report {
    pub valid: bool,
    pub work: usize,
}
pub(in crate::hashlife) fn analyze<F: FnMut() -> bool>(
    ports: &CorrelatedPorts,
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
    let mut sum = 0;
    for j in 0..Q {
        budget.charge()?;
        let term = if j % 2 == 0 {
            add(minus[j], plus[j])
        } else {
            add(minus[j], -plus[j])
        };
        sum = add(sum, mul(weight(j, &mut budget)?, term));
    }
    if sum % RECOVERY_SCALE != 0 {
        return None;
    }
    let count = u8::try_from(sum / RECOVERY_SCALE).ok()?;
    if count > 16 {
        return None;
    }
    Some(Certificate {
        ports: *ports,
        count,
        work: budget.used,
    })
}
/// Independent exact zero/count verifier for this incidence contract.
pub(in crate::hashlife) fn verify<F: FnMut() -> bool>(
    ports: &CorrelatedPorts,
    cert: &Certificate,
    work: usize,
    mut cancel: F,
) -> Option<Report> {
    let mut budget = Budget {
        left: work,
        used: 0,
        cancel: &mut cancel,
    };
    budget.charge()?;
    if *ports != cert.ports {
        return Some(Report {
            valid: false,
            work: budget.used,
        });
    }
    let mut equal = 0_u8;
    for i in 0..4 {
        budget.charge()?;
        equal += u8::from(ports.left[i] == ports.right[i]);
    }
    for i in 0..2 {
        budget.charge()?;
        let choices = u8::from(ports.unary_left[i][0] == ports.unary_right[i][0])
            + u8::from(ports.unary_left[i][1] == ports.unary_right[i][1]);
        equal = equal.checked_mul(choices)?;
    }
    let exact = if ports.fixed_disagreement {
        16
    } else {
        16 - equal
    };
    Some(Report {
        valid: exact == cert.count,
        work: budget.used,
    })
}

#[cfg(test)]
mod tests {
    use super::{CorrelatedPorts, analyze, verify};

    fn literal(p: &CorrelatedPorts) -> usize {
        (0..16)
            .filter(|&x| {
                p.fixed_disagreement
                    || p.left[x & 3] != p.right[x & 3]
                    || (0..2).any(|j| {
                        p.unary_left[j][(x >> (j + 2)) & 1] != p.unary_right[j][(x >> (j + 2)) & 1]
                    })
            })
            .count()
    }
    #[test]
    fn correlated_joint_factor_matches_literal_with_fail_closed_controls() -> Result<(), String> {
        let mut seed = 937_u32;
        for case in 0..512 {
            let mut p = CorrelatedPorts {
                left: [[false; 2]; 4],
                right: [[false; 2]; 4],
                unary_left: [[false; 2]; 2],
                unary_right: [[false; 2]; 2],
                fixed_disagreement: case % 29 == 0,
            };
            for table in [
                &mut p.left[..],
                &mut p.right[..],
                &mut p.unary_left[..],
                &mut p.unary_right[..],
            ] {
                for row in table {
                    for bit in row {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        *bit = seed >> 31 != 0;
                    }
                }
            }
            let cert = analyze(&p, 39, 1_000_000, || false).ok_or("contraction refused")?;
            assert_eq!(usize::from(cert.count), literal(&p), "case {case}");
            assert!(cert.work > 0);
            assert_eq!(verify(&p, &cert, 7, || false).map(|r| r.valid), Some(true));
            assert!(verify(&p, &cert, 6, || false).is_none());
            assert!(analyze(&p, 5, 1_000_000, || false).is_none());
            assert!(analyze(&p, 39, cert.work - 1, || false).is_none());
            assert!(analyze(&p, 39, 1_000_000, || true).is_none());
            let mut changed = p;
            changed.left[0][0] = !changed.left[0][0];
            assert_eq!(
                verify(&changed, &cert, 7, || false).map(|r| r.valid),
                Some(false)
            );
        }
        Ok(())
    }
    #[test]
    fn equal_output_marginals_do_not_imply_joint_equality() -> Result<(), String> {
        let p = CorrelatedPorts {
            left: [[false, false], [false, true], [true, false], [true, true]],
            right: [[false, false], [true, false], [false, true], [true, true]],
            unary_left: [[false; 2]; 2],
            unary_right: [[false; 2]; 2],
            fixed_disagreement: false,
        };
        let cert = analyze(&p, 39, 1_000_000, || false).ok_or("contraction refused")?;
        assert_eq!(cert.count, 8);
        assert_eq!(verify(&p, &cert, 7, || false).map(|r| r.valid), Some(true));
        Ok(())
    }
}
