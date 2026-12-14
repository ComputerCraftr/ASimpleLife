use super::{Builder, CompactMiter, Gate, Limits, Outcome, Scope, Verification, analyze, verify};

const LIMITS: Limits = Limits {
    work: 4_000_000,
    certificate_nodes: 4096,
};
const MARKED: Scope = Scope::Marked {
    horizon: 1,
    outputs: 1,
};

fn push(gates: &mut Vec<Gate>, gate: Gate) -> u16 {
    let id = u16::try_from(gates.len()).unwrap_or(u16::MAX);
    gates.push(gate);
    id
}
fn not(gates: &mut Vec<Gate>, a: u16) -> u16 {
    push(gates, Gate::Not(a))
}
fn and(gates: &mut Vec<Gate>, a: u16, b: u16) -> u16 {
    push(gates, Gate::And(a, b))
}
fn xor(gates: &mut Vec<Gate>, a: u16, b: u16) -> u16 {
    push(gates, Gate::Xor(a, b))
}
fn or(gates: &mut Vec<Gate>, a: u16, b: u16) -> u16 {
    let na = not(gates, a);
    let nb = not(gates, b);
    let both = and(gates, na, nb);
    not(gates, both)
}

// Two independently wired synchronous B3/S23 updates; gates are built from
// arithmetic carries, not a truth table. All inlets share input identifiers.
fn life(gates: &mut Vec<Gate>, center: u16, neighbors: &[u16; 8], zero: u16) -> u16 {
    let mut bits = [zero; 4];
    for &n in neighbors {
        let mut carry = n;
        for bit in &mut bits {
            let next = xor(gates, *bit, carry);
            carry = and(gates, *bit, carry);
            *bit = next;
        }
    }
    let not3 = not(gates, bits[3]);
    let not2 = not(gates, bits[2]);
    let high_zero = and(gates, not3, not2);
    let high_and_two = and(gates, high_zero, bits[1]);
    let not0 = not(gates, bits[0]);
    let eq2 = and(gates, high_and_two, not0);
    let eq3 = and(gates, high_and_two, bits[0]);
    let survive = and(gates, center, eq2);
    or(gates, eq3, survive)
}
fn life_miter(wrong: bool) -> (Vec<Gate>, u16) {
    let mut gates = Vec::new();
    for input in 0..10 {
        push(&mut gates, Gate::Input(input));
    }
    let zero = push(&mut gates, Gate::Const(false));
    let left = life(&mut gates, 0, &[1, 2, 3, 4, 5, 6, 7, 8], zero);
    let right = if wrong {
        life(&mut gates, 0, &[8, 7, 6, 5, 4, 3, 2, 9], zero)
    } else {
        life(&mut gates, 0, &[8, 7, 6, 5, 4, 3, 2, 1], zero)
    };
    let difference = xor(&mut gates, left, right);
    (gates, difference)
}
fn miter(nodes: &[Gate], discrepancy: u16) -> CompactMiter<'_> {
    CompactMiter {
        input_count: 10,
        nodes,
        discrepancy,
        scope: MARKED,
    }
}
fn scalar(mask: u32, neighbors: &[u8; 8]) -> bool {
    let count = neighbors
        .iter()
        .filter(|&&bit| mask & (1 << bit) != 0)
        .count();
    count == 3 || (count == 2 && mask & 1 != 0)
}
fn choose(n: u32, k: u32) -> u64 {
    if k > n {
        return 0;
    }
    let mut value = 1_u64;
    for i in 1..=k {
        value = value * u64::from(n + 1 - i) / u64::from(i);
    }
    value
}

#[test]
fn synchronous_life_miter_counts_exact_hasse_and_replays_witness() -> Result<(), String> {
    let (nodes, out) = life_miter(false);
    assert!(nodes.len() <= 256);
    let mut first_buffer = [0_u8; 4096];
    let accepted = analyze(miter(&nodes, out), 4, LIMITS, &mut first_buffer, || false);
    assert_eq!(accepted.coefficients, Some([0; 5]));
    let Outcome::Equivalent(cert) = accepted.outcome else {
        return Err("equal Life circuits refused".into());
    };
    let receipt = verify(miter(&nodes, out), &cert, LIMITS, || false);
    assert_eq!(receipt.outcome, Verification::Valid);
    assert!(receipt.work > 0 && receipt.gate_evaluations > 0);
    let (wrong, wrong_out) = life_miter(true);
    let mut second_buffer = [0_u8; 4096];
    let actual = analyze(
        miter(&wrong, wrong_out),
        4,
        LIMITS,
        &mut second_buffer,
        || false,
    );
    let mut exact = [0_u64; 5];
    for assignment in 0_u32..1024 {
        if scalar(assignment, &[1, 2, 3, 4, 5, 6, 7, 8])
            != scalar(assignment, &[8, 7, 6, 5, 4, 3, 2, 9])
        {
            for (degree, count) in exact.iter_mut().enumerate() {
                *count += choose(
                    assignment.count_ones(),
                    u32::try_from(degree).map_err(|e| e.to_string())?,
                );
            }
        }
    }
    assert!(exact[0] > 0);
    assert_eq!(actual.coefficients, Some(exact));
    let Outcome::Different { witness } = actual.outcome else {
        return Err("wrong diagonal missed".into());
    };
    assert!(witness < 1024);
    assert_ne!(
        scalar(witness, &[1, 2, 3, 4, 5, 6, 7, 8]),
        scalar(witness, &[8, 7, 6, 5, 4, 3, 2, 9])
    );
    assert_eq!(
        verify(miter(&wrong, wrong_out), &cert, LIMITS, || false).outcome,
        Verification::Rejected
    );
    Ok(())
}

#[test]
fn certificates_fail_closed_on_tampering_budget_and_scope() -> Result<(), String> {
    let nodes = [Gate::Input(0), Gate::Not(0), Gate::And(0, 1)];
    let graph = CompactMiter {
        input_count: 1,
        nodes: &nodes,
        discrepancy: 2,
        scope: MARKED,
    };
    let mut buffer = [0_u8; 32];
    let report = analyze(graph, 2, LIMITS, &mut buffer, || false);
    let Outcome::Equivalent(cert) = report.outcome else {
        return Err("zero graph refused".into());
    };
    assert_eq!(
        verify(graph, &cert, LIMITS, || false).outcome,
        Verification::Valid
    );
    let truncated = super::ZeroCertificate {
        tokens: &cert.tokens[..cert.tokens.len() - 1],
        ..cert.clone()
    };
    assert_eq!(
        verify(graph, &truncated, LIMITS, || false).outcome,
        Verification::Rejected
    );
    let mut extra = [0_u8; 32];
    extra[..cert.tokens.len()].copy_from_slice(cert.tokens);
    let trailing = super::ZeroCertificate {
        tokens: &extra[..cert.tokens.len() + 1],
        ..cert.clone()
    };
    assert_eq!(
        verify(graph, &trailing, LIMITS, || false).outcome,
        Verification::Rejected
    );
    let forged = super::ZeroCertificate {
        tokens: &[0],
        ..cert.clone()
    };
    assert_eq!(
        verify(graph, &forged, LIMITS, || false).outcome,
        Verification::Rejected
    );
    let wrong_scope = CompactMiter {
        scope: Scope::FullCrop {
            horizon: 1,
            width: 16,
        },
        ..graph
    };
    assert_eq!(
        verify(wrong_scope, &cert, LIMITS, || false).outcome,
        Verification::Rejected
    );
    assert_eq!(
        verify(graph, &cert, Limits { work: 0, ..LIMITS }, || false).outcome,
        Verification::Unknown
    );
    assert_eq!(
        verify(graph, &cert, LIMITS, || true).outcome,
        Verification::Unknown
    );
    assert!(matches!(
        analyze(graph, 0, Limits { work: 0, ..LIMITS }, &mut [0; 32], || {
            false
        })
        .outcome,
        Outcome::Unknown
    ));
    assert!(matches!(
        analyze(graph, 0, LIMITS, &mut [0; 32], || true).outcome,
        Outcome::Unknown
    ));
    assert!(matches!(
        analyze(graph, 5, LIMITS, &mut [0; 32], || false).outcome,
        Outcome::Unknown
    ));
    assert!(matches!(
        analyze(
            graph,
            0,
            Limits {
                certificate_nodes: 0,
                ..LIMITS
            },
            &mut [0; 32],
            || false
        )
        .outcome,
        Outcome::Unknown
    ));
    let cycle = [Gate::Not(0)];
    let invalid = CompactMiter {
        input_count: 0,
        nodes: &cycle,
        discrepancy: 0,
        scope: MARKED,
    };
    assert!(matches!(
        analyze(invalid, 0, LIMITS, &mut [0; 32], || false).outcome,
        Outcome::Unknown
    ));
    Ok(())
}

#[test]
fn fixed_capacity_builder_fails_closed_on_truncation() {
    let mut builder = Builder::new(1, MARKED);
    for _ in 0..256 {
        assert!(builder.push(Gate::Input(0)).is_some());
    }
    assert!(builder.push(Gate::Const(false)).is_none());
    assert!(builder.finish(0).is_none());
    let mut wrong = Builder::new(1, MARKED);
    assert!(wrong.push(Gate::Not(0)).is_none());
    assert!(wrong.push(Gate::Const(false)).is_none());
    assert!(wrong.finish(0).is_none());
}

#[test]
fn even_discrepancy_count_is_not_an_unsat_certificate() {
    let nodes = [Gate::Const(true)];
    let graph = CompactMiter {
        input_count: 1,
        nodes: &nodes,
        discrepancy: 0,
        scope: MARKED,
    };
    let mut proof_storage = [0_u8; 1];
    let result = analyze(graph, 1, LIMITS, &mut proof_storage, || false);
    assert_eq!(result.coefficients, Some([2, 1, 0, 0, 0]));
    assert!(matches!(result.outcome, Outcome::Different { witness: 0 }));
    let mut no_storage = [];
    assert!(matches!(
        analyze(graph, 1, LIMITS, &mut no_storage, || false).outcome,
        Outcome::Unknown
    ));
}

#[test]
fn verifier_never_accepts_a_nonzero_shared_assignment() {
    // Independently evaluate all 16 Boolean functions on two shared inputs.
    // Enumerate every small token sequence, including malformed split trees.
    for truth in 0_u8..16 {
        let nodes = [
            Gate::Input(0),
            Gate::Input(1),
            Gate::Not(0),
            Gate::Not(1),
            Gate::And(2, 3),
            Gate::And(0, 3),
            Gate::And(2, 1),
            Gate::And(0, 1),
            Gate::Const(truth & 1 != 0),
            Gate::Const(truth & 2 != 0),
            Gate::Const(truth & 4 != 0),
            Gate::Const(truth & 8 != 0),
            Gate::And(4, 8),
            Gate::And(5, 9),
            Gate::And(6, 10),
            Gate::And(7, 11),
            Gate::Xor(12, 13),
            Gate::Xor(14, 15),
            Gate::Xor(16, 17),
        ];
        let graph = CompactMiter {
            input_count: 2,
            nodes: &nodes,
            discrepancy: 18,
            scope: MARKED,
        };
        for len in 1_u32..=7 {
            for packed in 0_u32..4_u32.pow(len) {
                let mut tokens = [0_u8; 7];
                for (i, token) in tokens.iter_mut().take(len as usize).enumerate() {
                    *token = ((packed >> (2 * i)) & 3) as u8;
                }
                let cert = super::ZeroCertificate {
                    scope: MARKED,
                    input_count: 2,
                    tokens: &tokens[..len as usize],
                };
                let result = verify(graph, &cert, LIMITS, || false);
                if result.outcome == Verification::Valid {
                    assert_eq!(truth, 0, "accepted truth={truth}, tokens={:?}", cert.tokens);
                }
                assert_ne!(
                    verify(graph, &cert, Limits { work: 0, ..LIMITS }, || false).outcome,
                    Verification::Valid
                );
            }
        }
    }
}
