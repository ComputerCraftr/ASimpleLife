//! Bounded exact counting and replayable zero certificates for Boolean miters.
//!
//! Input bits are shared across both source circuits. Every other gate is a
//! deterministic function of earlier gates, so there are no free auxiliary
//! assignments. This module proves only the supplied discrepancy circuit;
//! the caller authenticates its source, seam and requested observation.

#[cfg(any(
    test,
    all(
        feature = "experimental-future",
        feature = "packed-leaf",
        feature = "authoritative-d4"
    )
))]
pub(in crate::hashlife) mod hermite_wire;

const MAX_INPUTS: u8 = 24;
const MAX_GATES: usize = 256;
const MAX_ORDER: u8 = 4;
const MAX_CERT_NODES: usize = 1 << 20;
const STACK_LEN: usize = 25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) enum Gate {
    Input(u8),
    Const(bool),
    Not(u16),
    And(u16, u16),
    Xor(u16, u16),
}

/// Scope is a caller-supplied contract, not proof that the miter encodes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) enum Scope {
    #[cfg(test)]
    Marked {
        horizon: u32,
        outputs: u16,
    },
    FullCrop {
        horizon: u32,
        width: u16,
    },
}

#[derive(Clone, Copy)]
pub(in crate::hashlife) struct CompactMiter<'a> {
    pub input_count: u8,
    pub nodes: &'a [Gate],
    pub discrepancy: u16,
    pub scope: Scope,
}

/// Fixed-capacity graph construction. A failed push poisons the builder so a
/// partial graph cannot accidentally be certified as the intended demand.
pub(in crate::hashlife) struct Builder {
    input_count: u8,
    scope: Scope,
    nodes: [Gate; MAX_GATES],
    len: usize,
    failed: bool,
}

impl Builder {
    pub fn new(input_count: u8, scope: Scope) -> Self {
        Self {
            input_count,
            scope,
            nodes: [Gate::Const(false); MAX_GATES],
            len: 0,
            failed: input_count > MAX_INPUTS,
        }
    }

    pub fn push(&mut self, gate: Gate) -> Option<u16> {
        if self.failed || self.len >= MAX_GATES {
            self.failed = true;
            return None;
        }
        let valid = match gate {
            Gate::Input(i) => i < self.input_count,
            Gate::Const(_) => true,
            Gate::Not(a) => usize::from(a) < self.len,
            Gate::And(a, b) | Gate::Xor(a, b) => {
                usize::from(a) < self.len && usize::from(b) < self.len
            }
        };
        if !valid {
            self.failed = true;
            return None;
        }
        let index = u16::try_from(self.len).ok()?;
        self.nodes[self.len] = gate;
        self.len += 1;
        Some(index)
    }

    pub fn finish(&self, discrepancy: u16) -> Option<CompactMiter<'_>> {
        if self.failed || usize::from(discrepancy) >= self.len {
            return None;
        }
        Some(CompactMiter {
            input_count: self.input_count,
            nodes: &self.nodes[..self.len],
            discrepancy,
            scope: self.scope,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::hashlife) struct Limits {
    pub work: usize,
    pub certificate_nodes: usize,
}

/// Prefix-ordered zero proof. Its tokens are checked against the supplied DAG;
/// neither the scope label nor this certificate authenticates that DAG's source.
#[derive(Debug, Clone)]
pub(in crate::hashlife) struct ZeroCertificate<'a> {
    scope: Scope,
    input_count: u8,
    tokens: &'a [u8],
}

#[derive(Debug)]
pub(in crate::hashlife) enum Outcome<'a> {
    Equivalent(ZeroCertificate<'a>),
    Different { witness: u32 },
    Unknown,
}

#[derive(Debug)]
pub(in crate::hashlife) struct Analysis<'a> {
    pub outcome: Outcome<'a>,
    /// Exact coefficients [Z^0] through the requested order, zero above it.
    pub coefficients: Option<[u64; 5]>,
    pub work: usize,
    pub gate_evaluations: usize,
    pub cubes: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::hashlife) enum Verification {
    Valid,
    Rejected,
    Unknown,
}

#[derive(Debug)]
pub(in crate::hashlife) struct VerificationReport {
    pub outcome: Verification,
    pub work: usize,
    pub gate_evaluations: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tri {
    False,
    True,
    Unknown,
}

fn tri_not(value: Tri) -> Tri {
    match value {
        Tri::False => Tri::True,
        Tri::True => Tri::False,
        Tri::Unknown => Tri::Unknown,
    }
}

fn tri_and(left: Tri, right: Tri) -> Tri {
    match (left, right) {
        (Tri::False, _) | (_, Tri::False) => Tri::False,
        (Tri::True, Tri::True) => Tri::True,
        _ => Tri::Unknown,
    }
}

fn tri_xor(left: Tri, right: Tri) -> Tri {
    match (left, right) {
        (Tri::False, Tri::False) | (Tri::True, Tri::True) => Tri::False,
        (Tri::False, Tri::True) | (Tri::True, Tri::False) => Tri::True,
        _ => Tri::Unknown,
    }
}

#[derive(Clone, Copy, Default)]
struct Frame {
    depth: u8,
    bits: u32,
}

struct Budget<'a, F> {
    left: usize,
    used: usize,
    gates: usize,
    cancel: &'a mut F,
}
impl<F: FnMut() -> bool> Budget<'_, F> {
    fn charge(&mut self, amount: usize) -> Option<()> {
        if (self.cancel)() || amount > self.left {
            return None;
        }
        self.left -= amount;
        self.used = self.used.checked_add(amount)?;
        Some(())
    }
}

fn valid<F: FnMut() -> bool>(m: CompactMiter<'_>, budget: &mut Budget<'_, F>) -> Option<bool> {
    budget.charge(1)?;
    let scope = match m.scope {
        #[cfg(test)]
        Scope::Marked { horizon, outputs } => horizon > 0 && outputs > 0,
        Scope::FullCrop { horizon, width } => horizon > 0 && width > 0,
    };
    if !scope
        || m.input_count > MAX_INPUTS
        || m.nodes.is_empty()
        || m.nodes.len() > MAX_GATES
        || usize::from(m.discrepancy) >= m.nodes.len()
    {
        return Some(false);
    }
    for (index, gate) in m.nodes.iter().enumerate() {
        budget.charge(1)?;
        let valid = match *gate {
            Gate::Input(i) => i < m.input_count,
            Gate::Const(_) => true,
            Gate::Not(a) => usize::from(a) < index,
            Gate::And(a, b) | Gate::Xor(a, b) => usize::from(a) < index && usize::from(b) < index,
        };
        if !valid {
            return Some(false);
        }
    }
    Some(true)
}

fn evaluate<F: FnMut() -> bool>(
    m: CompactMiter<'_>,
    frame: Frame,
    budget: &mut Budget<'_, F>,
) -> Option<Tri> {
    let mut values = [Tri::Unknown; MAX_GATES];
    for (i, gate) in m.nodes.iter().enumerate() {
        budget.charge(1)?;
        budget.gates = budget.gates.checked_add(1)?;
        values[i] = match *gate {
            Gate::Input(input) if input < frame.depth => {
                if frame.bits & (1_u32 << input) == 0 {
                    Tri::False
                } else {
                    Tri::True
                }
            }
            Gate::Input(_) => Tri::Unknown,
            Gate::Const(false) => Tri::False,
            Gate::Const(true) => Tri::True,
            Gate::Not(a) => tri_not(values[usize::from(a)]),
            Gate::And(a, b) => tri_and(values[usize::from(a)], values[usize::from(b)]),
            Gate::Xor(a, b) => tri_xor(values[usize::from(a)], values[usize::from(b)]),
        };
    }
    Some(values[usize::from(m.discrepancy)])
}

fn choose<F: FnMut() -> bool>(n: u8, k: u8, budget: &mut Budget<'_, F>) -> Option<u64> {
    if k > n {
        return Some(0);
    }
    let mut value = 1_u64;
    for i in 1..=k {
        budget.charge(1)?;
        value = value.checked_mul(u64::from(n + 1 - i))? / u64::from(i);
    }
    Some(value)
}

// A true cube contributes (1+Z)^ones (2+Z)^remaining. Every operation
// is exact integer arithmetic; in particular parity zero is never accepted.
fn add_cube<F: FnMut() -> bool>(
    coeff: &mut [u64; 5],
    ones: u8,
    remaining: u8,
    order: u8,
    budget: &mut Budget<'_, F>,
) -> Option<()> {
    for degree in 0..=order {
        for left in 0..=degree {
            budget.charge(1)?;
            let right = degree - left;
            if left > ones || right > remaining {
                continue;
            }
            let a = choose(ones, left, budget)?;
            let b = choose(remaining, right, budget)?;
            let power = 1_u64.checked_shl(u32::from(remaining - right))?;
            let value = a.checked_mul(b)?.checked_mul(power)?;
            coeff[usize::from(degree)] = coeff[usize::from(degree)].checked_add(value)?;
        }
    }
    Some(())
}

fn record(tokens: &mut [u8], used: &mut usize, token: u8, limit: usize) -> Option<()> {
    if *used >= limit {
        return None;
    }
    *tokens.get_mut(*used)? = token;
    *used = used.checked_add(1)?;
    Some(())
}

struct Visit {
    token_count: usize,
    coefficients: [u64; 5],
    witness: Option<u32>,
    cubes: usize,
}

fn visit<F: FnMut() -> bool>(
    m: CompactMiter<'_>,
    order: u8,
    limits: Limits,
    tokens: &mut [u8],
    budget: &mut Budget<'_, F>,
) -> Option<Visit> {
    if order > MAX_ORDER || limits.certificate_nodes > MAX_CERT_NODES {
        return None;
    }
    let mut stack = [Frame::default(); STACK_LEN];
    let mut size = 1_usize;
    let mut token_count = 0_usize;
    let mut coefficients = [0_u64; 5];
    let mut witness = None;
    let mut cubes = 0_usize;
    while size > 0 {
        budget.charge(1)?;
        size -= 1;
        let frame = stack[size];
        match evaluate(m, frame, budget)? {
            Tri::False => {
                record(tokens, &mut token_count, 0, limits.certificate_nodes)?;
                cubes = cubes.checked_add(1)?;
            }
            Tri::True => {
                record(tokens, &mut token_count, 2, limits.certificate_nodes)?;
                cubes = cubes.checked_add(1)?;
                witness.get_or_insert(frame.bits);
                add_cube(
                    &mut coefficients,
                    u8::try_from(frame.bits.count_ones()).ok()?,
                    m.input_count - frame.depth,
                    order,
                    budget,
                )?;
            }
            Tri::Unknown => {
                if frame.depth >= m.input_count || size.checked_add(2)? > stack.len() {
                    return None;
                }
                record(tokens, &mut token_count, 1, limits.certificate_nodes)?;
                let depth = frame.depth.checked_add(1)?;
                stack[size] = Frame {
                    depth,
                    bits: frame.bits | (1_u32 << frame.depth),
                };
                stack[size + 1] = Frame {
                    depth,
                    bits: frame.bits,
                };
                size += 2;
            }
        }
    }
    Some(Visit {
        token_count,
        coefficients,
        witness,
        cubes,
    })
}

/// Count the projected discrepancy exactly. Bit i of a witness is input i;
/// unused high bits are zero. Unsupported input or exhausted resources return
/// `Unknown`, never an equivalence.
pub(in crate::hashlife) fn analyze<'a, F: FnMut() -> bool>(
    m: CompactMiter<'_>,
    order: u8,
    limits: Limits,
    tokens: &'a mut [u8],
    mut cancel: F,
) -> Analysis<'a> {
    let mut budget = Budget {
        left: limits.work,
        used: 0,
        gates: 0,
        cancel: &mut cancel,
    };
    let mut result = Analysis {
        outcome: Outcome::Unknown,
        coefficients: None,
        work: 0,
        gate_evaluations: 0,
        cubes: 0,
    };
    if valid(m, &mut budget) == Some(true)
        && let Some(Visit {
            token_count,
            coefficients: coeff,
            witness,
            cubes,
        }) = visit(m, order, limits, tokens, &mut budget)
    {
        result.cubes = cubes;
        if let Some(witness) = witness {
            if evaluate(
                m,
                Frame {
                    depth: m.input_count,
                    bits: witness,
                },
                &mut budget,
            ) == Some(Tri::True)
            {
                result.outcome = Outcome::Different { witness };
                result.coefficients = Some(coeff);
            }
        } else if coeff[0] == 0 {
            result.outcome = Outcome::Equivalent(ZeroCertificate {
                scope: m.scope,
                input_count: m.input_count,
                tokens: &tokens[..token_count],
            });
            result.coefficients = Some(coeff);
        }
    }
    result.work = budget.used;
    result.gate_evaluations = budget.gates;
    result
}

/// Replay every zero leaf against the supplied miter; malformed, truncated,
/// out-of-scope or nonzero proofs reject, and resource denial is unknown.
pub(in crate::hashlife) fn verify<F: FnMut() -> bool>(
    m: CompactMiter<'_>,
    cert: &ZeroCertificate<'_>,
    limits: Limits,
    mut cancel: F,
) -> VerificationReport {
    let mut budget = Budget {
        left: limits.work,
        used: 0,
        gates: 0,
        cancel: &mut cancel,
    };
    let outcome = verify_inner(m, cert, limits, &mut budget);
    VerificationReport {
        outcome,
        work: budget.used,
        gate_evaluations: budget.gates,
    }
}

fn verify_inner<F: FnMut() -> bool>(
    m: CompactMiter<'_>,
    cert: &ZeroCertificate<'_>,
    limits: Limits,
    budget: &mut Budget<'_, F>,
) -> Verification {
    match valid(m, budget) {
        None => return Verification::Unknown,
        Some(false) => return Verification::Rejected,
        Some(true) => (),
    }
    if cert.scope != m.scope
        || cert.input_count != m.input_count
        || cert.tokens.is_empty()
        || cert.tokens.len() > MAX_CERT_NODES
    {
        return Verification::Rejected;
    }
    if cert.tokens.len() > limits.certificate_nodes {
        return Verification::Unknown;
    }
    let mut stack = [Frame::default(); STACK_LEN];
    let mut size = 1_usize;
    let mut cursor = 0_usize;
    while size > 0 {
        if budget.charge(1).is_none() {
            return Verification::Unknown;
        }
        size -= 1;
        let frame = stack[size];
        let Some(&token) = cert.tokens.get(cursor) else {
            return Verification::Rejected;
        };
        cursor += 1;
        let Some(value) = evaluate(m, frame, budget) else {
            return Verification::Unknown;
        };
        match (token, value) {
            (0, Tri::False) => (),
            (1, Tri::Unknown) if frame.depth < m.input_count && size + 2 <= stack.len() => {
                let depth = frame.depth + 1;
                stack[size] = Frame {
                    depth,
                    bits: frame.bits | (1_u32 << frame.depth),
                };
                stack[size + 1] = Frame {
                    depth,
                    bits: frame.bits,
                };
                size += 2;
            }
            _ => return Verification::Rejected,
        }
    }
    if cursor == cert.tokens.len() {
        Verification::Valid
    } else {
        Verification::Rejected
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod hermite_wire;
