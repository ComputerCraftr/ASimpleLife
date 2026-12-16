//! Bounded pointed Boolean constraints for a concrete two-tick crop.
//!
//! This is finite forward propagation on an acyclic Life-factor graph, not a
//! general SAT solver or a claim about compressed separator width. Global
//! coordinates identify seam variables, including distinct diagonal cells.

const SOURCE_SIDE: usize = 12;
const INTERMEDIATE_SIDE: usize = 10;
const SOURCE: usize = SOURCE_SIDE * SOURCE_SIDE;
const INTERMEDIATE: usize = INTERMEDIATE_SIDE * INTERMEDIATE_SIDE;
const OUTPUT: usize = 64;
const VARIABLES: usize = SOURCE + INTERMEDIATE + OUTPUT;
const LIFE_FACTORS: usize = INTERMEDIATE + OUTPUT;
const SEAM_FACTORS: usize = 44;
const UNASSIGNED: u8 = 2;

#[derive(Clone, Copy, Default)]
struct Factor {
    inputs: [u16; 9],
    output: u16,
}

#[derive(Clone, Copy, Default)]
struct SeamFactor {
    variable: u16,
    expected: u8,
}

struct Problem {
    values: [u8; VARIABLES],
    factors: [Factor; LIFE_FACTORS],
    seams: [SeamFactor; SEAM_FACTORS],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Receipt {
    pub(super) variables: usize,
    pub(super) life_factors: usize,
    pub(super) seam_factors: usize,
    pub(super) propagated: usize,
    pub(super) variable_reads: usize,
    /// Fixed graph storage; not a measurement of total call-stack usage.
    pub(super) storage_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    Budget,
    Malformed,
    Contradiction,
}

#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub(super) variables: usize,
    pub(super) factors: usize,
    pub(super) reads: usize,
    pub(super) storage_bytes: usize,
}

impl Limits {
    pub(super) const fn exact() -> Self {
        Self {
            variables: VARIABLES,
            factors: LIFE_FACTORS + SEAM_FACTORS,
            reads: LIFE_FACTORS * 9 + SEAM_FACTORS,
            storage_bytes: std::mem::size_of::<Problem>(),
        }
    }
}

/// Optional explicit assignments constrain physical source seam cells. This is
/// used by callers with independently supplied boundary facts and tests of
/// inconsistent seams; an absent claim still installs every source seam pin.
#[derive(Clone, Copy)]
pub(super) struct SeamClaim {
    pub(super) x: u8,
    pub(super) y: u8,
    pub(super) value: u8,
}

fn source_index(x: usize, y: usize) -> usize {
    (y - 2) * SOURCE_SIDE + x - 2
}
fn intermediate_index(x: usize, y: usize) -> usize {
    SOURCE + (y - 3) * INTERMEDIATE_SIDE + x - 3
}
fn source_value(tiles: [u64; 4], x: usize, y: usize) -> u8 {
    let tile = tiles[crate::hashlife::tile_layout::slot(2, x, y)];
    u8::from((tile & (1_u64 << crate::hashlife::tile_layout::bit(x, y))) != 0)
}

fn factor(
    x: usize,
    y: usize,
    base: fn(usize, usize) -> usize,
    output: usize,
) -> Result<Factor, Refusal> {
    let mut inputs = [0_u16; 9];
    inputs[0] = u16::try_from(base(x, y)).map_err(|_| Refusal::Malformed)?;
    let mut slot = 1;
    for dy in 0..3 {
        for dx in 0..3 {
            if dx == 1 && dy == 1 {
                continue;
            }
            inputs[slot] =
                u16::try_from(base(x + dx - 1, y + dy - 1)).map_err(|_| Refusal::Malformed)?;
            slot += 1;
        }
    }
    Ok(Factor {
        inputs,
        output: u16::try_from(output).map_err(|_| Refusal::Malformed)?,
    })
}

/// Returns an exact crop and measured solver work, or refuses without opening
/// dependencies. Factors are built before propagation; budgets are checked
/// before any graph construction or result publication.
pub(super) fn solve(
    tiles: [u64; 4],
    claims: &[SeamClaim],
    limits: Limits,
) -> Result<(u64, Receipt), Refusal> {
    let bound = Limits::exact();
    if claims.len() > SEAM_FACTORS {
        return Err(Refusal::Malformed);
    }
    let required_factors = bound
        .factors
        .checked_add(claims.len())
        .ok_or(Refusal::Budget)?;
    let required_reads = bound
        .reads
        .checked_add(claims.len())
        .ok_or(Refusal::Budget)?;
    if limits.variables < bound.variables
        || limits.factors < required_factors
        || limits.reads < required_reads
        || limits.storage_bytes < bound.storage_bytes
    {
        return Err(Refusal::Budget);
    }
    let mut problem = Problem {
        values: [UNASSIGNED; VARIABLES],
        factors: [Factor::default(); LIFE_FACTORS],
        seams: [SeamFactor::default(); SEAM_FACTORS],
    };
    let mut seam_count = 0;
    for y in 2..14 {
        for x in 2..14 {
            let value = source_value(tiles, x, y);
            let variable = source_index(x, y);
            problem.values[variable] = value;
            if x == 7 || x == 8 || y == 7 || y == 8 {
                problem.seams[seam_count] = SeamFactor {
                    variable: u16::try_from(variable).map_err(|_| Refusal::Malformed)?,
                    expected: value,
                };
                seam_count += 1;
            }
        }
    }
    if seam_count != SEAM_FACTORS {
        return Err(Refusal::Malformed);
    }
    for (i, claim) in claims.iter().enumerate() {
        let (x, y) = (usize::from(claim.x), usize::from(claim.y));
        if !(2..14).contains(&x)
            || !(2..14).contains(&y)
            || claim.value > 1
            || !(x == 7 || x == 8 || y == 7 || y == 8)
            || claims[..i]
                .iter()
                .any(|old| old.x == claim.x && old.y == claim.y)
        {
            return Err(Refusal::Malformed);
        }
        if problem.values[source_index(x, y)] != claim.value {
            return Err(Refusal::Contradiction);
        }
    }
    let mut count = 0;
    for y in 3..13 {
        for x in 3..13 {
            problem.factors[count] = factor(x, y, source_index, intermediate_index(x, y))?;
            count += 1;
        }
    }
    for y in 4..12 {
        for x in 4..12 {
            problem.factors[count] = factor(
                x,
                y,
                intermediate_index,
                SOURCE + INTERMEDIATE + (y - 4) * 8 + x - 4,
            )?;
            count += 1;
        }
    }
    if count != LIFE_FACTORS {
        return Err(Refusal::Malformed);
    }
    let mut receipt = Receipt {
        variables: VARIABLES,
        life_factors: LIFE_FACTORS,
        seam_factors: SEAM_FACTORS,
        storage_bytes: std::mem::size_of::<Problem>(),
        ..Receipt::default()
    };
    receipt.seam_factors += claims.len();
    receipt.variable_reads += claims.len();
    for seam in problem.seams {
        receipt.variable_reads += 1;
        if problem.values[usize::from(seam.variable)] != seam.expected {
            return Err(Refusal::Contradiction);
        }
    }
    for factor in problem.factors {
        let center = problem.values[usize::from(factor.inputs[0])];
        let mut neighbors = 0_u8;
        for input in &factor.inputs[1..] {
            let value = problem.values[usize::from(*input)];
            if value > 1 {
                return Err(Refusal::Malformed);
            }
            neighbors += value;
        }
        receipt.variable_reads += 9;
        if center > 1 {
            return Err(Refusal::Malformed);
        }
        let value = u8::from(neighbors == 3 || (center == 1 && neighbors == 2));
        let output = &mut problem.values[usize::from(factor.output)];
        if *output != UNASSIGNED && *output != value {
            return Err(Refusal::Contradiction);
        }
        *output = value;
        receipt.propagated += 1;
    }
    let mut crop = 0_u64;
    for (bit, value) in problem.values[SOURCE + INTERMEDIATE..].iter().enumerate() {
        if *value > 1 {
            return Err(Refusal::Malformed);
        }
        crop |= u64::from(*value) << bit;
    }
    Ok((crop, receipt))
}
