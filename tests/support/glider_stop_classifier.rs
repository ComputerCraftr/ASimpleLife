//! Experimental finite classifier for four labelled, noninteracting gliders.
//! This is a test-side model, not a production admission or transport API.

pub const ACTIONS: usize = 8;
const MODULUS: i32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct StopKey {
    pub survives: u8,
    pub zero_increment: u8,
}

pub fn action(mask: u8, symmetry: usize) -> u8 {
    let rotation = symmetry % 4;
    let reflected = symmetry >= 4;
    let mut result = 0;
    for source in 0..4 {
        let destination = if reflected {
            (rotation + 4 - source) % 4
        } else {
            (rotation + source) % 4
        };
        result |= ((mask >> source) & 1) << destination;
    }
    result
}

pub fn residue(mask: u8, prior: u8, weights: [i32; 4]) -> u8 {
    let sum = weights
        .iter()
        .enumerate()
        .fold(i32::from(prior), |acc, (i, weight)| {
            acc + weight * i32::from((mask >> i) & 1)
        });
    u8::try_from(sum.rem_euclid(MODULUS)).unwrap_or_default()
}

pub fn classify(mask: u8, prior: u8, weights: [i32; 4]) -> StopKey {
    let mut survives = 0;
    let mut zero_increment = 0;
    for symmetry in 0..ACTIONS {
        let transformed = action(mask, symmetry);
        if residue(transformed, prior, weights) == 0 {
            survives |= 1 << symmetry;
        }
        if residue(transformed, 0, weights) == 0 {
            zero_increment |= 1 << symmetry;
        }
    }
    StopKey {
        survives,
        zero_increment: if survives == 0 { 0 } else { zero_increment },
    }
}

pub fn subset_sum_mask(weights: [i32; 4], wanted: u8) -> u16 {
    let mut result = 0;
    for mask in 0..16_u8 {
        if residue(mask, 0, weights) == wanted {
            result |= 1 << mask;
        }
    }
    result
}

pub fn pullback(weights: [i32; 4], symmetry: usize) -> [i32; 4] {
    std::array::from_fn(|source| {
        let destination =
            usize::try_from(action(1 << source, symmetry).trailing_zeros()).unwrap_or_default();
        weights[destination]
    })
}

pub fn classify_with_masks(mask: u8, prior: u8, weights: [i32; 4]) -> StopKey {
    let mut survives = 0;
    let mut zero_increment = 0;
    let needed = u8::try_from((MODULUS - i32::from(prior)).rem_euclid(MODULUS)).unwrap_or_default();
    for symmetry in 0..ACTIONS {
        let transported = pullback(weights, symmetry);
        if subset_sum_mask(transported, needed) & (1 << mask) != 0 {
            survives |= 1 << symmetry;
        }
        if subset_sum_mask(transported, 0) & (1 << mask) != 0 {
            zero_increment |= 1 << symmetry;
        }
    }
    StopKey {
        survives,
        zero_increment: if survives == 0 { 0 } else { zero_increment },
    }
}

pub fn packed(key: StopKey) -> u16 {
    u16::from(key.survives) | (u16::from(key.zero_increment) << 8)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Observation {
    pub class: StopKey,
    pub exact_residue: u8,
    pub continues: bool,
}

pub fn observe(mask: u8, prior: u8, symmetry: usize, weights: [i32; 4]) -> Observation {
    let class = classify(mask, prior, weights);
    let exact_residue = residue(action(mask, symmetry), prior, weights);
    Observation {
        class,
        exact_residue,
        continues: exact_residue == 0,
    }
}
