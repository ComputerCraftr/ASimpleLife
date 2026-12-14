//! A small, time-bounded physical register sector of B3/S23 Life.
//!
//! The two independent counting gates were synthesized from Life's local
//! transition relation. Every increment has one input lane on each gate. The
//! complete truth table and the ready pulse are checked by a scalar oracle.

use crate::bitgrid::BitGrid;

use super::{BfIr, CellSign, CodegenOpts};

pub const LIFE_REGISTER_SCHEMA: &str = "asimplelife/bf-life-register/v2";
pub const LIFE_REGISTER_FIRST_READY: u64 = 3;
pub const LIFE_REGISTER_LAST_READY: u64 = 5;

const INPUTS: [(i64, i64); 3] = [(2, 1), (3, 1), (4, 1)];
const GATE_OFFSETS: [i64; 2] = [0, 32];
const LOW_BIT_GATE: [(i64, i64); 19] = [
    (1, 0),
    (2, 0),
    (4, 0),
    (6, 0),
    (1, 1),
    (3, 2),
    (5, 2),
    (6, 2),
    (1, 3),
    (2, 3),
    (6, 3),
    (1, 4),
    (2, 4),
    (4, 4),
    (5, 4),
    (0, 5),
    (1, 5),
    (6, 5),
    (2, 6),
];
const HIGH_BIT_GATE: [(i64, i64); 13] = [
    (6, 0),
    (1, 2),
    (3, 2),
    (0, 3),
    (1, 3),
    (1, 4),
    (4, 4),
    (5, 4),
    (1, 5),
    (2, 5),
    (3, 5),
    (4, 5),
    (5, 5),
];
const READY_ORIGIN: (i64, i64) = (72, 0);
const READY_SEED: [(i64, i64); 6] = [(0, 0), (0, 2), (1, 1), (2, 0), (2, 1), (3, 0)];

/// This sector accepts a single output after zero to three increment tokens.
/// Each token inserts the same stimulus on its own lane of both physical gates.
pub fn compile_life_register(program: &[BfIr], opts: CodegenOpts) -> Result<BitGrid, String> {
    if opts.cell_bits != 8
        || opts.cell_sign != CellSign::Unsigned
        || opts.output_bits.is_some_and(|bits| bits != 8)
    {
        return Err("the Life register sector requires unsigned eight-bit cells and output".into());
    }
    let Some((BfIr::Output, increments)) = program.split_last() else {
        return Err("the Life register sector requires a final output".into());
    };
    if increments.len() > INPUTS.len() || increments.iter().any(|op| !matches!(op, BfIr::Add(1))) {
        return Err(
            "the Life register sector supports at most three increments followed by one output"
                .into(),
        );
    }
    let mut grid = BitGrid::new();
    for (offset, gate) in [
        (GATE_OFFSETS[0], &LOW_BIT_GATE[..]),
        (GATE_OFFSETS[1], &HIGH_BIT_GATE[..]),
    ] {
        for &(x, y) in gate {
            grid.set(x + offset, y, true);
        }
        for &(x, y) in &INPUTS[..increments.len()] {
            grid.set(x + offset, y, true);
        }
    }
    for &(x, y) in &READY_SEED {
        grid.set(x + READY_ORIGIN.0, y + READY_ORIGIN.1, true);
    }
    Ok(grid)
}

/// Read a byte from fixed physical observation cells during the certified pulse.
pub fn read_life_register(grid: &BitGrid, generation: u64) -> Result<Option<u8>, String> {
    if generation < LIFE_REGISTER_FIRST_READY {
        return Ok(None);
    }
    if generation > LIFE_REGISTER_LAST_READY {
        return Err("the Life register readout window has expired".into());
    }
    if !grid.get(READY_ORIGIN.0 + 2, READY_ORIGIN.1 - 1) {
        return Err("Life register ready cell is absent during the readout window".into());
    }
    let mut value = 0_u8;
    for bit in 0..8 {
        let position = match bit {
            0 => (3, 4),
            1 => (35, 4),
            _ => (128 + 8 * i64::from(bit), 4),
        };
        value |= u8::from(grid.get(position.0, position.1)) << bit;
    }
    Ok(Some(value))
}

#[cfg(test)]
mod tests {
    use super::{
        BfIr, CellSign, CodegenOpts, GATE_OFFSETS, INPUTS, READY_ORIGIN, compile_life_register,
    };
    use crate::RequiredExt;
    use crate::bf::{IoMode, Parser};

    fn opts() -> CodegenOpts {
        CodegenOpts {
            io_mode: IoMode::Char,
            cell_bits: 8,
            cell_sign: CellSign::Unsigned,
            input_bits: None,
            output_bits: None,
        }
    }

    #[test]
    fn compilation_only_places_per_instruction_stimuli_and_rejects_other_programs() {
        let empty = compile_life_register(&[BfIr::Output], opts()).or_invariant("empty");
        assert!(!empty.get(3, 4) && !empty.get(35, 4));
        assert!(!empty.get(READY_ORIGIN.0 + 2, READY_ORIGIN.1 - 1));
        for count in 0..=3 {
            let program = format!("{}.", "+".repeat(count));
            let parsed = Parser::new(&program).parse().or_invariant("parse");
            let actual = compile_life_register(&parsed, opts()).or_invariant("compile");
            let mut expected = empty.clone();
            for &(x, y) in INPUTS.iter().take(count) {
                for offset in GATE_OFFSETS {
                    expected.set(x + offset, y, true);
                }
            }
            assert_eq!(actual, expected);
        }
        for source in ["++++.", "-.", "+>.", "+[.]", "..", "+", ",."] {
            let parsed = Parser::new(source)
                .parse()
                .or_invariant("parse rejection case");
            assert!(compile_life_register(&parsed, opts()).is_err(), "{source}");
        }
        let mut unsupported = opts();
        unsupported.cell_bits = 16;
        assert!(compile_life_register(&[BfIr::Output], unsupported).is_err());
    }
}
