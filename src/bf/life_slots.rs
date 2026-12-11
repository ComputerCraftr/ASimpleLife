//! Persistent two-slot Life register built from original paired-glider collisions.
//!
//! Each physical bit has complementary 2×2 blocks. A paired pulse toggles
//! both rails. A separate collision produces a persistent ready block.

use crate::bitgrid::BitGrid;

use super::{BfIr, CellSign, CodegenOpts};

pub const LIFE_SLOTS_SCHEMA: &str = "asimplelife/bf-life-slots/v3";
const BLOCK: [(i64, i64); 4] = [(3, 4), (3, 5), (4, 4), (4, 5)];
const GLIDER_A: [(i64, i64); 5] = [(0, 2), (1, 0), (1, 2), (2, 1), (2, 2)];
const GLIDER_B: [(i64, i64); 5] = [(5, 7), (5, 8), (6, 7), (6, 9), (7, 7)];
const RAIL_DISTANCE: i64 = 128;
const READY_OFFSET: i64 = 768;
const UPPER_OUTPUT_OFFSET: i64 = 1024;
const PULSE_INTERVAL: i64 = 32;
const MAX_PULSES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifeSlotsReadout {
    pub tape: [bool; 2],
    pub zero: [bool; 2],
    pub output: u8,
}

fn put_pattern(grid: &mut BitGrid, cells: &[(i64, i64)], dx: i64, dy: i64) {
    for &(x, y) in cells {
        grid.set(x + dx, y + dy, true);
    }
}

fn put_pulse(grid: &mut BitGrid, rail: i64, delay: i64) {
    let distance = delay / 4;
    put_pattern(grid, &GLIDER_A, rail - distance, -distance);
    put_pattern(grid, &GLIDER_B, rail + distance, distance);
}

/// Construct two physical one-bit slots, complementary zero rails and an
/// independent sticky-ready collision. Each listed slot receives one toggle.
pub fn build_life_slots(
    initial: [bool; 2],
    pulses: &[usize],
    output_slot: usize,
) -> Result<BitGrid, String> {
    if output_slot > 1 || pulses.len() > MAX_PULSES || pulses.iter().any(|&slot| slot > 1) {
        return Err("Life slots require two slots and at most four pulses".into());
    }
    let initial_rails = [initial[0], initial[1], initial[output_slot]];
    let mut grid = BitGrid::new();
    for (bank, &bit) in initial_rails.iter().enumerate() {
        let rail = i64::try_from(bank * 2 + usize::from(bit))
            .map_err(|_| "Life slot coordinate overflow")?
            * RAIL_DISTANCE;
        put_pattern(&mut grid, &BLOCK, rail, 0);
    }
    // The admitted byte values use only bit zero. Keep the other seven
    // output bits as physical zero rails and check them during readout.
    for bit in 1..8 {
        let offset = UPPER_OUTPUT_OFFSET + (bit - 1) * 2 * RAIL_DISTANCE;
        put_pattern(&mut grid, &BLOCK, offset, 0);
    }
    for (index, &slot) in pulses.iter().enumerate() {
        let delay = i64::try_from(index).map_err(|_| "Life pulse count overflow")? * PULSE_INTERVAL;
        let zero_rail =
            i64::try_from(slot * 2).map_err(|_| "Life slot coordinate overflow")? * RAIL_DISTANCE;
        put_pulse(&mut grid, zero_rail, delay);
        put_pulse(&mut grid, zero_rail + RAIL_DISTANCE, delay);
        if slot == output_slot {
            put_pulse(&mut grid, 4 * RAIL_DISTANCE, delay);
            put_pulse(&mut grid, 5 * RAIL_DISTANCE, delay);
        }
    }
    let delay =
        i64::try_from(pulses.len()).map_err(|_| "Life pulse count overflow")? * PULSE_INTERVAL;
    put_pulse(&mut grid, READY_OFFSET, delay);
    Ok(grid)
}

/// Compile a statically addressed bounded byte-BF sector. Each of the two
/// slots admits one increment optionally followed later by a decrement,
/// and one final output. Admission keeps each byte value in 0..=1.
pub fn compile_life_slots(program: &[BfIr], opts: CodegenOpts) -> Result<BitGrid, String> {
    if opts.cell_bits != 8
        || opts.cell_sign != CellSign::Unsigned
        || opts.output_bits.is_some_and(|bits| bits != 8)
    {
        return Err("the Life slots sector requires unsigned eight-bit cells and output".into());
    }
    let Some((BfIr::Output, instructions)) = program.split_last() else {
        return Err("the Life slots sector requires one final output".into());
    };
    let mut slot = 0_usize;
    let mut incremented = [false; 2];
    let mut decremented = [false; 2];
    let mut events = Vec::new();
    for instruction in instructions {
        match instruction {
            BfIr::MovePtr(1) if slot == 0 => slot = 1,
            BfIr::MovePtr(-1) if slot == 1 => slot = 0,
            BfIr::Add(1) if !incremented[slot] => {
                incremented[slot] = true;
                events.push(slot);
            }
            BfIr::Add(-1) if incremented[slot] && !decremented[slot] => {
                decremented[slot] = true;
                events.push(slot);
            }
            _ => return Err("unsupported Life slots instruction or byte range".into()),
        }
    }
    build_life_slots([false; 2], &events, slot)
}

fn read_rail(grid: &BitGrid, offset: i64) -> Result<bool, String> {
    let present = BLOCK
        .iter()
        .filter(|&&(x, y)| grid.get(offset + x, y))
        .count();
    match present {
        0 => Ok(false),
        4 => Ok(true),
        _ => Err("Life slot rail is not a settled block".into()),
    }
}

/// Sample settled physical rails. A missing ready block means the board has
/// not completed its pulse schedule.
pub fn read_life_slots(grid: &BitGrid) -> Result<Option<LifeSlotsReadout>, String> {
    if !BLOCK.iter().all(|&(x, y)| grid.get(READY_OFFSET + x, y)) {
        return Ok(None);
    }
    for x in 2..=5 {
        for y in 3..=6 {
            if !BLOCK.contains(&(x, y)) && grid.get(READY_OFFSET + x, y) {
                return Ok(None);
            }
        }
    }
    let mut tape = [false; 2];
    let mut zero = [false; 2];
    for slot in 0..2 {
        let offset =
            i64::try_from(slot * 2).map_err(|_| "Life slot coordinate overflow")? * RAIL_DISTANCE;
        zero[slot] = read_rail(grid, offset)?;
        tape[slot] = read_rail(grid, offset + RAIL_DISTANCE)?;
        if tape[slot] == zero[slot] {
            return Err("Life slot complementary rails disagree".into());
        }
    }
    let output_zero = read_rail(grid, 4 * RAIL_DISTANCE)?;
    let output_one = read_rail(grid, 5 * RAIL_DISTANCE)?;
    if output_zero == output_one {
        return Err("Life output complementary rails disagree".into());
    }
    let mut output = u8::from(output_one);
    for bit in 1..8 {
        let offset = UPPER_OUTPUT_OFFSET + (bit - 1) * 2 * RAIL_DISTANCE;
        let low = read_rail(grid, offset)?;
        let high = read_rail(grid, offset + RAIL_DISTANCE)?;
        if low == high {
            return Err("Life output complementary rails disagree".into());
        }
        output |= u8::from(high) << bit;
    }
    Ok(Some(LifeSlotsReadout { tape, zero, output }))
}
