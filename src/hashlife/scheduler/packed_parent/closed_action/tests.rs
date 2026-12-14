use super::{PHASES, centered_crop, powered_tiles};
use crate::bitgrid::BitGrid;
use crate::life::GameOfLife;
use std::fmt::Write as _;

fn input_grid(tiles: [u64; 4]) -> BitGrid {
    let mut grid = BitGrid::empty();
    for y in 0_i64..16 {
        for x in 0_i64..16 {
            let q = usize::try_from((y / 8) * 2 + x / 8).unwrap_or_default();
            let bit = (y % 8) * 8 + x % 8;
            if tiles[q] & (1 << bit) != 0 {
                grid.set(x, y, true);
            }
        }
    }
    grid
}

fn crop_grid(grid: &BitGrid) -> u64 {
    let mut packed = 0;
    for y in 0..8 {
        for x in 0..8 {
            if grid.get(x + 4, y + 4) {
                packed |= 1 << (y * 8 + x);
            }
        }
    }
    packed
}

#[test]
fn guard_is_disjoint_and_closed_under_the_phase_exchange() {
    for (i, &(current, other)) in PHASES.iter().enumerate() {
        assert!(PHASES[..i].iter().all(|&(earlier, _)| earlier != current));
        assert!(PHASES.contains(&(other, current)));
        assert_eq!(
            powered_tiles([current; 4], u64::MAX, false),
            Some([other; 4])
        );
        assert_eq!(
            powered_tiles([current; 4], u64::MAX - 1, false),
            Some([current; 4])
        );
    }
    for bit in 0..64 {
        assert_eq!(powered_tiles([0, 1 << bit, 0, 0], 4, false), None);
        assert_eq!(powered_tiles([0, 1 << bit, 0, 0], 4, true), None);
    }
    assert_eq!(centered_crop([0; 4], 5, false), None);
}

#[test]
fn packed_and_scalar_closed_crops_match_synchronous_life() {
    for a in 0..PHASES.len() {
        for b in 0..PHASES.len() {
            for c in 0..PHASES.len() {
                let d = (a + 3 * b + 7 * c) % PHASES.len();
                let inputs = [a, b, c, d].map(|index| PHASES[index].0);
                let mut reference = GameOfLife::new(input_grid(inputs));
                for ticks in 1..=4 {
                    reference.step();
                    let expected = Some(crop_grid(reference.grid()));
                    assert_eq!(centered_crop(inputs, ticks, false), expected);
                    assert_eq!(centered_crop(inputs, ticks, true), expected);
                }
            }
        }
    }
}

#[test]
fn four_tick_dispatch_powers_a_closed_parent_without_dependencies() {
    use super::super::{HashLifeEngine, tile_node};

    let mut engine = HashLifeEngine::default();
    let words = [PHASES[4].0, PHASES[7].0, PHASES[1].0, PHASES[9].0];
    let children = words.map(|word| tile_node(&mut engine, word, 8));
    let source = engine.join(children[0], children[1], children[2], children[3]);
    let expected = tile_node(&mut engine, crop_grid(&input_grid(words)), 8);
    assert_eq!(engine.advance_power_of_two_recursive(source, 2), expected);
    assert_eq!(engine.stats.scheduler.closed_action_hits, 1);
    assert_eq!(engine.stats.scheduler.scheduler_tasks, 0);
    assert_eq!(engine.stats.simd.overlap_prep_batches, 0);
}

fn bit(word: &str, x: i32, y: i32) -> String {
    if !(0..16).contains(&x) || !(0..16).contains(&y) {
        return "false".to_string();
    }
    let lane = (y / 8) * 2 + x / 8;
    let index = (y % 8) * 8 + x % 8;
    format!("(= ((_ extract {index} {index}) {word}{lane}) #b1)")
}

// SAT checks one tick on the whole 16×16 board and its one-cell halo. The
// generated guard and phase exchange come from the runtime table above. The
// B3/S23 neighborhood circuit here is independent of the packed evaluator.
fn closed_family_query() -> Result<String, std::fmt::Error> {
    let mut query = String::from("(set-logic QF_BV)\n");
    for lane in 0..4 {
        writeln!(query, "(declare-fun input{lane} () (_ BitVec 64))")?;
        write!(query, "(assert (or")?;
        for (current, _) in PHASES {
            write!(query, " (= input{lane} #x{current:016x})")?;
        }
        writeln!(query, "))")?;
        write!(query, "(define-fun output{lane} () (_ BitVec 64) ")?;
        for (current, next) in PHASES {
            write!(
                query,
                "(ite (= input{lane} #x{current:016x}) #x{next:016x} "
            )?;
        }
        writeln!(query, "#x0000000000000000{})", ")".repeat(PHASES.len()))?;
    }
    writeln!(query, "(assert (or")?;
    for y in -1..=16 {
        for x in -1..=16 {
            let mut sum = "#b0000".to_string();
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if (dx, dy) != (0, 0) {
                        let neighbor = bit("input", x + dx, y + dy);
                        sum = format!("(bvadd {sum} (ite {neighbor} #b0001 #b0000))");
                    }
                }
            }
            let live = bit("input", x, y);
            let expected = bit("output", x, y);
            writeln!(
                query,
                "(not (= {expected} (or (= {sum} #b0011) (and {live} (= {sum} #b0010)))))"
            )?;
        }
    }
    writeln!(query, "))\n(check-sat-using (then simplify bit-blast sat))")?;
    Ok(query)
}

#[test]
fn export_closed_action_sat_query_when_requested() -> Result<(), Box<dyn std::error::Error>> {
    if let Some(path) = std::env::var_os("ASL_CLOSED_ACTION_SMT_OUTPUT") {
        std::fs::write(path, closed_family_query()?)?;
    }
    Ok(())
}

#[test]
fn two_tick_marked_collar_refuses_four_tick_closed_power() {
    use super::super::{HashLifeEngine, tile_node};
    use crate::RequiredExt;

    let fixed = [1, 3, 5, 14, 15, 20, 25, 28, 29, 30, 34, 39, 42, 46, 48];
    let ports = [23, 24];
    let mut two_ticks = [0; 4];
    let mut four_ticks = [0; 4];
    for (assignment, (two, four)) in two_ticks.iter_mut().zip(&mut four_ticks).enumerate() {
        let mut words = [0_u64; 4];
        let active_ports = ports
            .into_iter()
            .enumerate()
            .filter_map(|(bit, port)| (assignment & (1 << bit) != 0).then_some(port));
        for index in fixed.into_iter().chain(active_ports) {
            let x = 4 + index % 7;
            let y = 4 + index / 7;
            words[(y / 8) * 2 + x / 8] |= 1 << ((y % 8) * 8 + x % 8);
        }

        assert_eq!(centered_crop(words, 4, false), None);
        assert_eq!(centered_crop(words, 4, true), None);
        let mut engine = HashLifeEngine::default();
        let [nw, ne, sw, se] = words.map(|word| tile_node(&mut engine, word, 8));
        let source = engine.join(nw, ne, sw, se);
        let mut reference = GameOfLife::new(input_grid(words));
        for (exponent, observation) in [(1, two), (2, four)] {
            reference.step();
            reference.step();
            let result = engine.advance_power_of_two_recursive(source, exponent);
            let expected = tile_node(&mut engine, crop_grid(reference.grid()), 8);
            assert_eq!(result, expected);
            for (bit, port) in ports.into_iter().enumerate() {
                let x = i64::try_from(port % 7).or_invariant("collar port x");
                let y = i64::try_from(port / 7).or_invariant("collar port y");
                *observation |= usize::from(engine.node_cell_alive(result, 0, 0, x, y)) << bit;
            }
        }
    }

    assert_eq!(two_ticks, [1, 2, 3, 0]);
    let abstract_square = two_ticks.map(|first| two_ticks[first]);
    assert_eq!(abstract_square, [2, 3, 0, 1]);
    assert_eq!(four_ticks, [0, 1, 3, 0]);
    assert_ne!(four_ticks, abstract_square);
}
