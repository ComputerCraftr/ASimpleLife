use super::import;

#[test]
fn faq_circuit_import_tracks_operations_and_rejects_unsafe_syntax() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = import::faq_circuit::translate(source)?;
    for (before, after) in [
        ("eight ^= carry3;", "eight |= carry3;"),
        ("two & !four & !eight", "two | !four & !eight"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, import::faq_circuit::translate(&mutant)?);
    }
    for (before, after) in [
        ("neighbours: [u64; 8]", "neighbours: [u64; 9]"),
        ("let carry1 = one & n;", "let carry1 = h1.outer & n;"),
        ("one ^= n;", "one += n;"),
        ("fn next_cell(", "#[cfg(test)]\nfn next_cell("),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(import::faq_circuit::translate(&mutant).is_err());
    }
    let renamed = source
        .replacen("for n in neighbours {", "for input_bit in neighbours {", 1)
        .replacen("let carry1 = one & n;", "let carry1 = one & input_bit;", 1)
        .replacen("one ^= n;", "one ^= input_bit;", 1);
    assert_eq!(original, import::faq_circuit::translate(&renamed)?);
    Ok(())
}

#[test]
fn sat_phase_import_evaluates_the_actual_constant_and_mutants() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/closed_action.rs");
    let original = import::sat_phases::translate(source)?;
    for (before, after) in [
        ("1 << 27", "1 << 26"),
        ("27 + i % 2", "26 + i % 2"),
        ("while i < 4", "while i < 3"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, import::sat_phases::translate(&mutant)?);
    }
    for (before, after) in [
        ("while i < 4", "while i < 99"),
        ("i += 1;", "i += 0;"),
        ("pairs[1] =", "pairs[11] ="),
        ("const PHASES:", "#[cfg(test)]\nconst PHASES:"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(import::sat_phases::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn sat_scalar_import_checks_source_lookup_and_guard() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/closed_action.rs");
    let original = import::sat_scalar::translate(source)?;
    assert!(original.contains("rust_sat_advance_scalar"));
    for shadow in [
        "type Option<T> = T;",
        "fn Some(x: u64) -> u64 { x }",
        "type bool = u8;",
        "mod u64 {}",
    ] {
        assert!(import::sat_scalar::translate(&format!("{source}\n{shadow}\n")).is_err());
    }
    for (before, after) in [
        ("current == tile", "current != tile"),
        (
            "if odd {\n            *tile = alternate;",
            "if !odd {\n            *tile = alternate;",
        ),
        ("PHASES.iter().find", "PHASES.iter().position"),
        ("let &(_, alternate)", "let &(alternate, _)"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(import::sat_scalar::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn sat_crop_import_tracks_actual_guard_and_shift() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/closed_action.rs");
    let original = import::sat_crop::translate(source)?;
    for (before, after) in [
        ("!(1..=4).contains", "!(1..=3).contains"),
        ("right << 4", "right << 5"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, import::sat_crop::translate(&mutant)?);
    }
    for (before, after) in [
        ("row_shift + 4", "row_shift + 68"),
        ("advance_scalar(tiles, odd)", "advance_packed(tiles, odd)"),
        ("for y in 0..8", "for y in 0..9"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(import::sat_crop::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn faq_trace_import_checks_order_and_u16_bounds() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = import::faq_trace::translate(source)?;
    for (before, after) in [
        ("(1_u16, 2_u16)", "(2_u16, 2_u16)"),
        ("% 25, a)", "% 26, a)"),
        ("if a == 3", "if a == 4"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, import::faq_trace::translate(&mutant)?);
    }
    for (before, after) in [
        ("% 25, a)", "% 300, a)"),
        ("a * u16::from(c)", "a + u16::from(c)"),
        ("if a == 3", "if a != 3"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(import::faq_trace::translate(&mutant).is_err());
    }
    assert!(import::faq_trace::translate(&format!("{source}\ntype u16 = u64;")).is_err());
    Ok(())
}
