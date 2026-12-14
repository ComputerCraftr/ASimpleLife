#[path = "../proof_rust_import/monge/monge_schedule.rs"]
mod monge_schedule;

const SOURCE: &str =
    include_str!("../../src/hashlife/scheduler/packed_parent/deep_constraint/monge.rs");

#[test]
fn schedule_tracks_order_ranges_and_result_bindings() -> Result<(), String> {
    let actual = monge_schedule::schedule_definition(SOURCE)?;
    assert!(actual.contains(
        "v0 = scan 2 0 3; v1 = scan 1 0 v0; v2 = scan 0 0 v1; v3 = scan 3 v0 3 in [v2, v1, v0, v3]"
    ));
    let changed = SOURCE.replacen("row_minimum(1, 0, third)", "row_minimum(1, 0, 3)", 1);
    assert_ne!(actual, monge_schedule::schedule_definition(&changed)?);
    let changed = SOURCE.replacen("row_minimum(2, 0, 3)", "other(2, 0, 3)", 1);
    assert!(monge_schedule::schedule_definition(&changed).is_err());
    Ok(())
}

#[test]
fn scanner_tracks_bounds_comparison_and_probe_updates() -> Result<(), String> {
    let scanner = monge_schedule::scanner_definition(SOURCE)?;
    assert!(scanner.contains("[Suc low_col..<Suc high_col]"));
    for (old, new) in [
        ("first + 1..=last", "first + 1..last"),
        ("candidate < best_cost", "candidate <= best_cost"),
        ("*probes += 1;", "*probes += 2;"),
        ("best = col;", "best = first;"),
    ] {
        let mutant = SOURCE.replacen(old, new, 1);
        assert_ne!(mutant, SOURCE);
        assert!(monge_schedule::scanner_definition(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn certificate_checks_minor_orientation_and_early_rejection() -> Result<(), String> {
    let definition = monge_schedule::certificate_definition(SOURCE)?;
    assert!(definition.contains(r"\<lambda>r."));
    let renamed = SOURCE.replacen("let diagonal", "let leading", 1).replacen(
        "if diagonal >",
        "if leading >",
        1,
    );
    assert_eq!(
        definition,
        monge_schedule::certificate_definition(&renamed)?
    );
    for (old, new) in [
        ("for row in 0..3", "for row in 0..2"),
        ("cost(row + 1, col + 1)", "cost(row + 1, col)"),
        ("if diagonal > crossed", "if diagonal >= crossed"),
        ("return false;", "return true;"),
    ] {
        let mutant = SOURCE.replacen(old, new, 1);
        assert_ne!(SOURCE, mutant);
        assert!(monge_schedule::certificate_definition(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn exact_schedule_checks_every_column_and_the_mode() -> Result<(), String> {
    let def = monge_schedule::schedule_definition(SOURCE)?;
    assert!(
        def.contains("rust_monge_full scan = [scan 0 0 3, scan 1 0 3, scan 2 0 3, scan 3 0 3]")
    );
    assert_ne!(
        def,
        monge_schedule::schedule_definition(&SOURCE.replacen(
            "row_minimum(0, 0, 3)",
            "row_minimum(0, 0, 2)",
            1
        ))?
    );
    assert!(
        monge_schedule::schedule_definition(&SOURCE.replace("if !certified", "if certified"))
            .is_err()
    );
    Ok(())
}

#[test]
fn packed_minimum_rejects_lost_ties_and_swapped_receivers() -> Result<(), String> {
    let expected = monge_schedule::packed_selection(SOURCE)?;
    assert_eq!(
        monge_schedule::packed_selection(&SOURCE.replace("\r\n", "\n"))?,
        expected
    );
    for (before, after) in [
        ("row * 4 + col", "col * 4 + row"),
        ("&mut probes, certified", "&mut probes, true"),
        ("output_cost == minimum", "output_cost != minimum"),
        ("!factors[1]", "!factors[0]"),
        ("witnesses |= left", "witnesses = left"),
        ("for output in 0..4", "for output in 0..3"),
    ] {
        let changed = SOURCE.replacen(before, after, 1);
        assert_ne!(changed, SOURCE);
        assert!(
            monge_schedule::packed_selection(&changed).is_err(),
            "{before}"
        );
    }
    Ok(())
}
