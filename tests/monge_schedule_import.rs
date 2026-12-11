#[path = "proof_rust_import/monge_schedule.rs"]
mod monge_schedule;

const SOURCE: &str =
    include_str!("../src/hashlife/scheduler/packed_parent/deep_constraint/monge.rs");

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
