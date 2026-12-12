#[path = "proof_rust_import/mod.rs"]
#[allow(dead_code, reason = "Only the FAQ schedule importer is exercised here")]
mod import;

#[test]
fn faq_complete_schedule_rejects_hidden_updates_and_impure_guards() -> Result<(), String> {
    let source = include_str!("../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = import::faq_schedule::translate(source)?;
    let formatted = source.replacen("if work > budget", "if /* budget */ work > budget", 1);
    assert_eq!(original, import::faq_schedule::translate(&formatted)?);
    for (before, after) in [
        ("if work > budget {", "if work > budget || read(0, 0) {"),
        ("if work > budget {", "if work >= budget {"),
        ("if !valid_chart(demand) {", "if false {"),
        (
            "!required[0][usize::from(position.1) * 16 + usize::from(position.0)]",
            "required[0][usize::from(position.1) * 16 + usize::from(position.0)]",
        ),
        ("factors.checked_mul(18)?", "factors.checked_mul(17)?"),
        (
            "    Some(Observations {",
            "    current.fill(0);\n    Some(Observations {",
        ),
        ("values: observations,", "values: [[0; 2]; 2],"),
        ("current = next;", "current = [0; 256];"),
        (
            "observations[tick / 2 - 1][i] = next[",
            "observations[tick / 2 - 1][i] = current[",
        ),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(changed, source);
        assert!(
            import::faq_schedule::translate(&changed).is_err(),
            "{before}"
        );
    }
    Ok(())
}
