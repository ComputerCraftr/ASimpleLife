#[path = "proof_rust_import/mod.rs"]
#[allow(dead_code, reason = "Only the FAQ fallback importer is exercised here")]
mod import;

#[test]
fn faq_fallback_import_rejects_changed_selection_and_cache() -> Result<(), String> {
    let source = include_str!("../src/hashlife/future/runtime/workloads/faq_four_tick.rs");
    let original = import::faq_fallback::translate(source)?;
    let formatted = source.replacen("if chart.is_none()", "if /* cache */ chart.is_none()", 1);
    assert_eq!(original, import::faq_fallback::translate(&formatted)?);
    for (before, after) in [
        (
            "session.try_faq_four_tick(origin, demand, budget)",
            "session.try_faq_four_tick(origin, demand, 0)",
        ),
        ("if chart.is_none()", "if chart.is_some()"),
        (
            "sample_chart(&session, origin)?",
            "sample_chart(&session, (0, 0))?",
        ),
        (
            "literal(chart.ok_or(\"chart unavailable\")?, demand)",
            "literal(chart.ok_or(\"chart unavailable\")?, other)",
        ),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(changed, source);
        assert!(import::faq_fallback::translate(&changed).is_err());
    }
    Ok(())
}
