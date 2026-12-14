#[path = "../proof_rust_import/mod.rs"]
#[allow(
    dead_code,
    reason = "The chart-world check reuses existing typed frontends"
)]
mod import;

#[test]
fn physical_chart_world_rejects_source_mutations() -> Result<(), String> {
    let session = include_str!("../../src/hashlife/session/faq_demand.rs");
    let point =
        include_str!("../../src/hashlife/scheduler/packed_parent/deep_constraint/faq_ai.rs");
    let faq = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let bitgrid = include_str!("../../src/bitgrid.rs");
    let original = import::faq_chart_world::translate(session, point, faq, bitgrid)?;
    assert!(original.contains("rust_faq_origin_valid"));
    let start = session.find("fn try_faq_four_tick(").ok_or("FAQ caller")?;
    for (before, after) in [
        ("origin.0.checked_add(15)?", "origin.0.checked_add(14)?"),
        ("origin.1.checked_add(15)?", "origin.1.checked_add(14)?"),
        ("origin.0 + Coord::from(x)", "origin.0 + Coord::from(y)"),
    ] {
        let mut changed = session.to_owned();
        let i = changed[start..]
            .find(before)
            .ok_or("missing caller mutation")?
            + start;
        changed.replace_range(i..i + before.len(), after);
        assert!(
            import::faq_chart_world::translate(&changed, point, faq, bitgrid).is_err(),
            "{before}"
        );
    }
    let changed = point.replacen("frame >= 8", "frame >= 7", 1);
    assert_ne!(changed, point);
    assert!(import::faq_chart_world::translate(session, &changed, faq, bitgrid).is_err());
    let changed = bitgrid.replacen("pub type Coord = i64;", "pub type Coord = i32;", 1);
    assert_ne!(changed, bitgrid);
    assert!(import::faq_chart_world::translate(session, point, faq, &changed).is_err());
    Ok(())
}
