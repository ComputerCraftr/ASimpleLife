use asl_proof_import as import;

#[test]
fn faq_fallback_import_rejects_changed_selection_and_cache() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/future/runtime/workloads/faq_four_tick.rs");
    let session = include_str!("../../src/hashlife/session/faq_demand.rs");
    check_fallback_mutations(source, session)?;
    let lf = source.replace("\r\n", "\n");
    let session_lf = session.replace("\r\n", "\n");
    if lf == source {
        check_fallback_mutations(&lf.replace('\n', "\r\n"), &session_lf.replace('\n', "\r\n"))
    } else {
        check_fallback_mutations(&lf, &session_lf)
    }
}

fn check_fallback_mutations(source: &str, session: &str) -> Result<(), String> {
    let original = import::faq_fallback::translate(source, session)?;
    assert!(original.contains("definition rust_literal_board"));
    assert!(original.contains("definition rust_literal_response_arrays"));
    let formatted = source.replacen("if chart.is_none()", "if /* cache */ chart.is_none()", 1);
    assert_eq!(
        original,
        import::faq_fallback::translate(&formatted, session)?
    );
    let mutated = session.replacen("n == 3 ||", "n == 4 ||", 1);
    assert_ne!(original, import::faq_fallback::translate(source, &mutated)?);
    for (before, after) in [
        ("faq_literal as literal", "other_literal as literal"),
        (".unwrap_or(true);", ".unwrap_or(false);"),
        ("for dy in 0..3", "for dy in 0..2"),
        ("board = next;", "next = board;"),
        ("if tick == 2 || tick == 4", "if tick == 1 || tick == 4"),
        (".zip(demand.weights)", ".zip([0, 0])"),
        ("pair[tick / 2 - 1]", "pair[0]"),
        ("run([pair[1], pair[0]])", "run(pair)"),
        ("(6, 7), (8, 7)", "(6, 7), (9, 7)"),
        (
            "board[y][x] = assignment & (1 << i) != 0",
            "board[y][x] = false",
        ),
        (
            "words[crate::hashlife::tile_layout::slot(2, x, y)]",
            "words[crate::hashlife::tile_layout::slot(2, y, y)]",
        ),
        (
            "board[y][x] = assignment & (1 << i) != 0",
            "board[x][y] = assignment & (1 << i) != 0",
        ),
        ("forward: [255; 64]", "forward: [0; 64]"),
        ("for assignment in 0_u8..64", "for assignment in 0_u8..63"),
        (
            "session.try_faq_four_tick(origin, demand, budget)",
            "session.try_faq_four_tick(origin, demand, 0)",
        ),
        ("if chart.is_none()", "if chart.is_some()"),
        (
            "sample_chart(&session, origin)?",
            "sample_chart(&session, (0, 0))?",
        ),
        (".sample_cell(px, py)", ".sample_cell(py, px)"),
        (
            "words[crate::hashlife::tile_layout::slot(2, x, y)] |=",
            "words[crate::hashlife::tile_layout::slot(2, y, y)] |=",
        ),
        (
            "literal(chart.ok_or(\"chart unavailable\")?, demand)",
            "literal(chart.ok_or(\"chart unavailable\")?, other)",
        ),
    ] {
        let workload_changed = source.replacen(before, after, 1);
        let session_changed = session.replacen(before, after, 1);
        assert!(
            workload_changed != source || session_changed != session,
            "mutation did not match {before:?}"
        );
        assert!(import::faq_fallback::translate(&workload_changed, &session_changed).is_err());
    }
    Ok(())
}
