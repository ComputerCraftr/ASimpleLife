use asl_proof_import::faq_session;

#[test]
fn public_session_caller_rejects_budget_epoch_and_reader_mutations() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/faq_demand.rs");
    let original = faq_session::translate(source)?;
    assert!(original.contains("rust_faq_session_caller"));
    let formatted = source.replacen(
        "budget.checked_sub(node_visit_bound)?",
        "budget /* debit */ .checked_sub(node_visit_bound)?",
        1,
    );
    assert_ne!(source, formatted);
    assert_eq!(original, faq_session::translate(&formatted)?);
    let formatted_path = source.replacen(
        "faq_four_tick::solve",
        "faq_four_tick /* chart */ :: solve",
        1,
    );
    assert_ne!(source, formatted_path);
    assert_eq!(original, faq_session::translate(&formatted_path)?);
    for (before, after) in [
        ("memo: None,", "memo: Some(value),"),
        ("faq_four_tick::solve", "other_module::solve"),
        (
            "if !faq_four_tick::valid_chart(demand)",
            "if faq_four_tick::valid_chart(demand)",
        ),
        (
            "sample_chart(self.session, origin).ok()?",
            "sample_chart(self.session, (0,0)).ok()?",
        ),
        (
            "checked_sub(node_visit_bound)?",
            "checked_add(node_visit_bound)?",
        ),
        (
            "checked_add(node_visit_bound)?",
            "checked_sub(node_visit_bound)?",
        ),
        ("memo.epoch == epoch", "memo.epoch != epoch"),
        ("memo.chart_origin == origin", "memo.chart_origin != origin"),
        (
            "self.engine.arena_epoch != epoch",
            "self.engine.arena_epoch == epoch",
        ),
        ("origin.0.checked_add(15)?", "origin.0.checked_add(14)?"),
        ("origin.0 + Coord::from(x)", "origin.0 + Coord::from(y)"),
        ("poll_advance_cancellation()", "other_poll()"),
    ] {
        let mutant = source.replace(before, after);
        assert_ne!(source, mutant, "missing mutation target: {before}");
        assert!(
            faq_session::translate(&mutant).is_err(),
            "accepted mutation: {before}"
        );
    }
    Ok(())
}

#[test]
fn public_sampler_rejects_changed_root_origin_and_reader() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/conversion.rs");
    let original = faq_session::translate_sample_cell(source)?;
    let formatted = source.replacen(
        "let root = self.current_root?;",
        "let root = /* snapshot */ self.current_root?;",
        1,
    );
    assert_eq!(original, faq_session::translate_sample_cell(&formatted)?);
    for (before, after) in [
        (
            "let root = self.current_root?;",
            "let root = self.other_root?;",
        ),
        (
            "self.current_origin_x, self.current_origin_y, x, y",
            "self.current_origin_y, self.current_origin_x, x, y",
        ),
        ("node_cell_alive(root,", "other_reader(root,"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(mutant, source);
        assert!(faq_session::translate_sample_cell(&mutant).is_err());
    }
    Ok(())
}
