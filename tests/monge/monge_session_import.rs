#[path = "../proof_rust_import/monge/monge_session.rs"]
mod monge_session;

#[test]
fn monge_session_rejects_debit_epoch_and_reader_mutations() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/faq_demand.rs");
    let expected = monge_session::translate(source)?;
    assert!(expected.contains("rust_monge_session_node_work"));
    let start = source
        .find("fn try_monge_four_tick(")
        .ok_or("Monge caller")?;
    let end = source[start..]
        .find("fn try_monge_marked_seam(")
        .ok_or("next caller")?
        + start;
    for (before, after) in [
        ("!options.monge_marked", "options.monge_marked"),
        ("budget > options.read_limit", "budget < options.read_limit"),
        ("if demand.carry_sector", "if !demand.carry_sector"),
        ("origin.0.checked_add(15)?", "origin.0.checked_add(14)?"),
        ("origin.1.checked_add(15)?", "origin.1.checked_add(14)?"),
        ("93_usize", "92_usize"),
        ("92_usize", "91_usize"),
        (".checked_add(1)?", ".checked_add(0)?"),
        (
            "budget.checked_sub(node_work)?",
            "budget.checked_add(node_work)?",
        ),
        ("origin.0 + Coord::from(x)", "origin.0 + Coord::from(y)"),
        ("origin.1 + Coord::from(y)", "origin.1 + Coord::from(x)"),
        (
            "result.work_bound.checked_add(node_work)?",
            "result.work_bound.checked_sub(node_work)?",
        ),
        (
            "self.engine.arena_epoch != epoch",
            "self.engine.arena_epoch == epoch",
        ),
        ("self.engine.poll_advance_cancellation()", "false"),
    ] {
        let local = source[start..end]
            .find(before)
            .ok_or_else(|| format!("missing {before}"))?;
        let mut changed = source.to_owned();
        let i = start + local;
        changed.replace_range(i..i + before.len(), after);
        assert!(monge_session::translate(&changed).is_err(), "{before}");
    }
    Ok(())
}
