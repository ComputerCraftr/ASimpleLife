use asl_proof_import::monge_session;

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
        ("!enabled", "enabled"),
        ("budget > limit", "budget < limit"),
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

#[test]
fn retained_selector_rejects_stale_weight_or_order() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/monge_cost.rs");
    assert!(monge_session::physical_frame(source)?.contains("rust_cost_values"));
    for (before, after) in [
        ("u16::from(a) + u16::from(b)", "u16::from(a) + u16::from(a)"),
        ("*v == result.minimum", "*v != result.minimum"),
        ("usize::from(entry.selector)", "0"),
        ("self.entries.fill(None);", ""),
        ("self.entries[weight_class(weights)]?", "self.entries[0]?"),
        (
            "self.columns != demand.columns",
            "self.columns == demand.columns",
        ),
        ("fn values(", "#[cfg(test)] fn values("),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(source, changed, "{before}");
        assert!(monge_session::physical_frame(&changed).is_err(), "{before}");
    }
    Ok(())
}

#[test]
fn periodic_session_reader_rejects_wrong_frame_and_fallback() -> Result<(), String> {
    let periodic = include_str!("../../src/hashlife/session/periodic_source.rs");
    let morton = include_str!("../../src/hashlife/morton.rs");
    let caller = include_str!("../../src/hashlife/session/faq_demand.rs");
    asl_proof_import::periodic_source::translate(periodic, morton)?;
    monge_session::translate(caller)?;
    let swapped = periodic.replacen(
        "source\n        .frame\n        .transform_coords(",
        "source\n        .frame.inverse()\n        .transform_coords(",
        1,
    );
    assert_ne!(swapped, periodic);
    assert_eq!(
        asl_proof_import::periodic_source::translate(&swapped, morton)
            .err()
            .as_deref(),
        Some("changed periodic source reader")
    );
    let changed = caller.replacen(
        "|x, y| super::periodic_source::read_periodic_16(words, x, y)",
        "|x, y| super::periodic_source::read_periodic_16(words, y, x)",
        1,
    );
    assert_ne!(changed, caller);
    assert_eq!(
        monge_session::translate(&changed).err().as_deref(),
        Some("Monge session source boundary changed")
    );
    Ok(())
}
