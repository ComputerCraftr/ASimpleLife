use asl_proof_import::gc_jump;

#[test]
fn short_continuation_source_projection_requires_the_actual_guards() -> Result<(), String> {
    let stream = include_str!("../../src/hashlife/session/collection/reserved_step.rs");
    let owner = include_str!("../../src/hashlife/session/collection/tail_advance.rs");
    let projection = asl_proof_import::gc_short_continuation::translate(stream, owner)?;
    assert!(projection.contains("rust_short_continuation"));
    assert!(
        asl_proof_import::gc_short_continuation::translate("fn unsupported() {}", owner).is_err()
    );
    assert!(
        asl_proof_import::gc_short_continuation::translate(stream, "fn unsupported() {}").is_err()
    );
    Ok(())
}

#[test]
fn committed_jump_import_rejects_changed_guards() -> Result<(), String> {
    let collection = include_str!("../../src/hashlife/session/collection/jump_entry.rs");
    let owner = include_str!("../../src/hashlife/session/collection/tail_advance.rs");
    let errors = include_str!("../../src/hashlife/session/collection/advance_error.rs");
    let session = include_str!("../../src/hashlife/session.rs");
    let cancellation = include_str!("../../src/hashlife/session/cancellation.rs");
    let translate = gc_jump::translate;
    translate(collection, owner, errors, session, cancellation)?;
    for (from, to) in [
        (
            "1_u64 << remaining.trailing_zeros()",
            "1_u64 << remaining.leading_zeros()",
        ),
        (
            "session.engine.record_retained_root(root);",
            "session.engine.retained_roots.clear();",
        ),
        (
            "session.engine.retained_roots.len() <= 1",
            "session.engine.retained_roots.len() <= 2",
        ),
    ] {
        let changed = owner.replace(from, to);
        assert_ne!(changed, owner);
        assert!(translate(collection, &changed, errors, session, cancellation).is_err());
    }
    let changed_setter = owner.replace("self.split_jumps = enabled;", "self.split_jumps = false;");
    assert_ne!(changed_setter, owner);
    assert!(translate(collection, &changed_setter, errors, session, cancellation).is_err());
    let changed = errors.replace(
        "reached.saturating_sub(start)",
        "reached.saturating_add(start)",
    );
    assert_ne!(changed, errors);
    assert!(translate(collection, owner, &changed, session, cancellation).is_err());
    Ok(())
}
