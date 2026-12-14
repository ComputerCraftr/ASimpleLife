#[path = "../proof_rust_import/gc/gc_jump.rs"]
mod gc_jump;
#[allow(dead_code, reason = "Only the shared method lookup is needed here")]
#[path = "../proof_rust_import/gc/gc_reserved.rs"]
mod gc_reserved;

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
