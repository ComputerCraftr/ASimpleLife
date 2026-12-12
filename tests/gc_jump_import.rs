#[path = "proof_rust_import/mod.rs"]
mod import;

#[test]
fn committed_jump_import_rejects_changed_guards() {
    let collection = include_str!("../src/hashlife/session/collection.rs");
    let owner = include_str!("../src/hashlife/session/collection/tail_advance.rs");
    let errors = include_str!("../src/hashlife/session/collection/advance_error.rs");
    let session = include_str!("../src/hashlife/session.rs");
    let cancellation = include_str!("../src/hashlife/session/cancellation.rs");
    let translate = import::gc_jump::translate;
    assert!(translate(collection, owner, errors, session, cancellation).is_ok());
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
    let changed = errors.replace(
        "reached.saturating_sub(start)",
        "reached.saturating_add(start)",
    );
    assert_ne!(changed, errors);
    assert!(translate(collection, owner, &changed, session, cancellation).is_err());
}
