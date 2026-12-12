#[path = "proof_rust_import/gc_backoff.rs"]
mod gc_backoff;
#[allow(dead_code, reason = "Only shared method extraction is used")]
#[path = "proof_rust_import/gc_reserved.rs"]
mod gc_reserved;

#[test]
fn retry_control_rejects_mutated_guards_and_restoration() -> Result<(), String> {
    let retry = include_str!("../src/hashlife/session/pressure_retry.rs");
    let session = include_str!("../src/hashlife/session.rs");
    gc_backoff::translate(retry, session)?;
    for (from, to) in [
        ("previous - 1", "previous + 1"),
        ("pressure_denied", "coverage_complete"),
        ("self.current_root.is_some()", "self.current_root.is_none()"),
        (
            "self.engine.record_retained_root(root);",
            "self.engine.retained_roots.clear();",
        ),
    ] {
        let changed = retry.replace(from, to);
        assert_ne!(changed, retry);
        assert!(gc_backoff::translate(&changed, session).is_err());
    }
    for (from, to) in [
        ("step_exp > 0", "step_exp >= 0"),
        ("if !stop_after_segment", "if stop_after_segment"),
        (
            "retry_step_cap = self.pressure_retry_next_cap(step_exp);",
            "retry_step_cap = step_exp;",
        ),
        (
            "self.reclaim_failed_jump();",
            "self.clear_cached_samples();",
        ),
    ] {
        let changed = session.replace(from, to);
        assert_ne!(changed, session);
        assert!(gc_backoff::translate(retry, &changed).is_err());
    }
    Ok(())
}
