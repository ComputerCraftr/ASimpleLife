#[path = "../proof_rust_import/gc/gc_backoff.rs"]
mod gc_backoff;
#[allow(dead_code, reason = "Only shared method extraction is used")]
#[path = "../proof_rust_import/gc/gc_reserved.rs"]
mod gc_reserved;

#[test]
fn retry_control_rejects_mutated_guards_and_restoration() -> Result<(), String> {
    let retry = include_str!("../../src/hashlife/session/pressure_retry.rs");
    let normalized = include_str!("../../src/hashlife/session.rs").replace("\r\n", "\n");
    let session = normalized.as_str();
    gc_backoff::translate(retry, session)?;
    for (from, to) in [
        (
            "self.engine.retained_roots.last()",
            "self.engine.retained_roots.first()",
        ),
        (
            "self.checkpoint_epoch.wrapping_add(1)",
            "self.checkpoint_epoch.wrapping_add(0)",
        ),
        (
            "self.clear_cached_samples();",
            "self.sampled_bounds = None;",
        ),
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
            "let step = 1_u64 << step_exp;",
            "let step_exp = 1; let step = 1_u64 << step_exp;",
        ),
        (
            "let step = 1_u64 << step_exp;",
            "debug_assert_eq!(retry_step_cap, 0); let step = 1_u64 << step_exp;",
        ),
        (
            "retry_step_cap = self.pressure_retry_next_cap(step_exp);",
            "retry_step_cap = step_exp;",
        ),
        (
            "self.reclaim_failed_jump();",
            "self.clear_cached_samples();",
        ),
        (
            "self.current_generation = staged_generation;",
            "self.current_generation = staged_generation; retry_step_cap = MAX_COORD_STEP_EXP;",
        ),
    ] {
        let changed = session.replace(from, to);
        assert_ne!(changed, session);
        assert!(gc_backoff::translate(retry, &changed).is_err());
    }
    let base = "let desired_step_exp = remaining.trailing_zeros().min(MAX_COORD_STEP_EXP);";
    let cap = "#[cfg(feature = \"pressure-jump-backoff\")]\n            let desired_step_exp = desired_step_exp.min(retry_step_cap);";
    let ordered = format!("{base}\n            {cap}");
    let reversed = format!("{cap}\n            {base}");
    let changed = session.replacen(&ordered, &reversed, 1);
    assert_ne!(changed, session);
    assert!(gc_backoff::translate(retry, &changed).is_err());
    Ok(())
}
