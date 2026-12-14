#[path = "../proof_rust_import/separator/candidate_four_tick.rs"]
mod candidate_four_tick;

#[test]
fn four_tick_wrapper_rejects_horizon_and_join_mutants() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/separator_candidate.rs");
    let original = candidate_four_tick::translate(source)?;
    assert!(original.contains("rust_candidate_four_tick"));
    for (before, after) in [
        (
            "separator_center_16_candidate(joined_step(joined_step(words)), 2)",
            "separator_center_16_candidate(joined_step(words), 2)",
        ),
        (
            "separator_center_16_candidate(joined_step(joined_step(words)), 2)",
            "separator_center_16_candidate(joined_step(joined_step(words)), 1)",
        ),
        ("pub(super) fn four_tick_center", "pub fn four_tick_center"),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(source, changed, "missing {before}");
        assert!(
            candidate_four_tick::translate(&changed).is_err(),
            "{before}"
        );
    }
    Ok(())
}
