#[path = "../proof_rust_import/d4/d4_task_frame.rs"]
mod d4_task_frame;

#[test]
fn task_frame_publication_and_fallback_are_source_bound() -> Result<(), String> {
    let results = include_str!("../../src/hashlife/canonical/results.rs");
    let flush = include_str!("../../src/hashlife/scheduler/flush.rs");
    let expected = d4_task_frame::translate(results, flush)?;
    assert!(expected.contains("rust_task_frame_single"));
    for (before, after) in [
        (
            "if packed_input.symmetry == Symmetry::Identity",
            "if packed_input.symmetry != Symmetry::Identity",
        ),
        (
            "lane.canonical_entry = packed_input;",
            "lane.canonical_entry = empty_entry;",
        ),
        (
            "if !lane.key.symmetry_admitted",
            "if lane.key.symmetry_admitted",
        ),
        (
            "if lane.unique_input_index != usize::MAX",
            "if lane.unique_input_index == usize::MAX",
        ),
    ] {
        let changed = results.replacen(before, after, 1);
        assert_ne!(changed, results, "missing {before}");
        assert!(
            d4_task_frame::translate(&changed, flush).is_err(),
            "{before}"
        );
    }
    let start = results
        .find("fn insert_canonical_jump_result(")
        .ok_or("missing single publication")?;
    let mut changed = results.to_owned();
    let before = "symmetry: Symmetry::Identity";
    let offset = changed[start..]
        .find(before)
        .ok_or("missing single frame")?
        + start;
    changed.replace_range(
        offset..offset + before.len(),
        "symmetry: Symmetry::Rotate90",
    );
    assert!(d4_task_frame::translate(&changed, flush).is_err());
    let changed = flush.replacen(
        "let physical = self.node_columns.packed_key(lane_state.result)",
        "let physical = self.node_columns.packed_key(lane_state.fallback)",
        1,
    );
    assert_ne!(changed, flush);
    assert!(d4_task_frame::translate(results, &changed).is_err());
    let changed = flush.replacen(
        "(physical, provisional.physical_to_owner.inverse())",
        "(physical, provisional.physical_to_owner)",
        1,
    );
    assert_ne!(changed, flush);
    assert!(d4_task_frame::translate(results, &changed).is_err());
    Ok(())
}
