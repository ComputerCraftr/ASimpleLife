#[path = "proof_rust_import/mod.rs"]
#[allow(dead_code, reason = "Only the SAT caller importer is exercised here")]
mod import;

#[test]
fn sat_caller_import_tracks_guard_and_refuses_changed_flow() -> Result<(), String> {
    let source = include_str!("../src/hashlife/scheduler/packed_parent.rs");
    let original = import::sat_caller::translate(source)?;
    let changed = source.replacen(
        "centered_crop(self.packed_parent_words(node), 4, scalar)",
        "centered_crop(self.packed_parent_words(node), 3, scalar)",
        1,
    );
    assert_ne!(source, changed);
    assert_ne!(original, import::sat_caller::translate(&changed)?);
    for (before, after) in [
        (
            "(1..=16).contains(&self.node_columns.population(node))",
            "(1..16).contains(&self.node_columns.population(node))",
        ),
        (
            "let result = tile_node(self, crop, 8);",
            "let result = tile_node(self, crop, 4);",
        ),
        (
            "closed_action::centered_crop(self.packed_parent_words(node), 4, scalar)?",
            "closed_action::centered_crop(self.packed_parent_words(node), 4, scalar).unwrap()",
        ),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(changed, source);
        assert!(import::sat_caller::translate(&changed).is_err());
    }
    Ok(())
}
