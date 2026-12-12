#[path = "proof_rust_import/mod.rs"]
#[allow(dead_code, reason = "Only the SAT caller importer is exercised here")]
mod import;
#[path = "support/donor_mutation.rs"]
mod donor_mutation;

#[test]
fn sat_caller_import_tracks_guard_and_refuses_changed_flow() -> Result<(), String> {
    let source = include_str!("../src/hashlife/scheduler/packed_parent.rs");
    let other = donor_mutation::alternate_endings(source);
    assert_eq!(check_sat_caller(source)?, check_sat_caller(&other)?);
    Ok(original)
}

fn check_sat_caller(source: &str) -> Result<String, String> {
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
            "self.try_packed_parent_h1(node, step_exp)\n    }",
            "None\n    }",
        ),
        (
            "        if step_exp == 2\n            && self.node_columns.level(node) == 4\n            && (1..=16)",
            "        return None;\n        if step_exp == 2\n            && self.node_columns.level(node) == 4\n            && (1..=16)",
        ),
        (
            "&& step_exp == 1\n            && self.node_columns.level(node) == 4",
            "&& step_exp == 2\n            && self.node_columns.level(node) == 4",
        ),
        (
            "&& step_exp == 2\n            && self.node_columns.level(node) == 5",
            "&& step_exp == 2\n            && self.node_columns.level(node) == 4",
        ),
        (
            "if ordered && step_exp <= 1 && self.node_columns.level(node) == 4",
            "if ordered && step_exp <= 2 && self.node_columns.level(node) == 4",
        ),
        (
            "if !packed || self.node_columns.level(node) != 3 || step_exp != 0",
            "if !packed || self.node_columns.level(node) != 3 || step_exp != 2",
        ),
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
        let changed = donor_mutation::mutate_once(source, before, after);
        assert!(import::sat_caller::translate(&changed).is_err());
    }
    Ok(original)
}
