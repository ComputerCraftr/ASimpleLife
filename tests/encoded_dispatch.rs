#[path = "support/donor_mutation.rs"]
mod donor_mutation;
#[path = "proof_rust_import/encoded_dispatch.rs"]
mod encoded_dispatch;

const SOURCE: &str = include_str!("../src/hashlife/scheduler/packed_parent.rs");
const DEEP: &str = include_str!("../src/hashlife/scheduler/packed_parent/deep_constraint.rs");

#[test]
fn importer_checks_exact_encoded_caller_and_physical_tile_order() -> Result<(), String> {
    let original = check(SOURCE, DEEP)?;
    let alternate = check(
        &donor_mutation::alternate_endings(SOURCE),
        &donor_mutation::alternate_endings(DEEP),
    )?;
    assert_eq!(original, alternate);
    Ok(())
}

fn check(source: &str, deep: &str) -> Result<String, String> {
    let original = encoded_dispatch::render(source, deep)?;
    assert!(original.contains("definition rust_encoded_dispatch"));
    let formatted = donor_mutation::mutate_once(
        source,
        "words[y * 4 + x] = word;",
        "words [ y * 4 + x ] = word ;",
    );
    assert_eq!(original, encoded_dispatch::render(&formatted, deep)?);
    for (before, after) in [
        ("words[y * 4 + x] = word;", "words[x * 4 + y] = word;"),
        (
            "let x = (quadrant % 2) * 2 + local % 2;",
            "let x = (quadrant % 2) * 2 + local / 2;",
        ),
        (
            "self.node_columns.level(node) != 5",
            "self.node_columns.level(node) != 4",
        ),
        (
            "options.read_limit < deep_constraint::VALUE_READ_BOUND",
            "options.read_limit > deep_constraint::VALUE_READ_BOUND",
        ),
        (
            "let result = (through_glider::first_hit(words, demand)?, false);\n        if self.arena_epoch != epoch",
            "let result = (through_glider::first_hit(words, demand)?, false);\n        if self.arena_epoch == epoch",
        ),
        (
            "through_mask::first_hit_or_fallback(words, demand)?",
            "through_mask::first_hit(words, demand).map(|hit| (hit, true))?",
        ),
        (
            "let words = self.packed_level_five_words(node);",
            "let words = [0_u64; 16];",
        ),
    ] {
        let mutant = donor_mutation::mutate_once(source, before, after);
        assert!(
            encoded_dispatch::render(&mutant, deep).is_err(),
            "accepted mutant: {before}"
        );
    }
    let bound = donor_mutation::mutate_once(
        deep,
        "VALUE_READ_BOUND: usize = 20_000",
        "VALUE_READ_BOUND: usize = 19_999",
    );
    assert!(encoded_dispatch::render(source, &bound).is_err());
    Ok(original)
}
