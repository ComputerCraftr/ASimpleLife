#[path = "proof_rust_import/spatial_method.rs"]
mod spatial_method;
const LEAF: &str = include_str!("../src/hashlife/node/packed_leaf.rs");
#[path = "proof_rust_import/encoded_dispatch.rs"]
mod encoded_dispatch;

const SOURCE: &str = include_str!("../src/hashlife/scheduler/packed_parent.rs");
const DEEP: &str = include_str!("../src/hashlife/scheduler/packed_parent/deep_constraint.rs");

#[test]
fn importer_checks_exact_encoded_caller_and_physical_tile_order() -> Result<(), String> {
    let original = encoded_dispatch::render(SOURCE, DEEP, LEAF)?;
    assert!(original.contains("definition rust_encoded_dispatch"));
    let formatted = SOURCE.replacen(
        "words[y * 4 + x] = word;",
        "words [ y * 4 + x ] = word ;",
        1,
    );
    assert_eq!(original, encoded_dispatch::render(&formatted, DEEP, LEAF)?);
    for (before, after) in [
        (
            "self.packed_level_three_word(child);",
            "self.packed_level_three_word(node);",
        ),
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
        let mutant = SOURCE.replacen(before, after, 1);
        assert_ne!(mutant, SOURCE, "fixture missing: {before}");
        assert!(
            encoded_dispatch::render(&mutant, DEEP, LEAF).is_err(),
            "accepted mutant: {before}"
        );
    }
    for (before, after) in [
        ("prefix.words[0].reverse_bits()", "prefix.words[0]"),
        ("swap(columns, 8,", "swap(columns, 4,"),
        ("0x00f0_00f0_00f0_00f0", "0x00f0_00f0_00f0_0000"),
        ("word ^ moved ^", "word | moved ^"),
    ] {
        let mutant = LEAF.replace(before, after);
        assert_ne!(mutant, LEAF);
        assert!(encoded_dispatch::render(SOURCE, DEEP, &mutant).is_err());
    }
    let bound = DEEP.replacen(
        "VALUE_READ_BOUND: usize = 20_000",
        "VALUE_READ_BOUND: usize = 19_999",
        1,
    );
    assert_ne!(bound, DEEP);
    assert!(encoded_dispatch::render(SOURCE, &bound, LEAF).is_err());
    Ok(())
}
