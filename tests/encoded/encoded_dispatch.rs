#[path = "../proof_rust_import/spatial/spatial_method.rs"]
mod spatial_method;
const LEAF: &str = include_str!("../../src/hashlife/node/packed_leaf.rs");
#[path = "../support/donor_mutation.rs"]
mod donor_mutation;
#[path = "../proof_rust_import/encoded/encoded_dispatch.rs"]
mod encoded_dispatch;

const SOURCE: &str = include_str!("../../src/hashlife/scheduler/packed_parent.rs");
const DEEP: &str = include_str!("../../src/hashlife/scheduler/packed_parent/deep_constraint.rs");

#[test]
fn importer_checks_exact_encoded_caller_and_physical_tile_order() -> Result<(), String> {
    let original = check(SOURCE, DEEP, LEAF)?;
    let alternate = check(
        &donor_mutation::alternate_endings(SOURCE),
        &donor_mutation::alternate_endings(DEEP),
        &donor_mutation::alternate_endings(LEAF),
    )?;
    assert_eq!(original, alternate);
    Ok(())
}

fn check(source: &str, deep: &str, leaf: &str) -> Result<String, String> {
    let original = encoded_dispatch::render(source, deep, leaf)?;
    assert!(original.contains("definition rust_encoded_dispatch"));
    assert!(original.contains("definition rust_encoded_preflight_refuses"));
    assert!(original.contains("definition rust_encoded_assembled_words"));
    let formatted = donor_mutation::mutate_once(
        source,
        "words[y * 4 + x] = word;",
        "words [ y * 4 + x ] = word ;",
    );
    assert_eq!(original, encoded_dispatch::render(&formatted, deep, leaf)?);
    for (before, after) in [
        (
            "self.packed_level_three_word(child);",
            "self.packed_level_three_word(node);",
        ),
        ("words[y * 4 + x] = word;", "words[x * 4 + y] = word;"),
        (
            "let y = (quadrant / 2) * 2 + local / 2;",
            "let y = (quadrant / 2) * 2 + local % 2;",
        ),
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
        (
            "demand.physical_seam != [0, 1, 2, 3]",
            "demand.physical_seam == [0, 1, 2, 3]",
        ),
        ("demand.prior == 0", "demand.prior != 0"),
        (
            "demand.prior >= demand.modulus",
            "demand.prior > demand.modulus",
        ),
    ] {
        let mutant = donor_mutation::mutate_once(source, before, after);
        assert!(
            encoded_dispatch::render(&mutant, deep, leaf).is_err(),
            "accepted mutant: {before}"
        );
    }
    for (before, after) in [
        ("prefix.words[0].reverse_bits()", "prefix.words[0]"),
        ("swap(columns, 8,", "swap(columns, 4,"),
        ("0x00f0_00f0_00f0_00f0", "0x00f0_00f0_00f0_0000"),
        ("word ^ moved ^", "word | moved ^"),
    ] {
        let mutant = leaf.replace(before, after);
        assert_ne!(mutant, leaf);
        assert!(encoded_dispatch::render(source, deep, &mutant).is_err());
    }
    let bound = donor_mutation::mutate_once(
        deep,
        "VALUE_READ_BOUND: usize = 20_000",
        "VALUE_READ_BOUND: usize = 19_999",
    );
    assert!(encoded_dispatch::render(source, &bound, leaf).is_err());
    Ok(original)
}

#[test]
fn direct_chart_callees_are_source_bound() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/through_glider.rs");
    let expected = encoded_dispatch::render_direct_admission(source)?;
    assert!(expected.contains("rust_encoded_bounded_admission"));
    assert!(expected.contains("rust_encoded_sector_admission"));
    let alternate = donor_mutation::alternate_endings(source);
    for donor in [source, alternate.as_str()] {
        assert_eq!(expected, encoded_dispatch::render_direct_admission(donor)?);
        for (before, after) in [
            ("(0..4_u8).any(|rotation|", "(0..3_u8).any(|rotation|"),
            (
                "if chart_is_dihedral(frame) {",
                "if !chart_is_dihedral(frame) {",
            ),
            ("Some(frame)\n    } else", "None\n    } else"),
            ("Some([a, b, (a + b) % 12])", "Some([b, a, (a + b) % 12])"),
        ] {
            let changed = donor_mutation::mutate_once(donor, before, after);
            assert!(encoded_dispatch::render_direct_admission(&changed).is_err());
        }
    }
    Ok(())
}
