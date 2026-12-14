#[path = "../proof_rust_import/faq/faq_reader.rs"]
mod faq_reader;

#[test]
fn physical_reader_rejects_quadrant_and_bounds_mutations() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/node.rs");
    let expected = faq_reader::translate(source)?;
    assert!(expected.contains("rust_faq_node_sample"));
    for (before, after) in [
        ("relative_x >= size", "relative_x > size"),
        (
            "i128::from(x) - i128::from(origin_x)",
            "i128::from(x) + i128::from(origin_x)",
        ),
        (
            "i128::from(y) - i128::from(origin_y)",
            "i128::from(y) - i128::from(origin_x)",
        ),
        ("relative_y < 0", "relative_y <= 0"),
        (
            "let half = 1_i128 << (level - 1)",
            "let half = 1_i128 << level",
        ),
        (
            "let east = relative_x >= half",
            "let east = relative_x > half",
        ),
        (
            "let south = relative_y >= half",
            "let south = relative_y > half",
        ),
        (
            "usize::from(south) * 2 + usize::from(east)",
            "usize::from(east) * 2 + usize::from(south)",
        ),
        ("relative_x -= half", "relative_x += half"),
        (
            "self.node_columns.population(node) == 0",
            "self.node_columns.population(node) != 0",
        ),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(changed, source, "missing {before}");
        assert!(faq_reader::translate(&changed).is_err(), "{before}");
    }
    Ok(())
}
