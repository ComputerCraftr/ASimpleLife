#[path = "proof_rust_import/bf_rom.rs"]
mod bf_rom;

#[test]
fn rom_encoding_source_rejects_field_and_table_mutants() -> Result<(), String> {
    let source = include_str!("../src/bf/qft_board/layout/rom.rs");
    let original = bf_rom::translate(source)?;
    assert!(original.contains("rust_bf_rom_row"));
    let formatted = source.replacen("rev(v1, 8)", "rev( /* operand */ v1, 8)", 1);
    assert_ne!(source, formatted);
    assert_eq!(original, bf_rom::translate(&formatted)?);
    for (before, after) in [
        ("rev(op, 3)", "rev(op, 2)"),
        ("rev(v1, 8)", "rev(v1, 7)"),
        ("rev(m1, 2)", "rev(m1, 1)"),
        ("rev(v2, 16)", "rev(v2, 15)"),
        ("rev(m2, 2)", "rev(m2, 1)"),
        ("rev(v3, 8)", "rev(v3, 7)"),
        ("rev(m3, 2)", "rev(m3, 1)"),
        ("operand(parts[2], 255)", "operand(parts[2], 254)"),
        ("word.replace(' ', \"0\")", "word.replace(' ', \"1\")"),
        (
            "rev(u32::try_from(hash).map_err(|_| \"QFT hash overflow\")?, 10)",
            "rev(u32::try_from(hash).map_err(|_| \"QFT hash overflow\")?, 9)",
        ),
        (
            "groups[10..].sort_by(|a, b| b.0.cmp(&a.0))",
            "groups[10..].sort_by(|a, b| a.0.cmp(&b.0))",
        ),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(source, changed, "missing mutant {before}");
        assert!(
            bf_rom::translate(&changed).is_err(),
            "accepted mutant {before}"
        );
    }
    Ok(())
}
