use asl_proof_import::bf_read;

#[test]
fn paired_readout_rejects_phase_geometry_and_protocol_mutants() -> Result<(), String> {
    let source = include_str!("../../src/bf/qft_read.rs");
    let expected = bf_read::translate(source)?;
    assert!(expected.contains("rust_bf_readout"));
    assert!(expected.contains("rust_bf_public_receipt"));
    let formatted = source.replacen("for i in 0..16", "for i in /* scan */ 0..16", 1);
    assert_ne!(source, formatted);
    assert_eq!(expected, bf_read::translate(&formatted)?);
    for (before, after) in [
        ("35_328", "35_327"),
        (
            "session.load_macrocell_reader(stream)",
            "session.load_binary_snapshot_reader(stream)",
        ),
        (
            "session.load_binary_snapshot_reader(stream)",
            "session.load_macrocell_reader(stream)",
        ),
        (
            "decode(session.generation(), |x, y| session.sample_cell(x, y))",
            "decode(0, |x, y| session.sample_cell(x, y))",
        ),
        ("Cursor::new(header).chain(reader)", "reader"),
        (
            "|x, y| session.sample_cell(x, y)",
            "|x, y| session.sample_cell(y, x)",
        ),
        (
            "_ => return Err(\"QFT RAM readback requires a Macrocell or native binary board\".into())",
            "_ => session.load_binary_snapshot_reader(stream)",
        ),
        ("const PITCH: i64 = 2048", "const PITCH: i64 = 2049"),
        ("337 + 376", "337 + 375"),
        ("239 + 536", "239 + 535"),
        ("for i in 0..16", "for i in 0..15"),
        (
            "cell(x + PITCH, y) != Some(a)",
            "cell(x + PITCH, y) == Some(a)",
        ),
        ("u16::from(!a)", "u16::from(a)"),
        ("value << 1", "value >> 1"),
        ("word(3)?", "word(2)?"),
        ("input > 255", "input >= 255"),
        ("ready > 1", "ready > 2"),
        ("generation / PERIOD", "generation % PERIOD"),
        (
            "generation / PERIOD,\n        pc == u16::MAX",
            "generation / PERIOD,\n        pc != u16::MAX",
        ),
        (
            "pc == u16::MAX && ready != 1",
            "pc == u16::MAX && ready == 1",
        ),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(source, changed, "missing mutant {before}");
        assert!(
            bf_read::translate(&changed).is_err(),
            "accepted mutant {before}"
        );
    }
    Ok(())
}
