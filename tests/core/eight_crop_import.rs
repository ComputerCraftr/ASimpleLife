#[path = "../proof_rust_import/packed/eight_crop.rs"]
mod eight_crop;

#[test]
fn packed_eight_crop_rejects_schedule_and_geometry_mutations() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/eight_crop.rs");
    let original = eight_crop::translate(source)?;
    assert!(original.contains("rust_eight_crop"));
    for (before, after) in [
        (
            "words.as_chunks::<4>().0.iter().enumerate()",
            "words.as_chunks::<8>().0.iter().enumerate()",
        ),
        ("for _ in 0..4", "for _ in 0..3"),
        ("for i in 1..33", "for i in 0..33"),
        (
            "next_row(scratch[i - 1], scratch[i], scratch[i + 1])",
            "next_row(rows[i - 1], rows[i], rows[i + 1])",
        ),
        ("1 + q % 2", "q % 2"),
        ("9 + 8 * (q / 2) + y", "8 + 8 * (q / 2) + y"),
        (
            "(n2 ^ s2 ^ horizontal ^ carry)",
            "(n2 | s2 | horizontal | carry)",
        ),
        ("twos & (ones | center)", "twos & ones"),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(changed, source, "{before}");
        assert!(eight_crop::translate(&changed).is_err(), "{before}");
    }
    Ok(())
}
