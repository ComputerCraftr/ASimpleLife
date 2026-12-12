#[allow(
    dead_code,
    reason = "Shared importer modules for focused source checks"
)]
#[path = "proof_rust_import/mod.rs"]
mod import;

#[test]
fn faq_source_masks_track_bit_and_guard_mutations() -> Result<(), String> {
    let source = include_str!("../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = import::faq_masks::translate(source)?;
    let formatted = source.replacen(
        "assignment & (1 << port)",
        "assignment /* bit */ & (1 << port)",
        1,
    );
    assert_eq!(original, import::faq_masks::translate(&formatted)?);
    for (before, after) in [("1 << port", "2 << port"), ("2..=4", "1..=4")] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(changed, source);
        assert_ne!(original, import::faq_masks::translate(&changed)?);
    }
    for (before, after) in [
        ("0_u8..64).fold", "0_u8..63).fold"),
        ("<< assignment)", ">> assignment)"),
        ("assignment.count_ones()", "assignment.leading_zeros()"),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(changed, source);
        assert!(import::faq_masks::translate(&changed).is_err());
    }
    Ok(())
}
