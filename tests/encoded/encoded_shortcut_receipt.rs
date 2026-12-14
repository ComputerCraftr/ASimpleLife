#[path = "../proof_rust_import/encoded/encoded_shortcut_receipt.rs"]
mod encoded_shortcut_receipt;

const SOURCE: &str = include_str!("../../src/hashlife/scheduler/packed_parent/through_mask.rs");

#[test]
fn shortcut_receipt_and_fallback_reject_semantic_mutations() -> Result<(), String> {
    let original = encoded_shortcut_receipt::render(SOURCE)?;
    assert!(original.contains("definition rust_shortcut_selected"));
    let formatted = SOURCE.replacen(
        "(first_value + delta2).rem_euclid(8)",
        "(first_value /* carry */ + delta2).rem_euclid(8)",
        1,
    );
    assert_eq!(original, encoded_shortcut_receipt::render(&formatted)?);
    for (before, after) in [
        (
            "(first_value + delta2).rem_euclid(8)",
            "(i16::try_from(demand.prior).ok()? + delta2).rem_euclid(8)",
        ),
        (
            "let selected = 1_u16 << source_mask;",
            "let selected = 1_u16 << (source_mask ^ 1);",
        ),
        ("p & selected != 0", "p & selected == 0"),
        (
            "let second_no_hit = first_no_hit & !(p2 ^ n2);",
            "let second_no_hit = !(p2 ^ n2);",
        ),
        ("if values[0] != 0", "if values[0] == 0"),
        ("Some([a, b, (a + b) % 12])", "Some([a, b, (a + b) % 4])"),
        (".map(|hit| (hit, true))", ".map(|hit| (hit, false))"),
        (
            "through_glider::first_hit(words, demand).map(|hit| (hit, false))",
            "through_glider::first_hit(words, demand).map(|hit| (hit, true))",
        ),
        (
            "[0xaaaa, 0xcccc, 0xf0f0, 0xff00]",
            "[0xcccc, 0xaaaa, 0xf0f0, 0xff00]",
        ),
    ] {
        let mutant = SOURCE.replacen(before, after, 1);
        assert_ne!(mutant, SOURCE, "fixture missing: {before}");
        assert!(
            encoded_shortcut_receipt::render(&mutant).is_err(),
            "accepted mutant: {before}"
        );
    }
    Ok(())
}
