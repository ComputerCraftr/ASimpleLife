#[path = "proof_rust_import/encoded_masks.rs"]
mod encoded_masks;

const SOURCE: &str = include_str!("../src/hashlife/scheduler/packed_parent/through_mask.rs");

#[test]
fn imported_masks_follow_source_truth_and_routing() -> Result<(), String> {
    let original = encoded_masks::render(SOURCE)?;
    assert!(original.contains("definition rust_shortcut_truth"));
    assert!(original.contains("definition rust_shortcut_masks"));
    let formatted = SOURCE.replacen("let first_no_hit =", "let first_no_hit /* mask */ =", 1);
    assert_eq!(original, encoded_masks::render(&formatted)?);
    let renamed = SOURCE.replace("first_no_hit", "initial_mask");
    assert_eq!(original, encoded_masks::render(&renamed)?);
    let changed_truth = SOURCE.replacen("0xaaaa", "0xaaab", 1);
    assert_ne!(original, encoded_masks::render(&changed_truth)?);
    for (before, after) in [
        ("demand.modulus != 8", "demand.modulus != 4"),
        (
            "demand.covector != [1, -1, 0, 0]",
            "demand.covector != [1, 0, -1, 0]",
        ),
        (
            "usize::from(*first.first()?)",
            "usize::from(*second.first()?)",
        ),
        (
            "usize::from(*first.get(usize::from(*second.first()?))?)",
            "usize::from(*second.get(usize::from(*first.first()?))?)",
        ),
        ("1 => !p & n", "1 if false => !p & n"),
        ("1 => !p & n", "1 => p & n"),
        ("7 => p & !n", "7 => !p & n"),
        ("first_no_hit & !(p2 ^ n2)", "first_no_hit | !(p2 ^ n2)"),
        ("fn first_hit(", "#[cfg(test)] fn first_hit("),
    ] {
        let mutant = SOURCE.replacen(before, after, 1);
        assert_ne!(mutant, SOURCE);
        assert!(
            encoded_masks::render(&mutant).is_err(),
            "mutant admitted: {before}"
        );
    }
    Ok(())
}
