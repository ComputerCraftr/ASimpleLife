#[path = "../proof_rust_import/encoded/encoded_source.rs"]
mod encoded_source;

const SOURCE: &str = include_str!("../../src/hashlife/scheduler/packed_parent/through_glider.rs");

#[test]
fn importer_checks_complete_source_admission() -> Result<(), String> {
    let original = encoded_source::render(SOURCE)?;
    assert!(original.contains("definition rust_source_authenticate"));
    let formatting = SOURCE.replacen("words == expected", "words /* source */ == expected", 1);
    assert_eq!(original, encoded_source::render(&formatting)?);
    let renamed = SOURCE.replace("marker_x", "probe_x");
    assert_eq!(original, encoded_source::render(&renamed)?);
    for (before, after) in [
        ("words == expected", "words != expected"),
        ("px + x + shift - 8", "px + x + shift - 7"),
        ("put(&mut crop, 2", "put(&mut crop, 4"),
        ("8 => 2,", "8 => 1,"),
        ("let mask = authenticate(words)?;", "let mask = 1;"),
        ("words == expected", "words[0] == expected[0]"),
        ("px + 1", "px + 2"),
        ("mask |= 1 << i", "mask ^= 1 << i"),
        (
            "put(&mut expected, 4, px + x, py + y)",
            "put(&mut expected, 4, px + y, py + x)",
        ),
        (
            "1_u64 << ((y % 8) * 8 + x % 8)",
            "1_u64 << ((x % 8) * 8 + y % 8)",
        ),
        ("fn authenticate(", "#[cfg(test)] fn authenticate("),
    ] {
        let mutant = SOURCE.replacen(before, after, 1);
        assert_ne!(mutant, SOURCE);
        assert!(
            encoded_source::render(&mutant).is_err(),
            "mutant admitted: {before}"
        );
    }
    Ok(())
}
