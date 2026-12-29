//! Acceptance of the checked-out physical packet source.
use asl_proof_import::packet_source;

const SOURCE: &str = crate::proof_donors::WIDE_MITER_SOURCE.source;

#[test]
fn packet_source_imports_production_port_geometry() -> Result<(), String> {
    let (independent, correlated) = packet_source::extract_ports(SOURCE)?;
    assert_eq!(independent, [9, 14, 49, 54]);
    assert_eq!(correlated, [9, 10, 49, 54]);
    Ok(())
}

#[test]
fn packet_compact_source_import_rejects_guard_and_word_mutations() -> Result<(), String> {
    let original = packet_source::translate(SOURCE)?;
    assert!(original.contains("definition packet_compact_admit"));
    assert!(original.contains("definition packet_compact_word"));
    for (before, after) in [
        (
            "((left ^ right) >> bit) & 1 != 0",
            "((left & right) >> bit) & 1 != 0",
        ),
        (
            "fixed[side].iter_mut().enumerate()",
            "fixed[0].iter_mut().enumerate()",
        ),
        ("*fixed_output = eval(false)", "*fixed_output = eval(true)"),
        ("left: joint[0],", "left: joint[1],"),
        ("unary_right: unary[1],", "unary_right: unary[0],"),
        ("words: [left, right]", "words: [right, left]"),
        ("let word = self.words[side];", "let word = self.words[0];"),
        ("let ports = self.ports;", "let ports = PORTS;"),
    ] {
        let changed = SOURCE.replacen(before, after, 1);
        assert_ne!(changed, SOURCE, "missing packet mutation: {before}");
        assert!(
            packet_source::translate(&changed).is_err(),
            "accepted packet mutation: {after}"
        );
    }
    Ok(())
}
