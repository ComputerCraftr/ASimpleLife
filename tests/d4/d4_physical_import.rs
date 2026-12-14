#[path = "../proof_rust_import/d4/d4_physical.rs"]
mod d4_physical;

#[test]
fn physical_stabilizer_and_reuse_reject_semantic_mutations() -> Result<(), String> {
    let adapters = include_str!("../../src/hashlife/canonical/d4_adapters.rs");
    let results = include_str!("../../src/hashlife/canonical/results.rs");
    let symmetry = include_str!("../../src/symmetry.rs");
    let original = d4_physical::translate(adapters, results, symmetry)?;
    assert!(original.contains("rust_d4_reuse_allowed"));
    let formatted = adapters.replacen(
        "frame.inverse().then(fixed).then(frame)",
        "frame.inverse() /* physical frame */ .then(fixed).then(frame)",
        1,
    );
    assert_ne!(adapters, formatted);
    assert_eq!(
        original,
        d4_physical::translate(&formatted, results, symmetry)?
    );
    for (before, after) in [
        (
            "frame.inverse().then(fixed).then(frame)",
            "frame.then(fixed).then(frame.inverse())",
        ),
        (
            "stabilizer & (1 << fixed.fingerprint_code()) != 0",
            "stabilizer & (1 << fixed.fingerprint_code()) == 0",
        ),
        ("|| stabilizer == 1 ||", "|| stabilizer == 0 ||"),
    ] {
        let changed = adapters.replacen(before, after, 1);
        assert_ne!(adapters, changed);
        assert!(d4_physical::translate(&changed, results, symmetry).is_err());
    }
    for (before, after) in [
        (
            "cached_result_symmetry.inverse().then(output_symmetry)",
            "output_symmetry.inverse().then(cached_result_symmetry)",
        ),
        ("self.find_node(&packed)", "None"),
        ("cached_node.or_else(|| self.find_node(&packed))", "None"),
        (
            "self.shape_stabilizer(occurrence) & (1 << (combined as u8)) != 0",
            "self.shape_stabilizer(occurrence) & (1 << (combined as u8)) == 0",
        ),
        ("return packed;", "return PackedNodeKey::default();"),
    ] {
        let changed = results.replacen(before, after, 1);
        assert_ne!(results, changed);
        assert!(d4_physical::translate(adapters, &changed, symmetry).is_err());
    }
    let changed = symmetry.replacen(
        "Self::Rotate90 => Self::Rotate270",
        "Self::Rotate90 => Self::Rotate90",
        1,
    );
    assert_ne!(symmetry, changed);
    assert!(d4_physical::translate(adapters, results, &changed).is_err());
    Ok(())
}
