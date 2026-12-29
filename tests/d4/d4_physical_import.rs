use asl_proof_import::d4_physical;

#[test]
fn physical_stabilizer_and_reuse_reject_semantic_mutations() -> Result<(), String> {
    let adapters = include_str!("../../src/hashlife/canonical/d4_adapters.rs");
    let results = include_str!("../../src/hashlife/canonical/results.rs");
    let symmetry = include_str!("../../src/symmetry.rs");
    let snapshot = include_str!("../../src/hashlife/snapshot.rs");
    let original = d4_physical::translate(adapters, results, symmetry, snapshot)?;
    assert!(original.contains("rust_d4_reuse_allowed"));
    assert!(original.contains("rust_d4_snapshot_reuse"));
    let formatted_snapshot = snapshot.replacen("== u8::MAX", "== /* full mask */ u8::MAX", 1);
    assert_ne!(snapshot, formatted_snapshot);
    assert_eq!(
        original,
        d4_physical::translate(adapters, results, symmetry, &formatted_snapshot)?
    );
    let formatted = adapters.replacen(
        "frame.inverse().then(fixed).then(frame)",
        "frame.inverse() /* physical frame */ .then(fixed).then(frame)",
        1,
    );
    assert_ne!(adapters, formatted);
    assert_eq!(
        original,
        d4_physical::translate(&formatted, results, symmetry, snapshot)?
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
        assert!(d4_physical::translate(&changed, results, symmetry, snapshot).is_err());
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
        assert!(d4_physical::translate(adapters, &changed, symmetry, snapshot).is_err());
    }
    let changed = symmetry.replacen(
        "Self::Rotate90 => Self::Rotate270",
        "Self::Rotate90 => Self::Rotate90",
        1,
    );
    assert_ne!(symmetry, changed);
    assert!(d4_physical::translate(adapters, results, &changed, snapshot).is_err());
    for (before, after) in [
        ("== u8::MAX", "!= u8::MAX"),
        ("!self.allocation_failed()", "self.allocation_failed()"),
        ("identity_ref(node)", "identity_ref(self.dead_leaf)"),
        ("logical_compare: 2", "logical_compare: 1"),
        ("return Ok(node);", "return Ok(self.dead_leaf);"),
        (
            "#[cfg(feature = \"authoritative-d4\")]\n        {",
            "#[cfg(not(feature = \"authoritative-d4\"))]\n        {",
        ),
        (
            "self.materialize_oriented_packed_result(packed, Symmetry::Identity, child.symmetry)",
            "self.dead_leaf",
        ),
    ] {
        let changed = snapshot.replacen(before, after, 1);
        assert_ne!(snapshot, changed);
        assert!(d4_physical::translate(adapters, results, symmetry, &changed).is_err());
    }
    Ok(())
}
