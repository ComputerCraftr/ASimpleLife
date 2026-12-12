#[path = "proof_rust_import/d4_group_probe.rs"]
mod d4_group_probe;

#[test]
fn grouped_owner_probe_and_fallback_reject_mutations() -> Result<(), String> {
    let builders = include_str!("../src/hashlife/simd/builders.rs");
    let results = include_str!("../src/hashlife/canonical/results.rs");
    let original = d4_group_probe::translate(builders, results)?;
    assert!(original.contains("rust_group_owner_lookup"));
    for (before, after) in [
        (
            "if !self.should_symmetry_canonicalize_jump_node(node)",
            "if self.should_symmetry_canonicalize_jump_node(node)",
        ),
        (
            "Some((key, symmetry.inverse(), key.fingerprint()))",
            "Some((key, symmetry, key.fingerprint()))",
        ),
        (
            "cached[index].is_none() && owned_queries[index]",
            "cached[index].is_some() && owned_queries[index]",
        ),
        (
            "unique_queries[index].inverse_symmetry = probe.node.symmetry.inverse()",
            "unique_queries[index].inverse_symmetry = probe.node.symmetry",
        ),
        (
            "cached_entry.symmetry.inverse().then(output_symmetry)",
            "cached_entry.symmetry.then(output_symmetry)",
        ),
        (
            "self.fallback_grouped_owner_query(unique_queries[index].query)",
            "self.fallback_grouped_owner_query(unique_queries[0].query)",
        ),
        ("cached[index] = entry;", "cached[index] = None;"),
    ] {
        let changed = builders.replacen(before, after, 1);
        assert_ne!(changed, builders, "{before}");
        assert!(
            d4_group_probe::translate(&changed, results).is_err(),
            "{before}"
        );
    }
    for (before, after) in [
        ("let inverse = frame.inverse();", "let inverse = frame;"),
        (
            ".map(|fixed| inverse.then(fixed))",
            ".map(|fixed| fixed.then(inverse))",
        ),
    ] {
        let changed = results.replacen(before, after, 1);
        assert_ne!(changed, results, "{before}");
        assert!(
            d4_group_probe::translate(builders, &changed).is_err(),
            "{before}"
        );
    }
    Ok(())
}
