#[path = "../proof_rust_import/d4/d4_group_probe.rs"]
mod d4_group_probe;

#[test]
fn grouped_owner_probe_and_fallback_reject_mutations() -> Result<(), String> {
    let builders = include_str!("../../src/hashlife/simd/builders.rs");
    let results = include_str!("../../src/hashlife/canonical/results.rs");
    let original = d4_group_probe::translate(builders, results)?;
    assert!(original.contains("rust_group_owner_lookup"));
    assert!(original.contains("rust_group_owner_representative"));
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
        ("if stabilizer == 1 {", "if stabilizer != 1 {"),
        (
            "inverse.then(fixed))\n            .min()",
            "inverse.then(fixed))\n            .max()",
        ),
        (
            ".map(|fixed| inverse.then(fixed))",
            ".map(|fixed| fixed.then(inverse))",
        ),
    ] {
        let normalized = results.replace("\r\n", "\n");
        let changed = normalized.replacen(before, after, 1);
        assert_ne!(changed, normalized, "{before}");
        assert!(
            d4_group_probe::translate(builders, &changed).is_err(),
            "{before}"
        );
    }
    Ok(())
}

#[test]
fn grouped_probe_rejects_shadowing_reordering_and_decoys() -> Result<(), String> {
    let builders = include_str!("../../src/hashlife/simd/builders.rs");
    let results = include_str!("../../src/hashlife/canonical/results.rs");
    d4_group_probe::translate(builders, results)?;
    let before = "let output_symmetry = unique_queries[index].inverse_symmetry;";
    let changed = builders.replacen(
        before,
        &format!("{before}\n            let output_symmetry = Symmetry::Identity;"),
        1,
    );
    assert_ne!(changed, builders);
    assert!(
        d4_group_probe::translate(&changed, results).is_err(),
        "shadowed frame"
    );
    let before = "self.record_kernel_accounting(probe_accounting);";
    let changed = builders.replacen(before, &format!("{before}\n        cached[0] = None;"), 1);
    assert_ne!(changed, builders);
    assert!(
        d4_group_probe::translate(&changed, results).is_err(),
        "inserted cache mutation"
    );
    let before = "unique_queries[index].cache_key = probe.key;";
    let changed = builders.replacen(
        before,
        &format!(
            "{before}\n                unique_queries[index].cache_key = CanonicalJumpKey::empty();"
        ),
        1,
    );
    assert_ne!(changed, builders);
    assert!(
        d4_group_probe::translate(&changed, results).is_err(),
        "fallback overwrite"
    );
    let beginning = "#[cfg(feature = \"authoritative-d4\")]";
    let end = "#[cfg(not(feature = \"authoritative-d4\"))]";
    let binding = builders
        .find("let owned = if self.allow_grouped_owner_probe")
        .ok_or("owner binding")?;
    let start = builders[..binding]
        .rfind(beginning)
        .ok_or("owned block start")?;
    let stop = builders[start..].find(end).ok_or("owned block end")? + start;
    let original = &builders[start..stop];
    let wrong = original.replace(
        "Some((key, symmetry.inverse(), key.fingerprint()))",
        "Some((key, symmetry, key.fingerprint()))",
    );
    assert_ne!(wrong, original);
    let mut changed = builders.to_owned();
    changed.replace_range(
        start..stop,
        &format!("if false {{\n{original}\n}}\n{wrong}"),
    );
    assert!(
        d4_group_probe::translate(&changed, results).is_err(),
        "unreachable correct decoy"
    );
    Ok(())
}
