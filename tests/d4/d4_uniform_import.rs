use asl_proof_import::d4_uniform;
#[path = "../support/donor_mutation.rs"]
mod donor_mutation;

const STORE: &str = include_str!("../../src/hashlife/canonical/d4_store.rs");
const CURSOR: &str = include_str!("../../src/hashlife/canonical/d4_intern.rs");
const SYMMETRY: &str = include_str!("../../src/symmetry.rs");
const ADAPTERS: &str = include_str!("../../src/hashlife/canonical/d4_adapters.rs");
const OCCURRENCE: &str = include_str!("../../src/hashlife/canonical/d4_occurrence.rs");
const CANONICAL: &str = include_str!("../../src/hashlife/canonical/mod.rs");

#[test]
fn packed_physical_join_imports_checked_out_sources() -> Result<(), String> {
    asl_proof_import::d4_packed_join::translate(
        include_str!("../../src/hashlife/scheduler/packed_parent.rs"),
        include_str!("../../src/hashlife/node.rs"),
        STORE,
    )?;
    Ok(())
}

#[test]
fn uniform_owner_import_checks_guard_stabilizer_and_relative_frame() -> Result<(), String> {
    let expected = check(STORE, CURSOR, SYMMETRY, ADAPTERS, CANONICAL, OCCURRENCE)?;
    let alternate = check(
        &donor_mutation::alternate_endings(STORE),
        &donor_mutation::alternate_endings(CURSOR),
        &donor_mutation::alternate_endings(SYMMETRY),
        &donor_mutation::alternate_endings(ADAPTERS),
        &donor_mutation::alternate_endings(CANONICAL),
        &donor_mutation::alternate_endings(OCCURRENCE),
    )?;
    assert_eq!(expected, alternate);
    Ok(())
}

fn check(
    store: &str,
    cursor: &str,
    symmetry: &str,
    adapters: &str,
    canonical: &str,
    occurrence: &str,
) -> Result<String, String> {
    let original = d4_uniform::render(store, cursor, symmetry, adapters, canonical, occurrence)?;
    assert!(original.contains("definition rust_uniform_parent_frame"));
    let formatted = donor_mutation::mutate_once(store, "*budget > 0", "*budget /* admitted */ > 0");
    assert_eq!(
        original,
        d4_uniform::render(
            &formatted, cursor, symmetry, adapters, canonical, occurrence
        )?
    );
    for (before, after) in [
        (
            "if !reclaim && *budget > 0 && key.children.iter().all",
            "if reclaim && *budget > 0 && key.children.iter().all",
        ),
        (
            "*child == key.children[0]",
            "child.raw() == key.children[0].raw()",
        ),
        (
            "shapes[child.index()].stabilizer",
            "shapes[child.index()].stabilizer ^ 1",
        ),
        ("child.with_frame(Symmetry::Identity)", "child"),
        (
            "let children = [to_occurrence(representative); 4];",
            "let children = [to_occurrence(child); 4];",
        ),
        (
            "Occurrence::new(orbit, to_occurrence(child).frame())",
            "Occurrence::new(orbit, Symmetry::Identity)",
        ),
        (
            "let meta = self.engine.d4_metadata(key, stabilizer);",
            "let meta = self.engine.d4_metadata(key, 1);",
        ),
        (
            "occurrence.transform(action, meta.stabilizer)",
            "occurrence.transform(action.inverse(), meta.stabilizer)",
        ),
        (".get(occurrence.orbit() as usize)?", ".get(0)?"),
        (
            "if action == Symmetry::Identity",
            "if action != Symmetry::Identity",
        ),
        ("shape.frame().inverse()", "shape.frame()"),
        (
            "with_frame(shape.frame().inverse())",
            "with_frame(shape.frame())",
        ),
    ] {
        let changed = donor_mutation::mutate_once(store, before, after);
        assert!(
            d4_uniform::render(&changed, cursor, symmetry, adapters, canonical, occurrence)
                .is_err(),
            "accepted mutant: {before}"
        );
    }
    // Limit this mutation to the checked uniform-parent method. The same
    // expression also appears in the earlier packed-minimum implementation.
    let start = store
        .find("fn intern_d4_shape(")
        .ok_or("uniform method missing")?;
    let (prefix, method) = store.split_at(start);
    let changed_method = donor_mutation::mutate_once(
        method,
        ".and_then(|value| value.normalized(stabilizer))",
        ".and_then(|value| value.normalized(1))",
    );
    let changed = format!("{prefix}{changed_method}");
    assert!(
        d4_uniform::render(&changed, cursor, symmetry, adapters, canonical, occurrence).is_err()
    );
    for (before, after) in [
        (
            "action.inverse().quadrant_perm()[self.generated_child]",
            "action.quadrant_perm()[self.generated_child]",
        ),
        (
            ".transform(self.input[source], action)",
            ".transform(self.input[0], action)",
        ),
    ] {
        let changed = donor_mutation::mutate_once(cursor, before, after);
        assert!(
            d4_uniform::render(store, &changed, symmetry, adapters, canonical, occurrence).is_err(),
            "accepted mutant: {before}"
        );
    }
    let wrong_quadrants = donor_mutation::mutate_once(
        symmetry,
        "Self::Rotate90 => [1, 3, 0, 2]",
        "Self::Rotate90 => [1, 2, 0, 3]",
    );
    assert!(
        d4_uniform::render(
            store,
            cursor,
            &wrong_quadrants,
            adapters,
            canonical,
            occurrence
        )
        .is_err()
    );
    for (before, after) in [
        (
            "normalized_pullback(composed, stabilizer)",
            "normalized_pullback(engine_action, stabilizer)",
        ),
        ("shape.with_frame(frame)", "shape.with_frame(composed)"),
    ] {
        let changed = donor_mutation::mutate_once(adapters, before, after);
        assert!(
            d4_uniform::render(store, cursor, symmetry, &changed, canonical, occurrence).is_err()
        );
    }
    let wrong_action = donor_mutation::mutate_once(
        adapters,
        "shape.frame().then(engine_action)",
        "engine_action.then(shape.frame())",
    );
    assert!(
        d4_uniform::render(
            store,
            cursor,
            symmetry,
            &wrong_action,
            canonical,
            occurrence
        )
        .is_err()
    );
    let disabled = donor_mutation::mutate_once(
        canonical,
        "#[cfg(feature = \"authoritative-d4\")]\npub(in crate::hashlife) mod d4_store;",
        "pub(in crate::hashlife) mod d4_store;",
    );
    assert!(d4_uniform::render(store, cursor, symmetry, adapters, &disabled, occurrence).is_err());
    for (before, after) in [
        (
            "let forward = Symmetry::ALL[frame].inverse() as usize;",
            "let forward = frame;",
        ),
        (
            "Symmetry::ALL[normalized as usize].inverse() as u8",
            "normalized",
        ),
        (
            "NORMALIZED_FRAME[mask][forward]",
            "NORMALIZED_FRAME[mask][frame]",
        ),
        (
            "NORMALIZED_PULLBACK[usize::from(stabilizer)][frame as usize]",
            "NORMALIZED_PULLBACK[usize::from(stabilizer)][0]",
        ),
    ] {
        let changed = donor_mutation::mutate_once(occurrence, before, after);
        assert!(
            d4_uniform::render(store, cursor, symmetry, adapters, canonical, &changed).is_err(),
            "accepted pullback mutant: {before}"
        );
    }
    Ok(original)
}
