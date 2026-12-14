#[path = "../proof_rust_import/d4/d4_carrier.rs"]
mod d4_carrier;
#[path = "../support/donor_mutation.rs"]
mod donor_mutation;

#[test]
fn carrier_frame_and_owner_publication_reject_mutants() -> Result<(), String> {
    let discovery = include_str!("../../src/hashlife/scheduler/discovery.rs");
    let spatial = include_str!("../../src/hashlife/scheduler/discovery/spatial.rs");
    let arena = include_str!("../../src/hashlife/scheduler/discovery/arena.rs");
    let builders = include_str!("../../src/hashlife/simd/builders.rs");
    let flush = include_str!("../../src/hashlife/scheduler/flush.rs");
    let original = check(discovery, spatial, arena, builders, flush)?;
    let alternate = check(
        &donor_mutation::alternate_endings(discovery),
        &donor_mutation::alternate_endings(spatial),
        &donor_mutation::alternate_endings(arena),
        &donor_mutation::alternate_endings(builders),
        &donor_mutation::alternate_endings(flush),
    )?;
    assert_eq!(original, alternate);
    Ok(())
}

fn check(
    discovery: &str,
    spatial: &str,
    arena: &str,
    builders: &str,
    flush: &str,
) -> Result<String, String> {
    let expected = d4_carrier::translate(discovery, spatial, arena, builders, flush)?;
    assert!(expected.contains("rust_d4_carrier_publish"));
    let changed = flush.replacen("symmetry: frame.inverse(),", "symmetry: frame,", 1);
    assert_ne!(changed, flush);
    assert!(d4_carrier::translate(discovery, spatial, arena, builders, &changed).is_err());
    for (before, after) in [
        (
            "physical_to_owner: frame,",
            "physical_to_owner: Symmetry::Identity,",
        ),
        (
            "physical_to_owner: task.physical_to_owner,",
            "physical_to_owner: Symmetry::Identity,",
        ),
        (
            "let frame = self.step0_physical_to_owner(record.discovered);",
            "let frame = Symmetry::Identity;",
        ),
    ] {
        let changed = discovery.replacen(before, after, 1);
        assert_ne!(changed, discovery, "{before}");
        assert!(
            d4_carrier::translate(&changed, spatial, arena, builders, flush).is_err(),
            "{before}"
        );
    }
    let changed = discovery.replacen(
        "let task_record = TaskRecord",
        "let other_record = TaskRecord",
        1,
    );
    assert_ne!(changed, discovery);
    assert!(d4_carrier::translate(&changed, spatial, arena, builders, flush).is_err());
    let changed = spatial.replacen(
        "self.claim_recursive_task_slot(state.tasks, state.task_keys)",
        "self.claim_recursive_task_slot(state.tasks, other_keys)",
        1,
    );
    assert_ne!(changed, spatial);
    assert!(d4_carrier::translate(discovery, &changed, arena, builders, flush).is_err());
    let changed = spatial.replacen(
        "record.physical_to_owner = self.step0_physical_to_owner(*task)",
        "record.physical_to_owner = Symmetry::Identity",
        1,
    );
    assert_ne!(changed, spatial);
    assert!(d4_carrier::translate(discovery, &changed, arena, builders, flush).is_err());
    let changed = spatial.replacen(
        "records.into_iter().zip(projected.iter())",
        "records.into_iter().zip(projected.iter().rev())",
        1,
    );
    assert_ne!(changed, spatial);
    assert!(d4_carrier::translate(discovery, &changed, arena, builders, flush).is_err());
    let changed = arena.replacen(
        "self.physical_discovered_identity(parent_records[lane].discovered)",
        "self.physical_discovered_identity(parent_records[0].discovered)",
        1,
    );
    assert_ne!(changed, arena);
    assert!(d4_carrier::translate(discovery, spatial, &changed, builders, flush).is_err());
    let changed = builders.replacen(
        "self.physical_discovered_identity(*discovered_task)?",
        "self.realize_discovered_packed(*discovered_task)?",
        1,
    );
    assert_ne!(changed, builders);
    assert!(d4_carrier::translate(discovery, spatial, arena, &changed, flush).is_err());
    let changed = arena.replacen(
        ".map(|child| self.node_columns.identity_ref(child))",
        ".map(|_| self.node_columns.identity_ref(task.source_node))",
        1,
    );
    assert_ne!(changed, arena);
    assert!(d4_carrier::translate(discovery, spatial, &changed, builders, flush).is_err());
    let changed = builders.replacen(
        "physical_to_owner: ready.physical_to_owner",
        "physical_to_owner: Symmetry::Identity",
        1,
    );
    assert_ne!(changed, builders);
    assert!(d4_carrier::translate(discovery, spatial, arena, &changed, flush).is_err());
    for (before, after) in [
        (".frame()\n                .inverse()", ".frame()"),
        (
            "if provisional.physical_to_owner == Symmetry::Identity",
            "if provisional.physical_to_owner != Symmetry::Identity",
        ),
        ("packed: owner,", "packed: physical,"),
        (
            "physical_to_owner: provisional.physical_to_owner,",
            "physical_to_owner: Symmetry::Identity,",
        ),
    ] {
        let changed = donor_mutation::mutate_once(flush, before, after);
        assert!(
            d4_carrier::translate(discovery, spatial, arena, builders, &changed).is_err(),
            "{before}"
        );
    }
    Ok(expected)
}
