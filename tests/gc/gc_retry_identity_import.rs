use asl_proof_import::gc_retry_identity;

#[test]
fn retry_identity_rejects_classification_and_root_mutations() -> Result<(), String> {
    let memory = include_str!("../../src/hashlife/memory.rs");
    let mandatory = include_str!("../../src/hashlife/memory/mandatory_nodes.rs");
    let lifetime = include_str!("../../src/hashlife/memory/lifetime.rs");
    let growth = include_str!("../../src/hashlife/memory/transform_growth.rs");
    let session = include_str!("../../src/hashlife/session.rs");
    let gc = include_str!("../../src/hashlife/gc.rs");
    let arena = include_str!("../../src/hashlife/arena.rs");
    gc_retry_identity::translate(memory, mandatory, lifetime, growth, session, gc, arena)?;
    let comment = format!("{memory}\n// note_budget_denial pressure_denied\n");
    gc_retry_identity::translate(&comment, mandatory, lifetime, growth, session, gc, arena)?;
    let extra_writer = format!(
        "{memory}\nimpl HashLifeEngine {{ fn reset_unchecked(&mut self) {{ self.allocation_lifetime.pressure_denied = true; }} }}"
    );
    assert!(
        gc_retry_identity::translate(
            &extra_writer,
            mandatory,
            lifetime,
            growth,
            session,
            gc,
            arena
        )
        .is_err()
    );
    let changed_arena = arena.replacen("self.note_quadrant_read()", "self.quadrant_reads()", 1);
    assert_ne!(changed_arena, arena);
    assert!(
        gc_retry_identity::translate(
            memory,
            mandatory,
            lifetime,
            growth,
            session,
            gc,
            &changed_arena
        )
        .is_err()
    );
    for (from, to) in [
        (
            "self.allocation_lifetime.pressure_denied = false;",
            "self.allocation_lifetime.pressure_denied = true;",
        ),
        (
            "self.note_budget_denial();",
            "self.sample_allocation_lifetime();",
        ),
        (
            "if projected > self.allocation_hard_limit {",
            "if projected < self.allocation_hard_limit {",
        ),
    ] {
        let changed = memory.replacen(from, to, 1);
        assert_ne!(changed, memory);
        assert!(
            gc_retry_identity::translate(&changed, mandatory, lifetime, growth, session, gc, arena)
                .is_err()
        );
    }
    let bad_mandatory = mandatory.replacen(
        "if !self.ensure_mandatory_reservation(candidate) {",
        "if self.ensure_mandatory_reservation(candidate) {",
        1,
    );
    assert_ne!(bad_mandatory, mandatory);
    assert!(
        gc_retry_identity::translate(memory, &bad_mandatory, lifetime, growth, session, gc, arena)
            .is_err()
    );
    let ordinary = growth.replace(
        "self.note_budget_denial();",
        "self.sample_allocation_lifetime();",
    );
    assert_ne!(ordinary, growth);
    assert!(
        gc_retry_identity::translate(memory, mandatory, lifetime, &ordinary, session, gc, arena)
            .is_err()
    );
    let changed_growth = growth.replace(
        "if !self.ensure_mandatory_reservation(growth.bytes) {",
        "if self.ensure_mandatory_reservation(growth.bytes) {",
    );
    assert_ne!(changed_growth, growth);
    assert!(
        gc_retry_identity::translate(
            memory,
            mandatory,
            lifetime,
            &changed_growth,
            session,
            gc,
            arena
        )
        .is_err()
    );
    for (from, to) in [
        (
            "self.repack_nodes_slice(&mut cursor, GC_SLICE_UNITS)",
            "true",
        ),
        (
            "self.node_columns.set_len_after_compaction(live);",
            "self.node_columns.set_len_after_compaction(old_len);",
        ),
        ("self.arena_epoch = self", "self.arena_epoch = other"),
        ("*retained = root;", "*retained = self.dead_leaf;"),
        (
            "self.node_columns.set_remap(current_idx, remapped_node);",
            "self.node_columns.set_remap(current_idx, self.dead_leaf);",
        ),
        (
            "NodeId::try_from(cursor.live)",
            "NodeId::try_from(cursor.live + 1)",
        ),
        (".remap(child)", ".remap(self.dead_leaf)"),
        (
            "if let Some(root) = columns.remap(roots[read])",
            "if let Some(root) = columns.remap(self.live_leaf)",
        ),
    ] {
        let changed = gc.replacen(from, to, 1);
        assert_ne!(changed, gc);
        assert!(
            gc_retry_identity::translate(
                memory, mandatory, lifetime, growth, session, &changed, arena
            )
            .is_err()
        );
    }
    for (from, to) in [
        ("segment.nws[row] = nw;", "segment.nws[row + 1] = nw;"),
        (
            "self.orbit_words[row] = identity.raw();",
            "self.orbit_words[0] = identity.raw();",
        ),
        (
            "segment.remap[row] = NodeId::MAX;",
            "segment.remap[0] = NodeId::MAX;",
        ),
        (
            "&mut self.segments[index >> NODE_SEGMENT_SHIFT]",
            "&mut self.segments[0]",
        ),
    ] {
        let changed = arena.replace(from, to);
        assert_ne!(changed, arena);
        assert!(
            gc_retry_identity::translate(
                memory, mandatory, lifetime, growth, session, gc, &changed
            )
            .is_err(),
            "{from}"
        );
    }
    let (prefix, columns) = arena
        .split_once("fn copy_node(")
        .ok_or("missing copy_node")?;
    let changed_arena = format!(
        "{prefix}fn copy_node({}",
        columns.replacen("segment.nws[row] = nw;", "segment.nws[row] = ne;", 1)
    );
    assert_ne!(changed_arena, arena);
    assert!(
        gc_retry_identity::translate(
            memory,
            mandatory,
            lifetime,
            growth,
            session,
            gc,
            &changed_arena
        )
        .is_err()
    );
    let changed = session.replacen(
        ".check(HashLifeAllocationClass::ArenaGrowth, 1)",
        ".check(HashLifeAllocationClass::ArenaGrowth, 2)",
        1,
    );
    assert_ne!(changed, session);
    assert!(
        gc_retry_identity::translate(memory, mandatory, lifetime, growth, &changed, gc, arena)
            .is_err()
    );
    Ok(())
}
