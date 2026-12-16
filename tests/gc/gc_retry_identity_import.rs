#[path = "split_arena_fixture.rs"]
mod split_arena_fixture;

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
    let block = include_str!("../../src/hashlife/arena/block_pool.rs");
    let segment = include_str!("../../src/hashlife/arena/prepared_segment.rs");
    let lower = |memory: &str,
                 mandatory: &str,
                 lifetime: &str,
                 growth: &str,
                 session: &str,
                 gc: &str,
                 arena: &str| {
        let assembled = split_arena_fixture::assemble(arena)?;
        gc_retry_identity::translate_block(
            memory,
            mandatory,
            lifetime,
            growth,
            session,
            gc,
            (&assembled, block, segment),
        )
    };
    lower(memory, mandatory, lifetime, growth, session, gc, arena)?;
    let bad_read = arena.replacen(
        "hash_leaf_population(self.population_stat(node).lo)",
        "hash_leaf_population(0)",
        1,
    );
    assert_ne!(bad_read, arena);
    assert!(lower(memory, mandatory, lifetime, growth, session, gc, &bad_read).is_err());
    let comment = format!("{memory}\n// note_budget_denial pressure_denied\n");
    lower(&comment, mandatory, lifetime, growth, session, gc, arena)?;
    let extra_writer = format!(
        "{memory}\nimpl HashLifeEngine {{ fn reset_unchecked(&mut self) {{ self.allocation_lifetime.pressure_denied = true; }} }}"
    );
    assert!(
        lower(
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
        lower(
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
        assert!(lower(&changed, mandatory, lifetime, growth, session, gc, arena).is_err());
    }
    let bad_mandatory = mandatory.replacen(
        "if !self.ensure_mandatory_reservation(candidate) {",
        "if self.ensure_mandatory_reservation(candidate) {",
        1,
    );
    assert_ne!(bad_mandatory, mandatory);
    assert!(lower(memory, &bad_mandatory, lifetime, growth, session, gc, arena).is_err());
    let ordinary = growth.replace(
        "self.note_budget_denial();",
        "self.sample_allocation_lifetime();",
    );
    assert_ne!(ordinary, growth);
    assert!(lower(memory, mandatory, lifetime, &ordinary, session, gc, arena).is_err());
    let changed_growth = growth.replace(
        "if !self.ensure_mandatory_reservation(growth.bytes) {",
        "if self.ensure_mandatory_reservation(growth.bytes) {",
    );
    assert_ne!(changed_growth, growth);
    assert!(
        lower(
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
            lower(
                memory, mandatory, lifetime, growth, session, &changed, arena
            )
            .is_err()
        );
    }
    let assembled = split_arena_fixture::assemble(arena)?;
    for (from, to) in [
        ("segment.nws[row] = _nw;", "segment.nws[row + 1] = _nw;"),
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
        use quote::ToTokens;
        let from_tokens = match syn::parse_str::<syn::Stmt>(from) {
            Ok(stmt) => stmt.to_token_stream().to_string(),
            Err(_) => syn::parse_str::<syn::Expr>(from)
                .map_err(|e| e.to_string())?
                .to_token_stream()
                .to_string(),
        };
        let to_tokens = match syn::parse_str::<syn::Stmt>(to) {
            Ok(stmt) => stmt.to_token_stream().to_string(),
            Err(_) => syn::parse_str::<syn::Expr>(to)
                .map_err(|e| e.to_string())?
                .to_token_stream()
                .to_string(),
        };
        let changed = assembled.replacen(&from_tokens, &to_tokens, 1);
        assert_ne!(changed, assembled, "{from}");
        assert!(
            gc_retry_identity::translate_block(
                memory,
                mandatory,
                lifetime,
                growth,
                session,
                gc,
                (&changed, block, segment)
            )
            .is_err(),
            "{from}"
        );
    }
    let (prefix, columns) = assembled
        .split_once("fn copy_node (")
        .ok_or("missing copy_node")?;
    let changed_arena = format!(
        "{prefix}fn copy_node ({}",
        columns.replacen(
            "segment . nws [row] = _nw ;",
            "segment . nws [row] = _ne ;",
            1
        )
    );
    assert_ne!(changed_arena, assembled);
    assert!(
        gc_retry_identity::translate_block(
            memory,
            mandatory,
            lifetime,
            growth,
            session,
            gc,
            (&changed_arena, block, segment)
        )
        .is_err()
    );
    let changed = session.replacen(
        ".check(HashLifeAllocationClass::ArenaGrowth, 1)",
        ".check(HashLifeAllocationClass::ArenaGrowth, 2)",
        1,
    );
    assert_ne!(changed, session);
    assert!(lower(memory, mandatory, lifetime, growth, &changed, gc, arena).is_err());
    Ok(())
}

#[test]
fn split_retry_identity_checks_actual_sources() -> Result<(), String> {
    let memory = include_str!("../../src/hashlife/memory.rs");
    let mandatory = include_str!("../../src/hashlife/memory/mandatory_nodes.rs");
    let lifetime = include_str!("../../src/hashlife/memory/lifetime.rs");
    let growth = include_str!("../../src/hashlife/memory/transform_growth.rs");
    let session = include_str!("../../src/hashlife/session.rs");
    let gc = include_str!("../../src/hashlife/gc.rs");
    let arena = include_str!("../../src/hashlife/arena.rs");
    let block = include_str!("../../src/hashlife/arena/block_pool.rs");
    let segment = include_str!("../../src/hashlife/arena/prepared_segment.rs");
    let assembled = split_arena_fixture::assemble(arena)?;
    gc_retry_identity::translate_block(
        memory,
        mandatory,
        lifetime,
        growth,
        session,
        gc,
        (&assembled, block, segment),
    )?;
    Ok(())
}
