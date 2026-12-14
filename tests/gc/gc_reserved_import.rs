#[path = "../proof_rust_import/gc/gc_reserved.rs"]
mod gc_reserved;

const STREAM: &str = include_str!("../../src/hashlife/session/collection/reserved_step.rs");
const MEMORY: &str = include_str!("../../src/hashlife/memory.rs");
const OWNER: &str = include_str!("../../src/hashlife/session/collection/tail_advance.rs");
const ERRORS: &str = include_str!("../../src/hashlife/session/session_errors.rs");

#[test]
fn refusal_and_publication_are_bound_to_the_stream() -> Result<(), String> {
    let lower = gc_reserved::translate;
    let expected = lower(STREAM, MEMORY, OWNER, ERRORS)?;
    for (a, b) in [
        ("bits & 0x0c0c", "bits & 0x0c00"),
        ("[0, 4, 8, 12]", "[0, 8, 4, 12]"),
        (
            "prepared.slot_revision != s.engine.node_columns.slot_revision()",
            "prepared.slot_revision == s.engine.node_columns.slot_revision()",
        ),
        (
            "prepared.shape_revision != s.engine.canonical_caches.shape_reuse_revision",
            "prepared.shape_revision == s.engine.canonical_caches.shape_reuse_revision",
        ),
        (
            "prepared.node_count != s.engine.node_count()",
            "prepared.node_count == s.engine.node_count()",
        ),
        (
            "prepared.shape_count != s.engine.canonical_caches.shapes.len()",
            "prepared.shape_count == s.engine.canonical_caches.shapes.len()",
        ),
        (
            "prepared.node_index_len != s.engine.intern.len()",
            "prepared.node_index_len == s.engine.intern.len()",
        ),
        (
            "prepared.shape_index_len != s.engine.canonical_caches.shape_intern.len()",
            "prepared.shape_index_len == s.engine.canonical_caches.shape_intern.len()",
        ),
        (
            "slot_revision: self.engine.node_columns.slot_revision()",
            "slot_revision: 0",
        ),
        (
            "shape_revision: self.engine.canonical_caches.shape_reuse_revision",
            "shape_revision: 0",
        ),
        (
            "self.reserved_step = None;",
            "self.reserved_step = self.reserved_step;",
        ),
        ("slot.push(scratch);", "slot.clear();"),
        (
            "slot.pop().or_invariant(\"exclusive join state\")",
            "JoinWorkspace::default()",
        ),
        ("row[i] = *node;", "row[0] = *node;"),
        (
            "BuildPhase::Tile { checked } => {",
            "BuildPhase::Tile { checked } | BuildPhase::Carry { node: _, depth: _, path: _ } => {",
        ),
        (
            "let children = [row[0], row[1], row[2], *node];",
            "let children = [row[1], row[0], row[2], *node];",
        ),
        ("budget -= stage_units;", "budget += stage_units;"),
        ("budget < stage_units", "budget == stage_units"),
        (
            "join.poll(engine, &mut budget)",
            "join.poll(engine, &mut 4096)",
        ),
        ("0..BUILD_STEPS_PER_POLL", "0..u32::MAX"),
        (
            "let ready = self.build_slice(engine, root, &mut scratch);",
            "let ready = None;",
        ),
        (
            "self.source_root = root;",
            "self.source_root = self.source_root;",
        ),
        (
            "self.source_epoch = s.engine.arena_epoch;",
            "self.source_epoch = 0;",
        ),
        (
            "s.current_generation = start + 1;",
            "s.current_generation = start + 2;",
        ),
        (
            "s.current_origin_y = self.origin.1;",
            "s.current_origin_y = self.origin.0;",
        ),
        ("s.clear_cached_samples();", "s.current_root = None;"),
        ("let result = ready?;", "let result = Some(root)?;"),
        (
            "self.pending_failure = Some(err);",
            "self.pending_failure = None;",
        ),
        (
            "cleanup_failed_stream(s);",
            "s.engine.scheduler_active = false;",
        ),
    ] {
        let m = STREAM.replace(a, b);
        assert_ne!(m, STREAM);
        assert!(lower(&m, MEMORY, OWNER, ERRORS).is_err(), "{a}");
    }
    assert_ne!(
        expected,
        lower(
            &STREAM.replace(
                "s.engine.scheduler_active = true;",
                "s.engine.scheduler_active = false;"
            ),
            MEMORY,
            OWNER,
            ERRORS
        )?
    );
    assert!(
        lower(
            STREAM,
            &MEMORY.replace("!self.scheduler_active &&", "self.scheduler_active &&"),
            OWNER,
            ERRORS
        )
        .is_err()
    );
    assert!(
        lower(
            STREAM,
            MEMORY,
            &OWNER.replace(
                "session.engine.scheduler_active = false;",
                "session.engine.scheduler_active = true;"
            ),
            ERRORS
        )
        .is_err()
    );
    let (owner_prefix, owner_tail) = OWNER
        .split_once("if let Some(cursor) = &mut self.stream {")
        .ok_or("missing reserved owner dispatch")?;
    for (before, after) in [
        (
            "let Some(result) = cursor.poll(session) else {",
            "let Some(result) = None else {",
        ),
        ("self.phase = Phase::Mark;", "self.phase = Phase::Reclaim;"),
        (
            "completed < self.generations",
            "completed <= self.generations",
        ),
        ("self.phase = Phase::Done;", "self.phase = Phase::Mark;"),
    ] {
        let changed_tail = owner_tail.replacen(before, after, 1);
        assert_ne!(owner_tail, changed_tail);
        let changed =
            format!("{owner_prefix}if let Some(cursor) = &mut self.stream {{{changed_tail}");
        assert!(lower(STREAM, MEMORY, &changed, ERRORS).is_err(), "{before}");
    }
    for (a, b) in [
        ("self.phase != Phase::Done", "self.phase == Phase::Done"),
        ("tokens.iter().any", "tokens.iter().all"),
        (
            "!self.has_reserved_failure()",
            "self.has_reserved_failure()",
        ),
        (
            "reached_generation.saturating_sub(self.starting_generation)",
            "0",
        ),
    ] {
        let changed = OWNER.replace(a, b);
        assert_ne!(OWNER, changed);
        assert!(lower(STREAM, MEMORY, &changed, ERRORS).is_err(), "{a}");
    }
    let changed_errors = ERRORS.replace(
        "starting_generation, requested_delta, false)",
        "starting_generation, requested_delta, true)",
    );
    assert_ne!(ERRORS, changed_errors);
    assert!(lower(STREAM, MEMORY, OWNER, &changed_errors).is_err());
    Ok(())
}

#[path = "../proof_rust_import/gc/gc_walk.rs"]
mod gc_walk;

#[test]
fn live_references_and_charges_come_from_the_walk() -> Result<(), String> {
    let walk = include_str!("../../src/hashlife/gc/root_walk.rs");
    let gc = include_str!("../../src/hashlife/gc.rs");
    let arena = include_str!("../../src/hashlife/arena.rs");
    let lower = gc_walk::translate;
    let expected = lower(walk, gc, arena)?;
    assert!(expected.contains("definition rust_publish_prefix"));
    for (a, b) in [
        (
            "pending.snapshot == snapshot",
            "pending.snapshot != snapshot",
        ),
        ("budget -= 6;", "budget -= 5;"),
        ("next_child == 4", "next_child == 3"),
        ("cursor.root - empty_count", "0"),
        ("cursor.walk.depth == 0", "cursor.walk.depth <= 1"),
        ("mark(node);", "mark(self.live_leaf);"),
    ] {
        let m = walk.replace(a, b);
        assert_ne!(walk, m);
        assert!(lower(&m, gc, arena).is_err(), "{a}");
    }
    for field in [
        "self.node_columns.slot_revision()",
        "self.node_columns.slot_generation(root)",
        "self.arena_epoch",
    ] {
        let m = gc.replace(field, "0");
        assert_ne!(m, gc);
        assert!(lower(walk, &m, arena).is_err(), "{field}");
    }
    let changed = walk
        .replace("budget >= 6", "budget >= 5")
        .replace("budget -= 6", "budget -= 5");
    assert_ne!(expected, lower(&changed, gc, arena)?);
    for (a, b) in [
        ("(generation & !SLOT_FREE) + 1", "generation & !SLOT_FREE"),
        ("let marked = self.is_marked(index);", "let marked = false;"),
        ("let index = *cursor;", "let index = 0;"),
        ("*cursor += 1;", "*cursor += 2;"),
        (
            "*cursor == 0 && *cursor < self.len && *budget >= 4",
            "*cursor == 0",
        ),
        (
            "generation & !SLOT_FREE < SLOT_FREE - 1",
            "generation & !SLOT_FREE <= SLOT_FREE - 1",
        ),
    ] {
        let m = arena.replace(a, b);
        assert_ne!(arena, m);
        assert!(lower(walk, gc, &m).is_err(), "{a}");
    }
    Ok(())
}

#[test]
fn reserved_rollback_binds_the_actual_session_fields() -> Result<(), String> {
    const SESSION: &str = include_str!("../../src/hashlife/session.rs");
    let expected = gc_reserved::translate_restore(SESSION)?;
    assert!(expected.contains("rust_gc_restore_segment"));
    for (before, after) in [
        ("self.current_root = root;", "self.current_root = None;"),
        (
            "self.current_origin_x = origin_x;",
            "self.current_origin_x = origin_y;",
        ),
        (
            "self.current_origin_y = origin_y;",
            "self.current_origin_y = origin_x;",
        ),
        (
            "self.current_generation = generation;",
            "self.current_generation = 0;",
        ),
        (
            "self.root_is_centered = centered;",
            "self.root_is_centered = false;",
        ),
        (
            "self.sampled_bounds = None;",
            "self.sampled_bounds = self.sampled_bounds;",
        ),
        (
            "self.sampled_checkpoint = None;",
            "self.sampled_checkpoint = self.sampled_checkpoint;",
        ),
    ] {
        // Restrict mutations to the actual method: other assignments elsewhere
        // in the large session file are not part of this source contract.
        let marker = if before.starts_with("self.sampled_") {
            "    fn clear_cached_samples("
        } else {
            "    fn restore_segment_state("
        };
        let start = SESSION.find(marker).ok_or("missing restore method")?;
        let (prefix, rest) = SESSION.split_at(start);
        let changed = rest.replacen(before, after, 1);
        assert_ne!(rest, changed, "mutation did not match: {before}");
        assert!(
            gc_reserved::translate_restore(&format!("{prefix}{changed}")).is_err(),
            "{before}"
        );
    }
    Ok(())
}
