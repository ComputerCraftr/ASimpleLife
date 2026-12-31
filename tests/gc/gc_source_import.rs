#[path = "split_arena_fixture.rs"]
mod split_arena_fixture;

use asl_proof_import::gc_mark;

const ARENA: &str = include_str!("../../src/hashlife/arena.rs");
const BLOCK: &str = include_str!("../../src/hashlife/arena/block_pool.rs");
const GC: &str = include_str!("../../src/hashlife/gc.rs");

#[test]
fn mark_clear_import_uses_checked_out_source_and_rejects_mutations() -> Result<(), String> {
    let assembled = split_arena_fixture::assemble(ARENA)?;
    let term = gc_mark::render_gc_mark_block(&assembled, GC, BLOCK)?;
    assert!(term.contains("rust_gc_slice_units = 4096"));
    assert!(term.contains("cursor div 64"));
    let lf = assembled.replace("\r\n", "\n");
    for arena in [&lf, &lf.replace('\n', "\r\n")] {
        assert_eq!(gc_mark::render_gc_mark_block(arena, GC, BLOCK)?, term);
        let (prefix, body) = arena
            .split_once("self . set_mark_word (segment , word , 0) ;")
            .ok_or("missing mark clear")?;
        let budget = body.replacen("* budget -= 1 ;", "* budget -= 2 ;", 1);
        assert_ne!(body, budget);
        for mutant in [
            format!("{prefix}self . set_mark_word (segment , word , 0) ;{budget}"),
            arena.replacen(
                "* cursor < total && * budget > 0",
                "* cursor <= total && * budget > 0",
                1,
            ),
            arena.replacen(
                "self . set_mark_word (segment , word , 0) ;",
                "self . set_mark_word (segment , word , 1) ;",
                1,
            ),
        ] {
            assert_ne!(&mutant, arena);
            assert!(gc_mark::render_gc_mark_block(&mutant, GC, BLOCK).is_err());
        }
    }
    let changed = GC.replacen(
        "const GC_SLICE_UNITS: usize = 4096;",
        "const GC_SLICE_UNITS: usize = 2048;",
        1,
    );
    assert_ne!(changed, GC);
    assert!(
        gc_mark::render_gc_mark_block(&assembled, &changed, BLOCK)?
            .contains("rust_gc_slice_units = 2048")
    );
    Ok(())
}

#[test]
fn emit_gc_mark_import_when_requested() -> Result<(), String> {
    let Some(path) = std::env::var_os("ASL_GC_IMPORT_OUTPUT") else {
        return Ok(());
    };
    let path = std::path::PathBuf::from(path);
    if !path.is_absolute() {
        return Err("GC output must be absolute".into());
    }
    let assembled = split_arena_fixture::assemble(ARENA)?;
    let term = gc_mark::render_gc_mark_block(&assembled, GC, BLOCK)?;
    let theory = format!(
        "theory Rust_GC_Import\n  imports \"Packed_Word.Word_Base\"\nbegin\n\n{term}\nend\n"
    );
    std::fs::write(path, theory).map_err(|e| e.to_string())
}

#[test]
fn idle_poll_import_accepts_checked_out_advance() -> Result<(), String> {
    let advance = include_str!("../../src/hashlife/advance.rs");
    let release = include_str!("../../src/hashlife/gc/bounded_release.rs");
    let report = include_str!("../../src/probe_table/reclamation.rs");
    let hol = asl_proof_import::gc_idle_poll::translate(advance, release, report)?;
    assert!(hol.contains("rust_idle_poll"));
    assert!(hol.contains("rust_active_skip"));
    for (old, new) in [
        (
            "self.last_collection.pending_mark.is_none()",
            "self.last_collection.pending_mark.is_some()",
        ),
        (
            "self.node_columns.capacity() / 64 > super::gc::GC_SLICE_UNITS",
            "self.node_columns.capacity() / 64 >= super::gc::GC_SLICE_UNITS",
        ),
        (
            "mandatory_bytes >= hard_memory_bytes.saturating_sub(hard_memory_bytes / 5)",
            "mandatory_bytes > hard_memory_bytes.saturating_sub(hard_memory_bytes / 5)",
        ),
        ("if !skip_discarded_slice", "if skip_discarded_slice"),
        (
            "if !active_gc_needed {",
            "self.poll_incremental_mark(); if !active_gc_needed {",
        ),
        (
            "let urgent = near_hard_limit",
            "if changed { return current_root; } let urgent = near_hard_limit",
        ),
        (
            "if near_hard_limit && !changed && self.at_gc_safepoint()",
            "if near_hard_limit && changed && self.at_gc_safepoint()",
        ),
        (
            "let urgent = near_hard_limit",
            "Self::poll_incremental_mark(self); let urgent = near_hard_limit",
        ),
        (
            "let urgent = near_hard_limit",
            "opaque_poll!(self); let urgent = near_hard_limit",
        ),
    ] {
        let changed = advance.replacen(old, new, 1);
        assert_ne!(changed, advance);
        assert!(asl_proof_import::gc_idle_poll::translate(&changed, release, report).is_err());
    }
    Ok(())
}
