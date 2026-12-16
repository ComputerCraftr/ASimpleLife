//! Authenticated view of the physically split arena for importer controls.
pub fn assemble(arena: &str) -> Result<String, String> {
    asl_proof_import::gc_arena_split::assemble(
        arena,
        include_str!("../../src/hashlife/arena/pooled_access.rs"),
        include_str!("../../src/hashlife/arena/storage.rs"),
        include_str!("../../src/hashlife/arena/compaction.rs"),
    )
}
