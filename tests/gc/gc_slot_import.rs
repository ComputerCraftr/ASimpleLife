#[path = "../proof_rust_import/gc/gc_reserved.rs"]
#[allow(dead_code, reason = "Shared AST method lookup")]
mod gc_reserved;
#[path = "../proof_rust_import/gc/gc_slot.rs"]
mod gc_slot;

#[test]
fn slot_bitmap_and_suspended_budget_are_source_bound() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/arena/slot_search.rs");
    gc_slot::translate_window(source, include_str!("../../src/hashlife/arena.rs"))?;
    let projection = gc_slot::translate(source)?;
    assert_eq!(
        projection,
        gc_slot::translate(&source.replace("first_row / 64", "first_row /* start */ / 64"))?
    );
    for (needle, replacement) in [
        ("self.slot_revision == columns.slot_revision", "true"),
        ("free_epoch: columns.free_epoch", "free_epoch: 0"),
        ("done: None", "done: Some(None)"),
        ("snapshot.matches(columns)", "true"),
        (".minimum", ".first_row"),
        ("*budget -= SEGMENT_UNITS", "*budget -= 1"),
        ("self.next_segment += 1", "self.next_segment += 2"),
        ("segment.free_epoch !=", "segment.free_epoch =="),
        ("u64::MAX << first_bit", "u64::MAX >> first_bit"),
        ("!(1_u64 << first_word)", "u64::MAX"),
        ("remaining.trailing_zeros()", "remaining.leading_zeros()"),
        ("word * 64 + bit", "word * 64 + first_bit"),
    ] {
        let mutant = source.replacen(needle, replacement, 1);
        assert_ne!(source, mutant);
        assert!(gc_slot::translate(&mutant).is_err(), "{needle}");
    }
    Ok(())
}
