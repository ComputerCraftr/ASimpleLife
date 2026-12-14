#[allow(dead_code, reason = "Only shared method extraction is used")]
#[path = "../proof_rust_import/gc/gc_reserved.rs"]
mod gc_reserved;
#[allow(dead_code, reason = "Tail projection is checked separately")]
#[path = "../proof_rust_import/gc/gc_shape_tail.rs"]
mod gc_shape_tail;

#[test]
fn compact_backing_transaction_rejects_ownership_and_charge_mutations() -> Result<(), String> {
    let rows = include_str!("../../src/hashlife/shape_rows.rs").replace("\r\n", "\n");
    let memory = include_str!("../../src/hashlife/memory.rs").replace("\r\n", "\n");
    for eol in ["\n", "\r\n"] {
        let rows = rows.replace('\n', eol);
        let memory = memory.replace('\n', eol);
        let projection = gc_shape_tail::translate_backing(&rows, &memory)?;
        assert!(projection.contains("rust_shape_backing_commit"));
        for (before, after) in [
            (
                "if first_new > first_old { first_new } else { 0 }",
                "if first_new > first_old { first_new - first_old } else { 0 }",
            ),
            (
                "page.extend_from_slice(&self.segments[0]);",
                "page.clear();",
            ),
            (
                "replacement.rotate_left(missing);",
                "replacement.rotate_right(missing);",
            ),
            ("self.segments.truncate(old_len);", "self.segments.clear();"),
            ("self.segment_bytes = new_bytes;", "self.segment_bytes = 0;"),
            (
                "if replacement.capacity() != target",
                "if replacement.capacity() < target",
            ),
        ] {
            let changed = rows.replacen(before, after, 1);
            assert_ne!(rows, changed, "missing row mutation {before}");
            assert!(
                gc_shape_tail::translate_backing(&changed, &memory).is_err(),
                "{before}"
            );
        }
        for (before, after) in [
            (
                ".growth_reservation_bytes(appended)",
                ".growth_reservation_bytes(0)",
            ),
            (
                "table_bytes.checked_add(metadata_bytes)",
                "table_bytes.checked_add(0)",
            ),
            (
                ".try_reserve_exact(shape.metadata_extra)",
                ".try_reserve_exact(0)",
            ),
        ] {
            let changed = memory.replacen(before, after, 1);
            assert_ne!(memory, changed, "missing memory mutation {before}");
            assert!(
                gc_shape_tail::translate_backing(&rows, &changed).is_err(),
                "{before}"
            );
        }
    }
    Ok(())
}
