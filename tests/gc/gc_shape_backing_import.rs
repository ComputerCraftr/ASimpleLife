use asl_proof_import::gc_shape_tail;

#[test]
fn compact_backing_transaction_rejects_ownership_and_charge_mutations() -> Result<(), String> {
    let rows = include_str!("../../src/hashlife/shape_rows.rs").replace("\r\n", "\n");
    let memory = include_str!("../../src/hashlife/memory.rs").replace("\r\n", "\n");
    let mandatory =
        include_str!("../../src/hashlife/memory/mandatory_nodes.rs").replace("\r\n", "\n");
    for eol in ["\n", "\r\n"] {
        let rows = rows.replace('\n', eol);
        let memory = memory.replace('\n', eol);
        let mandatory = mandatory.replace('\n', eol);
        let projection = gc_shape_tail::translate_backing(&rows, &memory, &mandatory)?;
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
            (
                "preparation::PreparedRows::begin(self, additional)",
                "preparation::PreparedRows::begin(self, 0)",
            ),
            (
                "preparation.poll(self, &mut budget)",
                "preparation.poll(self, &mut 0)",
            ),
            (".commit(self, &mut budget)?", ".commit(self, &mut 0)?"),
        ] {
            let changed = rows.replacen(before, after, 1);
            assert_ne!(rows, changed, "missing row mutation {before}");
            assert!(
                gc_shape_tail::translate_backing(&changed, &memory, &mandatory).is_err(),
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
        ] {
            let changed = memory.replacen(before, after, 1);
            assert_ne!(memory, changed, "missing memory mutation {before}");
            assert!(
                gc_shape_tail::translate_backing(&rows, &changed, &mandatory).is_err(),
                "{before}"
            );
        }
        for (before, after) in [
            (
                ".try_reserve_exact(shape.metadata_extra)",
                ".try_reserve_exact(0)",
            ),
            (
                "self.try_atomic_node_batch(additional, arena_additional, shape.metadata_extra)",
                "self.try_atomic_node_batch(additional, 0, shape.metadata_extra)",
            ),
            (
                "self.reserve_compact_index_pair_bounded(additional)",
                "self.reserve_compact_index_pair_bounded(0)",
            ),
            (
                "self.reserve_shape_index(additional)",
                "self.reserve_shape_index(0)",
            ),
            ("return self.reject_allocation(candidate);", "return true;"),
        ] {
            let changed = mandatory.replacen(before, after, 1);
            assert_ne!(mandatory, changed, "missing mandatory mutation {before}");
            assert!(
                gc_shape_tail::translate_backing(&rows, &memory, &changed).is_err(),
                "{before}"
            );
        }
    }
    Ok(())
}

#[test]
fn staged_batch_owner_source_is_checked() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/memory/batch_prepare.rs");
    let definitions = asl_proof_import::gc_batch_owner::translate(
        source,
        include_str!("../../src/hashlife/memory.rs"),
    )?;
    assert!(definitions.contains("rust_batch_disposition"));
    Ok(())
}
