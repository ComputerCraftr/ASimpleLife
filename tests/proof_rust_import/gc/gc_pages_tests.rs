use crate::lowering::gc_pages::*;

mod tests {
    use super::translate;

    #[test]
    fn owned_scatter_import_rejects_root_epoch_phase_and_cancellation_mutations()
    -> Result<(), String> {
        let tail = include_str!("../../../src/hashlife/session/collection/tail.rs");
        let walk = include_str!("../../../src/hashlife/gc/root_walk.rs");
        super::translate_owned(tail, walk)?;
        for (from, to) in [
            ("engine.arena_epoch += 1;", "engine.arena_epoch += 2;"),
            (
                "session.previous_root = session.current_root;",
                "session.previous_root = None;",
            ),
            (
                "self.phase = if self.cutoff.is_some() { 3 } else { 5 };",
                "self.phase = 4;",
            ),
            ("self.slot_cursor, &mut budget", "0, &mut budget"),
        ] {
            let changed = tail.replacen(from, to, 1);
            assert_ne!(changed, tail);
            assert!(super::translate_owned(&changed, walk).is_err());
        }
        let lf = tail.replace("\r\n", "\n");
        for newline in ["\n", "\r\n"] {
            let source = lf.replace('\n', newline);
            super::translate_owned(&source, walk)?;
            let signature =
                format!("pub fn into_session(self) -> HashLifeSession {{{newline}        ");
            let changed = source.replacen(
                &format!("{signature}self.session"),
                &format!("{signature}todo!()"),
                1,
            );
            assert_ne!(changed, source);
            assert!(super::translate_owned(&changed, walk).is_err());
        }
        let changed = walk.replace("pending.snapshot != self.mark_snapshot()", "false");
        assert_ne!(changed, walk);
        assert!(super::translate_owned(tail, &changed).is_err());
        Ok(())
    }

    #[test]
    fn idle_trim_rejects_live_release_and_unmetered_directory() -> Result<(), String> {
        let active = include_str!("../../../src/hashlife/active_index.rs");
        let dense = include_str!("../../../src/hashlife/active_index/dense.rs");
        super::translate_idle(active, dense)?;
        for (from, to) in [
            ("if !self.rows.is_empty()", "if self.rows.is_empty()"),
            ("budget >= FINAL_RELEASE", "budget > 0"),
            ("budget -= FINAL_RELEASE", "budget -= 1"),
            ("1 + 2 * SHARDS", "1 + SHARDS"),
        ] {
            let changed = dense.replace(from, to);
            assert_ne!(changed, dense);
            assert!(super::translate_idle(active, &changed).is_err());
        }
        Ok(())
    }

    #[test]
    fn owned_result_release_rejects_order_budget_and_cursor_mutations() -> Result<(), String> {
        let source = include_str!("../../../src/hashlife/cache_lifecycle.rs");
        for line_endings in [
            source.replace("\r\n", "\n"),
            source.replace("\r\n", "\n").replace('\n', "\r\n"),
        ] {
            let imported = super::verify_result_owners(&line_endings)?;
            assert!(imported.contains("rust_result_owner_order"));
            assert!(imported.contains("rust_result_owner_poll"));
            for (before, after) in [
                ("0 => release!(jump)", "0 => release!(root)"),
                ("*cursor += 1;", "*cursor += 2;"),
                ("*budget -= 1;", "*budget -= 0;"),
                ("if released {", "if !released {"),
            ] {
                let changed = line_endings.replacen(before, after, 1);
                assert_ne!(changed, line_endings);
                assert!(super::verify_result_owners(&changed).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_page_order_budget_and_invalidation_changes() -> Result<(), String> {
        let driver = include_str!("../../../src/hashlife/gc/bounded_release.rs");
        let transform = include_str!("../../../src/hashlife/canonical/transform.rs");
        let dense = include_str!("../../../src/hashlife/active_index/dense.rs");
        let tail = include_str!("../../../src/hashlife/session/collection/tail.rs");
        let shape = include_str!("../../../src/hashlife/session/collection/shape_reclaim.rs");
        translate(driver, transform, dense, tail, shape)?;
        let bad_result_tail = tail.replacen("result_cursor: 0", "result_cursor: 1", 1);
        assert_ne!(bad_result_tail, tail);
        assert!(translate(driver, transform, dense, &bad_result_tail, shape).is_err());
        let bad_result_shape = shape.replacen("result_cursor: 0", "result_cursor: 1", 1);
        assert_ne!(bad_result_shape, shape);
        assert!(translate(driver, transform, dense, tail, &bad_result_shape).is_err());
        let bad_tail = tail.replacen("shard_cursor: 0", "shard_cursor: 1", 1);
        assert_ne!(bad_tail, tail);
        assert!(translate(driver, transform, dense, &bad_tail, shape).is_err());
        let bad_shape = shape.replacen("shard_cursor: 0", "shard_cursor: 1", 1);
        assert_ne!(bad_shape, shape);
        assert!(translate(driver, transform, dense, tail, &bad_shape).is_err());
        for (before, after) in [
            ("if bytes != 0", "if bytes == 0"),
            ("*budget -= 1;", "*budget -= 0;"),
        ] {
            let changed = dense.replacen(before, after, 1);
            assert_ne!(changed, dense);
            assert!(translate(driver, transform, &changed, tail, shape).is_err());
        }
        for (before, after) in [
            (
                "budget.min(super::tail::OPTIONAL_PAGE_RELEASE_UNITS)",
                "budget",
            ),
            ("budget -= page_limit - page_budget;", "budget -= 1;"),
        ] {
            let changed = shape.replacen(before, after, 1);
            assert_ne!(changed, shape);
            let actual = translate(driver, transform, dense, tail, &changed);
            assert!(actual.is_err());
        }
        for changed in [
            tail.replace(
                "let mut budget = OPTIONAL_PAGE_RELEASE_UNITS;",
                "let mut budget = GC_SLICE_UNITS;",
            ),
            tail.replace(
                "OPTIONAL_PAGE_RELEASE_UNITS, budget",
                "GC_SLICE_UNITS, budget",
            ),
            tail.replace(
                "pub(super) const OPTIONAL_PAGE_RELEASE_UNITS",
                "#[cfg(test)] pub(super) const OPTIONAL_PAGE_RELEASE_UNITS",
            ),
            format!("{tail}\nconst OPTIONAL_PAGE_RELEASE_UNITS: usize = 1;"),
        ] {
            assert!(translate(driver, transform, dense, &changed, shape).is_err());
        }
        assert!(
            translate(
                &driver.replace(
                    "&& self.active_jump_results.release_pages_slice(budget)",
                    "|| self.active_jump_results.release_pages_slice(budget)"
                ),
                transform,
                dense,
                tail,
                shape
            )
            .is_err()
        );
        assert!(
            translate(
                driver,
                &transform.replace("nodes.clear()", "packed_roots.clear()"),
                dense,
                tail,
                shape
            )
            .is_err()
        );
        assert!(
            translate(
                driver,
                &transform.replace("&& self", "|| self"),
                dense,
                tail,
                shape
            )
            .is_err()
        );
        assert!(
            translate(
                driver,
                transform,
                &dense.replace(
                    "self.rows.release_unused_tail_slice(budget)",
                    "self.rows.release_unused_tail_slice(&mut 4096)"
                ),
                tail,
                shape
            )
            .is_err()
        );
        assert!(
            translate(
                driver,
                transform,
                dense,
                &tail.replace("self.phase = 6;", "self.phase = 1;"),
                shape
            )
            .is_err()
        );
        assert!(
            translate(
                driver,
                transform,
                dense,
                tail,
                &shape.replace("self.phase = 7;", "self.phase = 1;")
            )
            .is_err()
        );
        Ok(())
    }
}
