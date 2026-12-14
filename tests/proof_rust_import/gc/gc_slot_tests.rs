use crate::lowering::gc_slot::*;

mod tests {
    use super::translate_window;

    #[test]
    fn bounded_window_rejects_source_and_geometry_mutations() -> Result<(), String> {
        let slot = include_str!("../../../src/hashlife/arena/slot_search.rs");
        let arena = include_str!("../../../src/hashlife/arena.rs");
        let term = translate_window(slot, arena)?;
        assert!(term.contains("definition rust_slot_window_end"));
        for (before, after) in [
            (
                ".minimum\n                .checked_add(1)",
                ".minimum\n                .checked_add(0)",
            ),
            ("self.next_segment += 1;", "self.next_segment += 2;"),
            ("segment.free_epoch != columns.free_epoch", "false"),
            (
                "self.first_segment.saturating_add(MAX_SEGMENTS)",
                "self.first_segment.saturating_add(1)",
            ),
            ("*budget -= SEGMENT_UNITS;", "*budget -= 1;"),
        ] {
            let before = before.replace('\n', if slot.contains("\r\n") { "\r\n" } else { "\n" });
            let after = after.replace('\n', if slot.contains("\r\n") { "\r\n" } else { "\n" });
            let changed = slot.replacen(&before, &after, 1);
            assert_ne!(changed, slot);
            assert!(translate_window(&changed, arena).is_err());
        }
        let changed = arena.replacen(
            "NODE_SEGMENT_SHIFT: usize = 12",
            "NODE_SEGMENT_SHIFT: usize = 11",
            1,
        );
        assert_ne!(changed, arena);
        assert!(translate_window(slot, &changed).is_err());
        Ok(())
    }
}
