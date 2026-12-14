use crate::lowering::gc_pressure::*;

mod tests {
    use super::translate;

    #[test]
    fn rejects_secondary_accounting_release_and_guard_mutations() -> Result<(), String> {
        let mandatory = include_str!("../../../src/hashlife/memory/mandatory.rs");
        let discovery = include_str!("../../../src/hashlife/scheduler/discovery/arena.rs");
        let lifecycle = include_str!("../../../src/hashlife/cache_lifecycle.rs");
        let memory = include_str!("../../../src/hashlife/memory.rs");
        assert!(translate(mandatory, discovery, lifecycle, memory).is_ok());
        for (before, after) in [
            (
                "after.checked_sub(secondary)",
                "after.checked_add(secondary)",
            ),
            ("secondary != 0", "secondary == 0"),
            (
                "!canonical_sufficient && secondary_sufficient",
                "secondary_sufficient",
            ),
            (
                "!canonical_sufficient && !secondary_sufficient && !result_sufficient",
                "!canonical_sufficient && !result_sufficient",
            ),
        ] {
            let changed = mandatory.replacen(before, after, 1);
            assert_ne!(changed, mandatory);
            assert!(
                translate(&changed, discovery, lifecycle, memory).is_err(),
                "{before}"
            );
        }
        for (before, after) in [
            (
                "self.ensure_mandatory_reservation(required_bytes)",
                "self.ensure_mandatory_reservation(0)",
            ),
            (
                "reservation_bytes_for_insert_with_fingerprint(&key, fingerprint)",
                "reservation_bytes_for_insert_with_fingerprint(&key, 0)",
            ),
            (
                ".try_insert_with_fingerprint(key, fingerprint, value)",
                ".try_insert_with_fingerprint(key, 0, value)",
            ),
        ] {
            let start = memory
                .find("fn record_active_jump_result")
                .ok_or("missing active method")?;
            let changed_tail = memory[start..].replacen(before, after, 1);
            let changed = format!("{}{}", &memory[..start], changed_tail);
            assert_ne!(changed, memory);
            assert!(
                translate(mandatory, discovery, lifecycle, &changed).is_err(),
                "{before}"
            );
        }
        for (before, after) in [
            ("self.root.allocated_bytes()", "self.jump.allocated_bytes()"),
            (
                "self.bounds.release_storage();",
                "self.jump.release_storage();",
            ),
            (
                "self.overlap.release_storage();",
                "self.oriented.release_storage();",
            ),
        ] {
            let changed = lifecycle.replacen(before, after, 1);
            assert_ne!(changed, lifecycle);
            assert!(
                translate(mandatory, discovery, &changed, memory).is_err(),
                "{before}"
            );
        }
        Ok(())
    }
}
