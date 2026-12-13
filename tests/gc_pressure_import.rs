#[path = "proof_rust_import/gc_pressure.rs"]
mod gc_pressure;

#[test]
fn pressure_reservation_and_pinning_reject_semantic_mutations() -> Result<(), String> {
    let mandatory = include_str!("../src/hashlife/memory/mandatory.rs");
    let discovery = include_str!("../src/hashlife/scheduler/discovery/arena.rs");
    let lifecycle = include_str!("../src/hashlife/cache_lifecycle.rs");
    let memory = include_str!("../src/hashlife/memory.rs");
    let original = gc_pressure::translate(mandatory, discovery, lifecycle, memory)?;
    assert!(original.contains("rust_pressure_preflight"));
    for (before, after) in [
        ("track_caller", "inline"),
        ("projected <= limit", "projected < limit"),
        (
            "!canonical_sufficient && !secondary_sufficient && !result_sufficient",
            "!canonical_sufficient || !secondary_sufficient || !result_sufficient",
        ),
        (
            "retained.checked_sub(releasable)",
            "retained.checked_add(releasable)",
        ),
        (
            "if !fits(wide_allocated_bytes(self.allocated_bytes()))",
            "if fits(wide_allocated_bytes(self.allocated_bytes()))",
        ),
        (
            "self.result_caches.suppress_resident_jump_cache = true",
            "self.result_caches.suppress_resident_jump_cache = false",
        ),
    ] {
        let changed = mandatory.replacen(before, after, 1);
        assert_ne!(changed, mandatory, "missing {before}");
        assert!(
            gc_pressure::translate(&changed, discovery, lifecycle, memory).is_err(),
            "{before}"
        );
    }
    for (before, after) in [
        (
            "active || self.record_active_jump_result",
            "active && self.record_active_jump_result",
        ),
        ("let active = self", "let active = !self"),
        (
            "self.lookup_known_future_jump_result(keys[lane])",
            "self.lookup_known_future_jump_result(keys[0])",
        ),
        (
            "&self.result_caches.jump, keys, &fingerprints, active_lanes",
            "&self.result_caches.jump, keys, &fingerprints, 0",
        ),
        (
            "present[lane] = if let Some(entry)",
            "present[0] = if let Some(entry)",
        ),
    ] {
        let changed = discovery.replacen(before, after, 1);
        assert_ne!(changed, discovery, "missing {before}");
        assert!(
            gc_pressure::translate(mandatory, &changed, lifecycle, memory).is_err(),
            "{before}"
        );
    }
    Ok(())
}
