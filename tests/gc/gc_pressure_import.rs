#[path = "../proof_rust_import/gc/gc_pressure.rs"]
mod gc_pressure;

#[test]
fn pressure_reservation_and_pinning_reject_semantic_mutations() -> Result<(), String> {
    let mandatory = include_str!("../../src/hashlife/memory/mandatory.rs");
    let discovery = include_str!("../../src/hashlife/scheduler/discovery/arena.rs");
    let lifecycle = include_str!("../../src/hashlife/cache_lifecycle.rs");
    let memory = include_str!("../../src/hashlife/memory.rs");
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

#[test]
fn active_publication_rejects_unpinned_or_unchecked_wakeup() -> Result<(), String> {
    let results = include_str!("../../src/hashlife/canonical/results.rs").replace("\r\n", "\n");
    let flush = include_str!("../../src/hashlife/scheduler/flush.rs").replace("\r\n", "\n");
    let memory = include_str!("../../src/hashlife/memory.rs").replace("\r\n", "\n");
    for eol in ["\n", "\r\n"] {
        let results = results.replace('\n', eol);
        let flush = flush.replace('\n', eol);
        let memory = memory.replace('\n', eol);
        assert!(
            gc_pressure::translate_publication(&results, &flush, &memory)?
                .contains("rust_pressure_delivery")
        );
        for (before, after) in [
            (
                "if !self.record_active_jump_result(key, fingerprint, entry)",
                "if self.record_active_jump_result(key, fingerprint, entry)",
            ),
            (
                "self.publish_future_jump_entry(key, entry);",
                "self.publish_future_jump_entry(key, entry); self.allocation_failure = None;",
            ),
        ] {
            let changed = results.replacen(before, after, 1);
            assert_ne!(results, changed);
            assert!(gc_pressure::translate_publication(&changed, &flush, &memory).is_err());
        }
        let rerouted = flush.replacen(
            "self.commit_phase2_provisional_batch(",
            "self.commit_phase1_provisional_batch(",
            1,
        );
        assert_ne!(flush, rerouted);
        assert!(gc_pressure::translate_publication(&results, &rerouted, &memory).is_err());
        let (prefix, tail) = flush
            .split_once(
                "self.record_and_publish_jump_entry(lane.key, fingerprint, lane.canonical_entry);",
            )
            .ok_or("missing recursive publication")?;
        let changed_tail = tail.replacen(
            "if self.allocation_failed()",
            "if !self.allocation_failed()",
            1,
        );
        assert_ne!(tail, changed_tail);
        let changed = format!(
            "{prefix}self.record_and_publish_jump_entry(lane.key, fingerprint, lane.canonical_entry);{changed_tail}"
        );
        assert!(gc_pressure::translate_publication(&results, &changed, &memory).is_err());
        let (prefix, tail) = memory
            .split_once("fn reject_allocation(&mut self, requested_bytes: u128)")
            .ok_or("missing rejection")?;
        let changed_tail = tail.replacen("self.allocation_failure = Some(EngineAllocationFailure::Allocation { requested_bytes });", "self.allocation_failure = None;", 1);
        assert_ne!(tail, changed_tail);
        let changed =
            format!("{prefix}fn reject_allocation(&mut self, requested_bytes: u128){changed_tail}");
        assert!(gc_pressure::translate_publication(&results, &flush, &changed).is_err());
    }
    Ok(())
}
