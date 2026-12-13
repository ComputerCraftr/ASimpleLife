#[allow(dead_code, reason = "The separate pressure importer has its own tests")]
#[path = "proof_rust_import/gc_pressure.rs"]
mod gc_pressure;

#[test]
fn active_publication_rejects_unpinned_or_unchecked_wakeup() -> Result<(), String> {
    let results = include_str!("../src/hashlife/canonical/results.rs").replace("\r\n", "\n");
    let flush = include_str!("../src/hashlife/scheduler/flush.rs").replace("\r\n", "\n");
    let memory = include_str!("../src/hashlife/memory.rs").replace("\r\n", "\n");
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
