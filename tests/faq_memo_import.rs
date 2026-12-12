#[path = "proof_rust_import/faq_memo.rs"]
mod faq_memo;
#[path = "proof_rust_import/faq_session.rs"]
#[allow(dead_code, reason = "The memo importer reuses the session frontend")]
mod faq_session;

#[test]
fn memo_key_publication_and_default_reject_mutation() -> Result<(), String> {
    let session = include_str!("../src/hashlife/session/faq_demand.rs");
    let donor = include_str!("../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let runtime = include_str!("../src/hashlife/future/runtime.rs");
    let original = faq_memo::translate(session, donor, runtime)?;
    assert!(original.contains("rust_faq_memo_valid"));
    let start = session
        .find("fn try_faq_four_tick(")
        .ok_or("missing caller")?;
    for (before, after) in [
        ("memo.owner == root", "memo.owner != root"),
        ("memo.epoch == epoch", "memo.epoch != epoch"),
        (
            "memo.generation == self.current_generation",
            "memo.generation != self.current_generation",
        ),
        (
            "memo.source_origin == source_origin",
            "memo.source_origin != source_origin",
        ),
        ("memo.chart_origin == origin", "memo.chart_origin != origin"),
        ("memo.demand == demand", "memo.demand != demand"),
        ("response: result,", "response: memo.response,"),
        (
            "self.engine.arena_epoch != epoch",
            "self.engine.arena_epoch == epoch",
        ),
    ] {
        let mut changed = session.to_owned();
        let offset = changed[start..]
            .find(before)
            .ok_or_else(|| format!("missing {before}"))?
            + start;
        changed.replace_range(offset..offset + before.len(), after);
        assert!(
            faq_memo::translate(&changed, donor, runtime).is_err(),
            "{before}"
        );
    }
    for (before, after) in [
        (
            "pub(in crate::hashlife) epoch: u64,",
            "pub(in crate::hashlife) epoch: u32,",
        ),
        (
            "pub(in crate::hashlife) weights: [u8; 2],",
            "pub(in crate::hashlife) weights: [u8; 3],",
        ),
        (
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
            "#[derive(Clone, Copy, Debug)]",
        ),
    ] {
        let changed = donor.replacen(before, after, 1);
        assert_ne!(changed, donor);
        assert!(
            faq_memo::translate(session, &changed, runtime).is_err(),
            "{before}"
        );
    }
    let changed = runtime.replacen("faq_memo: None,", "faq_memo: Some(value),", 1);
    assert_ne!(changed, runtime);
    assert!(faq_memo::translate(session, donor, &changed).is_err());
    Ok(())
}
