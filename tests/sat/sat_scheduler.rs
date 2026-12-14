#[path = "../proof_rust_import/mod.rs"]
#[allow(dead_code, reason = "Only the SAT caller importer is exercised here")]
mod import;

#[test]
fn sat_scheduler_import_checks_fast_exit_and_fallthrough() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/discovery.rs");
    let original = import::sat_scheduler::translate(source)?;
    let formatting = source.replacen("return result;", "return /* root */ result;", 1);
    assert_eq!(original, import::sat_scheduler::translate(&formatting)?);
    for (before, after) in [
        (
            "self.dispatch_packed_parent_h1(root_node, root_step_exp)",
            "self.dispatch_packed_parent_h1(root_node, 0)",
        ),
        (
            "self.insert_jump_result(root_key, result);",
            "self.insert_jump_result(root_key, self.dead_leaf);",
        ),
        (
            "let root_key = (root_node, root_step_exp);",
            "let root_key = (root_node, 0);",
        ),
        (
            "self.stats.scheduler.packed_parent_cold_joins += 1;",
            "self.stats.scheduler.packed_parent_cold_joins += 2;",
        ),
        (
            "let level = self.node_columns.level(root_node) as usize;",
            "let level = 0_usize;",
        ),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(import::sat_scheduler::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn sat_publication_import_rejects_failed_result_and_cancellation_mutations() -> Result<(), String> {
    let results = include_str!("../../src/hashlife/canonical/results.rs");
    let memory = include_str!("../../src/hashlife/memory.rs");
    let original = import::sat_scheduler::translate_publication(results, memory)?;
    assert!(original.contains("rust_sat_fast_publication_gate"));
    let configured = results.replacen(
        "impl HashLifeEngine {",
        "#[cfg(test)] impl HashLifeEngine {",
        1,
    );
    assert_ne!(configured, results);
    assert!(import::sat_scheduler::translate_publication(&configured, memory).is_err());
    let start = results
        .find("fn insert_jump_result(")
        .ok_or("missing insertion")?;
    for (before, after) in [
        (
            "if self.allocation_failed() {",
            "if !self.allocation_failed() {",
        ),
        (
            "self.record_and_publish_jump_entry(",
            "self.publish_future_jump_entry(",
        ),
    ] {
        let suffix = results[start..].replacen(before, after, 1);
        let mutant = format!("{}{}", &results[..start], suffix);
        assert_ne!(mutant, results);
        assert!(import::sat_scheduler::translate_publication(&mutant, memory).is_err());
    }
    let mutant = memory.replacen("Some(EngineAllocationFailure::Cancelled)", "None", 1);
    assert_ne!(mutant, memory);
    assert!(import::sat_scheduler::translate_publication(results, &mutant).is_err());
    Ok(())
}
