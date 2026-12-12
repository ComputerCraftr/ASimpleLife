#[path = "proof_rust_import/mod.rs"]
#[allow(dead_code, reason = "Only the SAT caller importer is exercised here")]
mod import;

#[test]
fn sat_scheduler_import_checks_fast_exit_and_fallthrough() -> Result<(), String> {
    let source = include_str!("../src/hashlife/scheduler/discovery.rs");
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
