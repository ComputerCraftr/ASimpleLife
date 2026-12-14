#[path = "../proof_rust_import/spatial/spatial_jump.rs"]
mod spatial_jump;
#[path = "../proof_rust_import/spatial/spatial_method.rs"]
mod spatial_method;

#[test]
fn spatial_guard_and_same_exponent_reject_mutations() -> Result<(), String> {
    let discovery = include_str!("../../src/hashlife/scheduler/discovery.rs");
    let helper = include_str!("../../src/hashlife/scheduler/discovery/spatial.rs");
    let arena = include_str!("../../src/hashlife/scheduler/discovery/arena.rs");
    let original = spatial_jump::translate(discovery, helper, arena)?;
    assert!(original.contains("rust_spatial_eligible"));
    for (before, after) in [
        ("const SPATIAL: bool", "const SPATIAL: u8"),
        ("if SPATIAL &&", "if !SPATIAL &&"),
        (
            "discovered_step_exp <= discovered_level - 3",
            "discovered_step_exp <= discovered_level - 2",
        ),
        ("item.key == canonical_task", "item.key != canonical_task"),
        (
            "next_exp: discovered_step_exp - 1",
            "next_exp: discovered_step_exp",
        ),
    ] {
        let changed = discovery.replacen(before, after, 1);
        assert_ne!(changed, discovery, "missing {before}");
        assert!(
            spatial_jump::translate(&changed, helper, arena).is_err(),
            "{before}"
        );
    }
    for (before, after) in [
        (
            "try_periodic_dense_empty(root_node, root_step_exp)",
            "try_periodic_dense_empty(root_node, 0)",
        ),
        ("level(root_node) >= 16", "level(root_node) >= 15"),
        ("engine.future_state.h2_guard_enabled()", "false"),
        (
            "engine.cached_jump_result((root_node, root_step_exp))",
            "None",
        ),
        ("engine.poll_advance_cancellation()", "false"),
        ("recursive_in_scope::<true>", "recursive_in_scope::<false>"),
        (
            "cfg!(feature = \"spatial-jump\")",
            "cfg!(feature = \"other-jump\")",
        ),
    ] {
        let changed = arena.replacen(before, after, 1);
        assert_ne!(changed, arena, "missing {before}");
        assert!(
            spatial_jump::translate(discovery, helper, &changed).is_err(),
            "{before}"
        );
    }
    for (before, after) in [
        ("projected_lanes += 1", "projected_lanes += 2"),
        (
            "next_exp: record.cache_key.step_exp",
            "next_exp: record.cache_key.step_exp - 1",
        ),
        (
            "build_step0_provisional_records_staged(projected)",
            "build_other(projected)",
        ),
        (
            "flush_recursive_kernel_candidates(false, candidates, state)",
            "flush_recursive_kernel_candidates(true, candidates, state)",
        ),
    ] {
        let changed = helper.replacen(before, after, 1);
        assert_ne!(changed, helper, "missing {before}");
        assert!(
            spatial_jump::translate(discovery, &changed, arena).is_err(),
            "{before}"
        );
    }
    Ok(())
}
