#[path = "proof_rust_import/spatial_jump.rs"]
mod spatial_jump;
#[path = "proof_rust_import/spatial_method.rs"]
mod spatial_method;

#[test]
fn spatial_guard_and_same_exponent_reject_mutations() -> Result<(), String> {
    let discovery = include_str!("../src/hashlife/scheduler/discovery.rs");
    let helper = include_str!("../src/hashlife/scheduler/discovery/spatial.rs");
    let original = spatial_jump::translate(discovery, helper)?;
    assert!(original.contains("rust_spatial_eligible"));
    for (before, after) in [
        (
            "cfg!(feature = \"spatial-jump\")",
            "cfg!(feature = \"other-jump\")",
        ),
        ("level >= 16", "level >= 15"),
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
            spatial_jump::translate(&changed, helper).is_err(),
            "{before}"
        );
    }
    for (before, after) in [
        (
            "next_exp: record.cache_key.step_exp",
            "next_exp: record.cache_key.step_exp - 1",
        ),
        (
            "build_step0_provisional_records_staged(projected, true)",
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
            spatial_jump::translate(discovery, &changed).is_err(),
            "{before}"
        );
    }
    Ok(())
}
