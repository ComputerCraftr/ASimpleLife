#[path = "proof_rust_import/mod.rs"]
#[allow(
    dead_code,
    reason = "this integration test exercises only the Monge lane importer"
)]
mod rust_import;

use rust_import::monge;

const SOURCE: &str =
    include_str!("../src/hashlife/scheduler/packed_parent/deep_constraint/monge_four_tick.rs");

#[test]
fn lane_import_tracks_source_and_rejects_unsupported_syntax() -> Result<(), String> {
    let definition = monge::lane_definition(SOURCE)?;
    assert!(definition.contains("rust_monge_lane"));
    let renamed = SOURCE
        .replace(
            "fn lane(row: usize, column: usize, latent: usize)",
            "fn lane(r: usize, c: usize, z: usize)",
        )
        .replace("(row * 4 + column) * 2 + latent", "(r * 4 + c) * 2 + z");
    assert_eq!(definition, monge::lane_definition(&renamed)?);
    let mutant = SOURCE.replace(
        "(row * 4 + column) * 2 + latent",
        "(row * 3 + column) * 2 + latent",
    );
    assert_ne!(definition, monge::lane_definition(&mutant)?);
    let unsupported = SOURCE.replace("(row * 4 + column) * 2 + latent", "row / 4");
    assert!(monge::lane_definition(&unsupported).is_err());
    let duplicate =
        format!("{SOURCE}\nfn lane(a: usize, b: usize, c: usize) -> usize {{ a + b + c }}");
    assert!(monge::lane_definition(&duplicate).is_err());
    Ok(())
}

#[test]
fn elimination_preserves_ties_and_tracks_operands() -> Result<(), String> {
    let lower = monge::elimination_definition;
    let expected = lower(SOURCE)?;
    assert_eq!(
        expected,
        lower(&SOURCE.replace("first", "alpha").replace("second", "beta"))?
    );
    for mutant in ["first < second", "second <= first"] {
        assert_ne!(expected, lower(&SOURCE.replace("first <= second", mutant))?);
    }
    assert!(lower(&SOURCE.replace("first.min(second)", "first.max(second)")).is_err());
    Ok(())
}
