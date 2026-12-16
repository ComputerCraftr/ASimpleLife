const LEAF: &str = include_str!("../../src/hashlife/node/packed_leaf.rs");
#[path = "../support/donor_mutation.rs"]
mod donor_mutation;
use asl_proof_import::encoded_dispatch;

const SOURCE: &str = include_str!("../../src/hashlife/scheduler/packed_parent.rs");
const DEEP: &str = include_str!("../../src/hashlife/scheduler/packed_parent/deep_constraint.rs");
const ADVANCE: &str = include_str!("../../src/hashlife/advance.rs");
const WAVE: &str = include_str!("../../src/hashlife/scheduler/discovery/constraint_wave.rs");
const GC: &str = include_str!("../../src/hashlife/gc.rs");
const TAIL: &str = include_str!("../../src/hashlife/session/collection/tail.rs");
const ROOT_WALK: &str = include_str!("../../src/hashlife/gc/root_walk.rs");
const RESULTS: &str = include_str!("../../src/hashlife/canonical/results.rs");
const TRANSFORM: &str = include_str!("../../src/hashlife/canonical/transform.rs");

#[test]
fn importer_checks_transform_frame_publication() -> Result<(), String> {
    let definitions = encoded_dispatch::render_transform_frame(TRANSFORM)?;
    assert!(definitions.contains("definition rust_encoded_transform_children"));
    assert_eq!(
        definitions,
        encoded_dispatch::render_transform_frame(&donor_mutation::alternate_endings(TRANSFORM))?
    );
    Ok(())
}

#[test]
fn importer_checks_owned_cache_hit_and_materializer() -> Result<(), String> {
    let definitions = encoded_dispatch::render_owned_hit(RESULTS)?;
    assert!(definitions.contains("definition rust_encoded_owned_hit"));
    assert_eq!(
        definitions,
        encoded_dispatch::render_owned_hit(&donor_mutation::alternate_endings(RESULTS))?
    );
    Ok(())
}

#[test]
fn importer_checks_scheduler_exclusion_and_publication() -> Result<(), String> {
    let definitions = encoded_dispatch::render_scheduler(ADVANCE, WAVE, GC)?;
    assert!(definitions.contains("definition rust_encoded_wave_publish"));
    assert_eq!(
        definitions,
        encoded_dispatch::render_scheduler(
            &donor_mutation::alternate_endings(ADVANCE),
            &donor_mutation::alternate_endings(WAVE),
            &donor_mutation::alternate_endings(GC),
        )?
    );
    Ok(())
}

#[test]
fn importer_checks_exclusive_tail_owner() -> Result<(), String> {
    encoded_dispatch::verify_tail_owner(TAIL, ROOT_WALK)?;
    encoded_dispatch::verify_tail_owner(
        &donor_mutation::alternate_endings(TAIL),
        &donor_mutation::alternate_endings(ROOT_WALK),
    )
}

#[test]
fn importer_checks_exact_encoded_caller_and_physical_tile_order() -> Result<(), String> {
    let original = check(SOURCE, DEEP, LEAF)?;
    let alternate = check(
        &donor_mutation::alternate_endings(SOURCE),
        &donor_mutation::alternate_endings(DEEP),
        &donor_mutation::alternate_endings(LEAF),
    )?;
    assert_eq!(original, alternate);
    Ok(())
}

fn check(source: &str, deep: &str, leaf: &str) -> Result<String, String> {
    let original = encoded_dispatch::render(source, deep, leaf)?;
    assert!(original.contains("definition rust_encoded_dispatch"));
    assert!(original.contains("definition rust_encoded_preflight_refuses"));
    assert!(original.contains("definition rust_encoded_assembled_words"));
    let formatted = donor_mutation::mutate_once(
        source,
        "words[y * 4 + x] = word;",
        "words [ y * 4 + x ] = word ;",
    );
    assert_eq!(original, encoded_dispatch::render(&formatted, deep, leaf)?);
    for (before, after) in [
        (
            "self.packed_level_three_word(child);",
            "self.packed_level_three_word(node);",
        ),
        ("words[y * 4 + x] = word;", "words[x * 4 + y] = word;"),
        (
            "let y = (quadrant / 2) * 2 + local / 2;",
            "let y = (quadrant / 2) * 2 + local % 2;",
        ),
        (
            "let x = (quadrant % 2) * 2 + local % 2;",
            "let x = (quadrant % 2) * 2 + local / 2;",
        ),
        (
            "options.read_limit < deep_constraint::VALUE_READ_BOUND\n            || self.node_columns.level(node) != 5",
            "options.read_limit < deep_constraint::VALUE_READ_BOUND\n            || self.node_columns.level(node) != 4",
        ),
        (
            "options.read_limit < deep_constraint::VALUE_READ_BOUND",
            "options.read_limit > deep_constraint::VALUE_READ_BOUND",
        ),
        (
            "(through_glider::physical::first_hit(words, demand)?, false)\n        };\n        if self.arena_epoch != epoch",
            "(through_glider::physical::first_hit(words, demand)?, false)\n        };\n        if self.arena_epoch == epoch",
        ),
        (
            "through_glider::physical::first_hit(words, demand)?",
            "through_glider::first_hit(words, demand)?",
        ),
        (
            "through_mask::first_hit_or_fallback(words, demand)?",
            "through_mask::first_hit(words, demand).map(|hit| (hit, true))?",
        ),
        (
            "let words = self.packed_level_five_words(node);",
            "let words = [0_u64; 16];",
        ),
        (
            "through_glider::physical::admit_seam(demand.physical_seam).is_none()",
            "through_glider::physical::admit_seam(demand.physical_seam).is_some()",
        ),
        ("demand.prior == 0", "demand.prior != 0"),
        (
            "demand.prior >= demand.modulus",
            "demand.prior > demand.modulus",
        ),
    ] {
        let mutant = donor_mutation::mutate_once(source, before, after);
        assert!(
            encoded_dispatch::render(&mutant, deep, leaf).is_err(),
            "accepted mutant: {before}"
        );
    }
    for (before, after) in [
        ("prefix.words[0].reverse_bits()", "prefix.words[0]"),
        ("swap(columns, 8,", "swap(columns, 4,"),
        ("0x00f0_00f0_00f0_00f0", "0x00f0_00f0_00f0_0000"),
        ("word ^ moved ^", "word | moved ^"),
    ] {
        let mutant = leaf.replace(before, after);
        assert_ne!(mutant, leaf);
        assert!(encoded_dispatch::render(source, deep, &mutant).is_err());
    }
    let bound = donor_mutation::mutate_once(
        deep,
        "VALUE_READ_BOUND: usize = 20_000",
        "VALUE_READ_BOUND: usize = 19_999",
    );
    assert!(encoded_dispatch::render(source, &bound, leaf).is_err());
    Ok(original)
}

#[test]
fn direct_chart_callees_are_source_bound() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/through_glider.rs");
    let expected = encoded_dispatch::render_direct_admission(source)?;
    assert!(expected.contains("rust_encoded_bounded_admission"));
    assert!(expected.contains("rust_encoded_sector_admission"));
    let alternate = donor_mutation::alternate_endings(source);
    for donor in [source, alternate.as_str()] {
        assert_eq!(expected, encoded_dispatch::render_direct_admission(donor)?);
        for (before, after) in [
            ("(0..4_u8).any(|rotation|", "(0..3_u8).any(|rotation|"),
            (
                "if chart_is_dihedral(frame) {",
                "if !chart_is_dihedral(frame) {",
            ),
            ("Some(frame)\n    } else", "None\n    } else"),
            ("Some([a, b, (a + b) % 12])", "Some([b, a, (a + b) % 12])"),
        ] {
            let changed = donor_mutation::mutate_once(donor, before, after);
            assert!(encoded_dispatch::render_direct_admission(&changed).is_err());
        }
    }
    Ok(())
}

#[test]
fn physical_seam_import_rejects_semantic_mutations() -> Result<(), String> {
    use asl_proof_import::encoded_physical_seam;
    const PHYSICAL: &str =
        include_str!("../../src/hashlife/scheduler/packed_parent/through_glider/physical.rs");
    const PARENT: &str =
        include_str!("../../src/hashlife/scheduler/packed_parent/through_glider.rs");
    let original = encoded_physical_seam::render(PHYSICAL, PARENT)?;
    assert!(original.contains("definition rust_physical_admit"));
    assert!(original.contains("definition rust_physical_values"));
    assert_eq!(
        original,
        encoded_physical_seam::render(
            &donor_mutation::alternate_endings(PHYSICAL),
            &donor_mutation::alternate_endings(PARENT),
        )?
    );
    for (before, after) in [
        (
            "for action in D4Symmetry::ALL {",
            "#[cfg(any())] for action in D4Symmetry::ALL {",
        ),
        ("(x + 2, y + 2)", "(x + 1, y + 2)"),
        ("inverse[destination] =", "inverse[source] ="),
        (
            "source_demand.physical_seam = [0, 1, 2, 3]",
            "source_demand.physical_seam = [1, 0, 2, 3]",
        ),
        (
            "physical.inverse[usize::from(frames[0][usize::from(frames[1][i])])]",
            "physical.inverse[usize::from(frames[1][usize::from(frames[0][i])])]",
        ),
        (
            "no_hit_masks[1] |= 1_u16 << mask;",
            "no_hit_masks[0] |= 1_u16 << mask;",
        ),
        (
            "first.prior == 0 || mask == source_mask",
            "first.prior == 0 && mask == source_mask",
        ),
        ("prior: first.prior,", "prior: demand.prior,"),
        (".position(|&v| v != 0)", ".rposition(|&v| v != 0)"),
    ] {
        let mutant = donor_mutation::mutate_once(PHYSICAL, before, after);
        assert!(
            encoded_physical_seam::render(&mutant, PARENT).is_err(),
            "accepted mutant: {before}"
        );
    }
    let missing = donor_mutation::mutate_once(
        PARENT,
        "pub(in crate::hashlife) mod physical;",
        "mod physical;",
    );
    assert!(encoded_physical_seam::render(PHYSICAL, &missing).is_err());
    Ok(())
}

#[test]
fn physical_crop_import_rejects_mutation() -> Result<(), String> {
    use asl_proof_import::encoded_physical_workload;
    const SOURCE: &str =
        include_str!("../../src/hashlife/future/runtime/workloads/through_first_hit.rs");
    let original = encoded_physical_workload::render(SOURCE)?;
    assert!(original.contains("definition rust_physical_crop_coord"));
    assert_eq!(
        original,
        encoded_physical_workload::render(&donor_mutation::alternate_endings(SOURCE))?
    );
    for (before, after) in [
        ("pub(super) fn measure(", "pub(crate) fn measure("),
        (
            "through_glider::{Demand, FirstHit, physical}",
            "through_glider::{Demand, FirstHit}",
        ),
        (
            "let result = engine.advance_pow2(source, 3);",
            "let result = engine.advance_pow2(source, 2);",
        ),
        (
            "physical.action.transform_coords(x, y, 15)",
            "physical.action.transform_coords(x, y, 14)",
        ),
        (
            "transported[ty][tx] = alive;",
            "transported[tx][ty] = alive;",
        ),
        (
            "let elapsed = started.elapsed().as_nanos();",
            "let elapsed = 0_u128;",
        ),
    ] {
        let mutant = donor_mutation::mutate_once(SOURCE, before, after);
        assert!(
            encoded_physical_workload::render(&mutant).is_err(),
            "accepted mutant: {before}"
        );
    }
    Ok(())
}

#[test]
fn public_through_sampler_import_rejects_wrong_packing() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/session/through_seam.rs");
    let bitgrid = include_str!("../../src/bitgrid.rs");
    let imported = asl_proof_import::encoded_session::render(source, bitgrid)?;
    assert!(imported.contains("rust_through_sample_words"));
    asl_proof_import::encoded_session::verify_sample(source)?;
    assert!(matches!(
        asl_proof_import::encoded_session::verify_sample(include_str!("fixtures/through_bad_pack.fixture")),
        Err(reason) if reason == "sample cell packing"
    ));
    Ok(())
}
