#[path = "../proof_rust_import/mod.rs"]
#[allow(
    dead_code,
    reason = "this integration test exercises only the Monge lane importer"
)]
mod rust_import;

use rust_import::monge;

const SOURCE: &str =
    include_str!("../../src/hashlife/scheduler/packed_parent/deep_constraint/monge_four_tick.rs");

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

#[test]
fn cost_import_binds_each_bit_to_its_own_weight() -> Result<(), String> {
    let lower = monge::cost_definition;
    let expected = lower(SOURCE)?;
    let lf = SOURCE.replace("\r\n", "\n");
    for source in [&lf, &lf.replace('\n', "\r\n")] {
        assert_eq!(lower(source)?, expected);
        let (prefix, suffix) = source
            .split_once("completion_audit::count();")
            .ok_or("missing cost audit")?;
        let unguarded = prefix
            .trim_end()
            .strip_suffix("#[cfg(test)]")
            .ok_or("missing test-only guard")?;
        let mutant = format!("{unguarded}completion_audit::count();{suffix}");
        assert_ne!(&mutant, source);
        assert!(lower(&mutant).is_err());
    }
    assert!(
        lower(&SOURCE.replace("completion_audit::count();", "completion_audit::take();")).is_err()
    );
    for (before, after) in [
        ("factors[0] >> index", "factors[1] >> index"),
        ("weights[1])", "weights[0])"),
    ] {
        assert_ne!(lower(&SOURCE.replacen(before, after, 1))?, expected);
    }
    for after in [
        "factors[0] << index",
        "factors[0] >> 64",
        "factors[2] >> index",
    ] {
        assert!(lower(&SOURCE.replacen("factors[0] >> index", after, 1)).is_err());
    }
    Ok(())
}

#[test]
fn fallback_keeps_the_same_observations_and_demand() -> Result<(), String> {
    let lower = monge::fallback_definition;
    let expected = lower(SOURCE)?;
    for name in ["summarize", "summarize_carry"] {
        let entry = format!("{name}(demand, values, false)");
        assert_ne!(
            lower(&SOURCE.replace(&entry, &format!("{name}(demand, values, true)")))?,
            expected
        );
        assert!(lower(&SOURCE.replace(&entry, &format!("{name}(other, values, false)"))).is_err());
    }
    Ok(())
}

#[test]
fn witnesses_use_natural_labels_for_both_flags() -> Result<(), String> {
    let lower = monge::witness_definition;
    let expected = lower(SOURCE)?;
    assert_eq!(
        lower(&SOURCE.replace("if left {", "if   left   {"))?,
        expected
    );
    for (a, b) in [
        ("if left {", "if right {"),
        ("require_monge && !super", "require_monge && super"),
        ("&mut probes, require_monge", "&mut probes, true"),
        ("1 << lane(a, b, 0)", "1 << lane(b, a, 0)"),
        ("1 << lane(a, b, 1)", "1 << lane(a, b, 0)"),
        ("for b in 0..4", "for b in 0..3"),
        ("eliminate(first, second);", "eliminate(second, first);"),
        ("witnesses |= 1", "witnesses ^= 1"),
    ] {
        assert!(lower(&SOURCE.replace(a, b)).is_err(), "{a}");
    }
    Ok(())
}

#[test]
fn physical_masks_and_latent_position_are_source_bound() -> Result<(), String> {
    let lower = rust_import::monge_inlets::translate;
    let original = lower(SOURCE)?;
    for (a, b) in [
        ("0xff00_ff00_u64", "0xff00_ffff_u64"),
        ("0b1100", "0b1010"),
        ("0xaaaa_aaaa_u64", "0xaaaa_aaab_u64"),
    ] {
        assert_ne!(original, lower(&SOURCE.replace(a, b))?);
    }
    for (a, b) in [
        ("((6, 6), latent)", "((6, 7), latent)"),
        ("ports, None, read", "ports, latent, read"),
        ("mask & 0xf", "mask & 0x7"),
        (
            "!valid_order(demand.rows) || !valid_order(demand.columns)",
            "!valid_order(demand.rows) && !valid_order(demand.columns)",
        ),
        (
            "demand.rows != [0, 1, 2, 3] || demand.columns != [0, 1, 2, 3]",
            "demand.rows != [0, 1, 2, 3] && demand.columns != [0, 1, 2, 3]",
        ),
        (
            "result.source_reads = observation.source_reads",
            "result.source_reads = 0",
        ),
        (
            "result.life_factors = observation.factors",
            "result.life_factors = 0",
        ),
        (
            "result.work_bound = observation.work_bound",
            "result.work_bound = 0",
        ),
        ("return Some(result);", "return None;"),
    ] {
        assert!(SOURCE.contains(a), "mutation did not match: {a}");
        assert!(lower(&SOURCE.replace(a, b)).is_err(), "{a}");
    }
    Ok(())
}

#[test]
fn cost_publication_and_guard_are_checked() -> Result<(), String> {
    let lower = rust_import::monge_inlets::summaries;
    let expected = lower(SOURCE)?;
    let lf = SOURCE.replace("\r\n", "\n");
    for original in [&lf, &lf.replace('\n', "\r\n")] {
        let (start, rest) = original
            .split_once("fn valid_order(")
            .ok_or("missing order")?;
        let (body, tail) = rest.split_once("fn lane(").ok_or("missing lane")?;
        let renamed = body
            .replace("order", "input")
            .replace("used", "seen")
            .replace("item", "value");
        assert_ne!(body, renamed);
        assert_eq!(
            lower(&format!("{start}fn valid_order({renamed}fn lane({tail}"))?,
            expected
        );
        assert_eq!(lower(original)?, expected);
    }
    assert_ne!(lower(&SOURCE.replace("cost(3)?", "cost(2)?"))?, expected);
    for (before, after) in [
        (
            "summarize_carry(demand, factors, false)",
            "summarize_carry(demand, factors, true)",
        ),
        (
            "summarize(demand, factors, false)",
            "summarize(demand, factors, true)",
        ),
        ("item >= 4 || used", "item > 4 || used"),
        ("used |= 1 << item", "used = 1 << item"),
        ("[minor(0)?, minor(1)?]", "[minor(1)?, minor(0)?]"),
        ("carry_minors: Some(minors)", "carry_minors: None"),
        ("minors[1] > 0", "minors[0] > 0"),
        ("cost == minimum", "cost < minimum"),
        ("min_cost: minimum", "min_cost: 0"),
        ("demand.rows[row]", "demand.columns[row]"),
        ("demand.columns[col]", "demand.rows[col]"),
        ("demand.columns[usize::from(index)]", "index"),
        (
            "if require_monge && !super::monge::certify(&cell)",
            "if require_monge && super::monge::certify(&cell)",
        ),
        (
            "super::monge::row_minima(&cell, &mut probes, require_monge)",
            "super::monge::row_minima(&cell, &mut probes, false)",
        ),
    ] {
        assert!(SOURCE.contains(before), "mutation did not match: {before}");
        assert!(lower(&SOURCE.replace(before, after)).is_err(), "{before}");
    }
    let duplicate = format!("{SOURCE}\nfn valid_order(order: [u8; 4]) -> bool {{ true }}");
    assert!(lower(&duplicate).is_err());
    Ok(())
}
