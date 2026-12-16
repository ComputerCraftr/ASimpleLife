use asl_proof_import as lowering;
const MORTON_SOURCE: &str = include_str!("../src/hashlife/morton.rs");
const TILE_LAYOUT: &str = include_str!("../src/hashlife/tile_layout.rs");

#[path = "proof_rust_import/syntax_path.rs"]
mod syntax_path_fixtures;

#[path = "proof_rust_import/packet_caller_tests.rs"]
mod packet_caller_tests;
#[path = "proof_rust_import/packet_source_tests.rs"]
mod packet_source_tests;
#[path = "proof_rust_import/parent_empty_peer_tests.rs"]
mod parent_empty_peer_tests;
#[path = "proof_rust_import/parent_extinction_geometry_tests.rs"]
mod parent_extinction_geometry_tests;

#[path = "proof_rust_import/suite.rs"]
mod import;

#[path = "proof_rust_import/sector_tests.rs"]
mod sector_tests;

use lowering::{Contract, translate, verify_geometry};

#[path = "support/donor_mutation.rs"]
mod donor_mutation;
use donor_mutation::mutate_once;

#[test]
fn multiline_mutations_preserve_checkout_line_endings() {
    for eol in ["\n", "\r\n"] {
        let text = ["a", "b", "a", "b"].join(eol);
        assert_eq!(
            mutate_once(&text, "a\nb", "c\nd"),
            ["c", "d", "a", "b"].join(eol)
        );
    }
}

const SOURCE: &str = include_str!("../src/hashlife/scheduler/packed_parent/separator.rs");
const H1_SOURCE: &str = include_str!("../src/hashlife/kernels/future.rs");
const PARENT_SOURCE: &str = include_str!("../src/hashlife/scheduler/packed_parent.rs");
const H2_SOURCE: &str = include_str!("../src/hashlife/canonical/h2_guard.rs");

#[test]
fn export_h2_sat_input_when_requested() -> Result<(), Box<dyn std::error::Error>> {
    use sha2::{Digest, Sha256};
    use std::fmt::Write as _;
    use std::fs::OpenOptions;
    use std::io::Write as _;

    let Some(path) = std::env::var_os("ASL_H2_SAT_INPUT") else {
        return Ok(());
    };
    let masks = lowering::h2_guard::import_masks(H2_SOURCE, MORTON_SOURCE)?;
    let mut source_sha256 = String::with_capacity(64);
    for byte in Sha256::digest(H2_SOURCE) {
        write!(source_sha256, "{byte:02x}")?;
    }
    let input = serde_json::json!({
        "schema": "asimplelife-h2-donor-v1",
        "sourceSha256": source_sha256,
        "rowMajorNwLsb": format!("0x{:016x}", masks.base),
        "mortonNwMsb": masks.morton.map(|mask| format!("0x{mask:016x}")),
    });
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut file, &input)?;
    writeln!(file)?;
    Ok(())
}

#[test]
fn h2_guard_import_tracks_mask_actions_and_closure() -> Result<(), String> {
    let original = lowering::h2_guard::translate(H2_SOURCE, MORTON_SOURCE)?;
    assert!(original.contains("rust_h2_leaf_empty"));
    let formatting = H2_SOURCE.replacen("bits & !mask == 0", "bits /* guard */ & !mask == 0", 1);
    assert_eq!(
        original,
        lowering::h2_guard::translate(&formatting, MORTON_SOURCE)?
    );
    let renamed = H2_SOURCE
        .replacen(
            "fn h2_leaf_empty(bits: u64)",
            "fn h2_leaf_empty(word: u64)",
            1,
        )
        .replacen(
            "|mask| bits & !mask == 0",
            "|candidate| word & !candidate == 0",
            1,
        );
    assert_eq!(
        original,
        lowering::h2_guard::translate(&renamed, MORTON_SOURCE)?
    );
    let mask = H2_SOURCE.replacen("0x10_0824_0000", "0x10_082c_0000", 1);
    assert_ne!(
        original,
        lowering::h2_guard::translate(&mask, MORTON_SOURCE)?
    );
    let coordinate = H2_SOURCE.replacen("1 => (7 - y, x)", "1 => (6 - y, x)", 1);
    let changed = lowering::h2_guard::translate(&coordinate, MORTON_SOURCE);
    assert!(changed.is_err() || changed? != original);
    let closure = H2_SOURCE.replacen("bits & !mask == 0", "bits | !mask == 0", 1);
    assert!(lowering::h2_guard::translate(&closure, MORTON_SOURCE).is_err());
    let morton = MORTON_SOURCE.replacen("(y >> 2) & 1", "(y >> 1) & 1", 1);
    let changed = lowering::h2_guard::translate(H2_SOURCE, &morton);
    assert!(changed.is_err() || changed? != original);
    let unsafe_guard =
        H2_SOURCE.replacen("fn h2_leaf_empty(bits:", "unsafe fn h2_leaf_empty(bits:", 1);
    assert!(lowering::h2_guard::translate(&unsafe_guard, MORTON_SOURCE).is_err());
    let moving_closure = H2_SOURCE.replacen(".any(|mask|", ".any(move |mask|", 1);
    assert!(lowering::h2_guard::translate(&moving_closure, MORTON_SOURCE).is_err());
    let duplicate = format!("{H2_SOURCE}\nfn h2_leaf_empty(_: u64) -> bool {{ false }}");
    assert!(lowering::h2_guard::translate(&duplicate, MORTON_SOURCE).is_err());
    let configured = MORTON_SOURCE.replacen(
        "pub(super) const fn morton3",
        "#[cfg(target_arch = \"x86_64\")]\npub(super) const fn morton3",
        1,
    );
    assert!(lowering::h2_guard::translate(H2_SOURCE, &configured).is_err());
    Ok(())
}

#[test]
fn separator_boundary_expression_import_tracks_source() -> Result<(), String> {
    let original = lowering::separator::translate(SOURCE)?;
    assert!(original.contains("definition rust_separator_boundary_result"));
    assert!(original.contains("definition rust_separator_add_planes"));
    assert!(original.contains("rust_separator_add_planes a b c lane ="));
    assert!(original.contains("rust_separator_add_count a b c lane requested ="));
    assert!(!original.contains("rust_separator_add_planes a b c mask ="));
    let renamed = SOURCE.replace(
        "h1.interior | (BORDER",
        "h1.interior | /* comment */ (BORDER",
    );
    assert_eq!(original, lowering::separator::translate(&renamed)?);
    let changed = SOURCE.replace("(a | h1.outer)", "(a | h1.interior)");
    assert_ne!(original, lowering::separator::translate(&changed)?);
    let shifted = SOURCE.replace("(a | h1.outer)", "(a << h1.outer)");
    assert!(lowering::separator::translate(&shifted).is_err());
    let shadowed = SOURCE.replacen(
        "let h1 = scalar_h1(tile);",
        "let BORDER = 0_u64; let h1 = scalar_h1(tile);",
        1,
    );
    assert!(lowering::separator::translate(&shadowed).is_err());
    let imported = format!("use injected::BORDER;\n{SOURCE}");
    assert!(lowering::separator::translate(&imported).is_err());
    let changed_mask = SOURCE.replacen("0xff81_8181_8181_81ff", "0xff81_8181_8181_81fe", 1);
    assert_ne!(original, lowering::separator::translate(&changed_mask)?);
    let changed_counter = SOURCE.replacen("a ^= mask;", "a |= mask;", 1);
    assert_ne!(original, lowering::separator::translate(&changed_counter)?);
    let invalid_counter = SOURCE.replacen("a ^= mask;", "a += mask;", 1);
    assert!(lowering::separator::translate(&invalid_counter).is_err());
    let invalid_loop = SOURCE.replacen("for n in 0..8", "for n in 0..9", 1);
    assert!(lowering::separator::translate(&invalid_loop).is_err());
    let invalid_guard = SOURCE.replacen("if n < count", "if n <= count", 1);
    assert!(lowering::separator::translate(&invalid_guard).is_err());
    Ok(())
}

#[test]
fn separator_crop_import_tracks_source() -> Result<(), String> {
    let original = lowering::crop::translate(SOURCE)?;
    assert!(original.contains("definition rust_separator_crop"));
    let renamed = SOURCE.replace(
        "let quadrant = (y / 4)",
        "let /* comment */ quadrant = (y / 4)",
    );
    assert_eq!(original, lowering::crop::translate(&renamed)?);
    let wrong_nibble = SOURCE.replace("(row * 8 + 4)) & 15", "(row * 8 + 3)) & 15");
    assert_ne!(original, lowering::crop::translate(&wrong_nibble)?);
    let out_of_bounds = SOURCE.replace("children[quadrant + 1]", "children[quadrant + 4]");
    assert!(lowering::crop::translate(&out_of_bounds).is_err());
    let lf = SOURCE.replace("\r\n", "\n");
    let crlf = lf.replace('\n', "\r\n");
    const CROP_FUNCTION: &str = "fn separator_center_16(";
    for source in [&lf, &crlf] {
        assert_eq!(original, lowering::crop::translate(source)?);
        let (before, crop) = source
            .split_once(CROP_FUNCTION)
            .ok_or("missing crop donor")?;
        let wrong_loop = crop.replacen("for y in 0..8 {", "for y in 0..9 {", 1);
        assert_ne!(crop, wrong_loop);
        let mutant = format!("{before}{CROP_FUNCTION}{wrong_loop}");
        assert!(lowering::crop::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn separator_port_assignment_import_tracks_source() -> Result<(), String> {
    let original = lowering::join::translate(SOURCE)?;
    assert!(original.contains("definition rust_separator_port_value"));
    let formatted = SOURCE.replace(
        "*port = ((children[source]",
        "*port = /* comment */ ((children[source]",
    );
    assert_eq!(original, lowering::join::translate(&formatted)?);
    let mask = SOURCE.replacen("& 1) as u8;", "& 3) as u8;", 1);
    assert_ne!(original, lowering::join::translate(&mask)?);
    let shifted = SOURCE.replacen("children[source] >>", "children[source] <<", 1);
    assert!(lowering::join::translate(&shifted).is_err());
    let wrong_divisor = TILE_LAYOUT.replacen("(y % 8) * 8", "(y % 0) * 8", 1);
    assert!(lowering::tile_layout::translate(&wrong_divisor).is_err());
    Ok(())
}

#[test]
fn separator_count_step_import_tracks_source() -> Result<(), String> {
    let original = lowering::counts_full::translate(SOURCE)?;
    assert!(original.contains("definition rust_separator_step_counts"));
    let comment = SOURCE.replacen(
        "let count = counts[y * 8 + x];",
        "let count = /* comment */ counts[y * 8 + x];",
        1,
    );
    assert_eq!(original, lowering::counts_full::translate(&comment)?);
    let guard = SOURCE.replacen("if count > 8", "if count > 7", 1);
    assert_ne!(original, lowering::counts_full::translate(&guard)?);
    let index = SOURCE.replacen("counts[y * 8 + x]", "counts[y * 8 + x + 1]", 1);
    assert!(lowering::counts_full::translate(&index).is_err());
    let shift = SOURCE.replacen("1_u64 << (y * 8 + x)", "1_u64 << (y * 8 + x + 1)", 1);
    assert!(lowering::counts_full::translate(&shift).is_err());
    let extra = SOURCE.replacen(
        "let mask = 1_u64",
        "let unexpected = 0; let mask = 1_u64",
        1,
    );
    assert!(lowering::counts_full::translate(&extra).is_err());
    Ok(())
}

#[test]
fn separator_joined_step_import_tracks_source() -> Result<(), String> {
    let original = lowering::joined_full::translate(SOURCE)?;
    assert!(original.contains("definition rust_separator_step_8"));
    assert!(original.contains("definition rust_joined_step"));
    let seam = SOURCE.replacen("let gx = ox + px;", "let gx = ox + py;", 1);
    if let Ok(changed) = lowering::joined_full::translate(&seam) {
        assert_ne!(original, changed);
    }
    let diagonal = SOURCE.replacen("if dx == 1 && dy == 1", "if dx == 1 && dy == 2", 1);
    if let Ok(changed) = lowering::joined_full::translate(&diagonal) {
        assert_ne!(original, changed);
    }
    let invalid_loop = SOURCE.replacen("for dx in 0..3", "for dx in 0..4", 1);
    assert!(lowering::joined_full::translate(&invalid_loop).is_err());
    Ok(())
}

#[test]
fn separator_center_import_tracks_source() -> Result<(), String> {
    let original = lowering::center_full::translate(SOURCE)?;
    assert!(original.contains("definition rust_separator_center"));
    let changed = SOURCE.replacen("ticks != 1 && ticks != 2", "ticks != 1 && ticks != 3", 1);
    assert_ne!(original, lowering::center_full::translate(&changed)?);
    let bad_loop = SOURCE.replacen("for _ in 0..ticks", "for _ in 1..ticks", 1);
    assert!(lowering::center_full::translate(&bad_loop).is_err());
    let missing_try = SOURCE.replacen(
        "children = joined_step(children)?;",
        "children = joined_step(children);",
        1,
    );
    assert!(lowering::center_full::translate(&missing_try).is_err());
    Ok(())
}

#[test]
fn separator_center_accepts_crop_loop_alpha_renaming() -> Result<(), String> {
    let start = SOURCE
        .find("pub(super) fn separator_center_16")
        .ok_or("center function missing")?;
    let end = SOURCE[start..]
        .find("#[cfg(test)]")
        .map(|offset| start + offset)
        .ok_or("test module missing")?;
    let renamed = SOURCE[start..end]
        .replacen("for y in 0..8", "for row_index in 0..8", 1)
        .replacen("(y / 4) * 2", "(row_index / 4) * 2", 1)
        .replacen("(y + 4) % 8", "(row_index + 4) % 8", 1)
        .replacen("<< (y * 8)", "<< (row_index * 8)", 1);
    let renamed_source = format!("{}{}{}", &SOURCE[..start], renamed, &SOURCE[end..]);
    assert_eq!(
        lowering::render_theory(SOURCE, H1_SOURCE, PARENT_SOURCE, TILE_LAYOUT)?,
        lowering::render_theory(&renamed_source, H1_SOURCE, PARENT_SOURCE, TILE_LAYOUT)?
    );
    Ok(())
}

#[test]
fn separator_step_and_join_accept_lexical_alpha_renaming() -> Result<(), String> {
    let original = lowering::render_theory(SOURCE, H1_SOURCE, PARENT_SOURCE, TILE_LAYOUT)?;
    let step_start = SOURCE
        .find("pub(super) fn separator_step_8")
        .ok_or("step missing")?;
    let step_end = SOURCE[step_start..]
        .find("fn port_position")
        .map(|offset| step_start + offset)
        .ok_or("step end missing")?;
    let renamed_step = SOURCE[step_start..step_end].replace("dx", "delta_column");
    let step_source = format!(
        "{}{}{}",
        &SOURCE[..step_start],
        renamed_step,
        &SOURCE[step_end..]
    );
    assert_eq!(
        original,
        lowering::render_theory(&step_source, H1_SOURCE, PARENT_SOURCE, TILE_LAYOUT)?
    );

    let join_start = SOURCE.find("fn joined_step").ok_or("joined step missing")?;
    let join_end = SOURCE[join_start..]
        .find("/// NW, NE, SW, SE")
        .map(|offset| join_start + offset)
        .ok_or("joined step end missing")?;
    let renamed_join = SOURCE[join_start..join_end].replace("quadrant", "quad_index");
    let join_source = format!(
        "{}{}{}",
        &SOURCE[..join_start],
        renamed_join,
        &SOURCE[join_end..]
    );
    assert_eq!(
        original,
        lowering::render_theory(&join_source, H1_SOURCE, PARENT_SOURCE, TILE_LAYOUT)?
    );
    Ok(())
}

#[test]
fn parent_import_lowers_checked_out_functions() -> Result<(), String> {
    let theory = lowering::parent::translate(PARENT_SOURCE)?;
    assert!(theory.contains("definition rust_parent_tile"));
    assert!(theory.contains("definition rust_parent_observation"));
    assert!(theory.contains("definition rust_parent ::"));
    let renamed = PARENT_SOURCE.replace("let shift =", "let /* comment */ shift =");
    assert_eq!(theory, lowering::parent::translate(&renamed)?);
    let seam_mutant = PARENT_SOURCE.replacen("children[1] >> shift", "children[2] >> shift", 1);
    assert_ne!(theory, lowering::parent::translate(&seam_mutant)?);
    let crop_mutant = PARENT_SOURCE.replacen("(y + 2) * 8 + 2", "(y + 2) * 8 + 3", 1);
    assert_ne!(theory, lowering::parent::translate(&crop_mutant)?);
    for invalid in [
        PARENT_SOURCE.replacen("children[0] >> shift", "children[4] >> shift", 1),
        PARENT_SOURCE.replacen("for y in 0..4", "for y in 0..65", 1),
        PARENT_SOURCE.replacen("(children[0] >> shift)", "(children[0] >> 16)", 1),
        PARENT_SOURCE.replacen("let mut tile =", "#[cfg(any())] let mut tile =", 1),
    ] {
        assert!(lowering::parent::translate(&invalid).is_err());
    }
    Ok(())
}

fn reference_h1(bits: u64) -> Result<[u64; 5], String> {
    let mut result = [0_u64; 5];
    for y in 0_i32..8 {
        for x in 0_i32..8 {
            let index = u32::try_from(y * 8 + x).map_err(|e| e.to_string())?;
            let mask = 1_u64.checked_shl(index).ok_or("cell index")?;
            let alive = bits & mask != 0;
            let mut count = 0_u8;
            for dy in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    let nx = x + dx;
                    let ny = y + dy;
                    if (dx != 0 || dy != 0) && (0..8).contains(&nx) && (0..8).contains(&ny) {
                        let shift = u32::try_from(ny * 8 + nx).map_err(|e| e.to_string())?;
                        if bits & 1_u64.checked_shl(shift).ok_or("neighbor index")? != 0 {
                            count += 1;
                        }
                    }
                }
            }
            if x == 0 || x == 7 || y == 0 || y == 7 {
                if alive {
                    result[0] |= mask;
                }
                let capped = count.min(4);
                for bit in 0_u8..3 {
                    if capped & (1_u8 << bit) != 0 {
                        result[usize::from(bit) + 1] |= mask;
                    }
                }
            } else if count == 3 || (alive && count == 2) {
                result[4] |= mask;
            }
        }
    }
    Ok(result)
}

#[test]
fn scalar_h1_parses_and_matches_independent_cell_reference() -> Result<(), String> {
    let program = lowering::h1::parse(H1_SOURCE)?;
    assert!(program.theory().contains("definition rust_scalar_h1"));
    let mut state = 0x1234_5678_9abc_def0_u64;
    for bits in [0, u64::MAX, 1, 0x8040_2010_0804_0201]
        .into_iter()
        .chain((0..256).map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        }))
    {
        assert_eq!(program.evaluate(bits)?, reference_h1(bits)?);
    }
    Ok(())
}

#[test]
fn scalar_h1_alpha_renaming_and_semantic_mutants() -> Result<(), String> {
    let original = lowering::h1::parse(H1_SOURCE)?;
    let renamed = H1_SOURCE
        .replace("bits", "cells")
        .replace("let left =", "let /*comment*/ left =");
    assert_eq!(original.theory(), lowering::h1::parse(&renamed)?.theory());
    let equivalent = H1_SOURCE.replacen("a ^= n;", "a ^= n | 0_u64;", 1);
    let equivalent_program = lowering::h1::parse(&equivalent)?;
    assert_ne!(original.theory(), equivalent_program.theory());
    for bits in [0, u64::MAX, 0x1234_5678_9abc_def0] {
        assert_eq!(original.evaluate(bits)?, equivalent_program.evaluate(bits)?);
    }
    let mutant = H1_SOURCE.replacen("a ^= n;", "a |= n;", 1);
    let changed = lowering::h1::parse(&mutant)?;
    assert_ne!(original.theory(), changed.theory());
    let probes = [u64::MAX, 0x1234_5678_9abc_def0, 0x8181_8181_8181_8181];
    let mut rejected = false;
    for bits in probes {
        if changed.evaluate(bits)? != reference_h1(bits)? {
            rejected = true;
        }
    }
    assert!(rejected);
    for mutant in [
        H1_SOURCE.replacen("bits << 8", "bits << 64", 1),
        H1_SOURCE.replacen("let left =", "let dead = 1 << 40; let left =", 1),
        H1_SOURCE.replacen("#[derive(Clone,", "#[derive(Injected, Clone,", 1),
        format!("use injected::Clone;\n{H1_SOURCE}"),
        format!("#![allow(unused)]\n{H1_SOURCE}"),
        format!("type u64 = u32;\n{H1_SOURCE}"),
    ] {
        assert!(lowering::h1::parse(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn scalar_h1_cfg_imports_remain_namespace_safe() -> Result<(), String> {
    let original = lowering::h1::parse(H1_SOURCE)?.theory();
    let harmless = format!(
        "#[cfg(any(test, feature = \"experimental-future\"))]\nuse unrelated::SimdSupport;\n{H1_SOURCE}"
    );
    assert_eq!(original, lowering::h1::parse(&harmless)?.theory());

    for declaration in [
        "#[cfg(test)] use unrelated::H1Signature;",
        "#[cfg(test)] use unrelated::BORDER;",
        "#[cfg(test)] use unrelated::scalar_h1;",
        "#[cfg(test)] use unrelated::*;",
        "#[cfg(test)] use unrelated::Value as Alias;",
        "#[cfg_attr(test, allow(unused_imports))] use unrelated::Value;",
        "#[allow(unused_imports)] use unrelated::Value;",
        "#[cfg()] use unrelated::Value;",
    ] {
        let mutant = format!("{declaration}\n{H1_SOURCE}");
        assert!(lowering::h1::parse(&mutant).is_err(), "{declaration}");
    }
    for (before, after) in [
        ("const BORDER:", "#[cfg(test)] const BORDER:"),
        (
            "pub(in crate::hashlife) struct H1Signature",
            "#[cfg(test)] pub(in crate::hashlife) struct H1Signature",
        ),
        (
            "pub(in crate::hashlife) fn scalar_h1",
            "#[cfg(test)] pub(in crate::hashlife) fn scalar_h1",
        ),
    ] {
        assert!(H1_SOURCE.contains(before));
        assert!(lowering::h1::parse(&H1_SOURCE.replacen(before, after, 1)).is_err());
    }
    Ok(())
}

#[test]
fn imports_checked_out_port_geometry() -> Result<(), String> {
    let index = translate(SOURCE, "port_index", Contract::Perimeter)?;
    let position = translate(SOURCE, "port_position", Contract::PortIndex)?;
    assert!(index.contains("definition rust_port_index"));
    assert!(position.contains("definition rust_port_position"));
    assert!(position.contains("64 word"));
    verify_geometry(SOURCE)?;
    Ok(())
}

#[test]
fn formatting_and_alpha_renaming_do_not_change_output() -> Result<(), String> {
    let original = "fn port_position(index: usize) -> (usize, usize) { if index < 10 { (index, 0) } else { (0, 36 - index) } }";
    let renamed = "fn port_position( /* comment */ n: usize)->(usize,usize) { if (n < 10) { (n,0) } else { (0,36-n) } }";
    assert_eq!(
        translate(original, "port_position", Contract::PortIndex)?,
        translate(renamed, "port_position", Contract::PortIndex)?
    );
    Ok(())
}

#[test]
fn equivalent_expression_is_parsed_not_matched() -> Result<(), String> {
    let a = "fn port_position(i: usize) -> (usize, usize) { (i + 0, 0) }";
    let b = "fn port_position(i: usize) -> (usize, usize) { (i, 0 + 0) }";
    assert_ne!(
        translate(a, "port_position", Contract::PortIndex)?,
        translate(b, "port_position", Contract::PortIndex)?
    );
    Ok(())
}

#[test]
fn rejects_unsafe_and_unsupported_expressions() {
    for body in [
        "(i - 1, 0)",
        "(i << 64, 0)",
        "([0][i], 0)",
        "(i as u8, 0)",
        "(unknown(i), 0)",
        "{ let x = i; (x, 0) }",
    ] {
        let src = format!("fn port_position(i: usize) -> (usize, usize) {{ {body} }}");
        assert!(
            translate(&src, "port_position", Contract::PortIndex).is_err(),
            "{body}"
        );
    }
    let attributed = "#![allow(unused)]\nfn port_position(i: usize) -> (usize, usize) { (i, 0) }";
    assert!(translate(attributed, "port_position", Contract::PortIndex).is_err());
    let shadowed = "type usize = u8; fn port_position(i: usize) -> (usize, usize) { (i, 0) }";
    assert!(translate(shadowed, "port_position", Contract::PortIndex).is_err());
}

#[test]
fn changed_seam_changes_generated_term() -> Result<(), String> {
    let a = translate(SOURCE, "port_index", Contract::Perimeter)?;
    let mutant = SOURCE.replacen("27 - x", "28 - x", 1);
    let b = translate(&mutant, "port_index", Contract::Perimeter)?;
    assert_ne!(a, b);
    assert!(verify_geometry(&mutant).is_err());
    Ok(())
}

#[test]
fn emit_checked_out_theory_when_requested() -> Result<(), String> {
    if std::env::var_os("ASL_EMIT_RUST_IMPORT").is_none() {
        return Ok(());
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let directory = match std::env::var_os("ASL_RUST_IMPORT_OUTPUT") {
        Some(path) => {
            let directory = std::path::PathBuf::from(path);
            if !directory.is_absolute() {
                return Err("ASL_RUST_IMPORT_OUTPUT must be an absolute directory".into());
            }
            directory
        }
        None => root.join("evidence/typed-rust-import"),
    };
    std::fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
    let output = directory.join("Rust_Import.thy");
    // A failed regeneration must not leave a valid theory from an older donor.
    std::fs::write(&output, "(* Rust import generation did not complete. *)\n")
        .map_err(|e| e.to_string())?;
    let source =
        std::fs::read_to_string(root.join("src/hashlife/scheduler/packed_parent/separator.rs"))
            .map_err(|e| e.to_string())?;
    let h1_source = std::fs::read_to_string(root.join("src/hashlife/kernels/future.rs"))
        .map_err(|e| e.to_string())?;
    let parent_source =
        std::fs::read_to_string(root.join("src/hashlife/scheduler/packed_parent.rs"))
            .map_err(|e| e.to_string())?;
    let layout = std::fs::read_to_string(root.join("src/hashlife/tile_layout.rs"))
        .map_err(|e| e.to_string())?;
    let theory = lowering::render_theory(&source, &h1_source, &parent_source, &layout)?;
    std::fs::write(output, theory).map_err(|e| e.to_string())?;
    Ok(())
}

#[test]
fn d4_composition_import_tracks_rust_entries_and_rejects_changed_indexing() -> Result<(), String> {
    let source = include_str!("../src/symmetry.rs");
    let table = lowering::d4_composition::import_composition(source)?;
    assert_eq!(table[0], [0, 1, 2, 3, 4, 5, 6, 7]);
    let rendered = lowering::d4_composition::render_composition(source)?;
    assert!(rendered.contains("rust_d4_composition_table ::"));
    let changed = mutate_once(
        source,
        "                Rotate180,\n                Rotate270,\n                Identity,",
        "                Rotate90,\n                Rotate270,\n                Identity,",
    );
    assert_ne!(changed, source);
    assert_ne!(
        lowering::d4_composition::import_composition(&changed)?,
        table
    );
    let changed_index = source.replace(
        "COMPOSE[self as usize][next as usize]",
        "COMPOSE[next as usize][self as usize]",
    );
    assert!(lowering::d4_composition::import_composition(&changed_index).is_err());
    let cfg_method = source.replacen(
        "    pub(crate) const fn then(",
        "    #[cfg(test)]\n    pub(crate) const fn then(",
        1,
    );
    assert_ne!(cfg_method, source);
    assert!(lowering::d4_composition::import_composition(&cfg_method).is_err());
    let reordered = mutate_once(
        source,
        "    Identity,\n    Rotate90,",
        "    Rotate90,\n    Identity,",
    );
    assert_ne!(reordered, source);
    assert!(lowering::d4_composition::import_composition(&reordered).is_err());
    Ok(())
}

#[test]
fn d4_all_and_fingerprint_import_track_source_and_reject_configuration() -> Result<(), String> {
    let symmetry = include_str!("../src/symmetry.rs");
    let hashlife = include_str!("../src/hashlife.rs");
    let rendered = lowering::d4_composition::render_codes(symmetry, hashlife)?;
    assert!(rendered.contains("rust_d4_fingerprints ::"));
    assert_eq!(
        lowering::d4_composition::import_all(symmetry)?,
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(
        lowering::d4_composition::import_fingerprint(hashlife)?,
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    let changed_all = mutate_once(
        symmetry,
        "Self::Rotate90,\n        Self::Rotate180,",
        "Self::Rotate180,\n        Self::Rotate90,",
    );
    assert_ne!(changed_all, symmetry);
    assert_ne!(
        lowering::d4_composition::import_all(&changed_all)?,
        lowering::d4_composition::import_all(symmetry)?
    );
    let changed_code = hashlife.replacen("Self::Rotate90 => 1,", "Self::Rotate90 => 7,", 1);
    assert_ne!(changed_code, hashlife);
    assert_ne!(
        lowering::d4_composition::import_fingerprint(&changed_code)?,
        lowering::d4_composition::import_fingerprint(hashlife)?
    );
    let configured = hashlife.replacen(
        "    const fn fingerprint_code(self)",
        "    #[cfg(test)]\n    const fn fingerprint_code(self)",
        1,
    );
    assert_ne!(configured, hashlife);
    assert!(lowering::d4_composition::import_fingerprint(&configured).is_err());
    Ok(())
}

#[test]
fn d4_coordinate_import_tracks_arms_and_rejects_unsupported_arithmetic() -> Result<(), String> {
    let source = include_str!("../src/symmetry.rs");
    let original = lowering::d4_coordinates::import_coordinates(source)?;
    let rendered = lowering::d4_coordinates::render_coordinates(source)?;
    assert!(rendered.contains("rust_d4_coordinate"));
    let changed = source.replacen(
        "Self::Rotate90 => (max - y, x)",
        "Self::Rotate90 => (max - x, x)",
        1,
    );
    assert_ne!(changed, source);
    assert_ne!(
        original,
        lowering::d4_coordinates::import_coordinates(&changed)?
    );
    let invalid = source.replacen(
        "Self::Rotate90 => (max - y, x)",
        "Self::Rotate90 => (max + y, x)",
        1,
    );
    assert_ne!(invalid, source);
    assert!(lowering::d4_coordinates::import_coordinates(&invalid).is_err());
    Ok(())
}

#[test]
fn d4_normalization_interprets_actual_bounded_source() -> Result<(), String> {
    let source = include_str!("../src/hashlife/canonical/d4_occurrence.rs");
    let symmetry = include_str!("../src/symmetry.rs");
    let hashlife = include_str!("../src/hashlife.rs");
    let canonical = include_str!("../src/hashlife/canonical/mod.rs");
    lowering::d4_normalization::verify_module_links(hashlife, canonical)?;
    let disabled = mutate_once(
        canonical,
        "#[cfg(feature = \"authoritative-d4\")]\nmod d4_occurrence;",
        "mod d4_occurrence;",
    );
    assert_ne!(disabled, canonical);
    assert!(lowering::d4_normalization::verify_module_links(hashlife, &disabled).is_err());
    let all = lowering::d4_composition::import_all(symmetry)?;
    let composition = lowering::d4_composition::import_composition(symmetry)?;
    let table = lowering::d4_normalization::import_normalization(source, symmetry)?;
    assert!(
        lowering::d4_normalization::render_normalization(source, symmetry)?
            .contains("rust_d4_normalized_table")
    );
    for (mask, row) in table.iter().enumerate() {
        let valid = mask & 1 != 0
            && (0..8).all(|a| {
                (0..8).all(|b| {
                    mask & (1 << a) == 0
                        || mask & (1 << b) == 0
                        || mask & (1 << composition[usize::from(all[a])][usize::from(all[b])]) != 0
                })
            });
        for (frame, &actual) in row.iter().enumerate() {
            let expected = if valid {
                (0..8)
                    .filter(|h| mask & (1 << h) != 0)
                    .map(|h| composition[usize::from(all[frame])][usize::from(all[h])])
                    .min()
                    .ok_or("empty subgroup")?
            } else {
                255
            };
            assert_eq!(actual, expected, "mask={mask} frame={frame}");
        }
    }
    let changed = source.replacen("let mut best = INVALID_FRAME;", "let mut best = 0_u8;", 1);
    assert_ne!(changed, source);
    assert_ne!(
        table,
        lowering::d4_normalization::import_normalization(&changed, symmetry)?
    );
    let renamed = source.replace("mask", "renamed_mask");
    assert_eq!(
        table,
        lowering::d4_normalization::import_normalization(&renamed, symmetry)?
    );
    let changed_bound = source.replacen("while mask < 256", "while mask < 255", 1);
    assert_ne!(changed_bound, source);
    assert_ne!(
        table,
        lowering::d4_normalization::import_normalization(&changed_bound, symmetry)?
    );
    let unsupported = source.replacen("b += 1;", "b *= 1;", 1);
    assert_ne!(unsupported, source);
    assert!(lowering::d4_normalization::import_normalization(&unsupported, symmetry).is_err());
    Ok(())
}

#[test]
fn d4_occurrence_constructor_lowering_tracks_operations() -> Result<(), String> {
    let source = include_str!("../src/hashlife/canonical/d4_occurrence.rs");
    let rendered = lowering::d4_occurrence_new::render_new(source)?;
    let shadowed = format!("{source}\ntype u64 = u32;\n");
    assert!(lowering::d4_occurrence_new::render_new(&shadowed).is_err());
    let changed = source.replacen("u64::from(orbit) << 3", "u64::from(orbit) << 4", 1);
    assert_ne!(changed, source);
    assert_ne!(rendered, lowering::d4_occurrence_new::render_new(&changed)?);
    let guard = source.replacen("orbit != u32::MAX", "orbit == u32::MAX", 1);
    assert_ne!(guard, source);
    assert_ne!(rendered, lowering::d4_occurrence_new::render_new(&guard)?);
    let unsupported = source.replacen("u64::from(orbit) << 3", "u64::from(orbit) + 3", 1);
    assert_ne!(unsupported, source);
    assert!(lowering::d4_occurrence_new::render_new(&unsupported).is_err());
    Ok(())
}

#[test]
fn d4_occurrence_accessor_lowering_tracks_masks_and_shifts() -> Result<(), String> {
    let source = include_str!("../src/hashlife/canonical/d4_occurrence.rs");
    let original = lowering::d4_occurrence_access::render_accessors(source)?;
    let shift = source.replacen("self.0 >> 3", "self.0 >> 4", 1);
    assert_ne!(shift, source);
    assert_ne!(
        original,
        lowering::d4_occurrence_access::render_accessors(&shift)?
    );
    let mask = source.replacen("self.0 & 7", "self.0 & 3", 1);
    assert_ne!(mask, source);
    assert_ne!(
        original,
        lowering::d4_occurrence_access::render_accessors(&mask)?
    );
    let unsupported = source.replacen("self.0 >> 3", "self.0 + 3", 1);
    assert_ne!(unsupported, source);
    assert!(lowering::d4_occurrence_access::render_accessors(&unsupported).is_err());
    Ok(())
}

#[test]
fn d4_occurrence_method_lowering_tracks_guards_and_composition() -> Result<(), String> {
    let source = include_str!("../src/hashlife/canonical/d4_occurrence.rs");
    let original = lowering::d4_occurrence_methods::render_methods(source)?;
    let guard = source.replacen("stabilizer == 1", "stabilizer != 1", 1);
    assert_ne!(guard, source);
    assert_ne!(
        original,
        lowering::d4_occurrence_methods::render_methods(&guard)?
    );
    let changed = source.replacen("action.then(self.frame())", "self.frame().then(action)", 1);
    assert_ne!(changed, source);
    assert_ne!(
        original,
        lowering::d4_occurrence_methods::render_methods(&changed)?
    );
    let unsupported = source.replacen(
        "NORMALIZED_FRAME[usize::from(stabilizer)]",
        "NORMALIZED_FRAME[usize::from(stabilizer) + 1]",
        1,
    );
    assert_ne!(unsupported, source);
    assert!(lowering::d4_occurrence_methods::render_methods(&unsupported).is_err());
    Ok(())
}

#[test]
fn seven_mask_candidate_wiring_lowering_tracks_diagonal_and_shift() -> Result<(), String> {
    let source = include_str!("../src/hashlife/scheduler/packed_parent/separator_candidate.rs");
    let original = lowering::candidate_geometry::translate(source)?;
    let diagonal = source.replacen("se << 63", "se << 62", 1);
    assert_ne!(diagonal, source);
    assert_ne!(
        original,
        lowering::candidate_geometry::translate(&diagonal)?
    );
    let shift = source.replacen("horizontal << 8", "horizontal << 9", 1);
    assert_ne!(shift, source);
    assert_ne!(original, lowering::candidate_geometry::translate(&shift)?);
    let invalid = source.replacen("horizontal << 8", "horizontal << 64", 1);
    assert_ne!(invalid, source);
    assert!(lowering::candidate_geometry::translate(&invalid).is_err());
    for (old, new) in [
        ("mut a, mut b, mut c", "mut horizontal, mut b, mut c"),
        ("horizontal << 8", "!horizontal"),
        ("horizontal << 8", "horizontal & vertical"),
        ("horizontal << 8", "horizontal | vertical"),
    ] {
        let mutant = source.replacen(old, new, 1);
        assert_ne!(mutant, source);
        assert!(lowering::candidate_geometry::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn seven_mask_fold_lowering_tracks_semantic_mutations() -> Result<(), String> {
    let source = include_str!("../src/hashlife/scheduler/packed_parent/separator_candidate.rs");
    let original = lowering::candidate_fold::translate(source)?;
    for (old, new) in [
        ("a ^= contribution", "a |= contribution"),
        ("c |= carry2", "c ^= carry2"),
        ("a | h1.outer", "a & h1.outer"),
    ] {
        let mutant = source.replacen(old, new, 1);
        assert_ne!(mutant, source);
        assert_ne!(original, lowering::candidate_fold::translate(&mutant)?);
    }
    let mutant = source.replacen("let carry =", "let h1 =", 1);
    assert!(lowering::candidate_fold::translate(&mutant).is_err());
    Ok(())
}

#[test]
fn seven_mask_geometry_rejects_conditional_and_qualified_inputs() {
    let source = include_str!("../src/hashlife/scheduler/packed_parent/separator_candidate.rs");
    for (old, new) in [
        (
            "let [mut a, mut b, mut c] = h1.counts;",
            "#[cfg(any())] let [mut a, mut b, mut c] = h1.counts;",
        ),
        ("scalar_h1(tile)", "<u64>::scalar_h1(tile)"),
        ("scalar_h1(tile)", "scalar_h1(<u64>::tile)"),
        ("h1.counts", "<u64>::h1.counts"),
    ] {
        let mutant = source.replacen(old, new, 1);
        assert_ne!(mutant, source);
        assert!(lowering::candidate_geometry::translate(&mutant).is_err());
    }
}

#[test]
fn seven_mask_center_import_tracks_guard_and_crop() -> Result<(), String> {
    let source = include_str!("../src/hashlife/scheduler/packed_parent/separator_candidate.rs");
    let original = lowering::candidate_center::translate(source)?;
    for (old, new) in [("ticks != 2", "ticks != 3"), ("row * 8 + 4", "row * 8 + 3")] {
        let mutant = source.replacen(old, new, 1);
        assert_ne!(mutant, source);
        assert_ne!(original, lowering::candidate_center::translate(&mutant)?);
    }
    let mutant = source.replacen(
        "children = joined_step(children);",
        "children = joined_step(children)?;",
        1,
    );
    assert!(lowering::candidate_center::translate(&mutant).is_err());
    Ok(())
}

#[test]
fn periodic_dense_import_checks_every_route_and_fallback() -> Result<(), String> {
    use lowering::dense_extinction::translate;
    let source = include_str!("../src/hashlife/scheduler/discovery/h2_empty.rs");
    let hol = translate(source)?;
    assert!(hol.contains("rust_dense_result"));
    assert_eq!(
        hol,
        translate(&source.replace("holes << 1", "holes  <<  1"))?
    );
    for (from, to) in [
        (
            "let empty = self.empty(level);",
            "let empty = self.empty(level + 1);",
        ),
        ("self.poll_advance_cancellation()", "false"),
        (
            "ExecutionProfile::Interface8",
            "ExecutionProfile::ComposedParentH2",
        ),
        ("holes << 1", "holes << 2"),
        ("holes >> 6", "holes >> 7"),
        ("0x0101_0101_0101_0101", "0x0101_0101_0101_0100"),
        ("level.checked_mul(2)", "level.checked_mul(3)"),
        ("area >> 2", "area >> 3"),
        ("level < 4", "level < 3"),
        ("step_exp > level - 2", "step_exp > level - 1"),
        ("3..level", "4..level"),
        ("children[1..]", "children[2..]"),
        ("*child != children[0]", "*child == children[0]"),
        (
            "packed_level_three_word(tile)",
            "packed_level_three_word(node)",
        ),
        (
            "materialize_empty_crop(level - 1, true)",
            "materialize_empty_crop(level, true)",
        ),
    ] {
        let changed = mutate_once(source, from, to);
        assert!(translate(&changed).is_err(), "{from}");
    }
    Ok(())
}

#[test]
fn physical_cost_literal_pins_observations_and_inlet_bits() -> Result<(), String> {
    let source = include_str!("../src/hashlife/future/runtime/workloads/monge_four_tick.rs");
    let faq = include_str!("../src/hashlife/session/faq_demand.rs");
    let lower = |s: &str| lowering::monge_literal::translate(s, faq);
    let original = lower(source)?;
    assert_eq!(
        original,
        lower(&source.replace("\r\n", "\n").replace('\n', "\r\n"))?
    );
    assert_ne!(original, lower(&source.replacen("row & 1", "col & 1", 1))?);
    for (before, after) in [
        ("transform((6, 6))", "transform((7, 6))"),
        ("board[latent.1][latent.0]", "board[latent.0][latent.1]"),
        ("(index / 2) % 4", "(index / 2) % 3"),
        ("n == 2", "n == 1"),
        ("tick / 2 - 1", "tick / 2"),
        ("<< index", "<< 0"),
        (
            "u64::from(board[y][x]) << index",
            "u64::from(!board[y][x]) << index",
        ),
        (
            "factors[tick / 2 - 1][i] |=",
            "factors[tick / 2 - 1][i] ^= ",
        ),
        (
            "let lanes = if demand.carry_sector { 4 } else { 32 };",
            "let lanes = if demand.carry_sector { 3 } else { 32 };",
        ),
        ("0..lanes", "1..lanes"),
        ("if chart.is_none()", "if chart.is_some()"),
        ("result = Some(value);", "result = None;"),
        (
            "try_monge_four_tick(requested, true, origin, demand, budget)",
            "try_monge_four_tick(requested, true, origin, demand, 0)",
        ),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(mutant, source);
        assert!(lower(&mutant).is_err(), "{before}");
    }
    Ok(())
}

#[path = "proof_rust_import/marked_parent_tests.rs"]
mod marked_parent_tests;

#[path = "proof_rust_import/parent_polynomial_tests.rs"]
mod parent_polynomial_tests;

#[path = "proof_rust_import/miter_tri_tests.rs"]
mod miter_tri_tests;
