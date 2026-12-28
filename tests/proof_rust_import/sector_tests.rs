use super::{lowering, mutate_once};

#[test]
fn faq_circuit_import_tracks_operations_and_rejects_unsafe_syntax() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = lowering::faq_circuit::translate(source)?;
    for (before, after) in [
        ("eight ^= carry3;", "eight |= carry3;"),
        ("two & !four & !eight", "two | !four & !eight"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, lowering::faq_circuit::translate(&mutant)?);
    }
    for (before, after) in [
        ("neighbours: [u64; 8]", "neighbours: [u64; 9]"),
        ("let carry1 = one & n;", "let carry1 = h1.outer & n;"),
        ("one ^= n;", "one += n;"),
        ("fn next_cell(", "#[cfg(test)]\nfn next_cell("),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(lowering::faq_circuit::translate(&mutant).is_err());
    }
    let renamed = source
        .replacen("for n in neighbours {", "for input_bit in neighbours {", 1)
        .replacen("let carry1 = one & n;", "let carry1 = one & input_bit;", 1)
        .replacen("one ^= n;", "one ^= input_bit;", 1);
    assert_eq!(original, lowering::faq_circuit::translate(&renamed)?);
    Ok(())
}

#[test]
fn sat_phase_import_evaluates_the_actual_constant_and_mutants() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/closed_action.rs");
    let original = lowering::sat_phases::translate(source)?;
    for (before, after) in [
        ("1 << 27", "1 << 26"),
        ("27 + i % 2", "26 + i % 2"),
        ("while i < 4", "while i < 3"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, lowering::sat_phases::translate(&mutant)?);
    }
    for (before, after) in [
        ("while i < 4", "while i < 99"),
        ("i += 1;", "i += 0;"),
        ("pairs[1] =", "pairs[11] ="),
        ("const PHASES:", "#[cfg(test)]\nconst PHASES:"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(lowering::sat_phases::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn sat_scalar_import_checks_source_lookup_and_guard() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/closed_action.rs");
    let original = lowering::sat_scalar::translate(source)?;
    assert!(original.contains("rust_sat_advance_scalar"));
    for shadow in [
        "type Option<T> = T;",
        "fn Some(x: u64) -> u64 { x }",
        "type bool = u8;",
        "mod u64 {}",
    ] {
        assert!(lowering::sat_scalar::translate(&format!("{source}\n{shadow}\n")).is_err());
    }
    for (before, after) in [
        ("current == tile", "current != tile"),
        (
            "if odd {\n            *tile = alternate;",
            "if !odd {\n            *tile = alternate;",
        ),
        ("PHASES.iter().find", "PHASES.iter().position"),
        ("let &(_, alternate)", "let &(alternate, _)"),
    ] {
        let mutant = mutate_once(source, before, after);
        assert_ne!(source, mutant);
        assert!(lowering::sat_scalar::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn sat_crop_import_tracks_actual_guard_and_shift() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/closed_action.rs");
    let original = lowering::sat_crop::translate(source)?;
    for (before, after) in [
        ("!(1..=4).contains", "!(1..=3).contains"),
        ("right << 4", "right << 5"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, lowering::sat_crop::translate(&mutant)?);
    }
    for (before, after) in [
        ("row_shift + 4", "row_shift + 68"),
        ("advance_scalar(tiles, odd)", "advance_packed(tiles, odd)"),
        ("for y in 0..8", "for y in 0..9"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(lowering::sat_crop::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn faq_trace_import_checks_order_and_u16_bounds() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = lowering::faq_trace::translate(source)?;
    for (before, after) in [
        ("(1_u16, 2_u16)", "(2_u16, 2_u16)"),
        ("% 25, a)", "% 26, a)"),
        ("if a == 3", "if a == 4"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, lowering::faq_trace::translate(&mutant)?);
    }
    for (before, after) in [
        ("% 25, a)", "% 300, a)"),
        ("a * u16::from(c)", "a + u16::from(c)"),
        ("if a == 3", "if a != 3"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(lowering::faq_trace::translate(&mutant).is_err());
    }
    assert!(lowering::faq_trace::translate(&format!("{source}\ntype u16 = u64;")).is_err());
    Ok(())
}

#[test]
fn encoded_interval_import_tracks_rust_control_and_types() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/through_glider.rs");
    let original = lowering::encoded_interval::translate(source)?;
    assert!(original.contains("definition rust_interval_step"));
    assert!(original.contains("definition rust_apply_interval"));
    assert!(original.contains(r"\<Rightarrow>"));
    let formatted = source.replacen(
        "let value = (state.channels >> source) & 1;",
        "let value = /* independent formatting */ (state.channels >> source) & 1;",
        1,
    );
    assert_eq!(original, lowering::encoded_interval::translate(&formatted)?);
    let renamed = source
        .replace(
            "state: Continuation, frame: [u8; 4], demand: Demand",
            "input: Continuation, frame: [u8; 4], demand: Demand",
        )
        .replace("state.channels", "input.channels")
        .replace("state.prior", "input.prior");
    assert_eq!(original, lowering::encoded_interval::translate(&renamed)?);
    for (from, to) in [
        ("state.channels >> source", "state.channels << source"),
        ("& 1;", "& 3;"),
        ("channels |= value << i;", "channels ^= value << i;"),
        (
            "i32::from(value) * i32::from(demand.covector[i])",
            "i32::from(value) + i32::from(demand.covector[i])",
        ),
        (
            ".rem_euclid(i32::from(demand.modulus))",
            ".wrapping_rem(i32::from(demand.modulus))",
        ),
        ("covector: [i16; 4]", "covector: [u16; 4]"),
        (
            "fn apply_interval(",
            "#[cfg(target_arch = \"x86_64\")] fn apply_interval(",
        ),
        (
            "channels |= value << i;",
            "#[cfg(target_arch = \"x86_64\")] channels |= value << i;",
        ),
    ] {
        let mutant = source.replacen(from, to, 1);
        if mutant == source || lowering::encoded_interval::translate(&mutant).is_ok() {
            return Err(format!("interval mutant unexpectedly admitted: {from}"));
        }
    }
    Ok(())
}

#[test]
fn encoded_nohit_import_rejects_changed_branch_semantics() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/through_glider.rs");
    let original = lowering::encoded_interval::translate_nohit(source)?;
    assert!(original.contains("definition rust_nohit_branch"));
    assert!(original.contains(r"\<Rightarrow>"));
    let formatted = source.replacen(
        "if first.prior == 0 {",
        "if /* no-hit */ first.prior == 0 {",
        1,
    );
    assert_eq!(
        original,
        lowering::encoded_interval::translate_nohit(&formatted)?
    );
    for (from, to) in [
        (
            "chart_frame(demand.frames[0])?",
            "chart_frame(demand.frames[1])?",
        ),
        ("channels: mask,", "channels: 0,"),
        ("prior: demand.prior,", "prior: 0,"),
        (
            "apply_interval(initial, frames[0], demand)",
            "apply_interval(initial, frames[1], demand)",
        ),
        ("if first.prior == 0 {", "if first.prior != 0 {"),
        ("if next.prior == 0 {", "if next.prior != 0 {"),
        (
            "no_hit_masks[0] |= 1_u16 << mask;",
            "no_hit_masks[1] |= 1_u16 << mask;",
        ),
        (
            "no_hit_masks[1] |= 1_u16 << mask;",
            "no_hit_masks[1] ^= 1_u16 << mask;",
        ),
        (
            "apply_interval(first, frames[1], demand)",
            "apply_interval(first, frames[0], demand)",
        ),
        ("Some(next.prior)", "Some(first.prior)"),
    ] {
        let mutant = source.replacen(from, to, 1);
        if mutant == source || lowering::encoded_interval::translate_nohit(&mutant).is_ok() {
            return Err(format!("no-hit mutant unexpectedly admitted: {from}"));
        }
    }
    Ok(())
}

#[test]
fn encoded_seam_import_rejects_incompatible_mutations() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/through_glider.rs");
    // Exercise the actual checked-out bytes and the opposite checkout convention.
    let other = super::donor_mutation::alternate_endings(source);
    assert_eq!(check_encoded_seam(source)?, check_encoded_seam(&other)?);
    Ok(())
}

fn check_encoded_seam(source: &str) -> Result<String, String> {
    let original = lowering::encoded_interval::admission::translate_seam(source)?;
    assert!(original.contains("rust_encoded_seam_refuses"));
    assert!(original.contains("rust_encoded_scalar_admission"));
    let formatted = source.replacen(
        "demand.physical_seam !=",
        "demand.physical_seam /* seam */ !=",
        1,
    );
    assert_eq!(
        original,
        lowering::encoded_interval::admission::translate_seam(&formatted)?
    );
    for (before, after) in [
        (
            "if encoded[0].is_some() != encoded[1].is_some() {\n        return None;",
            "if encoded[0].is_some() != encoded[1].is_some() {\n        return Some(0);",
        ),
        ("    authenticate(words)\n}", "    Some(0)\n}"),
        ("|| demand.prior == 0", "|| demand.prior != 0"),
        (
            "|| demand.prior >= demand.modulus",
            "|| demand.prior > demand.modulus",
        ),
        ("|| demand.modulus < 2", "|| { return Some(0); }"),
        (
            "physical_seam != [0, 1, 2, 3]",
            "physical_seam != [0, 2, 1, 3]",
        ),
        (
            "physical_seam != [0, 1, 2, 3]",
            "physical_seam == [0, 1, 2, 3]",
        ),
        (
            "physical_seam != [0, 1, 2, 3]",
            "physical_seam != [0, 1, 2, 3] && false",
        ),
    ] {
        let mutant = mutate_once(source, before, after);
        assert!(lowering::encoded_interval::admission::translate_seam(&mutant).is_err());
    }
    Ok(original)
}

#[test]
fn encoded_first_hit_selection_rejects_mutants() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/through_glider.rs");
    let original = lowering::encoded_interval::admission::translate_first_hit(source)?;
    assert!(original.contains("rust_two_value_first_hit"));
    let formatted = source.replacen(
        ".position(|&v| v != 0)",
        ".position(|&v| /* observed */ v != 0)",
        1,
    );
    assert_eq!(
        original,
        lowering::encoded_interval::admission::translate_first_hit(&formatted)?
    );
    for (before, after) in [
        (".position(|&v| v != 0)", ".position(|&v| v == 0)"),
        (".position(|&v| v != 0)", ".rposition(|&v| v != 0)"),
        (
            ".and_then(|v| u8::try_from(v).ok())",
            ".and_then(|v| u8::try_from(v + 1).ok())",
        ),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(lowering::encoded_interval::admission::translate_first_hit(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn sat_packed_import_tracks_masks_and_rejects_altered_primitives() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/closed_action.rs");
    let original = lowering::sat_packed::translate(source)?;
    for (before, after) in [
        ("admitted |= matches;", "admitted ^= matches;"),
        (
            "matches & u64x4::splat(next)",
            "matches | u64x4::splat(next)",
        ),
    ] {
        let mutant = mutate_once(source, before, after);
        assert_ne!(mutant, source);
        assert_ne!(original, lowering::sat_packed::translate(&mutant)?);
    }
    for (before, after) in [
        ("u64x4::from_array(tiles)", "u64x4::splat(tiles[0])"),
        ("lanes.simd_eq(", "lanes.simd_ne("),
        (".all()\n        .then", ".any()\n        .then"),
        ("alternate.to_array()", "lanes.to_array()"),
        (
            "if odd {\n            alternate |=",
            "if !odd {\n            alternate |=",
        ),
    ] {
        let mutant = mutate_once(source, before, after);
        assert_ne!(mutant, source);
        assert!(lowering::sat_packed::translate(&mutant).is_err());
    }
    assert!(lowering::sat_packed::translate(&format!("{source}\nmod wide {{}}\n")).is_err());
    Ok(())
}

#[test]
fn encoded_caller_receipt_rejects_composition_and_carry_mutants() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/through_glider.rs");
    let original = lowering::encoded_interval::caller::translate(source)?;
    assert!(original.contains("rust_caller_values"));
    assert!(original.contains("rust_mask_fold"));
    for (before, after) in [
        ("for mask in 0_u8..16 {", "for mask in 0_u8..15 {"),
        ("if mask == source_mask {", "if mask != source_mask {"),
        (
            "        no_hit_masks,\n        first_hit:",
            "        no_hit_masks: [0, 0],\n        first_hit:",
        ),
        (
            "        values,\n        no_hit_masks,",
            "        values: [0, 0],\n        no_hit_masks,",
        ),
        (
            "frames[0][usize::from(frames[1][i])]",
            "frames[1][usize::from(frames[0][i])]",
        ),
        ("prior: first.prior,", "prior: demand.prior,"),
        (
            "source_values = Some([first.prior, last]);",
            "source_values = Some([last, first.prior]);",
        ),
    ] {
        let mutant = mutate_once(source, before, after);
        assert_ne!(source, mutant);
        assert!(lowering::encoded_interval::caller::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn faq_support_import_tracks_loops_and_rejects_unsupported_bounds() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = lowering::faq_cone::translate(source)?;
    let support = lowering::faq_cone::import_support(source)?;
    for (tick, row) in support.iter().enumerate() {
        for (lane, &present) in row.iter().enumerate() {
            let x = lane % 16;
            let y = lane / 16;
            let radius = 4 - tick;
            let expected =
                y.abs_diff(7) <= radius && (x.abs_diff(6) <= radius || x.abs_diff(8) <= radius);
            assert_eq!(present, expected, "tick {tick}, lane {lane}");
        }
    }
    assert_eq!(support[0].iter().filter(|&&present| present).count(), 99);
    for (before, after) in [
        ("for tick in [2, 4]", "for tick in [2, 3]"),
        ("for dx in 0..3 {", "for dx in 0..2 {"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, lowering::faq_cone::translate(&mutant)?);
    }
    for (before, after) in [
        ("tick - 1][", "tick - 6]["),
        ("for tick in (1..=4).rev()", "for tick in (1..=8).rev()"),
        ("required[tick][", "required[9]["),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(lowering::faq_cone::translate(&mutant).is_err());
    }
    assert!(lowering::faq_cone::translate(&format!("{source}\ntype usize = u8;")).is_err());
    Ok(())
}

#[test]
fn faq_forward_import_tracks_every_factor_and_source_mutations() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let support = lowering::faq_cone::import_support(source)?;
    let factors = lowering::faq_forward::import_factors(source)?;
    assert_eq!(factors.len(), 5);
    assert!(factors[0].is_empty());
    for tick in 1..5 {
        assert_eq!(
            factors[tick].len(),
            support[tick].iter().filter(|&&v| v).count()
        );
        for &(dst, center, neighbours) in &factors[tick] {
            assert!(support[tick][dst]);
            assert_eq!(dst, center);
            let x = dst % 16;
            let y = dst / 16;
            let expected = [
                y * 16 + x - 17,
                y * 16 + x - 16,
                y * 16 + x - 15,
                y * 16 + x - 1,
                y * 16 + x + 1,
                y * 16 + x + 15,
                y * 16 + x + 16,
                y * 16 + x + 17,
            ]
            .map(Some);
            assert_eq!(neighbours, expected, "tick {tick}, lane {dst}");
            for address in neighbours.into_iter().flatten() {
                assert!(support[tick - 1][address]);
            }
        }
    }
    let original = lowering::faq_forward::translate(source)?;
    for (before, after) in [
        ("if (dx, dy) != (1, 1)", "if (dx, dy) != (0, 0)"),
        (
            "next[y * 16 + x] = next_cell(current[y * 16 + x], neighbours);",
            "next[y * 16 + x] = next_cell(current[y * 16 + x + 1], neighbours);",
        ),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, lowering::faq_forward::translate(&mutant)?);
    }
    for (before, after) in [
        ("neighbours[n] =", "neighbours[9] ="),
        (
            "next_cell(current[y * 16 + x], neighbours)",
            "next_cell(current[y * 16 + x], current)",
        ),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(lowering::faq_forward::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn coefficient_preserves_widening_and_exact_division() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let lower = lowering::faq_coefficient::translate;
    let expected = lower(source)?;
    assert_eq!(expected, lower(&source.replace("weight", "total"))?);
    for (before, after) in [
        ("u32::from(sum)", "u16::from(sum)"),
        ("saturating_sub(1)", "saturating_sub(2)"),
        ("/ 2) % 25", "/ 3) % 25"),
        ("/ 2) % 25", "/ 2) % 5"),
        ("weight * weight", "weight + weight"),
    ] {
        let mutant = source.replace(before, after);
        assert_ne!(source, mutant);
        assert!(lower(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn faq_observation_import_tracks_source_selection_and_guards() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = lowering::faq_observations::translate(source)?;
    let selections = lowering::faq_observations::import_selections(source)?;
    assert_eq!(selections[2], vec![(0, 0, 118), (0, 1, 120)]);
    assert_eq!(selections[4], vec![(1, 0, 118), (1, 1, 120)]);
    assert!(selections[0].is_empty() && selections[1].is_empty() && selections[3].is_empty());
    for (before, after) in [
        ("if tick == 2 || tick == 4", "if tick == 3 || tick == 4"),
        ("if tick == 2 || tick == 4", "if tick == 2 && tick == 4"),
        (
            "next[usize::from(y) * 16 + usize::from(x)];",
            "next[usize::from(y) * 16 + usize::from(x) + 1];",
        ),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, lowering::faq_observations::translate(&mutant)?);
    }
    for (before, after) in [
        ("observations[tick / 2 - 1][i]", "observations[9][i]"),
        ("current = next;", "current = current;"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(lowering::faq_observations::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn faq_initialization_import_tracks_port_lookup_and_checked_coordinates() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = lowering::faq_initialization::translate(source)?;
    let layout = lowering::faq_initialization::import_layout(source)?;
    assert_eq!(layout.len(), 99);
    assert_eq!(
        layout
            .iter()
            .filter(|(_, _, _, port)| port.is_some())
            .count(),
        6
    );
    for (i, x, y, _) in layout {
        assert_eq!(
            (x, y),
            (
                u64::try_from(i % 16).unwrap_or_default(),
                u64::try_from(i / 16).unwrap_or_default()
            )
        );
    }
    for (before, after) in [
        ("u8::try_from(i % 16)", "u8::try_from(i % 15)"),
        ("(5, 4), (9, 4)", "(4, 4), (9, 4)"),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert_ne!(original, lowering::faq_initialization::translate(&mutant)?);
    }
    for (before, after) in [
        ("*p == (x, y)", "*p != (x, y)"),
        ("*position == (x, y)", "*position != (x, y)"),
        ("current[i] = mask;", "current[i] = !mask;"),
        ("if read(px, py)", "if !read(px, py)"),
        ("u64::MAX } else { 0", "0_u64 } else { 0"),
        (
            "current[i] = port_masks[port]",
            "current[i] = port_masks[0]",
        ),
    ] {
        let mutant = source.replacen(before, after, 1);
        assert_ne!(source, mutant);
        assert!(lowering::faq_initialization::translate(&mutant).is_err());
    }
    Ok(())
}

#[test]
fn faq_source_masks_track_bit_and_guard_mutations() -> Result<(), String> {
    let source = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = lowering::faq_masks::translate(source)?;
    let formatted = source.replacen(
        "assignment & (1 << port)",
        "assignment /* bit */ & (1 << port)",
        1,
    );
    assert_eq!(original, lowering::faq_masks::translate(&formatted)?);
    for (before, after) in [("1 << port", "2 << port"), ("2..=4", "1..=4")] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(changed, source);
        assert_ne!(original, lowering::faq_masks::translate(&changed)?);
    }
    for (before, after) in [
        ("0_u8..64).fold", "0_u8..63).fold"),
        ("<< assignment)", ">> assignment)"),
        ("assignment.count_ones()", "assignment.leading_zeros()"),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(changed, source);
        assert!(lowering::faq_masks::translate(&changed).is_err());
    }
    Ok(())
}

#[test]
fn imported_masks_follow_source_truth_and_routing() -> Result<(), String> {
    const SOURCE: &str = include_str!("../../src/hashlife/scheduler/packed_parent/through_mask.rs");
    let original = lowering::encoded_masks::render(SOURCE)?;
    assert!(original.contains("definition rust_shortcut_truth"));
    assert!(original.contains("definition rust_shortcut_masks"));
    let formatted = SOURCE.replacen("let first_no_hit =", "let first_no_hit /* mask */ =", 1);
    assert_eq!(original, lowering::encoded_masks::render(&formatted)?);
    let renamed = SOURCE.replace("first_no_hit", "initial_mask");
    assert_eq!(original, lowering::encoded_masks::render(&renamed)?);
    let changed_truth = SOURCE.replacen("0xaaaa", "0xaaab", 1);
    assert_ne!(original, lowering::encoded_masks::render(&changed_truth)?);
    for (before, after) in [
        ("demand.modulus != 8", "demand.modulus != 4"),
        (
            "demand.covector != [1, -1, 0, 0]",
            "demand.covector != [1, 0, -1, 0]",
        ),
        (
            "usize::from(*first.first()?)",
            "usize::from(*second.first()?)",
        ),
        (
            "usize::from(*first.get(usize::from(*second.first()?))?)",
            "usize::from(*second.get(usize::from(*first.first()?))?)",
        ),
        ("1 => !p & n", "1 if false => !p & n"),
        ("1 => !p & n", "1 => p & n"),
        ("7 => p & !n", "7 => !p & n"),
        ("first_no_hit & !(p2 ^ n2)", "first_no_hit | !(p2 ^ n2)"),
        ("fn first_hit(", "#[cfg(test)] fn first_hit("),
    ] {
        let mutant = SOURCE.replacen(before, after, 1);
        assert_ne!(mutant, SOURCE);
        assert!(
            lowering::encoded_masks::render(&mutant).is_err(),
            "mutant admitted: {before}"
        );
    }
    Ok(())
}

#[test]
fn one_tick_receiver_rejects_guard_geometry_and_factor_mutations() -> Result<(), String> {
    let binding =
        include_str!("../../src/hashlife/scheduler/packed_parent/deep_constraint/faq_ai.rs");
    let factors =
        include_str!("../../src/hashlife/scheduler/packed_parent/deep_constraint/monge.rs");
    let original = lowering::monge_receiver::translate(binding, factors)?;
    assert!(original.contains("rust_one_tick_port_masks = [61680,43690,52428,0,0,65280]"));
    assert_eq!(
        original,
        lowering::monge_receiver::translate(&binding.replace("\r\n", "\n"), factors)?
    );
    assert_eq!(
        original,
        lowering::monge_receiver::translate(
            &binding.replace("\r\n", "\n").replace('\n', "\r\n"),
            &factors.replace("\r\n", "\n").replace('\n', "\r\n"),
        )?
    );
    for (before, after) in [
        (
            "demand.seam != [0, 1, 2, 3, 4, 5]",
            "demand.seam == [0, 1, 2, 3, 4, 5]",
        ),
        (
            "x.abs_diff(u).max(y.abs_diff(v)) == 1",
            "x.abs_diff(u).max(y.abs_diff(v)) == 2",
        ),
    ] {
        let mutant = binding.replacen(before, after, 1);
        assert_ne!(mutant, binding);
        assert!(lowering::monge_receiver::translate(&mutant, factors).is_err());
    }
    for (before, after) in [
        ("let next = *plane & carry;", "let next = *plane | carry;"),
        (
            "two_or_three & (planes[0] | alive)",
            "two_or_three & (planes[0] & alive)",
        ),
    ] {
        let mutant = factors.replacen(before, after, 1);
        assert_ne!(mutant, factors);
        assert!(lowering::monge_receiver::translate(binding, &mutant).is_err());
    }
    for (before, after) in [
        ("(6, 6), (7, 6), (7, 8)", "(6, 6), (8, 6), (7, 8)"),
        ("0xf0f0, 0xaaaa", "0xf0f1, 0xaaaa"),
    ] {
        let source = if before.starts_with('(') {
            binding
        } else {
            factors
        };
        let mutant = source.replacen(before, after, 1);
        assert_ne!(mutant, source);
        let projected = if before.starts_with('(') {
            lowering::monge_receiver::translate(&mutant, factors)?
        } else {
            lowering::monge_receiver::translate(binding, &mutant)?
        };
        assert_ne!(original, projected);
    }
    Ok(())
}

#[test]
fn planar_circuit_import_checks_masks_and_real_adapter() -> Result<(), String> {
    let planar = include_str!("../../src/hashlife/session/planar_tick.rs");
    let faq = include_str!("../../src/hashlife/scheduler/packed_parent/faq_four_tick.rs");
    let original = lowering::planar_circuit::translate(planar, faq)?;
    let changed = mutate_once(planar, "0xaaaa_u16", "0xaaab_u16");
    assert_ne!(
        original,
        lowering::planar_circuit::translate(&changed, faq)?
    );
    for (before, after) in [
        ("Some(false) => !observed", "Some(false) => observed"),
        (".fold(u16::MAX", ".fold(0_u16"),
    ] {
        let changed = mutate_once(planar, before, after);
        assert_ne!(planar, changed);
        assert!(lowering::planar_circuit::translate(&changed, faq).is_err());
    }
    let changed = mutate_once(
        planar,
        "output[m] = next_cell_16(center, neighbours);",
        "output[m] = 0;",
    );
    assert_ne!(planar, changed);
    assert!(lowering::planar_circuit::translate(&changed, faq).is_err());
    assert!(
        lowering::planar_circuit::translate(&format!("{planar}\ntype u16 = u64;"), faq).is_err()
    );
    assert!(
        lowering::planar_circuit::translate(planar, &format!("{faq}\ntype u16 = u64;")).is_err()
    );
    let shadow_impl =
        format!("{planar}\n#[cfg(test)] impl HashLifeSession {{ fn planar_tick_one(&self) {{}} }}");
    assert!(lowering::planar_circuit::translate(&shadow_impl, faq).is_err());
    let qualified_impl = format!(
        "{planar}\n#[cfg(test)] impl crate::hashlife::HashLifeSession {{ fn planar_tick_one(&self) {{}} }}"
    );
    assert!(lowering::planar_circuit::translate(&qualified_impl, faq).is_err());
    let configured = mutate_once(planar, "let lanes =", "#[cfg(test)] let lanes =");
    assert_ne!(planar, configured);
    assert!(lowering::planar_circuit::translate(&configured, faq).is_err());
    let renamed = planar
        .replace("|bits, (wanted, observed)|", "|mask, (wanted, observed)|")
        .replace("bits & match wanted", "mask & match wanted");
    assert_ne!(planar, renamed);
    assert_eq!(
        original,
        lowering::planar_circuit::translate(&renamed, faq)?
    );
    let changed = mutate_once(
        faq,
        "u16::from_le_bytes([bytes[0], bytes[1]])",
        "u16::from_le_bytes([bytes[1], bytes[0]])",
    );
    assert_ne!(faq, changed);
    assert!(lowering::planar_circuit::translate(planar, &changed).is_err());
    Ok(())
}
