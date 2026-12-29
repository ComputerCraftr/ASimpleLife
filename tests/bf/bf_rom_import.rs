use asl_proof_import::bf_rom;

#[test]
fn rom_encoding_source_rejects_field_and_table_mutants() -> Result<(), String> {
    let source = include_str!("../../src/bf/qft_board/layout/rom.rs");
    let original = bf_rom::translate(source)?;
    assert!(original.contains("rust_bf_rom_row"));
    let formatted = source.replacen("rev(v1, 8)", "rev( /* operand */ v1, 8)", 1);
    assert_ne!(source, formatted);
    assert_eq!(original, bf_rom::translate(&formatted)?);
    for (before, after) in [
        ("rev(op, 3)", "rev(op, 2)"),
        ("rev(v1, 8)", "rev(v1, 7)"),
        ("rev(m1, 2)", "rev(m1, 1)"),
        ("rev(v2, 16)", "rev(v2, 15)"),
        ("rev(m2, 2)", "rev(m2, 1)"),
        ("rev(v3, 8)", "rev(v3, 7)"),
        ("rev(m3, 2)", "rev(m3, 1)"),
        ("operand(parts[2], 255)", "operand(parts[2], 254)"),
        ("word.replace(' ', \"0\")", "word.replace(' ', \"1\")"),
        (
            "rev(u32::try_from(hash).map_err(|_| \"QFT hash overflow\")?, 10)",
            "rev(u32::try_from(hash).map_err(|_| \"QFT hash overflow\")?, 9)",
        ),
        (
            "groups[10..].sort_by(|a, b| b.0.cmp(&a.0))",
            "groups[10..].sort_by(|a, b| a.0.cmp(&b.0))",
        ),
    ] {
        let changed = source.replacen(before, after, 1);
        assert_ne!(source, changed, "missing mutant {before}");
        assert!(
            bf_rom::translate(&changed).is_err(),
            "accepted mutant {before}"
        );
    }
    Ok(())
}

#[test]
fn rom_import_rejects_unmodelled_module_namespace() -> Result<(), String> {
    let source = include_str!("../../src/bf/qft_board/layout/rom.rs");
    let original = bf_rom::translate(source)?;
    assert_eq!(
        original,
        bf_rom::translate(&format!("//! Additional documentation.\n{source}"))?
    );
    let test_change = source.replacen(
        "assert_eq!(rom.addresses.len(), 72)",
        "assert_eq!(rom.addresses.len(), 73)",
        1,
    );
    assert_ne!(source, test_change);
    assert_eq!(original, bf_rom::translate(&test_change)?);
    for mutant in [
        source.replacen("#[cfg(test)]", "#[cfg(not(test))]", 1),
        source.replacen("#[cfg(test)]", "#[cfg(test)] #[macro_use]", 1),
        format!("#![cfg(any())]\n{source}"),
        format!("{source}\nuse std::primitive::u8 as u32;"),
        format!("{source}\nmacro_rules! format {{ ($($tokens:tt)*) => {{ String::new() }} }}"),
        source.replacen("pub words: Vec<String>", "pub words: Vec<u8>", 1),
        format!(
            "{source}\nfn operand(_: &str, _: u32) -> Result<(u32, u32), String> {{ Err(String::new()) }}"
        ),
    ] {
        assert_ne!(source, mutant);
        assert!(
            bf_rom::translate(&mutant).is_err(),
            "accepted unmodelled module"
        );
    }
    Ok(())
}

#[path = "../../src/bf/qft_board/layout/rom.rs"]
mod qft_rom;

// Independent little-endian field reader of the actual selected table row.
fn read_field(bits: &[u8]) -> Result<u32, String> {
    bits.iter()
        .enumerate()
        .try_fold(0_u32, |value, (index, b)| {
            let bit = match b {
                b'0' => 0_u32,
                b'1' => 1_u32,
                _ => return Err("non-binary selected ROM row".into()),
            };
            let shift = u32::try_from(index).map_err(|e| e.to_string())?;
            Ok(value | (bit << shift))
        })
}

fn fetch_fields(tables: &qft_rom::Tables, pc: usize) -> Result<[u32; 7], String> {
    let address = tables.addresses.get(pc).ok_or("missing address")?;
    assert_eq!(address.len(), 10);
    let index = usize::try_from(read_field(address.as_bytes())?).map_err(|e| e.to_string())?;
    let stored = tables.words.get(index).ok_or("missing ROM word")?;
    if index < 10 {
        assert!(!stored.contains(' '));
    }
    let row = stored.replace(' ', "0");
    let bits = row.as_bytes();
    assert_eq!(bits.len(), 41);
    Ok([
        read_field(&bits[..3])?,
        read_field(&bits[3..11])?,
        read_field(&bits[11..13])?,
        read_field(&bits[13..29])?,
        read_field(&bits[29..31])?,
        read_field(&bits[31..39])?,
        read_field(&bits[39..])?,
    ])
}

#[test]
fn decrement_loop_executes_scattered_rows_through_halt() -> Result<(), String> {
    use a_simple_life::bf::{Parser, emit_qftasm};

    let program = Parser::new(",[-].").parse()?;
    let tables = qft_rom::encode(&emit_qftasm(&program)?)?;
    let code = (0..72)
        .map(|p| fetch_fields(&tables, p))
        .collect::<Result<Vec<_>, _>>()?;
    for initial in 0..=255_u16 {
        let mut ram = [0_u16; 128];
        ram[3] = initial;
        let mut pc = 0;
        let mut pending = None;
        // Setup, input, zero-exit pairs, output, READY and HALT use 14 ticks.
        // Each nonzero visit adds header, ADD, mask and back edge pairs.
        for _ in 0..(8 * initial + 14) {
            let [op, a, ma, b, mb, d, md] = *code.get(pc).ok_or("early exit")?;
            if let Some((dst, value)) = pending.take() {
                if dst == 0 {
                    pc = usize::from(value);
                } else {
                    ram[dst] = value;
                }
            }
            let resolve = |raw, mode| -> Result<u16, String> {
                let mut value = u16::try_from(raw).map_err(|_| "operand overflow")?;
                for _ in 0..mode {
                    value = *ram.get(usize::from(value)).ok_or("unmapped register")?;
                }
                Ok(value)
            };
            let left = resolve(a, ma)?;
            let right = resolve(b, mb)?;
            let dest = usize::from(resolve(d, md)?);
            if dest >= ram.len() {
                return Err("unmapped destination".into());
            }
            pending = match op {
                0 if left == 0 => None,
                0 => Some((dest, right)),
                2 => Some((dest, left.wrapping_add(right))),
                7 => Some((dest, left & !right)),
                _ => return Err(format!("unexpected opcode {op}")),
            };
            pc += 1;
        }
        assert_eq!((pc, pending), (65535, None));
        assert_eq!(
            (ram[1], ram[3], ram[4], ram[5], ram[32]),
            (32, initial, 0, 1, 0)
        );
    }
    Ok(())
}

#[test]
fn selected_rom_words_decode_to_original_fields() -> Result<(), String> {
    let names = ["MNZ", "MLZ", "ADD", "SUB", "SRU", "SRE", "XOR", "ANT"];
    let modes = ["", "A", "B", "C"];
    for (opcode, name) in names.iter().enumerate() {
        for (m1, p1) in modes.iter().enumerate() {
            for (m2, p2) in modes.iter().enumerate() {
                for (m3, p3) in modes.iter().enumerate() {
                    let source = format!(
                        "0. {name} {p1}255 {p2}65535 {p3}129\n1. MNZ 128 65534 0\n2. MNZ 0 0 0\n"
                    );
                    let tables = qft_rom::encode(&source)?;
                    let decoded = fetch_fields(&tables, 0)?;
                    assert_eq!(
                        decoded,
                        [
                            u32::try_from(opcode).map_err(|e| e.to_string())?,
                            255,
                            u32::try_from(m1).map_err(|e| e.to_string())?,
                            65535,
                            u32::try_from(m2).map_err(|e| e.to_string())?,
                            129,
                            u32::try_from(m3).map_err(|e| e.to_string())?,
                        ]
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn every_address_selects_its_word_after_both_rom_sorts() -> Result<(), String> {
    // 36 distinct instructions. The first four recur ten times each, so
    // frequency ties and the separately sorted tail both affect placement.
    let mut source = String::new();
    let mut expected = Vec::new();
    for pc in 0..72 {
        let id = if pc < 36 { (pc * 13) % 36 } else { pc % 4 };
        let literal = id * 1025;
        source.push_str(&format!("{pc}. MNZ 0 {literal} 0\n"));
        expected.push(literal);
    }
    let rom = qft_rom::encode(&source)?;
    assert_eq!(rom.words.len(), 36);
    assert_eq!(rom.addresses.len(), expected.len());
    let mut visited = std::collections::BTreeSet::new();
    for (pc, (addr, literal)) in rom.addresses.iter().zip(expected).enumerate() {
        assert_eq!(addr.len(), 10);
        let index = usize::try_from(read_field(addr.as_bytes())?).map_err(|e| e.to_string())?;
        visited.insert(index);
        let row = rom.words.get(index).ok_or("invalid hash address")?;
        assert_eq!(row.len(), 41);
        assert_eq!(row.starts_with(' '), index >= 10);
        let bits = row.replace(' ', "0");
        let bytes = bits.as_bytes();
        assert_eq!(read_field(&bytes[..13])?, 0);
        assert_eq!(read_field(&bytes[13..29])?, literal, "wrong word at {pc}");
        assert_eq!(read_field(&bytes[29..])?, 0);
    }
    assert_eq!(visited.len(), rom.words.len());
    Ok(())
}

#[test]
fn nested_control_pairs_survive_physical_rom_grouping() -> Result<(), String> {
    use a_simple_life::bf::{Parser, emit_qftasm};

    // Initialization and input precede the loops. Each opening emits two
    // pairs, the innermost decrement emits two, and each close emits one.
    for depth in 1_usize..=10 {
        let source = format!(",{}-{}.", "[".repeat(depth), "]".repeat(depth));
        let ir = Parser::new(&source).parse().map_err(|e| format!("{e:?}"))?;
        let asm = emit_qftasm(&ir)?;
        assert_eq!(asm.lines().count(), 14 + 6 * depth);
        if depth == 10 {
            assert!(qft_rom::encode(&asm).is_err());
            continue;
        }
        let rom = qft_rom::encode(&asm)?;
        assert_eq!(rom.addresses.len(), 72);
        let fetch = |pc: usize| -> Result<[u32; 4], String> {
            let [opcode, condition, mode, operand, second, dest, dest_mode] =
                fetch_fields(&rom, pc)?;
            assert_eq!([second, dest, dest_mode], [0; 3]);
            Ok([opcode, condition, mode, operand])
        };
        for level in 0..depth {
            let top = 4 + 4 * level;
            let back = 4 + 4 * depth + 4 + 2 * (depth - level - 1);
            for (pc, condition, mode, target) in [
                (top, 1, 2, top + 4),
                (top + 2, 128, 0, back + 2),
                (back, 128, 0, top),
            ] {
                let operand = u32::try_from(target - 1).map_err(|e| e.to_string())?;
                assert_eq!(
                    fetch(pc)?,
                    [0, condition, mode, operand],
                    "depth {depth}, pc {pc}"
                );
                assert_eq!(fetch(pc + 1)?, [0; 4], "delay slot after {pc}");
            }
        }
    }
    Ok(())
}

#[test]
fn every_supported_group_count_fetches_each_program_counter() -> Result<(), String> {
    use std::fmt::Write as _;
    for unique in 1..=72 {
        let mut source = String::new();
        // Coprime to 72, so traversing all PCs visits each original index.
        let value = |pc: usize| ((pc * 37) % 72) % unique;
        for pc in 0..72 {
            writeln!(&mut source, "{pc}. MNZ 0 {} 0", value(pc)).map_err(|e| e.to_string())?;
        }
        let tables = qft_rom::encode(&source)?;
        assert_eq!(tables.words.len(), unique);
        assert_eq!(tables.addresses.len(), 72);
        for (pc, address) in tables.addresses.iter().enumerate() {
            assert_eq!(address.len(), 10);
            let hash =
                usize::try_from(read_field(address.as_bytes())?).map_err(|e| e.to_string())?;
            let word = tables
                .words
                .get(hash)
                .ok_or("out-of-range ROM address")?
                .replace(' ', "0");
            let decoded = read_field(&word.as_bytes()[13..29])?;
            assert_eq!(
                usize::try_from(decoded).map_err(|e| e.to_string())?,
                value(pc)
            );
        }
        source.push_str("72. MNZ 0 0 0\n");
        assert!(qft_rom::encode(&source).is_err());
    }
    Ok(())
}
