use std::io::{self, Read};

use super::c_backend::emit_c;
use super::c_super_backend::emit_c_super;
use super::ir::Parser;
use super::ir_report::{
    DEFAULT_IR_MAX_DEPTH, DEFAULT_IR_MAX_LINES, IrOutputFormat, IrRenderOpts, IrSectionSelection,
    build_ir_report, render_ir_json, render_ir_text,
};
use super::optimizer::{CellSign, CodegenOpts, IoMode, optimize_with_opts};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputMode {
    EmitQftasm,
    EmitIr,
    EmitC,
    EmitCSuper,
    EmitLifeRegister,
    ReadLifeRegister,
    EmitLifeSlots,
    ReadLifeSlots,
}

fn print_help() {
    println!(
        "usage: bf_life [--read-qft-ram|--emit-qftasm|--emit-ir|--emit-c|--emit-c-super|--emit-life-register|--read-life-register|--emit-life-slots|--read-life-slots] [opts] [-- <src>|<file>]"
    );
    println!("  --read-qft-ram <file.mc|file.hldb>  probe the fixed QFT metapixel register layout");
    println!("  --emit-qftasm experimental bounded QFTASM (not a Life board)");
    println!("  --emit-ir      print parsed and optimized IR (default)");
    println!("  --emit-c       emit a C translation");
    println!("  --emit-c-super emit the symbolic-memo C backend");
    println!("  --emit-life-slots compile the bounded two-slot physical sector to XRLE");
    println!("  --read-life-slots read a settled two-slot physical register");
    println!("  --emit-life-register compile up to three increments and one output to XRLE");
    println!("  --read-life-register read evolved XRLE in the generation 3–5 window");
    println!("source: program files are limited to 16 MiB; use -- before literal code");
    println!("opts: --cell-bits N  --io char|number  --signed-cells true|false");
    println!("ir opts: --emit-ir-format text|json  --emit-ir-section parsed|optimized|both");
    println!("         --emit-ir-max-lines N  --emit-ir-max-depth N  --emit-ir-no-elide");
}

pub fn run() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help();
        std::process::exit(0);
    }

    if args.first().is_some_and(|flag| flag == "--read-qft-ram") {
        let [_, path] = args.as_slice() else {
            eprintln!("error: --read-qft-ram requires one Macrocell or native binary file");
            std::process::exit(2);
        };
        match super::qft_read::read(path) {
            Ok(registers) => println!("{registers}"),
            Err(error) => {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    let (mode, opts, ir_opts, src) = match read_input(&args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };

    if matches!(mode, OutputMode::ReadLifeSlots) {
        let result = crate::rle::parse_rle_with_cell_limit(&src, 4096).and_then(|pattern| {
            let grid = crate::bitgrid::BitGrid::from_cells(&pattern.cells);
            super::read_life_slots(&grid)
        });
        match result {
            Ok(Some(readout)) => println!("{}", readout.output),
            Ok(None) => println!("waiting"),
            Err(error) => {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        }
        return;
    }

    if matches!(mode, OutputMode::ReadLifeRegister) {
        let result = crate::rle::parse_rle_with_cell_limit(&src, 4096).and_then(|pattern| {
            let grid = crate::bitgrid::BitGrid::from_cells(&pattern.cells);
            super::read_life_register(&grid, pattern.generation)
        });
        match result {
            Ok(Some(value)) => println!("{value}"),
            Ok(None) => println!("waiting"),
            Err(error) => {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        }
        return;
    }

    let parsed = match Parser::new(&src).parse() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("parse error: {e}");
            std::process::exit(1);
        }
    };

    if matches!(mode, OutputMode::EmitLifeSlots) {
        let emitted =
            super::compile_life_slots(&parsed, opts).and_then(|grid| crate::rle::encode(&grid, 0));
        match emitted {
            Ok(output) => {
                println!("#C {}", super::LIFE_SLOTS_SCHEMA);
                print!("{output}");
            }
            Err(error) => {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        }
        return;
    }

    if matches!(mode, OutputMode::EmitLifeRegister) {
        let emitted = super::compile_life_register(&parsed, opts)
            .and_then(|grid| crate::rle::encode(&grid, 0));
        match emitted {
            Ok(output) => {
                println!("#C {} ready=3..5", super::LIFE_REGISTER_SCHEMA);
                print!("{output}");
            }
            Err(error) => {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        }
        return;
    }

    if matches!(mode, OutputMode::EmitQftasm) {
        if opts.cell_bits != 8
            || opts.cell_sign != CellSign::Unsigned
            || opts.io_mode != IoMode::Char
            || opts.input_bits.is_some()
            || opts.output_bits.is_some()
        {
            eprintln!("error: QFTASM supports unsigned 8-bit character I/O only");
            std::process::exit(1);
        }
        match super::emit_qftasm(&parsed) {
            Ok(code) => print!("{code}"),
            Err(error) => {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        }
        return;
    }

    if matches!(mode, OutputMode::EmitIr) {
        let optimized = optimize_with_opts(parsed.clone(), opts);
        let report = build_ir_report(&src, &parsed, &optimized, opts, ir_opts);
        match ir_opts.format {
            IrOutputFormat::Text => print!("{}", render_ir_text(&report)),
            IrOutputFormat::Json => print!("{}", render_ir_json(&report)),
        }
        return;
    }

    let optimized = optimize_with_opts(parsed, opts);
    match mode {
        OutputMode::EmitQftasm
        | OutputMode::EmitIr
        | OutputMode::EmitLifeRegister
        | OutputMode::ReadLifeRegister
        | OutputMode::EmitLifeSlots
        | OutputMode::ReadLifeSlots => {
            crate::invariant_failure!()
        }
        OutputMode::EmitC | OutputMode::EmitCSuper => {
            let result = if matches!(mode, OutputMode::EmitC) {
                emit_c(&optimized, opts)
            } else {
                emit_c_super(&optimized, opts)
            };
            match result {
                Ok(code) => print!("{code}"),
                Err(error) => {
                    eprintln!("error: {error}");
                    std::process::exit(1);
                }
            }
        }
    }
}

pub(super) fn read_input(
    args: &[String],
) -> Result<(OutputMode, CodegenOpts, IrRenderOpts, String), String> {
    let mut mode = OutputMode::EmitIr;
    let mut rest = args;

    if let Some(first) = rest.first() {
        match first.as_str() {
            "--emit-qftasm" => {
                mode = OutputMode::EmitQftasm;
                rest = &rest[1..];
            }
            "--emit-c" => {
                mode = OutputMode::EmitC;
                rest = &rest[1..];
            }
            "--emit-c-super" => {
                mode = OutputMode::EmitCSuper;
                rest = &rest[1..];
            }
            "--emit-ir" => {
                mode = OutputMode::EmitIr;
                rest = &rest[1..];
            }
            "--emit-life" | "--emit-life-hashlife" => {
                return Err("the v1 Life emitter was retired; use --emit-life-register, --emit-life-slots, or the --bf-qft CPU workflow for their documented supported sectors".into());
            }
            "--emit-life-slots" => {
                mode = OutputMode::EmitLifeSlots;
                rest = &rest[1..];
            }
            "--read-life-slots" => {
                mode = OutputMode::ReadLifeSlots;
                rest = &rest[1..];
            }
            "--emit-life-register" => {
                mode = OutputMode::EmitLifeRegister;
                rest = &rest[1..];
            }
            "--read-life-register" => {
                mode = OutputMode::ReadLifeRegister;
                rest = &rest[1..];
            }
            _ => {}
        }
    }

    let (opts, ir_opts, rest) = parse_cli_opts(rest)?;

    if matches!(
        mode,
        OutputMode::EmitLifeRegister
            | OutputMode::ReadLifeRegister
            | OutputMode::EmitLifeSlots
            | OutputMode::ReadLifeSlots
    ) {
        return Ok((mode, opts, ir_opts, read_register_input(rest)?));
    }

    let src = read_source(rest, MAX_PROGRAM_INPUT_BYTES, "BF program")?;
    Ok((mode, opts, ir_opts, src))
}

const MAX_PROGRAM_INPUT_BYTES: usize = 16 * 1024 * 1024;
const MAX_REGISTER_INPUT_BYTES: usize = 16 * 1024;

fn read_bounded_source(mut reader: impl Read, limit: usize, label: &str) -> Result<String, String> {
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        let remaining = limit.saturating_sub(bytes.len());
        let to_read = remaining.saturating_add(1).min(chunk.len());
        let count = reader
            .read(&mut chunk[..to_read])
            .map_err(|error| format!("failed to read {label}: {error}"))?;
        if count == 0 {
            break;
        }
        if count > remaining {
            return Err(format!("{label} input exceeds {limit} bytes"));
        }
        bytes
            .try_reserve(count)
            .map_err(|_| format!("unable to allocate {label} input"))?;
        bytes.extend_from_slice(&chunk[..count]);
    }
    String::from_utf8(bytes).map_err(|error| format!("{label} input is not UTF-8: {error}"))
}

fn path_shaped(argument: &str) -> bool {
    let path = std::path::Path::new(argument);
    (argument.contains('/') || argument.contains('\\'))
        || path.extension().is_some_and(|extension| {
            extension.as_encoded_bytes().eq_ignore_ascii_case(b"bf")
                || extension.as_encoded_bytes().eq_ignore_ascii_case(b"b")
        })
}

fn join_source(words: &[String], limit: usize, label: &str) -> Result<String, String> {
    let size = words
        .iter()
        .try_fold(0_usize, |total, word| total.checked_add(word.len()))
        .and_then(|size| size.checked_add(words.len().saturating_sub(1)))
        .ok_or_else(|| format!("{label} input exceeds {limit} bytes"))?;
    if size > limit {
        return Err(format!("{label} input exceeds {limit} bytes"));
    }
    let mut text = String::new();
    text.try_reserve_exact(size)
        .map_err(|_| format!("unable to allocate {label} input"))?;
    for (index, word) in words.iter().enumerate() {
        if index != 0 {
            text.push(' ');
        }
        text.push_str(word);
    }
    Ok(text)
}

fn read_source(args: &[String], limit: usize, label: &str) -> Result<String, String> {
    if args.is_empty() {
        return read_bounded_source(io::stdin().lock(), limit, label);
    }
    if args[0] == "--" {
        return join_source(&args[1..], limit, label);
    }
    if let [arg] = args {
        let path = std::path::Path::new(arg);
        if path.exists() || (!arg.contains(['\n', '\r']) && path_shaped(arg)) {
            let file = std::fs::File::open(path).map_err(|error| {
                format!("failed to open {arg:?}: {error}; use -- before literal code")
            })?;
            return read_bounded_source(file, limit, label);
        }
    }
    join_source(args, limit, label)
}

fn read_register_input(args: &[String]) -> Result<String, String> {
    read_source(args, MAX_REGISTER_INPUT_BYTES, "Life register")
}

#[cfg(test)]
pub(super) fn parse_opts(args: &[String]) -> Result<(CodegenOpts, &[String]), String> {
    let (opts, _, rest) = parse_cli_opts(args)?;
    Ok((opts, rest))
}

fn parse_cli_opts(args: &[String]) -> Result<(CodegenOpts, IrRenderOpts, &[String]), String> {
    let mut opts = CodegenOpts {
        io_mode: IoMode::Char,
        cell_bits: 8,
        input_bits: None,
        output_bits: None,
        cell_sign: CellSign::Unsigned,
    };
    let mut ir_opts = IrRenderOpts::default();
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--emit-ir-format" => {
                let v = args
                    .get(i + 1)
                    .ok_or("missing value after --emit-ir-format")?;
                ir_opts.format = match v.as_str() {
                    "text" => IrOutputFormat::Text,
                    "json" => IrOutputFormat::Json,
                    other => {
                        return Err(format!(
                            "unsupported --emit-ir-format value '{other}'; expected 'text' or 'json'"
                        ));
                    }
                };
                i += 2;
            }
            "--emit-ir-section" => {
                let v = args
                    .get(i + 1)
                    .ok_or("missing value after --emit-ir-section")?;
                ir_opts.section = match v.as_str() {
                    "parsed" => IrSectionSelection::Parsed,
                    "optimized" => IrSectionSelection::Optimized,
                    "both" => IrSectionSelection::Both,
                    other => {
                        return Err(format!(
                            "unsupported --emit-ir-section value '{other}'; expected 'parsed', 'optimized', or 'both'"
                        ));
                    }
                };
                i += 2;
            }
            "--emit-ir-max-lines" => {
                let v = args
                    .get(i + 1)
                    .ok_or("missing value after --emit-ir-max-lines")?;
                ir_opts.max_lines = v
                    .parse()
                    .map_err(|_| format!("invalid --emit-ir-max-lines value '{v}'"))?;
                i += 2;
            }
            "--emit-ir-max-depth" => {
                let v = args
                    .get(i + 1)
                    .ok_or("missing value after --emit-ir-max-depth")?;
                ir_opts.max_depth = v
                    .parse()
                    .map_err(|_| format!("invalid --emit-ir-max-depth value '{v}'"))?;
                i += 2;
            }
            "--emit-ir-no-elide" => {
                ir_opts.no_elide = true;
                i += 1;
            }
            "--io" => {
                let v = args.get(i + 1).ok_or("missing value after --io")?;
                opts.io_mode = match v.as_str() {
                    "char" => IoMode::Char,
                    "number" => IoMode::Number,
                    other => {
                        return Err(format!(
                            "unsupported --io value '{other}'; expected 'char' or 'number'"
                        ));
                    }
                };
                i += 2;
            }
            "--cell-bits" => {
                let v = args.get(i + 1).ok_or("missing value after --cell-bits")?;
                let bits: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid --cell-bits value '{v}'"))?;
                if bits > 63 {
                    return Err(format!(
                        "unsupported --cell-bits value '{bits}'; expected 0..=63"
                    ));
                }
                opts.cell_bits = bits;
                i += 2;
            }
            "--input-bits" => {
                let v = args.get(i + 1).ok_or("missing value after --input-bits")?;
                let bits: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid --input-bits value '{v}'"))?;
                if bits > 63 {
                    return Err(format!(
                        "unsupported --input-bits value '{bits}'; expected 0..=63"
                    ));
                }
                opts.input_bits = Some(bits);
                i += 2;
            }
            "--output-bits" => {
                let v = args.get(i + 1).ok_or("missing value after --output-bits")?;
                let bits: u32 = v
                    .parse()
                    .map_err(|_| format!("invalid --output-bits value '{v}'"))?;
                if bits > 63 {
                    return Err(format!(
                        "unsupported --output-bits value '{bits}'; expected 0..=63"
                    ));
                }
                opts.output_bits = Some(bits);
                i += 2;
            }
            "--signed-cells" => {
                let v = args
                    .get(i + 1)
                    .ok_or("missing value after --signed-cells")?;
                let signed: bool = v
                    .parse()
                    .map_err(|_| format!("invalid --signed-cells value '{v}'"))?;
                opts.cell_sign = if signed {
                    CellSign::Signed
                } else {
                    CellSign::Unsigned
                };
                i += 2;
            }
            "--" => {
                break;
            }
            arg if arg.starts_with("--") => {
                return Err(format!(
                    "unexpected option '{arg}'; use --help to see supported BF and IR emit flags"
                ));
            }
            _ => {
                break;
            }
        }
    }
    if ir_opts.no_elide {
        ir_opts.max_lines = usize::MAX;
        ir_opts.max_depth = usize::MAX;
    } else {
        if ir_opts.max_lines == 0 {
            ir_opts.max_lines = DEFAULT_IR_MAX_LINES;
        }
        if ir_opts.max_depth == 0 {
            ir_opts.max_depth = DEFAULT_IR_MAX_DEPTH;
        }
    }
    Ok((opts, ir_opts, &args[i..]))
}

#[cfg(test)]
#[test]
fn life_register_stream_limits_cover_standard_input() {
    let limit = MAX_REGISTER_INPUT_BYTES;
    let allowed = vec![b'+'; limit];
    assert_eq!(
        read_bounded_source(allowed.as_slice(), limit, "Life register").map(|source| source.len()),
        Ok(limit)
    );
    let oversized = vec![b'+'; limit + 1];
    assert_eq!(
        read_bounded_source(oversized.as_slice(), limit, "Life register"),
        Err("Life register input exceeds 16384 bytes".into())
    );
}

#[cfg(test)]
#[test]
fn bounded_source_and_explicit_literal_handle_limits() {
    assert_eq!(
        read_bounded_source(&b"abcd"[..], 4, "BF program"),
        Ok("abcd".into())
    );
    assert!(read_bounded_source(&b"abcde"[..], 4, "BF program").is_err());
    assert!(read_bounded_source(&[0xff][..], 4, "BF program").is_err());
    assert_eq!(
        read_source(&["--".into(), "x/y.bf".into()], 32, "BF program"),
        Ok("x/y.bf".into())
    );
    assert!(read_source(&["--".into(), "abcde".into()], 4, "BF program").is_err());
    assert!(read_source(&["definitely_missing_source.bf".into()], 100, "BF program").is_err());
    assert_eq!(
        read_source(&["+++.".into()], 100, "BF program"),
        Ok("+++.".into())
    );
}
