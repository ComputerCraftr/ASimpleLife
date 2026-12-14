use std::io::{self, Read, Write};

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

fn print_help(out: &mut impl Write) -> io::Result<()> {
    writeln!(
        out,
        "usage: bf_life [--read-qft-ram|--emit-qftasm|--emit-ir|--emit-c|--emit-c-super|--emit-life-register|--read-life-register|--emit-life-slots|--read-life-slots] [opts] [-- <src>|<file>]"
    )?;
    writeln!(
        out,
        "  --read-qft-ram <file.mc|file.hldb>  probe the fixed QFT metapixel register layout"
    )?;
    writeln!(
        out,
        "  --emit-qftasm experimental bounded QFTASM (not a Life board)"
    )?;
    writeln!(
        out,
        "  --emit-ir      print parsed and optimized IR (default)"
    )?;
    writeln!(out, "  --emit-c       emit a C translation")?;
    writeln!(out, "  --emit-c-super emit the symbolic-memo C backend")?;
    writeln!(
        out,
        "  --emit-life-slots compile the bounded two-slot physical sector to XRLE"
    )?;
    writeln!(
        out,
        "  --read-life-slots read a settled two-slot physical register"
    )?;
    writeln!(
        out,
        "  --emit-life-register compile up to three increments and one output to XRLE"
    )?;
    writeln!(
        out,
        "  --read-life-register read evolved XRLE in the generation 3–5 window"
    )?;
    writeln!(
        out,
        "source: program files are limited to 16 MiB; use -- before literal code"
    )?;
    writeln!(
        out,
        "opts: --cell-bits N  --io char|number  --signed-cells true|false"
    )?;
    writeln!(
        out,
        "ir opts: --emit-ir-format text|json  --emit-ir-section parsed|optimized|both"
    )?;
    writeln!(
        out,
        "         --emit-ir-max-lines N  --emit-ir-max-depth N  --emit-ir-no-elide"
    )
}

fn bounded_error(mut message: String) -> String {
    const MAX_ERROR_BYTES: usize = 1024;
    if message.len() > MAX_ERROR_BYTES {
        let mut end = MAX_ERROR_BYTES;
        while !message.is_char_boundary(end) {
            end -= 1;
        }
        message.truncate(end);
        message.push_str("...");
    }
    message
}

#[derive(Debug)]
pub enum CliError {
    Usage(&'static str),
    Failure(String),
}

impl From<String> for CliError {
    fn from(message: String) -> Self {
        Self::Failure(bounded_error(message))
    }
}

/// Run the BF CLI and report input, compilation and output failures to the caller.
pub fn run() -> Result<(), CliError> {
    let args = std::env::args_os()
        .skip(1)
        .map(|arg| {
            arg.into_string()
                .map_err(|_| "error: arguments must be UTF-8".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let stdout = io::stdout();
    let mut out = stdout.lock();
    run_with(&args, &mut out)?;
    out.flush()
        .map_err(|error| format!("output error: {error}"))?;
    Ok(())
}

fn run_with(args: &[String], out: &mut impl Write) -> Result<(), CliError> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help(out).map_err(|error| format!("output error: {error}"))?;
        return Ok(());
    }
    if args.first().is_some_and(|flag| flag == "--read-qft-ram") {
        let [_, path] = args else {
            return Err(CliError::Usage(
                "error: --read-qft-ram requires one Macrocell or native binary file",
            ));
        };
        let registers = super::qft_read::read(path).map_err(|error| format!("error: {error}"))?;
        writeln!(out, "{registers}").map_err(|error| format!("output error: {error}"))?;
        return Ok(());
    }
    emit(args, out).map_err(CliError::from)
}

fn emit(args: &[String], out: &mut impl Write) -> Result<(), String> {
    let (mode, opts, ir_opts, src) = read_input(args).map_err(|error| format!("error: {error}"))?;
    if matches!(
        mode,
        OutputMode::ReadLifeSlots | OutputMode::ReadLifeRegister
    ) {
        let pattern = crate::rle::parse_rle_with_cell_limit(&src, 4096)
            .map_err(|error| format!("error: {error}"))?;
        let grid = crate::bitgrid::BitGrid::from_cells(&pattern.cells);
        let value = if matches!(mode, OutputMode::ReadLifeSlots) {
            super::read_life_slots(&grid).map(|value| value.map(|readout| readout.output))
        } else {
            super::read_life_register(&grid, pattern.generation)
        }
        .map_err(|error| format!("error: {error}"))?;
        return match value {
            Some(value) => writeln!(out, "{value}"),
            None => writeln!(out, "waiting"),
        }
        .map_err(|error| format!("output error: {error}"));
    }
    let parsed = Parser::new(&src)
        .parse()
        .map_err(|error| format!("parse error: {error}"))?;
    if matches!(
        mode,
        OutputMode::EmitLifeSlots | OutputMode::EmitLifeRegister
    ) {
        let (schema, grid) = if matches!(mode, OutputMode::EmitLifeSlots) {
            (
                super::LIFE_SLOTS_SCHEMA.to_string(),
                super::compile_life_slots(&parsed, opts),
            )
        } else {
            (
                format!("{} ready=3..5", super::LIFE_REGISTER_SCHEMA),
                super::compile_life_register(&parsed, opts),
            )
        };
        let output = grid
            .and_then(|grid| crate::rle::encode(&grid, 0))
            .map_err(|error| format!("error: {error}"))?;
        write!(out, "#C {schema}\n{output}").map_err(|error| format!("output error: {error}"))?;
        return Ok(());
    }
    if matches!(mode, OutputMode::EmitQftasm) {
        if opts.cell_bits != 8
            || opts.cell_sign != CellSign::Unsigned
            || opts.io_mode != IoMode::Char
            || opts.input_bits.is_some()
            || opts.output_bits.is_some()
        {
            return Err("error: QFTASM supports unsigned 8-bit character I/O only".into());
        }
        let code = super::emit_qftasm(&parsed).map_err(|error| format!("error: {error}"))?;
        return write!(out, "{code}").map_err(|error| format!("output error: {error}"));
    }
    if matches!(mode, OutputMode::EmitIr) {
        let optimized = optimize_with_opts(parsed.clone(), opts);
        let report = build_ir_report(&src, &parsed, &optimized, opts, ir_opts);
        let code = match ir_opts.format {
            IrOutputFormat::Text => render_ir_text(&report),
            IrOutputFormat::Json => render_ir_json(&report),
        };
        return write!(out, "{code}").map_err(|error| format!("output error: {error}"));
    }
    let optimized = optimize_with_opts(parsed, opts);
    let code = match mode {
        OutputMode::EmitC => emit_c(&optimized, opts).map_err(|error| format!("error: {error}"))?,
        OutputMode::EmitCSuper => {
            emit_c_super(&optimized, opts).map_err(|error| format!("error: {error}"))?
        }
        _ => return Err("error: unsupported output mode".into()),
    };
    write!(out, "{code}").map_err(|error| format!("output error: {error}"))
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

#[cfg(test)]
#[test]
fn output_errors_are_returned_and_bounded() {
    struct Closed;
    impl Write for Closed {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
    }
    for args in [
        vec!["--help".into()],
        vec!["--emit-c".into(), "--".into(), "+.".into()],
        vec!["--emit-ir".into(), "--".into(), "+.".into()],
    ] {
        assert!(run_with(&args, &mut Closed).is_err());
    }
    let error = bounded_error("é".repeat(2000));
    assert!(error.len() <= 1027);
    assert!(error.ends_with("..."));
}
