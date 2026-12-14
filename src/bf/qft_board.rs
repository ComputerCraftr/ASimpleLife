//! Native construction of the pinned two-state QFT CPU. The external
//! patterns are data only. The compiler never interprets the program.
use crate::cli::QftRequest;
use crate::hashing::sha256_hex;
use std::{io::Read, path::Path};

mod layout;
mod otca;

pub(crate) fn compile(request: &QftRequest) -> Result<Vec<u8>, String> {
    // Every supported instruction emits at least a pair of ROM entries.
    // Even an empty loop emits six entries for its two brackets.
    if request
        .program
        .bytes()
        .filter(|c| b"+-<>[],.".contains(c))
        .count()
        > 2047
    {
        return Err("program exceeds the QFT ROM".into());
    }
    let parsed = super::Parser::new(&request.program).parse()?;
    let rom = super::emit_qftasm(&parsed)?;
    let (cells, rect) = layout::build(&request.devkit, &rom, request.input)?;
    let template = pinned(
        &request.devkit.join("metatemplate11.mc"),
        otca::TEMPLATE_SHA256,
    )?;
    otca::emit(&cells, rect, &template)
}

const LIMIT: usize = 2 * 1024 * 1024;
fn pinned(path: &Path, digest: &str) -> Result<Vec<u8>, String> {
    if !path.is_file() {
        return Err(format!("missing regular QFT asset: {}", path.display()));
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .take(u64::try_from(LIMIT + 1).map_err(|_| "asset bound exceeds the reader limit")?)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > LIMIT || sha256_hex(&bytes) != digest {
        return Err(format!(
            "QFT devkit asset does not match the supported revision: {}",
            path.display()
        ));
    }
    Ok(bytes)
}
