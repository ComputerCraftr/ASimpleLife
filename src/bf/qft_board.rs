//! Native construction of the pinned two-state QFT CPU. The external
//! patterns are data only. The compiler never interprets the program.
use crate::cli::QftRequest;
use std::io::Read;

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
    let path = request.devkit.join("metatemplate11.mc");
    if !path.is_file() {
        return Err("missing QFT metatemplate11.mc".into());
    }
    let mut template = Vec::new();
    std::fs::File::open(&path)
        .and_then(|f| f.take(2 * 1024 * 1024 + 1).read_to_end(&mut template))
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    otca::emit(&cells, rect, &template)
}
