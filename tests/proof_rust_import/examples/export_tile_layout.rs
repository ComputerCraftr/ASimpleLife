//! Export the existing source-checked tile-layout lowering for the shared importer.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let source = match args.as_slice() {
        [] => include_str!("../../../src/hashlife/tile_layout.rs").to_owned(),
        [flag, path] if flag == "--verify-source" => std::fs::read_to_string(path)?,
        _ => return Err("expected no arguments or --verify-source PATH".into()),
    };
    let hol = asl_proof_import::tile_layout::translate(&source)?;
    print!("{hol}");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn real_layout_export_is_nonempty_and_contains_bit_term() -> Result<(), String> {
        let source = include_str!("../../../src/hashlife/tile_layout.rs");
        let result = asl_proof_import::tile_layout::translate(source)?;
        assert!(result.contains("rust_tile_bit x y \\<equiv> (y mod 8) * 8 + x mod 8"));
        Ok(())
    }
}
