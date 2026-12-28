//! Source-pinned structural import of the bounded QFT ROM table builder.
use syn::{Item, ItemFn};

// The accepted AST is deliberately closed: unrecognized source changes require
// a fresh lowering review rather than silently retaining the old HOL model.
const EXPECTED: &str = include_str!("fixtures/operand.rs.fixture");

fn function<'a>(file: &'a syn::File, name: &str) -> Result<&'a ItemFn, String> {
    let mut matches = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let found = matches.next().ok_or_else(|| format!("missing {name}"))?;
    if matches.next().is_some() || found.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err(format!("ambiguous or configured {name}"));
    }
    Ok(found)
}

pub fn translate(source: &str) -> Result<String, String> {
    let actual = syn::parse_file(source).map_err(|e| e.to_string())?;
    let expected = syn::parse_file(EXPECTED).map_err(|e| e.to_string())?;
    for name in ["operand", "rev", "encode"] {
        let a = function(&actual, name)?;
        let b = function(&expected, name)?;
        if a.sig != b.sig || a.vis != b.vis || a.block != b.block {
            return Err(format!("unsupported QFT ROM {name} AST"));
        }
    }
    // Project the checked builder at a single program counter. A later
    // address write overwrites an earlier one. Abstract both in-place sorts
    // by a permutation of whole groups, never of the two columns separately.
    Ok(include_str!("fixtures/rust_bf_rom_row.thy.fixture").into())
}
