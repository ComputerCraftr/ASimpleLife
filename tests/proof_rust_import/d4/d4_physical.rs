//! Closed AST import for physical stabilizer transport and guarded result reuse.
use syn::{ImplItem, ImplItemFn, Item};

const EXPECTED_STABILIZER: &str = include_str!("fixtures/shape_stabilizer.rs.fixture");
const EXPECTED_REUSE: &str = include_str!("fixtures/oriented_packed_result.rs.fixture");
const EXPECTED_SNAPSHOT: &str = include_str!("fixtures/snapshot_child.rs.fixture");
const EXPECTED_INVERSE: &str = include_str!("fixtures/inverse.rs.fixture");

fn method<'a>(file: &'a syn::File, owner: &str, name: &str) -> Result<&'a ImplItemFn, String> {
    let found: Vec<_> = file.items.iter().filter_map(|item| match item {
        Item::Impl(imp) if imp.trait_.is_none()
            && matches!(imp.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident(owner)) => Some(imp),
        _ => None,
    }).flat_map(|imp| imp.items.iter()).filter_map(|item| match item {
        ImplItem::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    }).collect();
    let [f] = found.as_slice() else {
        return Err(format!("ambiguous {owner}::{name}"));
    };
    if f.attrs
        .iter()
        .any(|a| !a.path().is_ident("doc") && !a.path().is_ident("inline"))
    {
        return Err(format!("configured {name}"));
    }
    Ok(f)
}

fn verify(source: &str, owner: &str, name: &str, expected: &str) -> Result<(), String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let actual = method(&file, owner, name)?;
    let expected: ImplItemFn = syn::parse_str(expected).map_err(|e| e.to_string())?;
    if actual.sig != expected.sig || actual.block != expected.block {
        return Err(format!("unsupported {name} AST"));
    }
    Ok(())
}

pub fn translate(
    adapters: &str,
    results: &str,
    symmetry: &str,
    snapshot: &str,
) -> Result<String, String> {
    verify(
        adapters,
        "HashLifeEngine",
        "shape_stabilizer",
        EXPECTED_STABILIZER,
    )?;
    verify(
        results,
        "HashLifeEngine",
        "oriented_packed_result",
        EXPECTED_REUSE,
    )?;
    verify(symmetry, "D4Symmetry", "inverse", EXPECTED_INVERSE)?;
    verify(
        snapshot,
        "HashLifeEngine",
        "import_snapshot_child_ref",
        EXPECTED_SNAPSHOT,
    )?;
    Ok(include_str!("fixtures/rust_d4_inverse_code.thy.fixture").into())
}
