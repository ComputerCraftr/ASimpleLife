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
    if actual.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured QFT ROM module".into());
    }
    let expected = syn::parse_file(EXPECTED).map_err(|e| e.to_string())?;
    let names = expected
        .items
        .iter()
        .map(|item| match item {
            Item::Fn(function) => Ok(function.sig.ident.to_string()),
            _ => Err("unsupported QFT ROM fixture item".to_owned()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if names.is_empty() {
        return Err("empty QFT ROM fixture".into());
    }
    let tables: syn::ItemStruct = syn::parse_quote! {
        pub(super) struct Tables {
            pub words: Vec<String>,
            pub addresses: Vec<String>,
        }
    };
    let test_cfg: syn::Attribute = syn::parse_quote!(#[cfg(test)]);
    let mut found_tests = false;
    let mut found_tables = false;
    for item in &actual.items {
        match item {
            Item::Struct(item) if !found_tables && *item == tables => found_tables = true,
            Item::Mod(item)
                if !found_tests
                    && item.ident == "tests"
                    && item.attrs.as_slice() == std::slice::from_ref(&test_cfg)
                    && matches!(item.vis, syn::Visibility::Inherited)
                    && item.unsafety.is_none()
                    && item.content.is_some()
                    && item.semi.is_none() =>
            {
                found_tests = true;
            }
            Item::Fn(item) if names.iter().any(|name| item.sig.ident == name.as_str()) => (),
            _ => return Err("unsupported QFT ROM module namespace".into()),
        }
    }
    if !found_tables || !found_tests {
        return Err("missing QFT ROM tables declaration or test module".into());
    }
    for name in &names {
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
