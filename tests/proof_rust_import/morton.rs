//! Validate the shared source address on its complete 8-by-8 domain.
use std::collections::BTreeMap;
use syn::{Expr, Item, Stmt, parse_quote};

pub fn checked_expression(source: &str) -> Result<Expr, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Fn(function) if function.sig.ident == "morton3" => Some(function),
        _ => None,
    });
    let function = found.next().ok_or("missing Morton helper")?;
    let signature: syn::Signature = parse_quote!(const fn morton3(x: usize, y: usize) -> usize);
    let visibility: syn::Visibility = parse_quote!(pub(super));
    if found.next().is_some()
        || function.sig != signature
        || function.vis != visibility
        || function.attrs.iter().any(|a| !a.path().is_ident("doc"))
    {
        return Err("changed Morton helper contract".into());
    }
    let [Stmt::Expr(expr, None)] = function.block.stmts.as_slice() else {
        return Err("unsupported Morton helper body".into());
    };
    for y in 0..8_u64 {
        for x in 0..8_u64 {
            let vars = BTreeMap::from([("x".to_string(), x), ("y".to_string(), y)]);
            let actual = crate::h2_guard::expression(expr, &vars, 64)?;
            let mut expected = 0_u64;
            for bit in (0..3).rev() {
                expected = 4 * expected + 2 * ((y >> bit) & 1) + ((x >> bit) & 1);
            }
            if actual != expected {
                return Err("Morton helper disagrees on bounded coordinates".into());
            }
        }
    }
    Ok(expr.clone())
}
