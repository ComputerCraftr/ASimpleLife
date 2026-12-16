//! Validate the shared source address on its complete 8-by-8 domain.
use std::collections::BTreeMap;
use syn::{Expr, Item, Stmt, parse_quote};

pub fn checked_expression(source: &str) -> Result<(Expr, Vec<u64>), String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || !file.items.iter().all(|i| match i {
            Item::Fn(f) => f.sig.ident == "morton3" || f.sig.ident == "periodic_slot",
            Item::Mod(m) => m.ident == "tests" && m.attrs == [parse_quote!(#[cfg(test)])],
            _ => false,
        })
    {
        return Err("unexpected Morton namespace or configuration".into());
    }
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Fn(function) if function.sig.ident == "morton3" => Some(function),
        _ => None,
    });
    let function = found.next().ok_or("missing Morton helper")?;
    let signature: syn::Signature =
        parse_quote!(const fn morton3(x: usize, y: usize) -> Option<usize>);
    let visibility: syn::Visibility = parse_quote!(pub(super));
    if found.next().is_some()
        || function.sig != signature
        || function.vis != visibility
        || function.attrs.iter().any(|a| !a.path().is_ident("doc"))
    {
        return Err("changed Morton helper contract".into());
    }
    let [guard, Stmt::Expr(Expr::Call(call), None)] = function.block.stmts.as_slice() else {
        return Err("unsupported Morton helper body".into());
    };
    if *guard
        != parse_quote!(if x >= 8 || y >= 8 {
            return None;
        })
        || !call.attrs.is_empty()
        || *call.func != parse_quote!(Some)
        || call.args.len() != 1
    {
        return Err("changed Morton bounds or result".into());
    }
    let expr = &call.args[0];
    let mut periodic = file.items.iter().filter_map(|item| match item {
        Item::Fn(function) if function.sig.ident == "periodic_slot" => Some(function),
        _ => None,
    });
    let periodic_function = periodic.next().ok_or("missing periodic address helper")?;
    if periodic.next().is_some() {
        return Err("ambiguous periodic address helper".into());
    }
    let expected: syn::Block = parse_quote!({
        let x = x % 16;
        let mut y = y % 16;
        if level == 4 {
            y %= 8;
        } else if y >= 8 {
            y = 15 - y;
        }
        let Some(offset) = morton3(x & 7, y) else {
            return None;
        };
        Some((x >> 3, offset))
    });
    let periodic_signature: syn::Signature = parse_quote!(
        const fn periodic_slot(level: u32, x: usize, y: usize) -> Option<(usize, usize)>
    );
    let periodic_cfg: syn::Attribute = parse_quote!(#[cfg(any(test, all(feature = "authoritative-d4", not(feature = "pressure-short-prefix"))))]);
    if periodic_function.sig != periodic_signature
        || periodic_function.vis != visibility
        || periodic_function.block.as_ref() != &expected
        || periodic_function
            .attrs
            .iter()
            .filter(|a| !a.path().is_ident("doc"))
            .collect::<Vec<_>>()
            != vec![&periodic_cfg]
    {
        return Err("changed periodic address helper".into());
    }
    let mut offsets = Vec::with_capacity(64);
    for y in 0..8_u64 {
        for x in 0..8_u64 {
            let vars = BTreeMap::from([("x".to_string(), x), ("y".to_string(), y)]);
            let actual = crate::h2_guard::expression(expr, &vars, 64)?;
            let mut expected = 0_u64;
            for bit in (0..3).rev() {
                expected = 4 * expected + 2 * ((y >> bit) & 1) + ((x >> bit) & 1);
            }
            offsets.push(actual);
            if actual != expected {
                return Err("Morton helper disagrees on bounded coordinates".into());
            }
        }
    }
    Ok((expr.clone(), offsets))
}
