//! Lower the actual bounded miter's three-valued Boolean gate functions.
use syn::{Expr, FnArg, Item, Pat};

pub(super) const SYMBOLS: [&str; 3] = ["Miter_Zero", "Miter_One", "Miter_Maybe"];

pub(super) fn variant(path: &syn::Path) -> Option<usize> {
    ["False", "True", "Unknown"]
        .iter()
        .position(|name| super::syntax_path::plain_path(path, &["Tri", name]))
}

fn atomic(pattern: &Pat, left: usize, right: Option<usize>) -> Result<bool, String> {
    if matches!(pattern, Pat::Wild(w) if w.attrs.is_empty()) {
        return Ok(true);
    }
    if let Some(right) = right {
        let Pat::Tuple(tuple) = pattern else {
            return Err("expected tri pair pattern".into());
        };
        if !tuple.attrs.is_empty() || tuple.elems.len() != 2 {
            return Err("unsupported tri pair".into());
        }
        return Ok(single(&tuple.elems[0], left)? && single(&tuple.elems[1], right)?);
    }
    single(pattern, left)
}
fn single(pattern: &Pat, value: usize) -> Result<bool, String> {
    match pattern {
        Pat::Wild(w) if w.attrs.is_empty() => Ok(true),
        Pat::Path(p) if p.attrs.is_empty() && p.qself.is_none() => {
            Ok(variant(&p.path).ok_or("unknown tri variant")? == value)
        }
        _ => Err("unsupported tri pattern".into()),
    }
}
fn matches_pattern(pattern: &Pat, left: usize, right: Option<usize>) -> Result<bool, String> {
    if let Pat::Or(or) = pattern {
        if !or.attrs.is_empty() || or.leading_vert.is_some() || or.cases.len() > 9 {
            return Err("unsupported tri alternatives".into());
        }
        let mut found = false;
        for case in &or.cases {
            found |= atomic(case, left, right)?;
        }
        Ok(found)
    } else {
        atomic(pattern, left, right)
    }
}
fn tri_result(expr: &Expr) -> Result<usize, String> {
    let Expr::Path(p) = expr else {
        return Err("unsupported tri result".into());
    };
    if !p.attrs.is_empty() || p.qself.is_some() {
        return Err("configured tri result".into());
    }
    variant(&p.path).ok_or_else(|| "unknown tri result".into())
}
fn table(file: &syn::File, name: &str, arity: usize) -> Result<Vec<usize>, String> {
    let mut fs = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("missing tri helper")?;
    if fs.next().is_some()
        || !f.attrs.is_empty()
        || !matches!(f.vis, syn::Visibility::Inherited)
        || f.sig.constness.is_some()
        || f.sig.asyncness.is_some()
        || !matches!(f.sig.safety, syn::Safety::Default)
        || f.sig.abi.is_some()
        || f.sig.variadic.is_some()
        || !f.sig.generics.params.is_empty()
        || f.sig.generics.where_clause.is_some()
        || f.sig.inputs.len() != arity
    {
        return Err("unsupported tri helper signature".into());
    }
    let mut names = Vec::new();
    for arg in &f.sig.inputs {
        let FnArg::Typed(arg) = arg else {
            return Err("tri receiver".into());
        };
        let Pat::Ident(p) = arg.pat.as_ref() else {
            return Err("tri parameter".into());
        };
        if !arg.attrs.is_empty()
            || !p.attrs.is_empty()
            || p.by_ref.is_some()
            || p.mutability.is_some()
            || p.subpat.is_some()
            || !matches!(arg.ty.as_ref(), syn::Type::Path(t) if t.qself.is_none() && t.path.is_ident("Tri"))
            || names.iter().any(|name| name == &p.ident)
            || p.ident == "Tri"
        {
            return Err("unsupported tri parameter".into());
        }
        names.push(p.ident.clone());
    }
    let result: syn::ReturnType = syn::parse_quote!(-> Tri);
    if f.sig.output != result {
        return Err("unsupported tri return".into());
    }
    let [syn::Stmt::Expr(Expr::Match(expr), None)] = f.block.stmts.as_slice() else {
        return Err("tri match body".into());
    };
    let expected: Expr = if arity == 1 {
        let first = &names[0];
        syn::parse_quote!(#first)
    } else {
        let first = &names[0];
        let second = &names[1];
        syn::parse_quote!((#first, #second))
    };
    if !expr.attrs.is_empty()
        || *expr.expr != expected
        || expr.arms.is_empty()
        || expr.arms.len() > 9
    {
        return Err("unsupported tri match".into());
    }
    let mut output = Vec::new();
    for left in 0..3 {
        for right in 0..if arity == 1 { 1 } else { 3 } {
            let mut value = None;
            for arm in &expr.arms {
                if !arm.attrs.is_empty() || arm.guard.is_some() {
                    return Err("configured tri arm".into());
                }
                let matched = matches_pattern(&arm.pat, left, (arity == 2).then_some(right))?;
                let branch = tri_result(&arm.body)?;
                if matched && value.is_none() {
                    value = Some(branch);
                }
            }
            output.push(value.ok_or("incomplete tri match")?);
        }
    }
    Ok(output)
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured miter source".into());
    }
    super::check_rust_namespace_allow(&file, &["Tri"], &[("Tri", "enum")])?;
    let mut definitions = file.items.iter().filter_map(|item| match item {
        Item::Enum(e) if e.ident == "Tri" => Some(e),
        _ => None,
    });
    let e = definitions.next().ok_or("missing tri type")?;
    let expected_derive: syn::Attribute = syn::parse_quote!(#[derive(Clone, Copy, PartialEq, Eq)]);
    if definitions.next().is_some()
        || e.attrs != [expected_derive]
        || !matches!(e.vis, syn::Visibility::Inherited)
        || !e.generics.params.is_empty()
        || e.generics.where_clause.is_some()
        || e.variants.len() != 3
        || !e
            .variants
            .iter()
            .zip(["False", "True", "Unknown"])
            .all(|(v, n)| {
                v.ident == n
                    && v.attrs.is_empty()
                    && matches!(v.fields, syn::Fields::Unit)
                    && v.discriminant.is_none()
            })
    {
        return Err("unsupported tri type".into());
    }
    let unary = table(&file, "tri_not", 1)?;
    let and = table(&file, "tri_and", 2)?;
    let xor = table(&file, "tri_xor", 2)?;
    let symbols = SYMBOLS;
    let mut output =
        String::from("datatype rust_miter_tri = Miter_Zero | Miter_One | Miter_Maybe\n");
    output.push_str(
        "fun rust_miter_tri_not :: \"rust_miter_tri \\<Rightarrow> rust_miter_tri\" where\n",
    );
    for (i, result) in unary.iter().enumerate() {
        output.push_str(&format!(
            "{}  \"rust_miter_tri_not {} = {}\"\n",
            if i == 0 { "" } else { "|" },
            symbols[i],
            symbols[*result]
        ));
    }
    for (name, values) in [("and", and), ("xor", xor)] {
        output.push_str(&format!("fun rust_miter_tri_{name} :: \"rust_miter_tri \\<Rightarrow> rust_miter_tri \\<Rightarrow> rust_miter_tri\" where\n"));
        for (i, result) in values.iter().enumerate() {
            output.push_str(&format!(
                "{}  \"rust_miter_tri_{name} {} {} = {}\"\n",
                if i == 0 { "" } else { "|" },
                symbols[i / 3],
                symbols[i % 3],
                symbols[*result]
            ));
        }
    }
    Ok(output)
}
