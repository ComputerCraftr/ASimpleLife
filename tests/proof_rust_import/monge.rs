//! Source-directed lowering of the four-tick latent assignment index.
//! This deliberately covers only `lane`, not the Monge solver.
use std::collections::BTreeMap;
use syn::{BinOp, Expr, FnArg, Item, Pat, ReturnType, Stmt, Type};

fn lower(expr: &Expr, names: &BTreeMap<String, usize>) -> Result<String, String> {
    super::lower_expression::<String>(
        expr,
        |expr| match expr {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Path(_) | Expr::Lit(_) => Ok(vec![]),
            _ => Err("unsupported lane expression".into()),
        },
        |expr, operands| match expr {
            Expr::Paren(_) => match operands.as_slice() {
                [inner] => Ok(inner.clone()),
                _ => Err("missing Monge lane group operand".into()),
            },
            Expr::Path(p)
                if p.attrs.is_empty()
                    && p.qself.is_none()
                    && p.path.leading_colon.is_none()
                    && p.path.segments.len() == 1
                    && matches!(p.path.segments[0].arguments, syn::PathArguments::None) =>
            {
                let index = names
                    .get(&p.path.segments[0].ident.to_string())
                    .ok_or("unbound lane name")?;
                Ok(format!("a{index}"))
            }
            Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() || n.suffix() == "usize" => {
                    let n = n.base10_parse::<u64>().map_err(|e| e.to_string())?;
                    Ok(format!("({n} :: 64 word)"))
                }
                _ => Err("unsupported lane literal".into()),
            },
            Expr::Binary(b) if b.attrs.is_empty() => {
                let op = match b.op {
                    BinOp::Add(_) => "+",
                    BinOp::Mul(_) => "*",
                    _ => return Err("unsupported lane operation".into()),
                };
                match operands.as_slice() {
                    [left, right] => Ok(format!("({left} {op} {right})")),
                    _ => Err("missing Monge lane binary operands".into()),
                }
            }
            _ => Err("unsupported lane expression".into()),
        },
    )
}

pub fn lane_definition(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured source".into());
    }
    let functions: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == "lane" => Some(f),
            _ => None,
        })
        .collect();
    let [f] = functions.as_slice() else {
        return Err("ambiguous lane".into());
    };
    let s = &f.sig;
    if !f.attrs.is_empty()
        || s.constness.is_some()
        || s.asyncness.is_some()
        || !matches!(s.safety, syn::Safety::Default)
        || s.abi.is_some()
        || s.variadic.is_some()
        || !s.generics.params.is_empty()
        || s.generics.where_clause.is_some()
        || s.inputs.len() != 3
    {
        return Err("unsupported lane signature".into());
    }
    let mut names = BTreeMap::new();
    for (index, arg) in s.inputs.iter().enumerate() {
        let FnArg::Typed(arg) = arg else {
            return Err("receiver".into());
        };
        let Pat::Ident(p) = arg.pat.as_ref() else {
            return Err("lane pattern".into());
        };
        if !arg.attrs.is_empty()
            || !p.attrs.is_empty()
            || p.by_ref.is_some()
            || p.mutability.is_some()
            || p.subpat.is_some()
            || !matches!(arg.ty.as_ref(), Type::Path(t) if t.qself.is_none() && t.path.is_ident("usize"))
            || names.insert(p.ident.to_string(), index).is_some()
        {
            return Err("lane argument".into());
        }
    }
    if !matches!(&s.output, ReturnType::Type(_, t) if matches!(t.as_ref(), Type::Path(p) if p.qself.is_none() && p.path.is_ident("usize")))
    {
        return Err("lane output".into());
    }
    let [Stmt::Expr(expr, None)] = f.block.stmts.as_slice() else {
        return Err("lane body".into());
    };
    Ok(format!(
        "definition rust_monge_lane :: \"64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word \\<Rightarrow> 64 word\" where\n  \"rust_monge_lane a0 a1 a2 = {}\"\n",
        lower(expr, &names)?
    ))
}
