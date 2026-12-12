//! Source-directed lowering of the four-tick latent assignment index.
//! Also import the two-completion minimum and both inclusive winner flags.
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

fn parameters<'a>(
    file: &'a syn::File,
    name: &str,
    ty: &str,
    arity: usize,
) -> Result<(&'a syn::ItemFn, BTreeMap<String, usize>), String> {
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured source".into());
    }
    let functions: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == name => Some(f),
            _ => None,
        })
        .collect();
    let [f] = functions.as_slice() else {
        return Err("ambiguous Monge function".into());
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
        || s.inputs.len() != arity
    {
        return Err("unsupported Monge signature".into());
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
            || !matches!(arg.ty.as_ref(), Type::Path(t) if t.qself.is_none() && t.path.is_ident(ty))
            || names.insert(p.ident.to_string(), index).is_some()
        {
            return Err("lane argument".into());
        }
    }
    Ok((f, names))
}

pub fn lane_definition(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let (f, names) = parameters(&file, "lane", "usize", 3)?;
    let s = &f.sig;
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

pub fn elimination_definition(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let (f, names) = parameters(&file, "eliminate", "u16", 2)?;
    let ReturnType::Type(_, out) = &f.sig.output else {
        return Err("missing output".into());
    };
    let Type::Tuple(types) = out.as_ref() else {
        return Err("expected tuple".into());
    };
    if types.elems.len() != 3
        || !types.elems.iter().zip(["u16", "bool", "bool"]).all(
            |(ty, name)| matches!(ty,Type::Path(p) if p.qself.is_none() && p.path.is_ident(name)),
        )
    {
        return Err("bad elimination types".into());
    }
    let [Stmt::Expr(Expr::Tuple(tuple), None)] = f.block.stmts.as_slice() else {
        return Err("expected elimination tuple".into());
    };
    if !tuple.attrs.is_empty() || tuple.elems.len() != 3 {
        return Err("bad elimination result".into());
    }
    let arg = |e: &Expr| -> Result<String, String> {
        if let Expr::Path(p) = e
            && p.attrs.is_empty()
            && p.qself.is_none()
            && let Some(id) = p.path.get_ident()
            && let Some(i) = names.get(&id.to_string())
        {
            return Ok(format!("v{i}"));
        }
        Err("unknown elimination input".into())
    };
    let Expr::MethodCall(call) = &tuple.elems[0] else {
        return Err("missing minimum".into());
    };
    if !call.attrs.is_empty()
        || call.method != "min"
        || call.turbofish.is_some()
        || call.args.len() != 1
    {
        return Err("unexpected projection".into());
    }
    let flag = |e: &Expr| -> Result<String, String> {
        let Expr::Binary(b) = e else {
            return Err("expected comparison".into());
        };
        if !b.attrs.is_empty() {
            return Err("configured comparison".into());
        }
        let op = match b.op {
            BinOp::Le(_) => r"\<le>",
            BinOp::Lt(_) => "<",
            _ => return Err("unsupported comparison".into()),
        };
        Ok(format!("{} {op} {}", arg(&b.left)?, arg(&b.right)?))
    };
    Ok(format!(
        r#"definition rust_monge_eliminate :: "nat \<Rightarrow> nat \<Rightarrow> nat \<times> bool \<times> bool" where
  "rust_monge_eliminate v0 v1 = (min {} {}, {}, {})"
"#,
        arg(&call.receiver)?,
        arg(&call.args[0])?,
        flag(&tuple.elems[1])?,
        flag(&tuple.elems[2])?
    ))
}
