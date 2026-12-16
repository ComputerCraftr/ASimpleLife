//! Typed import of the joined-step port assignment expression.

use syn::{BinOp, Expr, Item, Lit, Pat, UnOp};

fn natural(expr: &Expr) -> Result<String, String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Path(_) | Expr::Lit(_) => Ok(vec![]),
            _ => Err("unsupported port index expression".into()),
        },
        |expr, args| match expr {
            Expr::Paren(_) => args
                .into_iter()
                .next()
                .ok_or("missing index operand".into()),
            Expr::Path(p)
                if p.attrs.is_empty()
                    && p.qself.is_none()
                    && (p.path.is_ident("x")
                        || p.path.is_ident("y")
                        || p.path.is_ident("source")) =>
            {
                Ok(p.path.get_ident().ok_or("bad index name")?.to_string())
            }
            Expr::Lit(l) if l.attrs.is_empty() => {
                let Lit::Int(n) = &l.lit else {
                    return Err("integer index required".into());
                };
                if !n.suffix().is_empty() {
                    return Err("unsupported index literal".into());
                }
                let value = n.base10_parse::<u32>().map_err(|e| e.to_string())?;
                if value > 64 {
                    return Err("index literal out of supported range".into());
                }
                Ok(value.to_string())
            }
            Expr::Binary(b) if b.attrs.is_empty() => {
                let op = match b.op {
                    BinOp::Add(_) => "+",
                    BinOp::Mul(_) => "*",
                    BinOp::Rem(_) => "mod",
                    _ => return Err("unsupported index operation".into()),
                };
                if matches!(b.op, BinOp::Rem(_))
                    && !matches!(&*b.right, Expr::Lit(l) if matches!(&l.lit, Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u8>().ok() == Some(8)))
                {
                    return Err("unsupported index divisor".into());
                }
                Ok(format!("({} {op} {})", args[0], args[1]))
            }
            _ => Err("unsupported port index expression".into()),
        },
    )
}

fn word(expr: &Expr) -> Result<String, String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::Shr(_)) => {
                Ok(vec![&b.left])
            }
            Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::BitAnd(_)) => {
                Ok(vec![&b.left, &b.right])
            }
            Expr::Index(_) | Expr::Lit(_) => Ok(vec![]),
            _ => Err("unsupported port word expression".into()),
        },
        |expr, args| match expr {
            Expr::Paren(_) => args.into_iter().next().ok_or("missing word operand".into()),
            Expr::Index(i)
                if i.attrs.is_empty()
                    && matches!(&*i.expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("children")) =>
            {
                Ok(format!("(children ! {})", natural(&i.index)?))
            }
            Expr::Lit(l) if l.attrs.is_empty() => {
                let Lit::Int(n) = &l.lit else {
                    return Err("integer word required".into());
                };
                if !n.suffix().is_empty() && n.suffix() != "u64" {
                    return Err("unsupported word literal".into());
                }
                let value = n.base10_parse::<u64>().map_err(|e| e.to_string())?;
                Ok(format!("({value} :: 64 word)"))
            }
            Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::Shr(_)) => {
                if *b.right != syn::parse_quote!(crate::hashlife::tile_layout::bit(x, y)) {
                    return Err("expected bounded tile bit".into());
                }
                Ok(format!("(drop_bit (rust_tile_bit x y) {})", args[0]))
            }
            Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::BitAnd(_)) => {
                Ok(format!("({} AND {})", args[0], args[1]))
            }
            _ => Err("unsupported port word expression".into()),
        },
    )
}

pub fn translate(source: &str) -> Result<String, String> {
    super::separator::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "joined_step" => Some(f),
        _ => None,
    });
    let donor = functions.next().ok_or("joined-step donor missing")?;
    if functions.next().is_some() || !donor.attrs.is_empty() {
        return Err("ambiguous joined-step donor".into());
    }
    let normalized = super::joined_full::normalize_bindings(
        donor,
        &[
            "children", "next", "quadrant", "ox", "oy", "ports", "index", "port", "px", "py", "gx",
            "gy", "x", "y", "source",
        ],
    )?;
    let function = &normalized;
    let sig = &function.sig;
    if sig.constness.is_some()
        || sig.asyncness.is_some()
        || !matches!(sig.safety, syn::Safety::Default)
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || sig.inputs.len() != 1
    {
        return Err("unsupported joined-step signature".into());
    }
    let Some(syn::FnArg::Typed(children)) = sig.inputs.first() else {
        return Err("missing joined children".into());
    };
    if !children.attrs.is_empty()
        || !matches!(&*children.pat, Pat::Ident(p) if p.ident == "children" && p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none())
        || !matches!(&*children.ty, syn::Type::Array(a) if matches!(&*a.elem, syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("u64"))
            && matches!(&a.len, Expr::Lit(e) if matches!(&e.lit, Lit::Int(n) if n.base10_parse::<u8>().ok() == Some(4))))
        || !matches!(&sig.output, syn::ReturnType::Type(_, ty) if matches!(&**ty, syn::Type::Path(p)
            if p.qself.is_none() && p.path.segments.len() == 1 && p.path.segments[0].ident == "Option"
            && matches!(&p.path.segments[0].arguments, syn::PathArguments::AngleBracketed(a)
                if a.args.len() == 1 && matches!(a.args.first(), Some(syn::GenericArgument::Type(syn::Type::Array(result)))
                    if matches!(&*result.elem, syn::Type::Path(t) if t.qself.is_none() && t.path.is_ident("u64"))
                    && matches!(&result.len, Expr::Lit(e) if matches!(&e.lit, Lit::Int(n) if n.base10_parse::<u8>().ok() == Some(4)))))))
    {
        return Err("joined children must be [u64; 4]".into());
    }
    super::separator::check_scope(&function.block)?;
    let mut assignments = Vec::new();
    super::scan_block(
        &function.block,
        |expr| {
            if let Expr::Assign(assign) = expr
                && assign.attrs.is_empty()
                && matches!(&*assign.left, Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, UnOp::Deref(_))
                && matches!(&*u.expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("port")))
            {
                assignments.push(&*assign.right);
            }
            Ok(())
        },
        |_| Ok(()),
    )?;
    if assignments.len() != 1 {
        return Err("expected one joined port assignment".into());
    }
    let Expr::Cast(cast) = assignments[0] else {
        return Err("port cast required".into());
    };
    if !cast.attrs.is_empty()
        || !matches!(&*cast.ty, syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("u8"))
    {
        return Err("unsupported port cast".into());
    }
    let value = word(&cast.expr)?;
    Ok(format!(
        "definition rust_separator_port_value :: \"64 word list \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> 8 word\" where\n  \"rust_separator_port_value children source x y = (ucast {value} :: 8 word)\"\n"
    ))
}
