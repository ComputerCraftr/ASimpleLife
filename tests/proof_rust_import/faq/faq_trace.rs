//! Source-directed lowering of the FAQ two-coefficient ordered trace.
use quote::ToTokens;
use syn::{BinOp, Expr, Item, Lit, Pat, Stmt};

fn path(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}
fn literal(expr: &Expr, suffix: &str) -> Option<u64> {
    match expr {
        Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
            Lit::Int(n) if n.suffix() == suffix => n.base10_parse().ok(),
            _ => None,
        },
        _ => None,
    }
}
fn ident(pat: &Pat, mutable: bool) -> Option<String> {
    match pat {
        Pat::Ident(p)
            if p.attrs.is_empty()
                && p.by_ref.is_none()
                && p.mutability.is_some() == mutable
                && p.subpat.is_none() =>
        {
            Some(p.ident.to_string())
        }
        _ => None,
    }
}

pub fn translate(source: &str) -> Result<String, String> {
    super::faq_circuit::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    for item in &file.items {
        let name = match item {
            Item::Const(x) => Some(&x.ident),
            Item::Static(x) => Some(&x.ident),
            Item::Type(x) => Some(&x.ident),
            Item::Struct(x) => Some(&x.ident),
            Item::Enum(x) => Some(&x.ident),
            Item::Union(x) => Some(&x.ident),
            Item::Mod(x) => Some(&x.ident),
            _ => None,
        };
        if matches!(item, Item::Trait(_) | Item::Impl(_))
            || name.is_some_and(|n| n == "u8" || n == "u16")
        {
            return Err("FAQ trace namespace".into());
        }
    }
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "trace" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("FAQ trace missing")?;
    let expected: syn::Signature = syn::parse_quote!(fn trace(coefficients: [u8;2]) -> u8);
    if functions.next().is_some()
        || !f.attrs.is_empty()
        || !matches!(f.vis, syn::Visibility::Inherited)
        || f.sig.to_token_stream().to_string() != expected.to_token_stream().to_string()
    {
        return Err("FAQ trace signature".into());
    }
    let [
        Stmt::Local(initial),
        Stmt::Expr(Expr::ForLoop(loop_), None),
        Stmt::Expr(tail, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("FAQ trace body".into());
    };
    let Pat::Tuple(tuple) = &initial.pat else {
        return Err("FAQ trace initial pattern".into());
    };
    let init = initial.init.as_ref().ok_or("FAQ trace initializer")?;
    let Expr::Tuple(values) = init.expr.as_ref() else {
        return Err("FAQ trace initial tuple".into());
    };
    if !initial.attrs.is_empty()
        || !tuple.attrs.is_empty()
        || tuple.elems.len() != 2
        || init.diverge.is_some()
        || !values.attrs.is_empty()
        || values.elems.len() != 2
        || literal(tail, "") != Some(0)
    {
        return Err("FAQ trace initial state".into());
    }
    let a = ident(&tuple.elems[0], true).ok_or("FAQ trace a")?;
    let b = ident(&tuple.elems[1], true).ok_or("FAQ trace b")?;
    let initial_a = literal(&values.elems[0], "u16").ok_or("FAQ initial a")?;
    let initial_b = literal(&values.elems[1], "u16").ok_or("FAQ initial b")?;
    if a == b
        || ["coefficients", "u16", "u8"]
            .iter()
            .any(|n| a == *n || b == *n)
    {
        return Err("FAQ trace state shadow".into());
    }
    let Pat::Tuple(bindings) = loop_.pat.as_ref() else {
        return Err("FAQ trace loop pattern".into());
    };
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !bindings.attrs.is_empty()
        || bindings.elems.len() != 2
    {
        return Err("FAQ trace loop".into());
    }
    let index = ident(&bindings.elems[0], false).ok_or("FAQ trace index")?;
    let coefficient = ident(&bindings.elems[1], false).ok_or("FAQ trace coefficient")?;
    if [a.as_str(), b.as_str(), "coefficients", "u16", "u8"].contains(&index.as_str())
        || [a.as_str(), b.as_str(), "coefficients", "u16", "u8", &index]
            .contains(&coefficient.as_str())
    {
        return Err("FAQ trace binder shadow".into());
    }
    let Expr::MethodCall(enumerate) = loop_.expr.as_ref() else {
        return Err("FAQ enumerate".into());
    };
    let Expr::MethodCall(into_iter) = enumerate.receiver.as_ref() else {
        return Err("FAQ into_iter".into());
    };
    if !enumerate.attrs.is_empty()
        || enumerate.method != "enumerate"
        || enumerate.turbofish.is_some()
        || !enumerate.args.is_empty()
        || !into_iter.attrs.is_empty()
        || into_iter.method != "into_iter"
        || into_iter.turbofish.is_some()
        || !into_iter.args.is_empty()
        || !path(&into_iter.receiver, "coefficients")
    {
        return Err("FAQ trace loop source".into());
    }
    let [
        Stmt::Expr(Expr::Assign(assignment), Some(_)),
        Stmt::Expr(Expr::If(hit), None),
    ] = loop_.body.stmts.as_slice()
    else {
        return Err("FAQ trace loop statements".into());
    };
    let Expr::Tuple(lhs) = assignment.left.as_ref() else {
        return Err("FAQ trace state target".into());
    };
    let Expr::Tuple(rhs) = assignment.right.as_ref() else {
        return Err("FAQ trace state next".into());
    };
    if !assignment.attrs.is_empty()
        || !lhs.attrs.is_empty()
        || !rhs.attrs.is_empty()
        || lhs.elems.len() != 2
        || rhs.elems.len() != 2
        || !path(&lhs.elems[0], &a)
        || !path(&lhs.elems[1], &b)
        || !path(&rhs.elems[1], &a)
    {
        return Err("FAQ trace state assignment".into());
    }
    let Expr::Binary(remainder) = &rhs.elems[0] else {
        return Err("FAQ trace modulus".into());
    };
    let Expr::Paren(group) = remainder.left.as_ref() else {
        return Err("FAQ trace sum group".into());
    };
    let Expr::Binary(sum) = group.expr.as_ref() else {
        return Err("FAQ trace sum".into());
    };
    let Expr::Binary(product) = sum.left.as_ref() else {
        return Err("FAQ trace product".into());
    };
    let Expr::Call(convert) = product.right.as_ref() else {
        return Err("FAQ trace coefficient conversion".into());
    };
    let Expr::Path(convert_path) = convert.func.as_ref() else {
        return Err("FAQ trace conversion path".into());
    };
    let conversion: syn::Path = syn::parse_quote!(u16::from);
    if !remainder.attrs.is_empty()
        || !matches!(remainder.op, BinOp::Rem(_))
        || !group.attrs.is_empty()
        || !sum.attrs.is_empty()
        || !matches!(sum.op, BinOp::Add(_))
        || !path(&sum.right, &b)
        || !product.attrs.is_empty()
        || !matches!(product.op, BinOp::Mul(_))
        || !path(&product.left, &a)
        || !convert.attrs.is_empty()
        || convert.args.len() != 1
        || !path(&convert.args[0], &coefficient)
        || !convert_path.attrs.is_empty()
        || convert_path.qself.is_some()
        || convert_path.path.to_token_stream().to_string()
            != conversion.to_token_stream().to_string()
    {
        return Err("FAQ trace arithmetic".into());
    }
    let modulus = literal(&remainder.right, "").ok_or("FAQ trace modulus literal")?;
    if modulus == 0
        || initial_a >= modulus
        || initial_b >= modulus
        || modulus
            .checked_sub(1)
            .and_then(|v| v.checked_mul(256))
            .is_none_or(|v| v > u64::from(u16::MAX))
    {
        return Err("FAQ trace u16 overflow bound".into());
    }
    if !hit.attrs.is_empty() || hit.else_branch.is_some() {
        return Err("FAQ trace hit guard".into());
    }
    let Expr::Binary(test) = hit.cond.as_ref() else {
        return Err("FAQ trace test".into());
    };
    let target = literal(&test.right, "").ok_or("FAQ trace target")?;
    if !test.attrs.is_empty()
        || !matches!(test.op, BinOp::Eq(_))
        || !path(&test.left, &a)
        || target > u64::from(u16::MAX)
    {
        return Err("FAQ trace hit condition".into());
    }
    let [Stmt::Expr(Expr::Return(ret), Some(_))] = hit.then_branch.stmts.as_slice() else {
        return Err("FAQ trace return".into());
    };
    let Expr::MethodCall(unwrap) = ret.expr.as_deref().ok_or("FAQ hit value")? else {
        return Err("FAQ hit fallback".into());
    };
    let Expr::Call(try_from) = unwrap.receiver.as_ref() else {
        return Err("FAQ hit conversion".into());
    };
    let Expr::Path(try_path) = try_from.func.as_ref() else {
        return Err("FAQ hit conversion path".into());
    };
    let try_expected: syn::Path = syn::parse_quote!(u8::try_from);
    if !ret.attrs.is_empty()
        || !unwrap.attrs.is_empty()
        || unwrap.method != "unwrap_or"
        || unwrap.turbofish.is_some()
        || unwrap.args.len() != 1
        || literal(&unwrap.args[0], "") != Some(0)
        || !try_from.attrs.is_empty()
        || try_from.args.len() != 1
        || !try_path.attrs.is_empty()
        || try_path.qself.is_some()
        || try_path.path.to_token_stream().to_string() != try_expected.to_token_stream().to_string()
        || !matches!(&try_from.args[0],Expr::Binary(i) if i.attrs.is_empty() && matches!(i.op,BinOp::Add(_)) && path(&i.left,&index) && literal(&i.right, "") == Some(1))
    {
        return Err("FAQ hit index conversion".into());
    }
    Ok(format!(
        r#"fun rust_faq_trace_go :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat list \<Rightarrow> nat" where
  "rust_faq_trace_go i a b [] = 0"
| "rust_faq_trace_go i a b (c # cs) = (let step_value = (a*c+b) mod {modulus} in if step_value = {target} then i+1 else rust_faq_trace_go (i+1) step_value a cs)"

definition rust_faq_trace :: "8 word \<Rightarrow> 8 word \<Rightarrow> nat" where
  "rust_faq_trace c0 c1 = rust_faq_trace_go 0 {initial_a} {initial_b} [unat c0, unat c1]"
"#
    ))
}
