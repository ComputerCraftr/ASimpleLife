//! Typed lowering for the four-tick marked response after the two receiver
//! masks have been selected. Reject changes to widening or the checked cast.
use super::monge_schedule::{binding, ident_expr, is_number, parameter};
use syn::{BinOp, Expr, FnArg, Item, ReturnType, Stmt, Type};

fn static_arg<'a>(e: &'a Expr, ty: &str, method: &str) -> Result<&'a Expr, String> {
    let Expr::Call(call) = e else {
        return Err("expected conversion".into());
    };
    let Expr::Path(p) = call.func.as_ref() else {
        return Err("indirect conversion".into());
    };
    if !call.attrs.is_empty()
        || !p.attrs.is_empty()
        || p.qself.is_some()
        || p.path.leading_colon.is_some()
        || call.args.len() != 1
        || p.path.segments.len() != 2
        || !p
            .path
            .segments
            .iter()
            .zip([ty, method])
            .all(|(s, id)| s.ident == id && matches!(s.arguments, syn::PathArguments::None))
    {
        return Err("unsupported coefficient conversion".into());
    }
    Ok(&call.args[0])
}

fn method<'a>(e: &'a Expr, name: &str, n: u8) -> Result<&'a Expr, String> {
    let Expr::MethodCall(call) = e else {
        return Err("expected method".into());
    };
    if call.method != name
        || !call.attrs.is_empty()
        || call.turbofish.is_some()
        || call.args.len() != 1
        || !is_number(&call.args[0], n)
    {
        return Err("changed coefficient method".into());
    }
    Ok(&call.receiver)
}

fn primitive(t: &Type, name: &str) -> bool {
    matches!(t,Type::Path(p) if p.qself.is_none() && p.path.is_ident(name))
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "marked_coefficient" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("missing marked coefficient")?;
    let sig = &f.sig;
    let Some(FnArg::Typed(arg)) = sig.inputs.first() else {
        return Err("missing weight".into());
    };
    let name = parameter(&arg.pat)?;
    if functions.next().is_some()
        || file.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || !f.attrs.is_empty()
        || sig.constness.is_some()
        || sig.asyncness.is_some()
        || !matches!(sig.safety, syn::Safety::Default)
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || sig.inputs.len() != 1
        || !arg.attrs.is_empty()
        || !primitive(&arg.ty, "u16")
        || !matches!(&sig.output,ReturnType::Type(_,t) if primitive(t,"u8"))
    {
        return Err("unsupported marked coefficient signature".into());
    }
    let [Stmt::Local(widen), Stmt::Expr(value, None)] = f.block.stmts.as_slice() else {
        return Err("coefficient body".into());
    };
    let (weight, init) = binding(widen, false)?;
    let Expr::Binary(rem) = static_arg(method(value, "unwrap_or", 0)?, "u8", "try_from")? else {
        return Err("missing remainder".into());
    };
    let Expr::Paren(p) = rem.left.as_ref() else {
        return Err("missing group".into());
    };
    let Expr::Binary(div) = p.expr.as_ref() else {
        return Err("missing divisor".into());
    };
    let Expr::Binary(mul) = div.left.as_ref() else {
        return Err("missing product".into());
    };
    if ident_expr(static_arg(init, "u32", "from")?).as_ref() != Some(&name)
        || !rem.attrs.is_empty()
        || !matches!(rem.op, BinOp::Rem(_))
        || !is_number(&rem.right, 25)
        || !p.attrs.is_empty()
        || !div.attrs.is_empty()
        || !matches!(div.op, BinOp::Div(_))
        || !is_number(&div.right, 2)
        || !mul.attrs.is_empty()
        || !matches!(mul.op, BinOp::Mul(_))
        || ident_expr(&mul.left).as_ref() != Some(&weight)
        || ident_expr(method(&mul.right, "saturating_sub", 1)?).as_ref() != Some(&weight)
    {
        return Err("changed marked coefficient arithmetic".into());
    }
    Ok(
        r#"definition rust_marked_coefficient :: "nat \<Rightarrow> 8 word" where
  "rust_marked_coefficient n = of_nat ((n * (n - 1) div 2) mod 25)"
"#
        .into(),
    )
}
