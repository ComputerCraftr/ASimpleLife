//! Source-derived guard and tick loop for the ordered separator center.

use syn::{BinOp, Expr, Item, Lit, Pat, Stmt};

pub(super) fn path(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}

pub(super) fn condition(expr: &Expr) -> Result<String, String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Binary(b)
                if b.attrs.is_empty() && matches!(b.op, BinOp::And(_) | BinOp::Or(_)) =>
            {
                Ok(vec![&b.left, &b.right])
            }
            Expr::Binary(b)
                if b.attrs.is_empty() && matches!(b.op, BinOp::Eq(_) | BinOp::Ne(_)) =>
            {
                Ok(vec![])
            }
            _ => Err("unsupported tick condition".into()),
        },
        |node, args| match node {
            Expr::Paren(_) => args
                .into_iter()
                .next()
                .ok_or("missing parenthesized condition".into()),
            Expr::Binary(b) if matches!(b.op, BinOp::And(_) | BinOp::Or(_)) => {
                let op = if matches!(b.op, BinOp::And(_)) {
                    "\\<and>"
                } else {
                    "\\<or>"
                };
                Ok(format!("({} {op} {})", args[0], args[1]))
            }
            Expr::Binary(b) => {
                if !path(&b.left, "ticks") {
                    return Err("unsupported tick comparison".into());
                }
                let Expr::Lit(l) = &*b.right else {
                    return Err("tick literal required".into());
                };
                let Lit::Int(n) = &l.lit else {
                    return Err("tick integer required".into());
                };
                if !l.attrs.is_empty() || !n.suffix().is_empty() {
                    return Err("unsupported tick literal".into());
                }
                let n = n.base10_parse::<u8>().map_err(|e| e.to_string())?;
                let op = if matches!(b.op, BinOp::Eq(_)) {
                    "="
                } else {
                    "\\<noteq>"
                };
                Ok(format!("(ticks {op} ({n} :: 8 word))"))
            }
            _ => Err("unsupported tick condition".into()),
        },
    )
}

pub fn translate(source: &str) -> Result<String, String> {
    super::crop::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "separator_center_16" => Some(f),
        _ => None,
    });
    let function = functions.next().ok_or("center donor missing")?;
    if functions.next().is_some() {
        return Err("duplicate center donor".into());
    }
    let [guard, tick_loop, _init, _crop, _output] = function.block.stmts.as_slice() else {
        return Err("unsupported center body".into());
    };
    let Stmt::Expr(Expr::If(branch), _) = guard else {
        return Err("tick guard required".into());
    };
    if !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || branch.then_branch.stmts.len() != 1
        || !matches!(&branch.then_branch.stmts[0], Stmt::Expr(Expr::Return(r), _) if r.attrs.is_empty() && matches!(r.expr.as_deref(), Some(e) if path(e, "None")))
    {
        return Err("unsupported tick guard branch".into());
    }
    let guard = condition(&branch.cond)?;
    let Stmt::Expr(Expr::ForLoop(f), _) = tick_loop else {
        return Err("tick loop required".into());
    };
    if !f.attrs.is_empty()
        || f.label.is_some()
        || !matches!(&*f.pat, Pat::Wild(p) if p.attrs.is_empty())
        || !matches!(&*f.expr, Expr::Range(r) if r.attrs.is_empty() && matches!(r.limits, syn::RangeLimits::HalfOpen(_))
            && matches!(r.start.as_deref(), Some(Expr::Lit(l)) if l.attrs.is_empty() && matches!(&l.lit, Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u8>().ok() == Some(0)))
            && matches!(r.end.as_deref(), Some(e) if path(e, "ticks")))
    {
        return Err("unsupported tick loop bounds".into());
    }
    let [Stmt::Expr(Expr::Assign(assign), Some(_))] = f.body.stmts.as_slice() else {
        return Err("tick loop assignment required".into());
    };
    if !assign.attrs.is_empty() || !path(&assign.left, "children") {
        return Err("unsupported tick target".into());
    }
    let Expr::Try(propagate) = &*assign.right else {
        return Err("tick failure propagation required".into());
    };
    let Expr::Call(call) = &*propagate.expr else {
        return Err("joined-step call required".into());
    };
    if !propagate.attrs.is_empty()
        || !call.attrs.is_empty()
        || !path(&call.func, "joined_step")
        || call.args.len() != 1
        || !call.args.first().is_some_and(|a| path(a, "children"))
    {
        return Err("unsupported tick step".into());
    }
    Ok(format!(
        r#"fun rust_separator_ticks :: "nat \<Rightarrow> 64 word list \<Rightarrow> 64 word list option" where
  "rust_separator_ticks 0 children = Some children"
| "rust_separator_ticks (Suc n) children = (case rust_joined_step children of None \<Rightarrow> None | Some next \<Rightarrow> rust_separator_ticks n next)"

definition rust_separator_center :: "64 word list \<Rightarrow> 8 word \<Rightarrow> 64 word option" where
  "rust_separator_center children ticks = (if length children \<noteq> 4 \<or> {guard} then None else
    map_option (\<lambda>next. rust_separator_crop (next ! 0) (next ! 1) (next ! 2) (next ! 3)) (rust_separator_ticks (unat ticks) children))"
"#
    ))
}
