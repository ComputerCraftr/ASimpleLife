//! Bounded extraction of the actual FAQ assignment masks and filter.
use std::collections::BTreeMap;
use syn::{BinOp, Expr, Item, Pat, Stmt};

fn name(e: &Expr, s: &str) -> bool {
    matches!(e, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(s))
}
fn number(e: &Expr, value: u64, suffix: &str) -> bool {
    matches!(e, Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit, syn::Lit::Int(n) if n.suffix()==suffix && n.base10_parse::<u64>().ok()==Some(value)))
}
fn unwrap_block(e: &Expr) -> Result<&Expr, String> {
    match e {
        Expr::Block(b) if b.attrs.is_empty() && b.label.is_none() => match b.block.stmts.as_slice()
        {
            [Stmt::Expr(e, None)] => Ok(e),
            _ => Err("FAQ closure block".into()),
        },
        _ => Ok(e),
    }
}
fn closure<'a>(e: &'a Expr, names: &[&str]) -> Result<&'a Expr, String> {
    let Expr::Closure(c) = e else {
        return Err("FAQ closure".into());
    };
    if !c.attrs.is_empty()
        || c.lifetimes.is_some()
        || c.constness.is_some()
        || c.asyncness.is_some()
        || c.capture.is_some()
        || !matches!(c.output, syn::ReturnType::Default)
        || c.inputs.len() != names.len()
    {
        return Err("FAQ closure signature".into());
    }
    for (pat, expected) in c.inputs.iter().zip(names) {
        if !matches!(pat, Pat::Ident(i) if i.attrs.is_empty() && i.ident==*expected && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
        {
            return Err("FAQ closure binder".into());
        }
    }
    unwrap_block(&c.body)
}
fn range(e: &Expr) -> bool {
    matches!(e, Expr::Range(r) if r.attrs.is_empty() && matches!(r.limits,syn::RangeLimits::HalfOpen(_)) && r.start.as_ref().is_some_and(|v| number(v,0,"u8")) && r.end.as_ref().is_some_and(|v| number(v,64,"")))
}
fn paren(e: &Expr) -> &Expr {
    match e {
        Expr::Paren(p) if p.attrs.is_empty() => &p.expr,
        _ => e,
    }
}

/// Lower the bounded source fold into a checked finite table and the source
/// count-ones guard into its inclusive bounds. Unsupported syntax fails closed.
pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut fs = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == "solve" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("FAQ solve missing")?;
    if fs.next().is_some() || f.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("FAQ solve ambiguity".into());
    }
    let mut observers = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == "observe" => Some(f),
        _ => None,
    });
    let observer = observers.next().ok_or("FAQ observe missing")?;
    let expected_type: syn::Type = syn::parse_quote!([u64; 6]);
    if observers.next().is_some()
        || !observer.attrs.is_empty()
        || !matches!(observer.sig.inputs.iter().nth(2),Some(syn::FnArg::Typed(a)) if a.attrs.is_empty() && matches!(a.pat.as_ref(),Pat::Ident(i) if i.attrs.is_empty() && i.ident=="port_masks" && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none()) && quote::ToTokens::to_token_stream(&a.ty).to_string()==quote::ToTokens::to_token_stream(&expected_type).to_string())
    {
        return Err("FAQ observe mask type".into());
    }
    let locals: Vec<_> = f
        .block
        .stmts
        .iter()
        .filter_map(|s| match s {
            Stmt::Local(l) if matches!(&l.pat,Pat::Ident(i) if i.ident=="port_masks") => Some(l),
            _ => None,
        })
        .collect();
    let [local] = locals.as_slice() else {
        return Err("FAQ mask local ambiguity".into());
    };
    if !local.attrs.is_empty()
        || !matches!(&local.pat,Pat::Ident(i) if i.attrs.is_empty() && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
    {
        return Err("FAQ mask binding".into());
    }
    let position = f
        .block
        .stmts
        .iter()
        .position(|s| matches!(s,Stmt::Local(l) if std::ptr::eq(l,*local)))
        .ok_or("FAQ mask location")?;
    let Some(Stmt::Local(observation)) = f.block.stmts.get(position + 1) else {
        return Err("FAQ observation binding".into());
    };
    if !matches!(observation.init.as_ref().map(|i| i.expr.as_ref()),Some(Expr::Try(t)) if t.attrs.is_empty() && matches!(t.expr.as_ref(),Expr::Call(c) if c.attrs.is_empty() && name(&c.func,"observe") && c.args.len()==5 && name(&c.args[2],"port_masks")))
    {
        return Err("FAQ observation mask flow".into());
    }
    let init = local
        .init
        .as_ref()
        .filter(|i| i.diverge.is_none())
        .ok_or("FAQ mask init")?;
    let Expr::Call(call) = init.expr.as_ref() else {
        return Err("FAQ array constructor".into());
    };
    if !call.attrs.is_empty()
        || !matches!(call.func.as_ref(),Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.leading_colon.is_none() && p.path.segments.iter().map(|s|s.ident.to_string()).collect::<Vec<_>>()==["std","array","from_fn"] && p.path.segments.iter().all(|s| matches!(s.arguments,syn::PathArguments::None)))
        || call.args.len() != 1
    {
        return Err("FAQ array constructor path".into());
    }
    let Expr::MethodCall(fold) = closure(&call.args[0], &["port"])? else {
        return Err("FAQ fold".into());
    };
    if !fold.attrs.is_empty()
        || fold.method != "fold"
        || fold.turbofish.is_some()
        || fold.args.len() != 2
        || !matches!(fold.receiver.as_ref(),Expr::Paren(p) if p.attrs.is_empty() && range(&p.expr))
        || !number(&fold.args[0], 0, "u64")
    {
        return Err("FAQ fold bounds".into());
    }
    let Expr::Binary(or) = closure(&fold.args[1], &["mask", "assignment"])? else {
        return Err("FAQ fold body".into());
    };
    if !or.attrs.is_empty() || !matches!(or.op, BinOp::BitOr(_)) || !name(&or.left, "mask") {
        return Err("FAQ fold accumulator".into());
    }
    let Expr::Binary(shift) = paren(&or.right) else {
        return Err("FAQ lane shift".into());
    };
    if !shift.attrs.is_empty()
        || !matches!(shift.op, BinOp::Shl(_))
        || !name(&shift.right, "assignment")
    {
        return Err("FAQ lane placement".into());
    }
    let Expr::Call(convert) = shift.left.as_ref() else {
        return Err("FAQ bool widening".into());
    };
    if !convert.attrs.is_empty()
        || convert.args.len() != 1
        || !matches!(convert.func.as_ref(),Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.leading_colon.is_none() && p.path.segments.len()==2 && p.path.segments[0].ident=="u64" && p.path.segments[1].ident=="from" && p.path.segments.iter().all(|s|matches!(s.arguments,syn::PathArguments::None)))
    {
        return Err("FAQ bool widening path".into());
    }
    let Expr::Binary(test) = &convert.args[0] else {
        return Err("FAQ bit test".into());
    };
    if !test.attrs.is_empty() || !matches!(test.op, BinOp::Ne(_)) || !number(&test.right, 0, "") {
        return Err("FAQ bit comparison".into());
    }
    let Expr::Binary(and) = test.left.as_ref() else {
        return Err("FAQ bit operand".into());
    };
    if !and.attrs.is_empty()
        || !matches!(and.op, BinOp::BitAnd(_))
        || !name(&and.left, "assignment")
    {
        return Err("FAQ bit operand shape".into());
    }
    if !matches!(paren(&and.right),Expr::Binary(s) if s.attrs.is_empty() && matches!(s.op,BinOp::Shl(_)) && matches!(s.left.as_ref(),Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Int(n) if n.suffix().is_empty())) && name(&s.right,"port"))
    {
        return Err("FAQ u8 shift shape".into());
    }
    // Both operands have Rust u8 type, including all evaluated shifts.
    for port in 0_u64..6 {
        let vars = BTreeMap::from([("port".to_owned(), port)]);
        if super::h2_guard::expression(&and.right, &vars, 32)? > 255 {
            return Err("FAQ u8 bit operand overflow".into());
        }
    }
    // Evaluate the actual integer AST, in the u8 domain of `assignment`.
    let mut masks = [0_u64; 6];
    for (port, mask) in masks.iter_mut().enumerate() {
        for assignment in 0_u64..64 {
            let vars = BTreeMap::from([
                (
                    "port".to_owned(),
                    u64::try_from(port).map_err(|_| "FAQ port index")?,
                ),
                ("assignment".to_owned(), assignment),
            ]);
            let value = super::h2_guard::expression(&test.left, &vars, 32)?;
            if value > 255 {
                return Err("FAQ u8 expression overflow".into());
            }
            *mask |= u64::from(value != 0) << assignment;
        }
    }
    let loops: Vec<_> = f.block.stmts.iter().filter_map(|s| match s { Stmt::Expr(Expr::ForLoop(l),None) if matches!(l.pat.as_ref(),Pat::Ident(i) if i.ident=="assignment") => Some(l), _=>None }).collect();
    let [loop_] = loops.as_slice() else {
        return Err("FAQ assignment loop ambiguity".into());
    };
    if !loop_.attrs.is_empty() || loop_.label.is_some() || !range(&loop_.expr) {
        return Err("FAQ assignment loop bounds".into());
    }
    let Some(Stmt::Expr(Expr::If(skip), None)) = loop_.body.stmts.first() else {
        return Err("FAQ guard missing".into());
    };
    let Expr::Unary(not) = skip.cond.as_ref() else {
        return Err("FAQ guard negation".into());
    };
    let Expr::MethodCall(contains) = not.expr.as_ref() else {
        return Err("FAQ guard contains".into());
    };
    let Expr::Range(bounds) = paren(&contains.receiver) else {
        return Err("FAQ guard range".into());
    };
    if !skip.attrs.is_empty()
        || skip.else_branch.is_some()
        || !matches!(skip.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Continue(c),Some(_))] if c.attrs.is_empty() && c.label.is_none())
        || !not.attrs.is_empty()
        || !matches!(not.op, syn::UnOp::Not(_))
        || !contains.attrs.is_empty()
        || contains.method != "contains"
        || contains.turbofish.is_some()
        || contains.args.len() != 1
        || !bounds.attrs.is_empty()
        || !matches!(bounds.limits, syn::RangeLimits::Closed(_))
    {
        return Err("FAQ guard shape".into());
    }
    let parse_bound = |e: &Option<Box<Expr>>| -> Result<u64, String> {
        match e {
            Some(e) => super::h2_guard::expression(e, &BTreeMap::new(), 32),
            None => Err("FAQ open guard".into()),
        }
    };
    let lo = parse_bound(&bounds.start)?;
    let hi = parse_bound(&bounds.end)?;
    if hi > 8 || lo > hi {
        return Err("FAQ guard range bounds".into());
    }
    if !matches!(&contains.args[0],Expr::Reference(r) if r.attrs.is_empty() && r.mutability.is_none() && matches!(r.expr.as_ref(),Expr::MethodCall(m) if m.attrs.is_empty() && m.method=="count_ones" && m.turbofish.is_none() && m.args.is_empty() && name(&m.receiver,"assignment")))
    {
        return Err("FAQ guard count".into());
    }
    let entries = masks
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let admitted = (0_u8..64)
        .map(|a| {
            if (lo..=hi).contains(&u64::from(a.count_ones())) {
                "True"
            } else {
                "False"
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    Ok(format!(
        r#"definition rust_faq_assignment_masks :: "64 word list" where
  "rust_faq_assignment_masks = [{entries}]"

definition rust_faq_admissible_lanes :: "bool list" where
  "rust_faq_admissible_lanes = [{admitted}]"
"#
    ))
}
