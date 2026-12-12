//! Typed extraction of the bounded physical chart point and FAQ chart guard.
use syn::{BinOp, Expr, FnArg, Item, ItemFn, Pat, Stmt, Type};

fn donor<'a>(file: &'a syn::File, label: &str) -> Result<&'a ItemFn, String> {
    let found: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == label => Some(f),
            _ => None,
        })
        .collect();
    let [function] = found.as_slice() else {
        return Err(format!("ambiguous {label}"));
    };
    if function.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || function.sig.constness.is_some()
        || function.sig.asyncness.is_some()
        || !matches!(function.sig.safety, syn::Safety::Default)
        || function.sig.abi.is_some()
        || function.sig.variadic.is_some()
        || !function.sig.generics.params.is_empty()
        || function.sig.generics.where_clause.is_some()
    {
        return Err(format!("configured or unsupported {label}"));
    }
    Ok(function)
}
fn ident(p: &Pat, mutable: bool) -> Result<String, String> {
    match p {
        Pat::Ident(p)
            if p.attrs.is_empty()
                && p.by_ref.is_none()
                && p.subpat.is_none()
                && p.mutability.is_some() == mutable =>
        {
            Ok(p.ident.to_string())
        }
        _ => Err("unsupported binding".into()),
    }
}
fn path(e: &Expr, name: &str) -> bool {
    matches!(e, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}
fn number(e: &Expr, value: u64) -> bool {
    matches!(e, Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit, syn::Lit::Int(n)
        if n.suffix().is_empty() && n.base10_parse::<u64>().ok() == Some(value)))
}
fn pair(e: &Expr, x: &str, y: &str) -> bool {
    matches!(e, Expr::Tuple(t) if t.attrs.is_empty() && t.elems.len() == 2
        && path(&t.elems[0], x) && path(&t.elems[1], y))
}
fn u8_type(ty: &Type) -> bool {
    matches!(ty, Type::Path(p) if p.qself.is_none() && p.path.is_ident("u8"))
}
fn sub(e: &Expr, name: &str) -> bool {
    matches!(e, Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::Sub(_))
        && number(&b.left, 15) && path(&b.right, name))
}
fn verify_point(source: &str) -> Result<(), String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let f = donor(&file, "point")?;
    let arguments: Vec<_> = f.sig.inputs.iter().collect();
    let [FnArg::Typed(frame), FnArg::Typed(coords)] = arguments.as_slice() else {
        return Err("unsupported point signature".into());
    };
    let frame_name = ident(&frame.pat, false)?;
    let Pat::Tuple(pattern) = coords.pat.as_ref() else {
        return Err("point coordinates required".into());
    };
    let Type::Tuple(types) = coords.ty.as_ref() else {
        return Err("coordinate types required".into());
    };
    if !frame.attrs.is_empty()
        || !coords.attrs.is_empty()
        || !u8_type(&frame.ty)
        || !pattern.attrs.is_empty()
        || pattern.elems.len() != 2
        || types.elems.len() != 2
        || !types.elems.iter().all(u8_type)
    {
        return Err("unsupported point arguments".into());
    }
    let x = ident(&pattern.elems[0], true)?;
    let y = ident(&pattern.elems[1], true)?;
    if x == y || x == frame_name || y == frame_name {
        return Err("ambiguous point bindings".into());
    }
    let syn::ReturnType::Type(_, result) = &f.sig.output else {
        return Err("point result required".into());
    };
    if !matches!(result.as_ref(), Type::Path(p) if p.qself.is_none() && p.path.segments.len() == 1
        && p.path.segments[0].ident == "Option"
        && matches!(&p.path.segments[0].arguments, syn::PathArguments::AngleBracketed(a)
            if a.args.len() == 1 && matches!(&a.args[0], syn::GenericArgument::Type(Type::Tuple(t))
                if t.elems.len() == 2 && t.elems.iter().all(u8_type))))
    {
        return Err("unsupported point return".into());
    }
    let [
        Stmt::Expr(Expr::If(bound), _),
        Stmt::Expr(Expr::If(mirror), _),
        Stmt::Expr(Expr::ForLoop(rotation), _),
        Stmt::Expr(Expr::Call(some), None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("unsupported point body".into());
    };
    if !bound.attrs.is_empty()
        || bound.else_branch.is_some()
        || !matches!(bound.cond.as_ref(), Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::Ge(_)) && path(&b.left, &frame_name) && number(&b.right, 8))
        || !matches!(bound.then_branch.stmts.as_slice(), [Stmt::Expr(Expr::Return(r), _)] if r.attrs.is_empty() && r.expr.as_ref().is_some_and(|e| path(e, "None")))
    {
        return Err("unsupported frame bound".into());
    }
    if !mirror.attrs.is_empty()
        || mirror.else_branch.is_some()
        || !matches!(mirror.cond.as_ref(), Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::Ne(_)) && number(&b.right, 0)
            && matches!(b.left.as_ref(), Expr::Binary(bits) if bits.attrs.is_empty() && matches!(bits.op, BinOp::BitAnd(_)) && path(&bits.left, &frame_name) && number(&bits.right, 1)))
        || !matches!(mirror.then_branch.stmts.as_slice(), [Stmt::Expr(Expr::Assign(a), Some(_))] if a.attrs.is_empty() && path(&a.left, &x) && sub(&a.right, &x))
    {
        return Err("unsupported point reflection".into());
    }
    if !rotation.attrs.is_empty()
        || rotation.label.is_some()
        || !matches!(rotation.pat.as_ref(), Pat::Wild(w) if w.attrs.is_empty())
        || !matches!(rotation.expr.as_ref(), Expr::Range(range) if range.attrs.is_empty() && matches!(range.limits, syn::RangeLimits::HalfOpen(_))
            && range.start.as_ref().is_some_and(|e| number(e, 0))
            && matches!(range.end.as_deref(), Some(Expr::Binary(div)) if div.attrs.is_empty() && matches!(div.op, BinOp::Div(_)) && path(&div.left, &frame_name) && number(&div.right, 2)))
        || !matches!(rotation.body.stmts.as_slice(), [Stmt::Expr(Expr::Assign(a), Some(_))] if a.attrs.is_empty()
            && pair(&a.left, &x, &y) && matches!(a.right.as_ref(), Expr::Tuple(t) if t.attrs.is_empty() && t.elems.len() == 2 && sub(&t.elems[0], &y) && path(&t.elems[1], &x)))
    {
        return Err("unsupported point rotation".into());
    }
    if !some.attrs.is_empty()
        || !path(&some.func, "Some")
        || some.args.len() != 1
        || !pair(&some.args[0], &x, &y)
    {
        return Err("unsupported point output".into());
    }
    Ok(())
}
fn field(e: &Expr, base: &str, member: &str) -> bool {
    matches!(e, Expr::Field(f) if f.attrs.is_empty() && path(&f.base, base)
        && matches!(&f.member, syn::Member::Named(id) if id == member))
}
fn marks_expr(e: &Expr, demand: &str, index: usize) -> bool {
    matches!(e, Expr::Index(i) if i.attrs.is_empty() && field(&i.expr, demand, "marks") && number(&i.index, index as u64))
}
fn point_check(e: &Expr, demand: &str, x: u64, y: u64, index: usize) -> bool {
    matches!(e, Expr::Binary(eq) if eq.attrs.is_empty() && matches!(eq.op, BinOp::Eq(_))
        && matches!(eq.left.as_ref(), Expr::Call(p) if p.attrs.is_empty() && path(&p.func, "point")
            && p.args.len() == 2 && field(&p.args[0], demand, "frame")
            && matches!(&p.args[1], Expr::Tuple(t) if t.attrs.is_empty() && t.elems.len() == 2
                && number(&t.elems[0], x) && number(&t.elems[1], y)))
        && matches!(eq.right.as_ref(), Expr::Call(s) if s.attrs.is_empty() && path(&s.func, "Some")
            && s.args.len() == 1 && marks_expr(&s.args[0], demand, index)))
}
fn verify_guard(source: &str) -> Result<(), String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let linked = file
        .items
        .iter()
        .filter(|item| {
            matches!(item, Item::Use(u) if u.attrs.is_empty()
        && matches!(&u.tree, syn::UseTree::Path(a) if a.ident == "super"
            && matches!(a.tree.as_ref(), syn::UseTree::Path(b) if b.ident == "deep_constraint"
                && matches!(b.tree.as_ref(), syn::UseTree::Path(c) if c.ident == "faq_ai"
                    && matches!(c.tree.as_ref(), syn::UseTree::Name(n) if n.ident == "point")))))
        })
        .count();
    if linked != 1 {
        return Err("ambiguous point source link".into());
    }
    let demands: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Struct(item) if item.ident == "Demand" => Some(item),
            _ => None,
        })
        .collect();
    let [demand_struct] = demands.as_slice() else {
        return Err("ambiguous chart demand".into());
    };
    if demand_struct
        .attrs
        .iter()
        .any(|a| !a.path().is_ident("derive"))
        || !demand_struct.generics.params.is_empty()
        || demand_struct.generics.where_clause.is_some()
    {
        return Err("configured chart demand".into());
    }
    let syn::Fields::Named(fields) = &demand_struct.fields else {
        return Err("named chart fields required".into());
    };
    for (label, expected) in [
        ("frame", "u8"),
        ("seam", "[u8; 6]"),
        ("marks", "[(u8, u8); 2]"),
    ] {
        let candidates: Vec<_> = fields
            .named
            .iter()
            .filter(|field| field.ident.as_ref().is_some_and(|name| name == label))
            .collect();
        let [candidate] = candidates.as_slice() else {
            return Err("missing chart field".into());
        };
        let expected: Type =
            syn::parse_str(expected).map_err(|e| format!("invalid expected type: {e}"))?;
        use quote::ToTokens;
        if !candidate.attrs.is_empty()
            || candidate.ty.to_token_stream().to_string() != expected.to_token_stream().to_string()
        {
            return Err("unsupported chart field type".into());
        }
    }
    let f = donor(&file, "valid_chart")?;
    let arguments: Vec<_> = f.sig.inputs.iter().collect();
    let [FnArg::Typed(arg)] = arguments.as_slice() else {
        return Err("chart demand required".into());
    };
    let demand = ident(&arg.pat, false)?;
    if !arg.attrs.is_empty()
        || !matches!(arg.ty.as_ref(), Type::Path(p) if p.qself.is_none() && p.path.is_ident("Demand"))
        || !matches!(&f.sig.output, syn::ReturnType::Type(_, t) if matches!(t.as_ref(), Type::Path(p) if p.qself.is_none() && p.path.is_ident("bool")))
    {
        return Err("unsupported chart signature".into());
    }
    let [Stmt::Expr(expr, None)] = f.block.stmts.as_slice() else {
        return Err("unsupported chart body".into());
    };
    let mut pending = vec![expr];
    let mut clauses = Vec::new();
    while let Some(expr) = pending.pop() {
        if let Expr::Binary(b) = expr
            && b.attrs.is_empty()
            && matches!(b.op, BinOp::And(_))
        {
            pending.push(&b.right);
            pending.push(&b.left);
        } else {
            clauses.push(expr);
        }
        if pending.len() + clauses.len() > 3 {
            return Err("unsupported chart conjunction".into());
        }
    }
    let [seam, mark0, mark1] = clauses.as_slice() else {
        return Err("chart obligations required".into());
    };
    if !matches!(seam, Expr::Binary(eq) if eq.attrs.is_empty() && matches!(eq.op, BinOp::Eq(_))
        && field(&eq.left, &demand, "seam") && matches!(eq.right.as_ref(), Expr::Array(a)
            if a.attrs.is_empty() && a.elems.len() == 6 && a.elems.iter().enumerate().all(|(i, e)| number(e, i as u64))))
        || !point_check(mark0, &demand, 6, 7, 0)
        || !point_check(mark1, &demand, 8, 7, 1)
    {
        return Err("unsupported seam or mark chart".into());
    }
    Ok(())
}

/// Render only after both exact donor ASTs have passed the typed subset checks.
/// The point definition is specified only for frame bytes and coordinates in
/// the 0..=15 source grid. The outer `None` makes that domain explicit.
pub fn render(point_source: &str, chart_source: &str) -> Result<String, String> {
    verify_point(point_source)?;
    verify_guard(chart_source)?;
    Ok(r#"
definition rust_chart_point :: "nat \<Rightarrow> nat \<times> nat \<Rightarrow> (nat \<times> nat) option" where
  "rust_chart_point frame xy =
    (if frame \<ge> 8 \<or> fst xy > 15 \<or> snd xy > 15 then None else
     Some (foldl (\<lambda>(x,y) _. (15 - y,x))
       (if frame mod 2 = 1 then (15 - fst xy,snd xy) else xy) [0..<frame div 2]))"

definition rust_valid_chart :: "nat \<Rightarrow> nat list \<Rightarrow> (nat \<times> nat) list \<Rightarrow> bool" where
  "rust_valid_chart frame seam marks =
    (seam = [0,1,2,3,4,5] \<and> length marks = 2 \<and>
      rust_chart_point frame (6,7) = Some (marks ! 0) \<and>
      rust_chart_point frame (8,7) = Some (marks ! 1))"
"#.into())
}
