//! Source-linked import of the first and second no-hit bit masks.
//! The selected residue and final receipt remain separate proof obligations.
use syn::{BinOp, Expr, FnArg, Item, ItemFn, Pat, Stmt, UnOp};

fn path(e: &Expr, name: &str) -> bool {
    matches!(e, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}
fn number(e: &Expr, value: u64) -> bool {
    matches!(e, Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit, syn::Lit::Int(n)
        if n.suffix().is_empty() && n.base10_parse::<u64>().ok() == Some(value)))
}
fn ident(p: &Pat) -> Result<String, String> {
    match p {
        Pat::Ident(p)
            if p.attrs.is_empty()
                && p.by_ref.is_none()
                && p.mutability.is_none()
                && p.subpat.is_none() =>
        {
            Ok(p.ident.to_string())
        }
        _ => Err("unsupported mask binding".into()),
    }
}
fn local(stmt: &Stmt) -> Result<(String, &Expr), String> {
    let Stmt::Local(l) = stmt else {
        return Err("mask local required".into());
    };
    let init = l.init.as_ref().ok_or("mask initializer required")?;
    if !l.attrs.is_empty() || init.diverge.is_some() {
        return Err("unsupported mask local".into());
    }
    Ok((ident(&l.pat)?, &init.expr))
}
fn field(e: &Expr, base: &str, name: &str) -> bool {
    matches!(e, Expr::Field(f) if f.attrs.is_empty() && path(&f.base, base)
        && matches!(&f.member, syn::Member::Named(n) if n == name))
}
fn qualified(e: &Expr, names: &[&str]) -> bool {
    matches!(e, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.leading_colon.is_none()
        && p.path.segments.len() == names.len() && p.path.segments.iter().zip(names).all(|(s,n)|
            s.ident == *n && matches!(s.arguments, syn::PathArguments::None)))
}
fn indexed(e: &Expr, base: &str, i: u64) -> bool {
    matches!(e, Expr::Index(x) if x.attrs.is_empty() && path(&x.expr, base) && number(&x.index, i))
}
fn negated(e: &Expr, name: &str) -> bool {
    matches!(e, Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, UnOp::Not(_)) && path(&u.expr, name))
}
fn and(e: &Expr, left: impl Fn(&Expr) -> bool, right: impl Fn(&Expr) -> bool) -> bool {
    matches!(e, Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::BitAnd(_)) && left(&b.left) && right(&b.right))
}
fn through_get(e: &Expr, base: &str, key: &str) -> bool {
    matches!(e, Expr::Unary(d) if d.attrs.is_empty() && matches!(d.op, UnOp::Deref(_))
        && matches!(d.expr.as_ref(), Expr::Try(t) if t.attrs.is_empty()
            && matches!(t.expr.as_ref(), Expr::MethodCall(g) if g.attrs.is_empty() && g.method == "get"
                && g.turbofish.is_none() && path(&g.receiver, base) && g.args.len() == 1 && path(&g.args[0], key))))
}
fn from_usize(e: &Expr, inner: impl Fn(&Expr) -> bool) -> bool {
    matches!(e, Expr::Call(c) if c.attrs.is_empty() && qualified(&c.func, &["usize", "from"])
        && c.args.len() == 1 && inner(&c.args[0]))
}
fn frame_access(e: &Expr, frame: &str, argument: Option<&dyn Fn(&Expr) -> bool>) -> bool {
    matches!(e, Expr::Unary(d) if d.attrs.is_empty() && matches!(d.op, UnOp::Deref(_))
    && matches!(d.expr.as_ref(), Expr::Try(t) if t.attrs.is_empty()
        && matches!(t.expr.as_ref(), Expr::MethodCall(m) if m.attrs.is_empty() && m.turbofish.is_none()
            && path(&m.receiver, frame) && match argument {
                None => m.method == "first" && m.args.is_empty(),
                Some(arg) => m.method == "get" && m.args.len() == 1 && arg(&m.args[0]),
            })))
}
fn function<'a>(file: &'a syn::File) -> Result<&'a ItemFn, String> {
    let mut found = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == "first_hit" => Some(f),
        _ => None,
    });
    let f = found.next().ok_or("shortcut missing")?;
    if found.next().is_some()
        || f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || f.sig.constness.is_some()
        || f.sig.asyncness.is_some()
        || !matches!(f.sig.safety, syn::Safety::Default)
        || f.sig.abi.is_some()
        || f.sig.variadic.is_some()
        || !f.sig.generics.params.is_empty()
        || f.sig.generics.where_clause.is_some()
        || f.sig.inputs.len() != 2
    {
        return Err("unsupported shortcut signature".into());
    }
    Ok(f)
}
fn truth_values(file: &syn::File) -> Result<[u16; 4], String> {
    let values: Vec<_> = file
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Const(c) if c.ident == "CHANNEL_TRUTH" => Some(c),
            _ => None,
        })
        .collect();
    let [c] = values.as_slice() else {
        return Err("ambiguous channel truth".into());
    };
    if !c.attrs.is_empty()
        || !matches!(c.ty.as_ref(), syn::Type::Array(t)
        if matches!(t.elem.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("u16")) && number(&t.len, 4))
    {
        return Err("unsupported truth type".into());
    }
    let Expr::Array(a) = c.expr.as_ref() else {
        return Err("truth array required".into());
    };
    if !a.attrs.is_empty() || a.elems.len() != 4 {
        return Err("unsupported truth array".into());
    }
    let mut out = [0; 4];
    for (slot, value) in out.iter_mut().zip(&a.elems) {
        let Expr::Lit(l) = value else {
            return Err("truth literal required".into());
        };
        let syn::Lit::Int(n) = &l.lit else {
            return Err("truth integer required".into());
        };
        if !l.attrs.is_empty() || !n.suffix().is_empty() {
            return Err("unsupported truth integer".into());
        }
        *slot = n.base10_parse::<u16>().map_err(|e| e.to_string())?;
    }
    Ok(out)
}
fn guard(stmt: &Stmt, demand: &str) -> bool {
    let Stmt::Expr(Expr::If(branch), _) = stmt else {
        return false;
    };
    if !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || !matches!(branch.then_branch.stmts.as_slice(), [Stmt::Expr(Expr::Return(r), _)] if r.attrs.is_empty() && r.expr.as_ref().is_some_and(|e| path(e, "None")))
    {
        return false;
    }
    matches!(branch.cond.as_ref(), Expr::Binary(or) if or.attrs.is_empty() && matches!(or.op, BinOp::Or(_))
        && matches!(or.left.as_ref(), Expr::Binary(m) if m.attrs.is_empty() && matches!(m.op, BinOp::Ne(_)) && field(&m.left,demand,"modulus") && number(&m.right,8))
        && matches!(or.right.as_ref(), Expr::Binary(c) if c.attrs.is_empty() && matches!(c.op, BinOp::Ne(_)) && field(&c.left,demand,"covector")
            && matches!(c.right.as_ref(), Expr::Array(a) if a.attrs.is_empty() && a.elems.len()==4
                && number(&a.elems[0],1) && matches!(&a.elems[1], Expr::Unary(n) if n.attrs.is_empty() && matches!(n.op,UnOp::Neg(_)) && number(&n.expr,1))
                && number(&a.elems[2],0) && number(&a.elems[3],0))))
}
fn chart_lookup(e: &Expr, encoded: &str, demand: &str, i: u64) -> bool {
    matches!(e, Expr::MethodCall(m) if m.attrs.is_empty() && m.method == "map_or" && m.turbofish.is_none() && m.args.len() == 2
        && indexed(&m.receiver, encoded, i)
        && matches!(&m.args[0], Expr::Index(x) if x.attrs.is_empty() && field(&x.expr,demand,"frames") && number(&x.index,i))
        && matches!(&m.args[1], Expr::Closure(c) if c.attrs.is_empty() && c.inputs.len()==1 && c.asyncness.is_none()
            && c.constness.is_none() && c.capture.is_none() && c.lifetimes.is_none() && matches!(c.output,syn::ReturnType::Default)
            && matches!(&c.inputs[0], Pat::Tuple(t) if t.attrs.is_empty() && t.elems.len()==2 && matches!(&t.elems[0], Pat::Wild(w) if w.attrs.is_empty())
                && ident(&t.elems[1]).is_ok_and(|chart| path(&c.body,&chart)))))
}
/// Imports exact truth words, composed lane routing, and both no-hit masks.
/// The computed source receipt and dispatcher are deliberately not included.
pub fn render(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let truth = truth_values(&file)?;
    let f = function(&file)?;
    let FnArg::Typed(words_arg) = &f.sig.inputs[0] else {
        return Err("source words required".into());
    };
    if !words_arg.attrs.is_empty()
        || !matches!(words_arg.ty.as_ref(), syn::Type::Array(a)
        if matches!(a.elem.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("u64")) && number(&a.len,16))
    {
        return Err("unsupported source words".into());
    }
    let words = ident(&words_arg.pat)?;
    let FnArg::Typed(demand_arg) = &f.sig.inputs[1] else {
        return Err("demand argument required".into());
    };
    if !demand_arg.attrs.is_empty()
        || !matches!(demand_arg.ty.as_ref(), syn::Type::Path(p)
        if p.qself.is_none() && p.path.leading_colon.is_none() && p.path.segments.len()==2
        && p.path.segments[0].ident == "through_glider" && p.path.segments[1].ident == "Demand")
    {
        return Err("unsupported demand type".into());
    }
    let demand = ident(&demand_arg.pat)?;
    let statements = &f.block.stmts;
    if statements.len() < 15 || !guard(&statements[0], &demand) {
        return Err("unsupported shortcut guard".into());
    }
    let (source_mask, authenticate) = local(&statements[1])?;
    if !matches!(authenticate, Expr::Try(t) if t.attrs.is_empty() && matches!(t.expr.as_ref(), Expr::Call(c)
        if c.attrs.is_empty() && qualified(&c.func, &["through_glider","authenticate_demand"])
        && c.args.len()==2 && path(&c.args[0],&words) && path(&c.args[1],&demand)))
    {
        return Err("source authentication required".into());
    }
    let (encoded, encoded_expr) = local(&statements[2])?;
    if !matches!(encoded_expr, Expr::MethodCall(m) if m.attrs.is_empty() && m.method=="map" && m.turbofish.is_none()
        && field(&m.receiver,&demand,"frames") && m.args.len()==1 && qualified(&m.args[0], &["port_transport","encoded_chart"]))
    {
        return Err("encoded frame decoding required".into());
    }
    let (first, f_expr) = local(&statements[3])?;
    let (second, s_expr) = local(&statements[4])?;
    if !chart_lookup(f_expr, &encoded, &demand, 0) || !chart_lookup(s_expr, &encoded, &demand, 1) {
        return Err("unsupported frame projection".into());
    }
    let mut positions = Vec::new();
    for stmt in &statements[5..9] {
        positions.push(local(stmt)?);
    }
    let at_one = |e: &Expr| number(e, 1);
    let from_second_first = |e: &Expr| from_usize(e, |a| frame_access(a, &second, None));
    let from_second_one = |e: &Expr| from_usize(e, |a| frame_access(a, &second, Some(&at_one)));
    if !from_usize(positions[0].1, |a| frame_access(a, &first, None))
        || !from_usize(positions[1].1, |a| frame_access(a, &first, Some(&at_one)))
        || !from_usize(positions[2].1, |a| {
            frame_access(a, &first, Some(&from_second_first))
        })
        || !from_usize(positions[3].1, |a| {
            frame_access(a, &first, Some(&from_second_one))
        })
    {
        return Err("unsupported composed channel routing".into());
    }
    let mut lanes = Vec::new();
    for (idx, stmt) in statements[9..13].iter().enumerate() {
        let (binding, value) = local(stmt)?;
        if !through_get(value, "CHANNEL_TRUTH", &positions[idx].0) {
            return Err("unsupported channel truth lookup".into());
        }
        lanes.push(binding);
    }
    let (first_mask, first_expr) = local(&statements[13])?;
    let Expr::Match(choose) = first_expr else {
        return Err("prior match required".into());
    };
    if !choose.attrs.is_empty() || !field(&choose.expr, &demand, "prior") || choose.arms.len() != 3
    {
        return Err("unsupported prior match".into());
    }
    let arms: Vec<_> = choose.arms.iter().collect();
    if arms
        .iter()
        .any(|a| !a.attrs.is_empty() || matches!(a.pat, Pat::Guard(_)))
        || !matches!(&arms[0].pat, Pat::Lit(l) if number(&Expr::Lit(l.clone()),1))
        || !matches!(&arms[1].pat, Pat::Lit(l) if number(&Expr::Lit(l.clone()),7))
        || !matches!(&arms[2].pat, Pat::Wild(w) if w.attrs.is_empty())
        || !and(
            &arms[0].body,
            |e| negated(e, &lanes[0]),
            |e| path(e, &lanes[1]),
        )
        || !and(
            &arms[1].body,
            |e| path(e, &lanes[0]),
            |e| negated(e, &lanes[1]),
        )
        || !number(&arms[2].body, 0)
    {
        return Err("unsupported first no-hit formula".into());
    }
    let (_, second_expr) = local(&statements[14])?;
    if !and(
        second_expr,
        |e| path(e, &first_mask),
        |e| {
            matches!(e, Expr::Unary(n) if n.attrs.is_empty() && matches!(n.op,UnOp::Not(_))
        && matches!(n.expr.as_ref(), Expr::Paren(p) if p.attrs.is_empty() && matches!(p.expr.as_ref(), Expr::Binary(x) if x.attrs.is_empty()
            && matches!(x.op,BinOp::BitXor(_)) && path(&x.left,&lanes[2]) && path(&x.right,&lanes[3]))))
        },
    ) {
        return Err("unsupported second no-hit formula".into());
    }
    let mut bindings = vec![
        words,
        demand,
        source_mask,
        encoded,
        first,
        second,
        first_mask,
    ];
    bindings.extend(positions.into_iter().map(|x| x.0));
    bindings.extend(lanes);
    bindings.sort();
    if bindings.windows(2).any(|p| p[0] == p[1])
        || bindings
            .iter()
            .any(|s| ["CHANNEL_TRUTH", "usize", "None"].contains(&s.as_str()))
    {
        return Err("shadowed shortcut binding".into());
    }
    Ok(format!(
        r#"
definition rust_shortcut_truth :: "16 word list" where
  "rust_shortcut_truth = [{},{},{},{}]"

definition rust_shortcut_masks :: "nat \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> 16 word \<times> 16 word" where
  "rust_shortcut_masks prior p n p2 n2 =
    (let first_mask = (if prior = 1 then NOT p AND n else if prior = 7 then p AND NOT n else 0)
     in (first_mask, first_mask AND NOT (p2 XOR n2)))"
"#,
        truth[0], truth[1], truth[2], truth[3]
    ))
}
