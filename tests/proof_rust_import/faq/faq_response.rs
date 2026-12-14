//! Lower source publication of marked coefficients and ordered traces.
use syn::{Expr, Item, Member, Pat, Stmt};

fn path(e: &Expr, s: &str) -> bool {
    match s {
        "usize :: from" => super::syntax_path::expression_path(e, &["usize", "from"]),
        "std :: array :: from_fn" => {
            super::syntax_path::expression_path(e, &["std", "array", "from_fn"])
        }
        "super :: deep_constraint :: monge_four_tick :: completion_cost" => {
            super::syntax_path::expression_path(
                e,
                &[
                    "super",
                    "deep_constraint",
                    "monge_four_tick",
                    "completion_cost",
                ],
            )
        }
        _ => super::syntax_path::expression_path(e, &[s]),
    }
}
fn num(e: &Expr, n: u64) -> bool {
    matches!(e,Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Int(i) if i.suffix().is_empty() && i.base10_parse::<u64>().ok()==Some(n)))
}
fn call<'a>(
    e: &'a Expr,
    f: &str,
    len: usize,
) -> Result<&'a syn::punctuated::Punctuated<Expr, syn::token::Comma>, String> {
    let Expr::Call(c) = e else {
        return Err("FAQ response call".into());
    };
    if !c.attrs.is_empty() || !path(&c.func, f) || c.args.len() != len {
        return Err("FAQ response call target".into());
    }
    Ok(&c.args)
}
fn local<'a>(s: &'a Stmt, n: &str, mutable: bool) -> Result<&'a Expr, String> {
    let Stmt::Local(l) = s else {
        return Err("FAQ response local".into());
    };
    if !l.attrs.is_empty()
        || !matches!(&l.pat,Pat::Ident(i) if i.attrs.is_empty() && i.ident==n && i.mutability.is_some()==mutable && i.by_ref.is_none() && i.subpat.is_none())
    {
        return Err("FAQ response binding".into());
    }
    let init = l
        .init
        .as_ref()
        .filter(|i| i.diverge.is_none())
        .ok_or("FAQ response init")?;
    Ok(&init.expr)
}
fn index<'a>(e: &'a Expr, base: &str) -> Result<&'a Expr, String> {
    let Expr::Index(i) = e else {
        return Err("FAQ response index".into());
    };
    if !i.attrs.is_empty() || !path(&i.expr, base) {
        return Err("FAQ response index base".into());
    }
    Ok(&i.index)
}
fn lane_index(e: &Expr) -> bool {
    call(e, "usize :: from", 1).is_ok_and(|a| path(&a[0], "assignment"))
}
fn pair_index(e: &Expr) -> Result<usize, String> {
    let i = index(e, "pair")?;
    if num(i, 0) {
        Ok(0)
    } else if num(i, 1) {
        Ok(1)
    } else {
        Err("FAQ pair index".into())
    }
}
fn array_pair(e: &Expr) -> Result<[usize; 2], String> {
    let Expr::Array(a) = e else {
        return Err("FAQ trace pair".into());
    };
    if !a.attrs.is_empty() || a.elems.len() != 2 {
        return Err("FAQ trace arity".into());
    }
    Ok([pair_index(&a.elems[0])?, pair_index(&a.elems[1])?])
}
fn response_target<'a>(s: &'a Stmt, expected: &str) -> Result<&'a Expr, String> {
    let Stmt::Expr(Expr::Assign(a), Some(_)) = s else {
        return Err("FAQ publication assignment".into());
    };
    let Expr::Index(i) = a.left.as_ref() else {
        return Err("FAQ publication index".into());
    };
    let Expr::Field(field) = i.expr.as_ref() else {
        return Err("FAQ publication field".into());
    };
    if !a.attrs.is_empty()
        || !i.attrs.is_empty()
        || !field.attrs.is_empty()
        || !path(&field.base, "out")
        || !matches!(&field.member,Member::Named(n) if n==expected)
        || !lane_index(&i.index)
    {
        return Err("FAQ publication target".into());
    }
    Ok(&a.right)
}
fn repeat(e: &Expr, value: u64, count: u64) -> bool {
    matches!(e,Expr::Repeat(r) if r.attrs.is_empty() && num(&r.expr,value) && num(&r.len,count))
}

/// Extract the caller's two coefficient selectors, trace order and default
/// output values; the context filter is checked by the separate mask importer.
pub fn translate(source: &str) -> Result<String, String> {
    super::faq_masks::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let f = file
        .items
        .iter()
        .find_map(|i| match i {
            Item::Fn(f) if f.sig.ident == "solve" => Some(f),
            _ => None,
        })
        .ok_or("FAQ solve")?;
    let expected_signature: syn::Signature = syn::parse_quote!(fn solve<F: FnMut(u8, u8) -> bool>(demand: Demand, budget: usize, read: F) -> Option<Response>);
    let mut signature = f.sig.clone();
    if signature.inputs.trailing_punct() {
        signature.inputs.pop_punct();
    }
    if signature != expected_signature {
        return Err("FAQ solve signature".into());
    }
    let [
        Stmt::Expr(Expr::If(guard), None),
        _,
        Stmt::Local(observed),
        _,
        _,
        Stmt::Expr(result, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("FAQ solve outer control flow".into());
    };
    if !guard.attrs.is_empty()
        || guard.else_branch.is_some()
        || !matches!(guard.cond.as_ref(),Expr::Unary(n) if n.attrs.is_empty() && matches!(n.op,syn::UnOp::Not(_)) && call(&n.expr,"valid_chart",1).is_ok_and(|a|path(&a[0],"demand")))
        || !matches!(guard.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Return(r),Some(_))] if r.attrs.is_empty() && r.expr.as_ref().is_some_and(|e|path(e,"None")))
    {
        return Err("FAQ source guard".into());
    }
    if !matches!(observed.init.as_ref(),Some(init) if init.diverge.is_none() && matches!(init.expr.as_ref(),Expr::Try(t) if t.attrs.is_empty() && call(&t.expr,"observe",5).is_ok_and(|a| path(&a[0],"demand") && path(&a[1],"budget") && path(&a[2],"port_masks") && path(&a[3],"None") && path(&a[4],"read"))))
    {
        return Err("FAQ observation call".into());
    }
    let Pat::Struct(pattern) = &observed.pat else {
        return Err("FAQ observation destructuring".into());
    };
    if !observed.attrs.is_empty()
        || !pattern.attrs.is_empty()
        || !pattern.path.is_ident("Observations")
        || pattern.rest.is_some()
        || pattern.fields.len() != 4
    {
        return Err("FAQ observation fields".into());
    }
    for (field, binding) in [
        ("values", "observations"),
        ("source_reads", "source_reads"),
        ("factors", "factors"),
        ("work_bound", "work"),
    ] {
        if !pattern.fields.iter().any(|p| p.attrs.is_empty() && matches!(&p.member,Member::Named(n) if n==field) && matches!(p.pat.as_ref(),Pat::Ident(i) if i.attrs.is_empty() && i.ident==binding && i.mutability.is_none() && i.by_ref.is_none() && i.subpat.is_none())) {
            return Err("FAQ observation binding".into());
        }
    }
    if !call(result, "Some", 1).is_ok_and(|a| path(&a[0], "out")) {
        return Err("FAQ result return".into());
    }
    let outputs: Vec<_> = f
        .block
        .stmts
        .iter()
        .filter(|s| matches!(s, Stmt::Local(l) if matches!(&l.pat,Pat::Ident(i) if i.ident=="out")))
        .collect();
    let [out] = outputs.as_slice() else {
        return Err("FAQ output local ambiguity".into());
    };
    let Expr::Struct(initial) = local(out, "out", true)? else {
        return Err("FAQ response initializer".into());
    };
    if !initial.attrs.is_empty()
        || initial.qself.is_some()
        || !initial.path.is_ident("Response")
        || initial.rest.is_some()
    {
        return Err("FAQ response initializer type".into());
    }
    let field = |name: &str| -> Result<&Expr, String> {
        let found: Vec<_> = initial
            .fields
            .iter()
            .filter(|f| matches!(&f.member,Member::Named(n) if n==name))
            .collect();
        match found.as_slice() {
            [f] if f.attrs.is_empty() => Ok(&f.expr),
            _ => Err("FAQ response field".into()),
        }
    };
    if initial.fields.len() != 7
        || !repeat(field("forward")?, 255, 64)
        || !repeat(field("reverse")?, 255, 64)
        || !matches!(field("coefficients")?,Expr::Repeat(r) if r.attrs.is_empty() && repeat(&r.expr,0,2) && num(&r.len,64))
        || !path(field("source_reads")?, "source_reads")
        || !path(field("factors")?, "factors")
        || !path(field("work_bound")?, "work")
        || !matches!(field("cache_hit")?,Expr::Lit(l) if matches!(&l.lit,syn::Lit::Bool(b) if !b.value))
    {
        return Err("FAQ response defaults".into());
    }
    let loops:Vec<_>=f.block.stmts.iter().filter_map(|s|match s {Stmt::Expr(Expr::ForLoop(l),None) if matches!(l.pat.as_ref(),Pat::Ident(i) if i.ident=="assignment")=>Some(l),_=>None}).collect();
    let [loop_] = loops.as_slice() else {
        return Err("FAQ response loop ambiguity".into());
    };
    let [_, pair, coeff, forward, reverse] = loop_.body.stmts.as_slice() else {
        return Err("FAQ response loop shape".into());
    };
    let pair_init = local(pair, "pair", false)?;
    let args = call(pair_init, "std :: array :: from_fn", 1)?;
    let Expr::Closure(c) = &args[0] else {
        return Err("FAQ response pair closure".into());
    };
    if !c.attrs.is_empty()
        || c.inputs.len() != 1
        || c.lifetimes.is_some()
        || c.constness.is_some()
        || c.asyncness.is_some()
        || c.capture.is_some()
        || !matches!(c.output, syn::ReturnType::Default)
        || !matches!(&c.inputs[0],Pat::Ident(i) if i.attrs.is_empty() && i.ident=="time" && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
    {
        return Err("FAQ response pair argument".into());
    }
    let Expr::Block(b) = c.body.as_ref() else {
        return Err("FAQ response pair body".into());
    };
    if !b.attrs.is_empty() || b.label.is_some() {
        return Err("FAQ response pair block".into());
    }
    let [Stmt::Expr(value, None)] = b.block.stmts.as_slice() else {
        return Err("FAQ response pair body shape".into());
    };
    let marked = call(value, "marked_coefficient", 1)?;
    let cost = call(
        &marked[0],
        "super :: deep_constraint :: monge_four_tick :: completion_cost",
        3,
    )?;
    if !name_index(&cost[0], "observations", "time")
        || !matches!(&cost[1],Expr::Field(f) if f.attrs.is_empty() && path(&f.base,"demand") && matches!(&f.member,Member::Named(n) if n=="weights"))
        || !lane_index(&cost[2])
    {
        return Err("FAQ response weighted observation".into());
    }
    if !path(response_target(coeff, "coefficients")?, "pair") {
        return Err("FAQ response coefficients".into());
    }
    let fwd = call(response_target(forward, "forward")?, "trace", 1)?;
    if !path(&fwd[0], "pair") {
        return Err("FAQ forward pair".into());
    }
    let rev = call(response_target(reverse, "reverse")?, "trace", 1)?;
    let order = array_pair(&rev[0])?;
    let pairname = |i| if i == 0 { "c0" } else { "c1" };
    Ok(format!(
        r#"definition rust_faq_response_lane :: "nat \<Rightarrow> 8 word \<Rightarrow> 8 word \<Rightarrow> (nat \<times> nat \<times> (8 word \<times> 8 word))" where
  "rust_faq_response_lane a c0 c1 = (if a < 64 \<and> rust_faq_admissible_lanes ! a then
     (rust_faq_trace c0 c1, rust_faq_trace {} {}, (c0,c1)) else (255,255,(0,0)))"

definition rust_faq_response_write :: "(nat \<Rightarrow> 8 word) \<Rightarrow> (nat \<Rightarrow> 8 word) \<Rightarrow> (nat \<times> nat \<times> (8 word \<times> 8 word)) list \<Rightarrow> nat \<Rightarrow> (nat \<times> nat \<times> (8 word \<times> 8 word)) list" where
  "rust_faq_response_write c0 c1 out a =
    (if rust_faq_admissible_lanes ! a then out[a := rust_faq_response_lane a (c0 a) (c1 a)] else out)"

definition rust_faq_response_arrays :: "(nat \<Rightarrow> 8 word) \<Rightarrow> (nat \<Rightarrow> 8 word) \<Rightarrow> (nat \<times> nat \<times> (8 word \<times> 8 word)) list" where
  "rust_faq_response_arrays c0 c1 = foldl (rust_faq_response_write c0 c1)
    (replicate 64 (255,255,(0,0))) [0..<64]"
"#,
        pairname(order[0]),
        pairname(order[1])
    ))
}
fn name_index(e: &Expr, base: &str, at: &str) -> bool {
    index(e, base).is_ok_and(|i| path(i, at))
}
