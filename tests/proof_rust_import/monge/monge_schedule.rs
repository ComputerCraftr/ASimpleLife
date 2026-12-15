//! Lower only the outer call schedule of `row_minima`; the scanner is abstract.
use std::collections::BTreeMap;
use syn::{Expr, FnArg, Item, Pat, Stmt};

fn number_or_binding(e: &Expr, env: &BTreeMap<String, String>) -> Result<String, String> {
    match e {
        Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
            syn::Lit::Int(n) if n.suffix().is_empty() => Ok(n
                .base10_parse::<u8>()
                .map_err(|e| e.to_string())?
                .to_string()),
            _ => Err("unsupported schedule literal".into()),
        },
        Expr::Path(p)
            if p.attrs.is_empty()
                && p.qself.is_none()
                && p.path.leading_colon.is_none()
                && p.path.segments.len() == 1 =>
        {
            env.get(&p.path.segments[0].ident.to_string())
                .cloned()
                .ok_or_else(|| "unknown schedule binding".into())
        }
        _ => Err("unsupported schedule argument".into()),
    }
}

/// Returns a definition parameterized by the actual closure's result.
/// This says nothing about the closure body, effects or Monge certification.
pub fn schedule_definition(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured source".into());
    }
    let found: Vec<_> = file
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) if f.sig.ident == "row_minima" => Some(f),
            _ => None,
        })
        .collect();
    let [f] = found.as_slice() else {
        return Err("ambiguous row_minima".into());
    };
    if f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || f.sig.inputs.len() != 3
        || f.sig.asyncness.is_some()
        || f.sig.constness.is_some()
        || !matches!(f.sig.safety, syn::Safety::Default)
        || f.sig.abi.is_some()
        || f.sig.variadic.is_some()
    {
        return Err("unsupported row_minima signature".into());
    }
    if !f.sig.inputs.iter().all(|a| matches!(a, FnArg::Typed(_))) {
        return Err("receiver".into());
    }
    let [Stmt::Local(first), rest @ ..] = f.block.stmts.as_slice() else {
        return Err("missing closure".into());
    };
    let Pat::Ident(closure) = &first.pat else {
        return Err("closure binding".into());
    };
    let Some(init) = &first.init else {
        return Err("closure initializer".into());
    };
    if !first.attrs.is_empty()
        || !closure.attrs.is_empty()
        || closure.by_ref.is_some()
        || closure.mutability.is_none()
        || closure.subpat.is_some()
        || init.diverge.is_some()
        || !matches!(init.expr.as_ref(), Expr::Closure(c) if c.attrs.is_empty() && c.inputs.len() == 3)
    {
        return Err("unsupported scanner closure".into());
    }
    let [Stmt::Expr(Expr::If(branch), None), rest @ ..] = rest else {
        return Err("missing fallback".into());
    };
    let Some(FnArg::Typed(mode)) = f.sig.inputs.last() else {
        return Err("missing mode".into());
    };
    let Expr::Unary(test) = branch.cond.as_ref() else {
        return Err("missing negation".into());
    };
    let [Stmt::Expr(Expr::Return(ret), Some(_))] = branch.then_branch.stmts.as_slice() else {
        return Err("fallback return".into());
    };
    let Some(Expr::Array(array)) = ret.expr.as_deref() else {
        return Err("fallback rows".into());
    };
    if !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || !test.attrs.is_empty()
        || !matches!(test.op, syn::UnOp::Not(_))
        || !mode.attrs.is_empty()
        || ident_expr(&test.expr) != Some(parameter(&mode.pat)?)
        || !ret.attrs.is_empty()
        || !array.attrs.is_empty()
        || array.elems.len() != 4
    {
        return Err("changed fallback guard".into());
    }
    let mut full = Vec::new();
    for elem in &array.elems {
        let Expr::Call(call) = elem else {
            return Err("invalid full scan".into());
        };
        if !call.attrs.is_empty()
            || call.args.len() != 3
            || ident_expr(&call.func) != Some(closure.ident.to_string())
        {
            return Err("changed fallback scanner".into());
        }
        let args = call
            .args
            .iter()
            .map(|e| number_or_binding(e, &BTreeMap::new()))
            .collect::<Result<Vec<_>, _>>()?;
        full.push(format!("scan {}", args.join(" ")));
    }
    let (last, calls) = rest.split_last().ok_or("missing result")?;
    let mut env = BTreeMap::new();
    let mut bindings = Vec::new();
    for stmt in calls {
        let Stmt::Local(local) = stmt else {
            return Err("unsupported schedule statement".into());
        };
        let Pat::Ident(p) = &local.pat else {
            return Err("schedule pattern".into());
        };
        if !local.attrs.is_empty()
            || !p.attrs.is_empty()
            || p.mutability.is_some()
            || p.by_ref.is_some()
            || p.subpat.is_some()
        {
            return Err("schedule binding".into());
        }
        let init = local.init.as_ref().ok_or("schedule initializer")?;
        let Expr::Call(call) = init.expr.as_ref() else {
            return Err("schedule call".into());
        };
        if init.diverge.is_some()
            || !call.attrs.is_empty()
            || call.args.len() != 3
            || !matches!(call.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.path.is_ident(&closure.ident))
        {
            return Err("unsupported schedule call".into());
        }
        let args = call
            .args
            .iter()
            .map(|e| number_or_binding(e, &env))
            .collect::<Result<Vec<_>, _>>()?;
        let var = format!("v{}", bindings.len());
        if env.insert(p.ident.to_string(), var.clone()).is_some() {
            return Err("shadowed schedule binding".into());
        }
        bindings.push(format!("{var} = scan {} {} {}", args[0], args[1], args[2]));
    }
    let Stmt::Expr(Expr::Array(array), None) = last else {
        return Err("schedule result".into());
    };
    if !array.attrs.is_empty() || array.elems.len() != 4 || bindings.len() != 4 {
        return Err("schedule size".into());
    }
    let result = array
        .elems
        .iter()
        .map(|e| number_or_binding(e, &env))
        .collect::<Result<Vec<_>, _>>()?
        .join(", ");
    Ok(format!(
        "definition rust_monge_schedule :: \"(nat \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> nat) \\<Rightarrow> nat list\" where\n  \"rust_monge_schedule scan = (let {} in [{}])\"\n",
        bindings.join("; "),
        result
    ) + &format!(
        r#"
definition rust_monge_full :: "(nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> nat list" where
  "rust_monge_full scan = [{}]"
"#,
        full.join(", ")
    ))
}

// This recognises the supported mutation/iteration construct structurally. Every
// operation that contributes to the generated fold is checked; other bodies
// fail closed instead of receiving a handwritten replacement semantics.
pub(super) fn ident_expr(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Path(p)
            if p.attrs.is_empty()
                && p.qself.is_none()
                && p.path.leading_colon.is_none()
                && p.path.segments.len() == 1 =>
        {
            Some(p.path.segments[0].ident.to_string())
        }
        _ => None,
    }
}
pub(super) fn binding(local: &syn::Local, mutable: bool) -> Result<(String, &Expr), String> {
    let Pat::Ident(p) = &local.pat else {
        return Err("scanner binding pattern".into());
    };
    let init = local.init.as_ref().ok_or("scanner binding initializer")?;
    if !local.attrs.is_empty()
        || !p.attrs.is_empty()
        || p.by_ref.is_some()
        || p.subpat.is_some()
        || p.mutability.is_some() != mutable
        || init.diverge.is_some()
    {
        return Err("scanner binding modifiers".into());
    }
    Ok((p.ident.to_string(), &init.expr))
}
pub(super) fn parameter(p: &Pat) -> Result<String, String> {
    let p = match p {
        Pat::Ident(p) => p,
        Pat::Type(t) if t.attrs.is_empty() => match t.pat.as_ref() {
            Pat::Ident(p) => p,
            _ => return Err("scanner parameter".into()),
        },
        _ => return Err("scanner parameter".into()),
    };
    if !p.attrs.is_empty() || p.by_ref.is_some() || p.mutability.is_some() || p.subpat.is_some() {
        return Err("scanner parameter modifiers".into());
    }
    Ok(p.ident.to_string())
}
fn call_cost(expr: &Expr, cost: &str, row: &str, col: &str, converted: bool) -> bool {
    let Expr::Call(call) = expr else { return false };
    if !call.attrs.is_empty()
        || ident_expr(&call.func).as_deref() != Some(cost)
        || call.args.len() != 2
        || ident_expr(&call.args[0]).as_deref() != Some(row)
    {
        return false;
    }
    if !converted {
        return ident_expr(&call.args[1]).as_deref() == Some(col);
    }
    let Expr::Call(cast) = &call.args[1] else {
        return false;
    };
    matches!(cast.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.path.segments.len() == 2 && p.path.segments[0].ident == "usize" && p.path.segments[1].ident == "from")
        && cast.attrs.is_empty()
        && cast.args.len() == 1
        && ident_expr(&cast.args[0]).as_deref() == Some(col)
}
fn probe(stmt: &Stmt, name: &str) -> bool {
    let Stmt::Expr(Expr::Binary(op), Some(_)) = stmt else {
        return false;
    };
    matches!(op.op, syn::BinOp::AddAssign(_))
        && op.attrs.is_empty()
        && matches!(op.left.as_ref(), Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, syn::UnOp::Deref(_)) && ident_expr(&u.expr).as_deref() == Some(name))
        && matches!(op.right.as_ref(), Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit, syn::Lit::Int(n) if n.base10_parse::<u8>().ok() == Some(1) && n.suffix().is_empty()))
}
fn assignment(stmt: &Stmt, lhs: &str, rhs: &str) -> bool {
    matches!(stmt, Stmt::Expr(Expr::Assign(a), Some(_)) if a.attrs.is_empty() && ident_expr(&a.left).as_deref() == Some(lhs) && ident_expr(&a.right).as_deref() == Some(rhs))
}

/// Lower the scanner to a typed HOL fold. The cost function is assumed pure;
/// the enclosing source's caller contract and cost safety remain separate.
pub fn scanner_definition(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let found: Vec<_> = file
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) if f.sig.ident == "row_minima" => Some(f),
            _ => None,
        })
        .collect();
    let [f] = found.as_slice() else {
        return Err("ambiguous scanner owner".into());
    };
    if file.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || f.sig.inputs.len() != 3
    {
        return Err("configured scanner owner".into());
    }
    let mut args = f.sig.inputs.iter();
    let FnArg::Typed(cost) = args.next().ok_or("cost arg")? else {
        return Err("cost receiver".into());
    };
    let FnArg::Typed(probes) = args.next().ok_or("probe arg")? else {
        return Err("probe receiver".into());
    };
    let cost = parameter(&cost.pat)?;
    let probes = parameter(&probes.pat)?;
    let Some(Stmt::Local(local)) = f.block.stmts.first() else {
        return Err("scanner local".into());
    };
    let (_, init) = binding(local, true)?;
    let Expr::Closure(closure) = init else {
        return Err("scanner closure".into());
    };
    if !closure.attrs.is_empty()
        || closure.inputs.len() != 3
        || closure.asyncness.is_some()
        || closure.capture.is_some()
    {
        return Err("scanner closure modifiers".into());
    }
    let row = parameter(&closure.inputs[0])?;
    let first = parameter(&closure.inputs[1])?;
    let last = parameter(&closure.inputs[2])?;
    let Expr::Block(block) = closure.body.as_ref() else {
        return Err("scanner body".into());
    };
    let [
        Stmt::Local(best),
        Stmt::Local(best_cost),
        first_probe,
        Stmt::Expr(Expr::ForLoop(loop_), _),
        Stmt::Expr(ret, None),
    ] = block.block.stmts.as_slice()
    else {
        return Err("scanner statements".into());
    };
    let (best, best_init) = binding(best, true)?;
    let (best_cost, cost_init) = binding(best_cost, true)?;
    if ident_expr(best_init).as_deref() != Some(&first)
        || !call_cost(cost_init, &cost, &row, &first, true)
        || !probe(first_probe, &probes)
        || ident_expr(ret).as_deref() != Some(&best)
    {
        return Err("scanner initialization or return".into());
    }
    let col = parameter(&loop_.pat)?;
    let Expr::Range(range) = loop_.expr.as_ref() else {
        return Err("scanner range".into());
    };
    let Some(start) = &range.start else {
        return Err("scanner range start".into());
    };
    let Some(end) = &range.end else {
        return Err("scanner range end".into());
    };
    let Expr::Binary(add) = start.as_ref() else {
        return Err("scanner range increment".into());
    };
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !range.attrs.is_empty()
        || !matches!(range.limits, syn::RangeLimits::Closed(_))
        || !add.attrs.is_empty()
        || !matches!(add.op, syn::BinOp::Add(_))
        || ident_expr(&add.left).as_deref() != Some(&first)
        || !matches!(add.right.as_ref(), Expr::Lit(l) if matches!(&l.lit, syn::Lit::Int(n) if n.base10_parse::<u8>().ok() == Some(1) && n.suffix().is_empty()))
        || ident_expr(end).as_deref() != Some(&last)
    {
        return Err("unsupported scanner range".into());
    }
    let [
        Stmt::Local(candidate),
        next_probe,
        Stmt::Expr(Expr::If(condition), _),
    ] = loop_.body.stmts.as_slice()
    else {
        return Err("scanner loop body".into());
    };
    let (candidate, candidate_init) = binding(candidate, false)?;
    let Expr::Binary(compare) = condition.cond.as_ref() else {
        return Err("scanner comparison".into());
    };
    if !call_cost(candidate_init, &cost, &row, &col, true)
        || !probe(next_probe, &probes)
        || !condition.attrs.is_empty()
        || condition.else_branch.is_some()
        || !compare.attrs.is_empty()
        || !matches!(compare.op, syn::BinOp::Lt(_))
        || ident_expr(&compare.left).as_deref() != Some(&candidate)
        || ident_expr(&compare.right).as_deref() != Some(&best_cost)
        || condition.then_branch.stmts.len() != 2
        || !assignment(&condition.then_branch.stmts[0], &best, &col)
        || !assignment(&condition.then_branch.stmts[1], &best_cost, &candidate)
    {
        return Err("scanner update".into());
    }
    Ok("definition rust_monge_scan :: \"(nat \\<Rightarrow> nat \\<Rightarrow> nat) \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> (nat \\<times> nat)\" where\n  \"rust_monge_scan cost row low_col high_col = (let best = foldl (\\<lambda>best col. if cost row col < cost row best then col else best) low_col [Suc low_col..<Suc high_col] in (best, Suc (length [Suc low_col..<Suc high_col])))\"\n".into())
}
pub(super) fn is_number(expr: &Expr, expected: u8) -> bool {
    matches!(expr, Expr::Lit(lit) if lit.attrs.is_empty() &&
        matches!(&lit.lit, syn::Lit::Int(n)
            if n.suffix().is_empty() && n.base10_parse::<u8>().ok() == Some(expected)))
}

pub(super) fn range_loop(stmt: &Stmt, end: u8) -> Result<(String, &[Stmt]), String> {
    let Stmt::Expr(Expr::ForLoop(loop_), _) = stmt else {
        return Err("Monge certificate loop".into());
    };
    let Expr::Range(range) = loop_.expr.as_ref() else {
        return Err("Monge certificate range".into());
    };
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !range.attrs.is_empty()
        || !matches!(range.limits, syn::RangeLimits::HalfOpen(_))
        || !range
            .start
            .as_deref()
            .is_some_and(|expr| is_number(expr, 0))
        || !range
            .end
            .as_deref()
            .is_some_and(|expr| is_number(expr, end))
    {
        return Err("Monge certificate loop bounds".into());
    }
    Ok((parameter(&loop_.pat)?, &loop_.body.stmts))
}

fn corner_index(expr: &Expr, name: &str, next: bool) -> bool {
    if next {
        matches!(expr, Expr::Binary(add)
            if add.attrs.is_empty() && matches!(add.op, syn::BinOp::Add(_))
                && ident_expr(&add.left).as_deref() == Some(name) && is_number(&add.right, 1))
    } else {
        ident_expr(expr).as_deref() == Some(name)
    }
}

fn minor_sum(expr: &Expr, cost: &str, row: &str, col: &str, crossed: bool) -> bool {
    let Expr::Binary(sum) = expr else {
        return false;
    };
    let corner = |expr: &Expr, next_row, next_col| {
        matches!(expr, Expr::Call(call)
            if call.attrs.is_empty() && ident_expr(&call.func).as_deref() == Some(cost)
                && call.args.len() == 2 && corner_index(&call.args[0], row, next_row)
                && corner_index(&call.args[1], col, next_col))
    };
    sum.attrs.is_empty()
        && matches!(sum.op, syn::BinOp::Add(_))
        && corner(&sum.left, false, crossed)
        && corner(&sum.right, true, !crossed)
}

fn boolean(expr: &Expr, value: bool) -> bool {
    matches!(expr, Expr::Lit(lit) if lit.attrs.is_empty() &&
        matches!(&lit.lit, syn::Lit::Bool(b) if b.value == value))
}

/// Covers the pure certificate under the two-cost u16 addition bound.
pub fn certificate_definition(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "certify" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("missing Monge certificate")?;
    let mut signature = f.sig.clone();
    let Some(FnArg::Typed(argument)) = signature.inputs.first_mut() else {
        return Err("Monge certificate argument".into());
    };
    let cost = parameter(&argument.pat)?;
    *argument.pat = syn::parse_quote!(cost);
    let expected: syn::Signature =
        syn::parse_quote!(fn certify<F: Fn(usize, usize) -> u16>(cost: &F) -> bool);
    if functions.next().is_some()
        || file
            .attrs
            .iter()
            .chain(&f.attrs)
            .any(|a| !a.path().is_ident("doc"))
        || signature != expected
    {
        return Err("unsupported Monge certificate declaration".into());
    }
    let [outer, Stmt::Expr(success, None)] = f.block.stmts.as_slice() else {
        return Err("Monge certificate body".into());
    };
    let (row, [inner]) = range_loop(outer, 3)? else {
        return Err("Monge certificate outer body".into());
    };
    let (
        col,
        [
            Stmt::Local(diagonal),
            Stmt::Local(crossed),
            Stmt::Expr(Expr::If(reject), _),
        ],
    ) = range_loop(inner, 3)?
    else {
        return Err("Monge certificate inner body".into());
    };
    let (diagonal, first) = binding(diagonal, false)?;
    let (crossed, second) = binding(crossed, false)?;
    let names = [&cost, &row, &col, &diagonal, &crossed];
    let Expr::Binary(test) = reject.cond.as_ref() else {
        return Err("Monge certificate comparison".into());
    };
    let [Stmt::Expr(Expr::Return(ret), Some(_))] = reject.then_branch.stmts.as_slice() else {
        return Err("Monge certificate refusal".into());
    };
    if names
        .iter()
        .enumerate()
        .any(|(i, name)| names[..i].contains(name))
        || !minor_sum(first, &cost, &row, &col, false)
        || !minor_sum(second, &cost, &row, &col, true)
        || !reject.attrs.is_empty()
        || reject.else_branch.is_some()
        || !test.attrs.is_empty()
        || !matches!(test.op, syn::BinOp::Gt(_))
        || ident_expr(&test.left).as_deref() != Some(diagonal.as_str())
        || ident_expr(&test.right).as_deref() != Some(crossed.as_str())
        || !ret.attrs.is_empty()
        || !ret.expr.as_deref().is_some_and(|expr| boolean(expr, false))
        || !boolean(success, true)
    {
        return Err("unsupported Monge adjacent-minor test".into());
    }
    Ok(r#"definition rust_monge_certify :: "(nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> bool" where
  "rust_monge_certify cost = list_all (\<lambda>r. list_all (\<lambda>c.
     cost r c + cost (Suc r) (Suc c) \<le> cost r (Suc c) + cost (Suc r) c) [0..<3]) [0..<3]"
"#.into())
}

/// Bind the one-tick caller separately from the two-completion four-tick chart.
/// The only opaque input after source binding is the pair of receiver words.
pub fn packed_selection(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let find = |name: &str| {
        let mut items = file.items.iter().filter_map(|i| match i {
            Item::Fn(f) if f.sig.ident == name => Some(f),
            _ => None,
        });
        let f = items.next().ok_or("missing packed cost function")?;
        let configured: Vec<_> = f
            .attrs
            .iter()
            .filter(|a| !a.path().is_ident("doc"))
            .cloned()
            .collect();
        if items.next().is_some() || !super::monge::experimental_cfg(&configured) {
            return Err("configured or ambiguous packed cost function");
        }
        Ok(f)
    };
    let cost: syn::ItemFn = syn::parse_quote! {
        #[cfg(any(test, feature = "experimental-future"))]
        fn cost(factors: [u16; 2], weights: [u8; 2], row: usize, col: usize) -> u16 {
            let bit = row * 4 + col;
            ((factors[0] >> bit) & 1) * u16::from(weights[0])
                + ((factors[1] >> bit) & 1) * u16::from(weights[1])
        }
    };
    if find("cost")? != &cost {
        return Err("packed lane or receiver weights changed".into());
    }
    let solver = find("solve")?;
    let signature: syn::Signature = syn::parse_quote!(
        fn solve<F: FnMut(u8, u8) -> bool>(demand: Demand, read: F,) -> Option<Minimum>
    );
    let prefix: syn::Block = syn::parse_quote!({
        if demand.live_range != [0, 6] {
            return None;
        }
        let factors = source_factors(faq_ai::source_binding(demand, read)?);
        let evaluate = |row, col| cost(factors, demand.weights, row, col);
        let certified = certify(&evaluate);
        let mut probes = 0;
        let rows = row_minima(&evaluate, &mut probes, certified);
        let minimum = rows
            .into_iter()
            .enumerate()
            .map(|(row, col)| cost(factors, demand.weights, row, usize::from(col)))
            .min()?;
        let mut witnesses = 0;
    });
    let result: Expr = syn::parse_quote!(Some(Minimum {
        cost: minimum,
        witnesses,
        row_minima: rows,
        probes,
        certified,
    }));
    let stmts = &solver.block.stmts;
    if solver.sig != signature
        || stmts.len() != prefix.stmts.len() + 2
        || !stmts.starts_with(&prefix.stmts)
        || stmts.last() != Some(&Stmt::Expr(result, None))
    {
        return Err("one-tick chart admission, scan or return changed".into());
    }
    let (output, body) = range_loop(&stmts[prefix.stmts.len()], 4)?;
    let expected: syn::Block = syn::parse_quote!({
        let output_cost = u16::from(output & 2 != 0) * u16::from(demand.weights[0])
            + u16::from(output & 1 != 0) * u16::from(demand.weights[1]);
        if output_cost == minimum {
            let left = if output & 2 != 0 {
                factors[0]
            } else {
                !factors[0]
            };
            let right = if output & 1 != 0 {
                factors[1]
            } else {
                !factors[1]
            };
            witnesses |= left & right;
        }
    });
    if output != "output" || body != expected.stmts {
        return Err("packed minimum witness recovery changed".into());
    }
    let mut mask = "0".to_string();
    for output in 0..4 {
        let (left, u) = if output & 2 != 0 {
            ("a", "u")
        } else {
            ("NOT a", "0")
        };
        let (right, v) = if output & 1 != 0 {
            ("b", "v")
        } else {
            ("NOT b", "0")
        };
        mask = format!("({mask} OR (if {u} + {v} = m then {left} AND {right} else 0))");
    }
    Ok(format!(
        r#"
definition rust_monge_packed_lane :: "16 word \<Rightarrow> 16 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_monge_packed_lane a b u v i =
    (if bit a i then u else 0) + (if bit b i then v else 0)"
definition rust_monge_packed_winners :: "16 word \<Rightarrow> 16 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 16 word" where
  "rust_monge_packed_winners a b u v m = {mask}"
definition rust_monge_packed_minimum where
  "rust_monge_packed_minimum f =
    (let cell = (\<lambda>r c. f (r * 4 + c));
         scan = (\<lambda>r lo hi. fst (rust_monge_scan cell r lo hi));
         rows = (if rust_monge_certify cell then rust_monge_schedule scan else rust_monge_full scan)
     in rust_monge_row_cost cell rows)"
"#
    ))
}
