//! Syntax-directed import of the complete separator port and join control flow.
//!
//! This importer supports only the bounded scalar subset used by these donors.
//! HOL list indexing is justified by the fixed lengths and bounds documented in
//! the generated theory. The caller must also import and bridge the source-derived
//! geometry, count step, and joined-port expression before claiming refinement.

use std::collections::{BTreeMap, BTreeSet};
use syn::{BinOp, Expr, Item, ItemFn, Lit, Pat, Stmt};

enum RenameTask<'a> {
    Pattern(&'a mut Pat),
    Expression(&'a mut Expr),
    Block(&'a mut syn::Block),
    Statement(&'a mut Stmt),
}

fn rename_bindings(
    function: &mut ItemFn,
    bindings: &BTreeMap<String, &'static str>,
) -> Result<(), String> {
    let mut tasks = vec![RenameTask::Block(&mut function.block)];
    for argument in &mut function.sig.inputs {
        let syn::FnArg::Typed(argument) = argument else {
            return Err("receiver unsupported".into());
        };
        tasks.push(RenameTask::Pattern(&mut argument.pat));
    }
    let mut visits = 0_usize;
    while let Some(task) = tasks.pop() {
        visits += 1;
        if visits > 8192 {
            return Err("joined donor too large".into());
        }
        match task {
            RenameTask::Pattern(pattern) => match pattern {
                Pat::Ident(p) => {
                    let canonical = bindings
                        .get(&p.ident.to_string())
                        .ok_or("unknown binding")?;
                    p.ident = syn::Ident::new(canonical, p.ident.span());
                    if let Some((_, subpattern)) = &mut p.subpat {
                        tasks.push(RenameTask::Pattern(subpattern));
                    }
                }
                Pat::Tuple(p) => {
                    for element in &mut p.elems {
                        tasks.push(RenameTask::Pattern(element));
                    }
                }
                Pat::Reference(p) => tasks.push(RenameTask::Pattern(&mut p.pat)),
                _ => return Err("unsupported pattern in joined donor".into()),
            },
            RenameTask::Block(block) => {
                for statement in &mut block.stmts {
                    tasks.push(RenameTask::Statement(statement));
                }
            }
            RenameTask::Statement(statement) => match statement {
                Stmt::Local(local) => {
                    tasks.push(RenameTask::Pattern(&mut local.pat));
                    if let Some(init) = &mut local.init {
                        tasks.push(RenameTask::Expression(&mut init.expr));
                        if let Some((_, branch)) = &mut init.diverge {
                            tasks.push(RenameTask::Expression(branch));
                        }
                    }
                }
                Stmt::Expr(expr, _) => tasks.push(RenameTask::Expression(expr)),
                _ => return Err("unsupported statement in joined donor".into()),
            },
            RenameTask::Expression(expr) => match expr {
                Expr::Path(path)
                    if path.qself.is_none()
                        && path.path.leading_colon.is_none()
                        && path.path.segments.len() == 1 =>
                {
                    let segment = path.path.segments.first_mut().ok_or("empty path")?;
                    if let Some(canonical) = bindings.get(&segment.ident.to_string()) {
                        segment.ident = syn::Ident::new(canonical, segment.ident.span());
                    }
                }
                Expr::Lit(_) | Expr::Continue(_) => {}
                Expr::Paren(e) => tasks.push(RenameTask::Expression(&mut e.expr)),
                Expr::Unary(e) => tasks.push(RenameTask::Expression(&mut e.expr)),
                Expr::Reference(e) => tasks.push(RenameTask::Expression(&mut e.expr)),
                Expr::Try(e) => tasks.push(RenameTask::Expression(&mut e.expr)),
                Expr::Cast(e) => tasks.push(RenameTask::Expression(&mut e.expr)),
                Expr::Binary(e) => {
                    tasks.push(RenameTask::Expression(&mut e.left));
                    tasks.push(RenameTask::Expression(&mut e.right));
                }
                Expr::Assign(e) => {
                    tasks.push(RenameTask::Expression(&mut e.left));
                    tasks.push(RenameTask::Expression(&mut e.right));
                }
                Expr::Index(e) => {
                    tasks.push(RenameTask::Expression(&mut e.expr));
                    tasks.push(RenameTask::Expression(&mut e.index));
                }
                Expr::Repeat(e) => {
                    tasks.push(RenameTask::Expression(&mut e.expr));
                    tasks.push(RenameTask::Expression(&mut e.len));
                }
                Expr::Range(e) => {
                    if let Some(start) = &mut e.start {
                        tasks.push(RenameTask::Expression(start));
                    }
                    if let Some(end) = &mut e.end {
                        tasks.push(RenameTask::Expression(end));
                    }
                }
                Expr::Call(e) => {
                    // Only local names are alpha-renamed. The exact qualified calls
                    // and arguments are checked in the joined port importer.
                    if *e.func != syn::parse_quote!(crate::hashlife::tile_layout::slot)
                        && *e.func != syn::parse_quote!(crate::hashlife::tile_layout::bit)
                    {
                        tasks.push(RenameTask::Expression(&mut e.func));
                    }
                    for arg in &mut e.args {
                        tasks.push(RenameTask::Expression(arg));
                    }
                }
                Expr::MethodCall(e) => {
                    tasks.push(RenameTask::Expression(&mut e.receiver));
                    for arg in &mut e.args {
                        tasks.push(RenameTask::Expression(arg));
                    }
                }
                Expr::Closure(e) => {
                    for pattern in &mut e.inputs {
                        tasks.push(RenameTask::Pattern(pattern));
                    }
                    tasks.push(RenameTask::Expression(&mut e.body));
                }
                Expr::ForLoop(e) => {
                    tasks.push(RenameTask::Pattern(&mut e.pat));
                    tasks.push(RenameTask::Expression(&mut e.expr));
                    tasks.push(RenameTask::Block(&mut e.body));
                }
                Expr::If(e) => {
                    tasks.push(RenameTask::Expression(&mut e.cond));
                    tasks.push(RenameTask::Block(&mut e.then_branch));
                    if let Some((_, branch)) = &mut e.else_branch {
                        tasks.push(RenameTask::Expression(branch));
                    }
                }
                Expr::Return(e) => {
                    if let Some(value) = &mut e.expr {
                        tasks.push(RenameTask::Expression(value));
                    }
                }
                _ => return Err("unsupported expression in joined donor".into()),
            },
        }
    }
    Ok(())
}

pub(super) fn normalize_bindings(
    function: &ItemFn,
    canonical: &[&'static str],
) -> Result<ItemFn, String> {
    let mut names = Vec::new();
    for argument in &function.sig.inputs {
        let syn::FnArg::Typed(argument) = argument else {
            return Err("receiver unsupported".into());
        };
        let Pat::Ident(name) = &*argument.pat else {
            return Err("unsupported argument binding".into());
        };
        names.push(name.ident.to_string());
    }
    super::scan_block(
        &function.block,
        |_| Ok(()),
        |pat| {
            if let Pat::Ident(name) = pat {
                names.push(name.ident.to_string());
            }
            Ok(())
        },
    )?;
    if names.len() != canonical.len() {
        return Err("unexpected joined binding count".into());
    }
    let reserved: BTreeSet<&str> = [
        "Some",
        "None",
        "BORDER",
        "u8",
        "u64",
        "usize",
        "scalar_h1",
        "port_index",
        "port_position",
        "separator_step_8",
        "separator_step_counts_8",
        "joined_step",
    ]
    .into_iter()
    .collect();
    let mut bindings = BTreeMap::new();
    for (name, canonical_name) in names.into_iter().zip(canonical.iter().copied()) {
        if reserved.contains(name.as_str()) || bindings.insert(name, canonical_name).is_some() {
            return Err("shadowed or reserved joined binding".into());
        }
    }
    let mut normalized = function.clone();
    rename_bindings(&mut normalized, &bindings)?;
    Ok(normalized)
}

fn ident(expr: &Expr) -> Option<&str> {
    let Expr::Path(path) = expr else { return None };
    if !path.attrs.is_empty() || path.qself.is_some() || path.path.leading_colon.is_some() {
        return None;
    }
    path.path
        .get_ident()
        .map(|name| name.to_string())
        .and_then(|name| match name.as_str() {
            "x" => Some("x"),
            "y" => Some("y"),
            "dx" => Some("dx"),
            "dy" => Some("dy"),
            "px" => Some("px"),
            "py" => Some("py"),
            "gx" => Some("gx"),
            "gy" => Some("gy"),
            "ox" => Some("ox"),
            "oy" => Some("oy"),
            "source" => Some("source"),
            "index" => Some("index"),
            "quadrant" => Some("quadrant"),
            "width" => Some("width"),
            "tile" => Some("tile"),
            "ports" => Some("ports"),
            "counts" => Some("counts"),
            "children" => Some("children"),
            "next" => Some("next"),
            "port" => Some("port"),
            "bit" => Some("bit"),
            "Some" => Some("Some"),
            "None" => Some("None"),
            "port_index" => Some("port_index"),
            "port_position" => Some("port_position"),
            "separator_step_counts_8" => Some("separator_step_counts_8"),
            "separator_step_8" => Some("separator_step_8"),
            _ => None,
        })
}

fn number(expr: &Expr) -> Result<u64, String> {
    let Expr::Lit(lit) = expr else {
        return Err("integer literal required".into());
    };
    let Lit::Int(value) = &lit.lit else {
        return Err("integer literal required".into());
    };
    if !lit.attrs.is_empty() || !matches!(value.suffix(), "" | "u8" | "u64") {
        return Err("unsupported integer literal".into());
    }
    value
        .base10_parse()
        .map_err(|error: syn::Error| error.to_string())
}

fn unsuffixed_number(expr: &Expr) -> Result<u64, String> {
    let Expr::Lit(lit) = expr else {
        return Err("integer literal required".into());
    };
    if !matches!(&lit.lit, Lit::Int(value) if value.suffix().is_empty()) {
        return Err("unsuffixed integer required".into());
    }
    number(expr)
}

fn unparen(mut expr: &Expr) -> Result<&Expr, String> {
    while let Expr::Paren(paren) = expr {
        if !paren.attrs.is_empty() {
            return Err("parenthesis attributes unsupported".into());
        }
        expr = &paren.expr;
    }
    Ok(expr)
}

#[derive(Clone, Copy)]
enum ExpressionKind {
    Natural,
    Condition,
}

enum RenderTask<'a> {
    Visit(&'a Expr, ExpressionKind),
    Binary(&'static str),
    InclusiveRange,
}

fn render(expr: &Expr, allowed: &[&str], kind: ExpressionKind) -> Result<String, String> {
    let mut tasks = vec![RenderTask::Visit(expr, kind)];
    let mut values: Vec<String> = Vec::new();
    let mut visits = 0_usize;
    while let Some(task) = tasks.pop() {
        visits += 1;
        if visits > 4096 {
            return Err("joined expression too large".into());
        }
        match task {
            RenderTask::Binary(op) => {
                let right = values.pop().ok_or("missing right operand")?;
                let left = values.pop().ok_or("missing left operand")?;
                values.push(format!("({left} {op} {right})"));
            }
            RenderTask::InclusiveRange => {
                let upper = values.pop().ok_or("missing upper bound")?;
                let lower = values.pop().ok_or("missing lower bound")?;
                let value = values.pop().ok_or("missing range value")?;
                values.push(format!(
                    "({lower} \\<le> {value} \\<and> {value} \\<le> {upper})"
                ));
            }
            RenderTask::Visit(expr, kind) => match (kind, expr) {
                (_, Expr::Paren(p)) if p.attrs.is_empty() => {
                    tasks.push(RenderTask::Visit(&p.expr, kind))
                }
                (ExpressionKind::Natural, Expr::Path(_)) => {
                    let name = ident(expr).ok_or("unknown natural variable")?;
                    if !allowed.contains(&name) {
                        return Err("natural variable outside scope".into());
                    }
                    values.push(name.into());
                }
                (ExpressionKind::Natural, Expr::Lit(_)) => {
                    values.push(unsuffixed_number(expr)?.to_string())
                }
                (ExpressionKind::Natural, Expr::Binary(binary)) if binary.attrs.is_empty() => {
                    let op = match binary.op {
                        BinOp::Add(_) => "+",
                        BinOp::Sub(_) => "-",
                        BinOp::Mul(_) => "*",
                        BinOp::Div(_) => "div",
                        BinOp::Rem(_) => "mod",
                        _ => return Err("unsupported natural operation".into()),
                    };
                    if matches!(binary.op, BinOp::Div(_) | BinOp::Rem(_))
                        && number(&binary.right)? == 0
                    {
                        return Err("zero divisor".into());
                    }
                    tasks.push(RenderTask::Binary(op));
                    tasks.push(RenderTask::Visit(&binary.right, ExpressionKind::Natural));
                    tasks.push(RenderTask::Visit(&binary.left, ExpressionKind::Natural));
                }
                (ExpressionKind::Condition, Expr::Binary(binary)) if binary.attrs.is_empty() => {
                    let (op, child_kind) = match binary.op {
                        BinOp::And(_) => ("\\<and>", ExpressionKind::Condition),
                        BinOp::Or(_) => ("\\<or>", ExpressionKind::Condition),
                        BinOp::Eq(_) => ("=", ExpressionKind::Natural),
                        BinOp::Ne(_) => ("\\<noteq>", ExpressionKind::Natural),
                        BinOp::Lt(_) => ("<", ExpressionKind::Natural),
                        BinOp::Le(_) => ("\\<le>", ExpressionKind::Natural),
                        BinOp::Gt(_) => (">", ExpressionKind::Natural),
                        BinOp::Ge(_) => ("\\<ge>", ExpressionKind::Natural),
                        _ => return Err("unsupported comparison".into()),
                    };
                    tasks.push(RenderTask::Binary(op));
                    tasks.push(RenderTask::Visit(&binary.right, child_kind));
                    tasks.push(RenderTask::Visit(&binary.left, child_kind));
                }
                (ExpressionKind::Condition, Expr::MethodCall(call))
                    if call.attrs.is_empty()
                        && call.turbofish.is_none()
                        && call.method == "contains"
                        && call.args.len() == 1 =>
                {
                    let Expr::Paren(paren) = &*call.receiver else {
                        return Err("range receiver required".into());
                    };
                    let Expr::Range(range) = &*paren.expr else {
                        return Err("range receiver required".into());
                    };
                    if !paren.attrs.is_empty()
                        || !range.attrs.is_empty()
                        || !matches!(range.limits, syn::RangeLimits::Closed(_))
                    {
                        return Err("inclusive range required".into());
                    }
                    let Expr::Reference(reference) =
                        call.args.first().ok_or("missing range value")?
                    else {
                        return Err("borrowed range value required".into());
                    };
                    if !reference.attrs.is_empty() || reference.mutability.is_some() {
                        return Err("invalid borrow".into());
                    }
                    tasks.push(RenderTask::InclusiveRange);
                    tasks.push(RenderTask::Visit(
                        range.end.as_deref().ok_or("missing end")?,
                        ExpressionKind::Natural,
                    ));
                    tasks.push(RenderTask::Visit(
                        range.start.as_deref().ok_or("missing start")?,
                        ExpressionKind::Natural,
                    ));
                    tasks.push(RenderTask::Visit(&reference.expr, ExpressionKind::Natural));
                }
                _ => return Err("unsupported joined expression".into()),
            },
        }
    }
    if values.len() != 1 {
        return Err("invalid joined expression stack".into());
    }
    values.pop().ok_or("missing joined expression".into())
}

fn natural(expr: &Expr, allowed: &[&str]) -> Result<String, String> {
    render(expr, allowed, ExpressionKind::Natural)
}

fn condition(expr: &Expr, allowed: &[&str]) -> Result<String, String> {
    render(expr, allowed, ExpressionKind::Condition)
}

fn local<'a>(stmt: &'a Stmt, name: &str, mutable: bool) -> Result<&'a Expr, String> {
    let Stmt::Local(local) = stmt else {
        return Err("local binding required".into());
    };
    let Pat::Ident(pat) = &local.pat else {
        return Err("identifier binding required".into());
    };
    if !local.attrs.is_empty()
        || !pat.attrs.is_empty()
        || pat.ident != name
        || pat.mutability.is_some() != mutable
        || pat.by_ref.is_some()
        || pat.subpat.is_some()
    {
        return Err("unsupported local binding".into());
    }
    let init = local.init.as_ref().ok_or("initializer required")?;
    if init.diverge.is_some() {
        return Err("let-else unsupported".into());
    }
    Ok(&init.expr)
}

fn expr_stmt(stmt: &Stmt) -> Result<&Expr, String> {
    match stmt {
        Stmt::Expr(expr, _) => Ok(expr),
        _ => Err("expression statement required".into()),
    }
}

fn tail(stmt: &Stmt) -> Result<&Expr, String> {
    match stmt {
        Stmt::Expr(expr, None) => Ok(expr),
        _ => Err("tail expression required".into()),
    }
}

fn bounded_loop<'a>(stmt: &'a Stmt, name: &str, limit: u64) -> Result<&'a syn::Block, String> {
    let Expr::ForLoop(loop_) = expr_stmt(stmt)? else {
        return Err("for loop required".into());
    };
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !matches!(&*loop_.pat, Pat::Ident(p) if p.attrs.is_empty() && p.ident == name && p.mutability.is_none() && p.by_ref.is_none() && p.subpat.is_none())
    {
        return Err("unsupported loop binding".into());
    }
    let Expr::Range(range) = &*loop_.expr else {
        return Err("loop range required".into());
    };
    if !range.attrs.is_empty()
        || !matches!(range.limits, syn::RangeLimits::HalfOpen(_))
        || unsuffixed_number(range.start.as_deref().ok_or("missing loop start")?)? != 0
        || unsuffixed_number(range.end.as_deref().ok_or("missing loop end")?)? != limit
    {
        return Err("unsupported loop bound".into());
    }
    Ok(&loop_.body)
}

fn continue_guard(stmt: &Stmt, allowed: &[&str]) -> Result<String, String> {
    let Expr::If(branch) = expr_stmt(stmt)? else {
        return Err("guard required".into());
    };
    if !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || !matches!(branch.then_branch.stmts.as_slice(), [Stmt::Expr(Expr::Continue(c), Some(_))] if c.attrs.is_empty() && c.label.is_none())
    {
        return Err("unsupported continue guard".into());
    }
    condition(&branch.cond, allowed)
}

fn repeat(expr: &Expr, value: u64, suffix: &str, len: u64) -> Result<(), String> {
    let Expr::Repeat(repeat) = expr else {
        return Err("array initializer required".into());
    };
    let Expr::Lit(lit) = &*repeat.expr else {
        return Err("typed array value required".into());
    };
    let Lit::Int(n) = &lit.lit else {
        return Err("typed array value required".into());
    };
    if !repeat.attrs.is_empty()
        || n.suffix() != suffix
        || number(&repeat.expr)? != value
        || unsuffixed_number(&repeat.len)? != len
    {
        return Err("unsupported array initializer".into());
    }
    Ok(())
}

fn function<'a>(items: &'a [Item], name: &str, inputs: usize) -> Result<&'a ItemFn, String> {
    let mut matches = items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = matches.next().ok_or("missing donor")?;
    if matches.next().is_some()
        || f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || f.sig.constness.is_some()
        || f.sig.asyncness.is_some()
        || !matches!(f.sig.safety, syn::Safety::Default)
        || f.sig.abi.is_some()
        || !f.sig.generics.params.is_empty()
        || f.sig.generics.where_clause.is_some()
        || f.sig.variadic.is_some()
        || f.sig.inputs.len() != inputs
    {
        return Err("unsupported donor declaration".into());
    }
    super::separator::check_scope(&f.block)?;
    Ok(f)
}

fn path_type(ty: &syn::Type, expected: &str) -> bool {
    matches!(ty, syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident(expected))
}

fn array_type(ty: &syn::Type, expected: &str, size: u64) -> bool {
    matches!(ty, syn::Type::Array(a) if path_type(&a.elem, expected) && unsuffixed_number(&a.len).ok() == Some(size))
}

fn typed_arg(arg: &syn::FnArg, name: &str, ty: impl FnOnce(&syn::Type) -> bool) -> bool {
    matches!(arg, syn::FnArg::Typed(a) if a.attrs.is_empty() && ty(&a.ty)
        && matches!(&*a.pat, Pat::Ident(p) if p.ident == name && p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none()))
}

fn option_result(ty: &syn::ReturnType, inner: impl FnOnce(&syn::Type) -> bool) -> bool {
    let syn::ReturnType::Type(_, ty) = ty else {
        return false;
    };
    let syn::Type::Path(path) = &**ty else {
        return false;
    };
    if path.qself.is_some() || path.path.leading_colon.is_some() || path.path.segments.len() != 1 {
        return false;
    }
    let segment = &path.path.segments[0];
    let syn::PathArguments::AngleBracketed(args) = &segment.arguments else {
        return false;
    };
    segment.ident == "Option"
        && args.args.len() == 1
        && matches!(args.args.first(), Some(syn::GenericArgument::Type(ty)) if inner(ty))
}

fn plain_call<'a>(
    expr: &'a Expr,
    expected: &str,
    count: usize,
) -> Result<&'a syn::ExprCall, String> {
    let Expr::Call(call) = expr else {
        return Err("function call required".into());
    };
    if !call.attrs.is_empty() || ident(&call.func) != Some(expected) || call.args.len() != count {
        return Err("unsupported function call".into());
    }
    Ok(call)
}

fn expect_ident(expr: &Expr, expected: &str) -> Result<(), String> {
    if ident(expr) == Some(expected) {
        Ok(())
    } else {
        Err(format!("expected {expected}"))
    }
}

fn indexed<'a>(expr: &'a Expr, expected: &str) -> Result<&'a Expr, String> {
    let Expr::Index(index) = expr else {
        return Err("array indexing required".into());
    };
    if !index.attrs.is_empty() {
        return Err("index attributes unsupported".into());
    }
    expect_ident(&index.expr, expected)?;
    Ok(&index.index)
}

fn step_guard(stmt: &Stmt) -> Result<(), String> {
    let Expr::If(branch) = expr_stmt(stmt)? else {
        return Err("width guard required".into());
    };
    if !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || !matches!(branch.then_branch.stmts.as_slice(), [Stmt::Expr(Expr::Return(r), Some(_))] if r.attrs.is_empty() && matches!(r.expr.as_deref(), Some(e) if ident(e) == Some("None")))
    {
        return Err("unsupported width rejection".into());
    }
    let Expr::Binary(or) = &*branch.cond else {
        return Err("compound width guard required".into());
    };
    if !or.attrs.is_empty() || !matches!(or.op, BinOp::Or(_)) {
        return Err("width guard operator".into());
    }
    let Expr::Binary(width) = &*or.left else {
        return Err("width comparison required".into());
    };
    if !width.attrs.is_empty()
        || !matches!(width.op, BinOp::Ne(_))
        || ident(&width.left) != Some("width")
        || unsuffixed_number(&width.right)? != 1
    {
        return Err("unsupported width comparison".into());
    }
    let Expr::MethodCall(any) = &*or.right else {
        return Err("port validation required".into());
    };
    if !any.attrs.is_empty()
        || any.method != "any"
        || any.turbofish.is_some()
        || any.args.len() != 1
    {
        return Err("unsupported port validation".into());
    }
    let Expr::MethodCall(iter) = &*any.receiver else {
        return Err("port iterator required".into());
    };
    if !iter.attrs.is_empty()
        || iter.method != "iter"
        || iter.turbofish.is_some()
        || !iter.args.is_empty()
        || ident(&iter.receiver) != Some("ports")
    {
        return Err("unsupported port iterator".into());
    }
    let Expr::Closure(closure) = any.args.first().ok_or("missing port predicate")? else {
        return Err("port closure required".into());
    };
    if !closure.attrs.is_empty()
        || closure.lifetimes.is_some()
        || closure.constness.is_some()
        || closure.asyncness.is_some()
        || closure.capture.is_some()
        || !matches!(closure.output, syn::ReturnType::Default)
        || closure.inputs.len() != 1
        || !matches!(closure.inputs.first(), Some(Pat::Reference(r)) if r.attrs.is_empty() && r.mutability.is_none()
            && matches!(&*r.pat, Pat::Ident(p) if p.ident == "bit" && p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none()))
    {
        return Err("unsupported port predicate".into());
    }
    let Expr::Binary(cmp) = &*closure.body else {
        return Err("port comparison required".into());
    };
    if !cmp.attrs.is_empty()
        || !matches!(cmp.op, BinOp::Gt(_))
        || ident(&cmp.left) != Some("bit")
        || unsuffixed_number(&cmp.right)? != 1
    {
        return Err("unsupported port comparison".into());
    }
    Ok(())
}

fn step_lower(function: &ItemFn) -> Result<String, String> {
    let args: Vec<_> = function.sig.inputs.iter().collect();
    if !typed_arg(args[0], "tile", |t| path_type(t, "u64"))
        || !typed_arg(args[1], "width", |t| path_type(t, "u8"))
        || !typed_arg(args[2], "ports", |t| array_type(t, "u8", 36))
        || !option_result(&function.sig.output, |t| path_type(t, "u64"))
    {
        return Err("unsupported separator step signature".into());
    }
    let [guard, counts, rows, result] = function.block.stmts.as_slice() else {
        return Err("unsupported separator step body".into());
    };
    step_guard(guard)?;
    repeat(local(counts, "counts", true)?, 0, "u8", 64)?;
    let rows = bounded_loop(rows, "y", 8)?;
    let [columns] = rows.stmts.as_slice() else {
        return Err("unsupported row body".into());
    };
    let columns = bounded_loop(columns, "x", 8)?;
    let [boundary, dy] = columns.stmts.as_slice() else {
        return Err("unsupported column body".into());
    };
    let boundary = continue_guard(boundary, &["x", "y"])?;
    let dy = bounded_loop(dy, "dy", 3)?;
    let [dx] = dy.stmts.as_slice() else {
        return Err("unsupported vertical neighbor body".into());
    };
    let dx = bounded_loop(dx, "dx", 3)?;
    let [center, px, py, internal, addition] = dx.stmts.as_slice() else {
        return Err("unsupported neighbor body".into());
    };
    let center = continue_guard(center, &["dx", "dy"])?;
    let px = natural(local(px, "px", false)?, &["x", "dx"])?;
    let py = natural(local(py, "py", false)?, &["y", "dy"])?;
    let internal = continue_guard(internal, &["px", "py"])?;
    let Expr::Binary(add) = expr_stmt(addition)? else {
        return Err("count addition required".into());
    };
    if !add.attrs.is_empty() || !matches!(add.op, BinOp::AddAssign(_)) {
        return Err("unsupported count mutation".into());
    }
    let target = natural(indexed(&add.left, "counts")?, &["x", "y"])?;
    let index = indexed(&add.right, "ports")?;
    let call = plain_call(index, "port_index", 2)?;
    expect_ident(&call.args[0], "px")?;
    expect_ident(&call.args[1], "py")?;
    let call = plain_call(tail(result)?, "separator_step_counts_8", 3)?;
    for (arg, expected) in call.args.iter().zip(["tile", "width", "counts"]) {
        expect_ident(arg, expected)?;
    }
    // These contracts are proved over exactly the checked finite domains.
    let expected = |text: &str, names: &[&str]| -> Result<String, String> {
        let expr = syn::parse_str::<Expr>(text).map_err(|error| error.to_string())?;
        condition(&expr, names)
    };
    if boundary != expected("x != 0 && x != 7 && y != 0 && y != 7", &["x", "y"])?
        || center != expected("dx == 1 && dy == 1", &["dx", "dy"])?
        || internal != expected("px != 0 && px != 9 && py != 0 && py != 9", &["px", "py"])?
        || px != "(x + dx)"
        || py != "(y + dy)"
        || target != "((y * 8) + x)"
    {
        return Err("step index safety contract not established".into());
    }
    Ok(format!(
        r#"definition rust_separator_add_port_at :: "8 word list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 8 word list \<Rightarrow> 8 word list" where
  "rust_separator_add_port_at ports x y dx dy counts =
    (if {center} then counts else let px = {px}; py = {py} in
      if {internal} then counts else
        counts[{target} := counts ! {target} + ports ! unat (rust_port_index (of_nat px) (of_nat py))])"

definition rust_separator_count_ports_at :: "8 word list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 8 word list \<Rightarrow> 8 word list" where
  "rust_separator_count_ports_at ports x y counts =
    (if {boundary} then counts else foldl (\<lambda>counts dy. foldl (\<lambda>counts dx.
      rust_separator_add_port_at ports x y dx dy counts) counts [0..<3]) counts [0..<3])"

definition rust_separator_port_counts :: "8 word list \<Rightarrow> 8 word list" where
  "rust_separator_port_counts ports = foldl (\<lambda>counts y. foldl (\<lambda>counts x.
      rust_separator_count_ports_at ports x y counts) counts [0..<8]) (replicate 64 0) [0..<8]"

definition rust_separator_step_8 :: "64 word \<Rightarrow> 8 word \<Rightarrow> 8 word list \<Rightarrow> 64 word option" where
  "rust_separator_step_8 tile width ports =
    (if length ports \<noteq> 36 \<or> width \<noteq> 1 \<or> (\<exists>p\<in>set ports. unat p > 1) then None
     else rust_separator_step_counts tile width (rust_separator_port_counts ports))"
"#
    ))
}

fn enumerated_ports(stmt: &Stmt) -> Result<&syn::Block, String> {
    let Expr::ForLoop(loop_) = expr_stmt(stmt)? else {
        return Err("port loop required".into());
    };
    if !loop_.attrs.is_empty() || loop_.label.is_some() {
        return Err("unsupported port loop".into());
    }
    let Pat::Tuple(tuple) = &*loop_.pat else {
        return Err("port pair required".into());
    };
    if !tuple.attrs.is_empty()
        || tuple.elems.len() != 2
        || !matches!(&tuple.elems[0], Pat::Ident(p) if p.ident == "index" && p.attrs.is_empty() && p.mutability.is_none() && p.by_ref.is_none() && p.subpat.is_none())
        || !matches!(&tuple.elems[1], Pat::Ident(p) if p.ident == "port" && p.attrs.is_empty() && p.mutability.is_none() && p.by_ref.is_none() && p.subpat.is_none())
    {
        return Err("unsupported port loop pattern".into());
    }
    let Expr::MethodCall(enumerate) = &*loop_.expr else {
        return Err("enumeration required".into());
    };
    if !enumerate.attrs.is_empty()
        || enumerate.method != "enumerate"
        || enumerate.turbofish.is_some()
        || !enumerate.args.is_empty()
    {
        return Err("unsupported enumeration".into());
    }
    let Expr::MethodCall(iter) = &*enumerate.receiver else {
        return Err("mutable iterator required".into());
    };
    if !iter.attrs.is_empty()
        || iter.method != "iter_mut"
        || iter.turbofish.is_some()
        || !iter.args.is_empty()
        || ident(&iter.receiver) != Some("ports")
    {
        return Err("unsupported port iterator".into());
    }
    Ok(&loop_.body)
}

fn position_local(stmt: &Stmt) -> Result<(), String> {
    let Stmt::Local(local) = stmt else {
        return Err("position binding required".into());
    };
    let Pat::Tuple(tuple) = &local.pat else {
        return Err("position pair required".into());
    };
    if !local.attrs.is_empty()
        || !tuple.attrs.is_empty()
        || tuple.elems.len() != 2
        || !matches!(&tuple.elems[0], Pat::Ident(p) if p.ident == "px" && p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none())
        || !matches!(&tuple.elems[1], Pat::Ident(p) if p.ident == "py" && p.attrs.is_empty() && p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none())
    {
        return Err("unsupported position binding".into());
    }
    let init = local.init.as_ref().ok_or("position initializer missing")?;
    if init.diverge.is_some() {
        return Err("position let-else unsupported".into());
    }
    let call = plain_call(&init.expr, "port_position", 1)?;
    expect_ident(&call.args[0], "index")
}

fn port_assignment(stmt: &Stmt) -> Result<(), String> {
    let Expr::Assign(assign) = expr_stmt(stmt)? else {
        return Err("port assignment required".into());
    };
    if !assign.attrs.is_empty()
        || !matches!(&*assign.left, Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, syn::UnOp::Deref(_)) && ident(&u.expr) == Some("port"))
    {
        return Err("unsupported port assignment".into());
    }
    let Expr::Cast(cast) = &*assign.right else {
        return Err("port cast required".into());
    };
    if !cast.attrs.is_empty() || !path_type(&cast.ty, "u8") {
        return Err("unsupported port cast".into());
    }
    let Expr::Binary(mask) = unparen(&cast.expr)? else {
        return Err("port mask required".into());
    };
    if !mask.attrs.is_empty()
        || !matches!(mask.op, BinOp::BitAnd(_))
        || unsuffixed_number(&mask.right)? != 1
    {
        return Err("unsupported port mask".into());
    }
    let Expr::Binary(shift) = unparen(&mask.left)? else {
        return Err("port shift required".into());
    };
    if !shift.attrs.is_empty() || !matches!(shift.op, BinOp::Shr(_)) {
        return Err("unsupported port shift".into());
    }
    expect_ident(indexed(&shift.left, "children")?, "source")?;
    if *shift.right != syn::parse_quote!(crate::hashlife::tile_layout::bit(x, y)) {
        return Err("port shift safety contract not established".into());
    }
    // The checked assignment expression is lowered by join::translate.
    Ok(())
}

fn next_assignment(stmt: &Stmt) -> Result<(), String> {
    let Expr::Assign(assign) = expr_stmt(stmt)? else {
        return Err("successor assignment required".into());
    };
    if !assign.attrs.is_empty() {
        return Err("assignment attributes unsupported".into());
    }
    expect_ident(indexed(&assign.left, "next")?, "quadrant")?;
    let Expr::Try(propagate) = &*assign.right else {
        return Err("Option propagation required".into());
    };
    if !propagate.attrs.is_empty() {
        return Err("Option attributes unsupported".into());
    }
    let call = plain_call(&propagate.expr, "separator_step_8", 3)?;
    expect_ident(indexed(&call.args[0], "children")?, "quadrant")?;
    if unsuffixed_number(&call.args[1])? != 1 {
        return Err("unsupported separator width".into());
    }
    expect_ident(&call.args[2], "ports")
}

fn joined_lower(function: &ItemFn) -> Result<String, String> {
    let args: Vec<_> = function.sig.inputs.iter().collect();
    if !typed_arg(args[0], "children", |t| array_type(t, "u64", 4))
        || !option_result(&function.sig.output, |t| array_type(t, "u64", 4))
    {
        return Err("unsupported joined-step signature".into());
    }
    let [next, quadrants, result] = function.block.stmts.as_slice() else {
        return Err("unsupported joined-step body".into());
    };
    repeat(local(next, "next", true)?, 0, "u64", 4)?;
    let quadrants = bounded_loop(quadrants, "quadrant", 4)?;
    let [ox, oy, ports, port_loop, assignment] = quadrants.stmts.as_slice() else {
        return Err("unsupported quadrant body".into());
    };
    let ox = natural(local(ox, "ox", false)?, &["quadrant"])?;
    let oy = natural(local(oy, "oy", false)?, &["quadrant"])?;
    repeat(local(ports, "ports", true)?, 0, "u8", 36)?;
    let port_loop = enumerated_ports(port_loop)?;
    let [position, gx, gy, branch] = port_loop.stmts.as_slice() else {
        return Err("unsupported port body".into());
    };
    position_local(position)?;
    let gx = natural(local(gx, "gx", false)?, &["ox", "px"])?;
    let gy = natural(local(gy, "gy", false)?, &["oy", "py"])?;
    let Expr::If(branch) = expr_stmt(branch)? else {
        return Err("port guard required".into());
    };
    if !branch.attrs.is_empty() || branch.else_branch.is_some() {
        return Err("unsupported port branch".into());
    }
    let guard = condition(&branch.cond, &["gx", "gy"])?;
    let [x, y, source, port] = branch.then_branch.stmts.as_slice() else {
        return Err("unsupported port branch body".into());
    };
    let x = natural(local(x, "x", false)?, &["gx"])?;
    let y = natural(local(y, "y", false)?, &["gy"])?;
    let source = local(source, "source", false)?;
    port_assignment(port)?;
    next_assignment(assignment)?;
    let call = plain_call(tail(result)?, "Some", 1)?;
    expect_ident(&call.args[0], "next")?;
    let expected_guard = {
        let expr: Expr = syn::parse_str("(1..=16).contains(&gx) && (1..=16).contains(&gy)")
            .map_err(|e: syn::Error| e.to_string())?;
        condition(&expr, &["gx", "gy"])?
    };
    if ox != "((quadrant mod 2) * 8)"
        || oy != "((quadrant div 2) * 8)"
        || gx != "(ox + px)"
        || gy != "(oy + py)"
        || x != "(gx - 1)"
        || y != "(gy - 1)"
        || *source != syn::parse_quote!(crate::hashlife::tile_layout::slot(2, x, y))
        || guard != expected_guard
    {
        return Err("joined-step index safety contract not established".into());
    }
    Ok(format!(
        r#"definition rust_joined_port :: "64 word list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 8 word" where
  "rust_joined_port children quadrant index =
    (let ox = {ox}; oy = {oy}; position = rust_port_position (of_nat index);
         px = unat (fst position); py = unat (snd position); gx = {gx}; gy = {gy}
     in if {guard} then let x = {x}; y = {y}; source = rust_tile_slot 2 x y
       in rust_separator_port_value children source x y else 0)"

definition rust_joined_step :: "64 word list \<Rightarrow> 64 word list option" where
  "rust_joined_step children = (if length children \<noteq> 4 then None else
    foldl (\<lambda>state quadrant. case state of None \<Rightarrow> None | Some next \<Rightarrow>
      let ports = map (rust_joined_port children quadrant) [0..<36]
      in map_option (\<lambda>value. next[quadrant := value])
        (rust_separator_step_8 (children ! quadrant) 1 ports)) (Some (replicate 4 0)) [0..<4])"
"#
    ))
}

pub fn translate(source: &str) -> Result<String, String> {
    if source.len() > 1_000_000 {
        return Err("separator source too large".into());
    }
    // Validate the surrounding declarations and the source-derived port expression.
    super::join::translate(source)?;
    super::verify_geometry(source)?;
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let step = normalize_bindings(
        function(&file.items, "separator_step_8", 3)?,
        &[
            "tile", "width", "ports", "bit", "counts", "y", "x", "dy", "dx", "px", "py",
        ],
    )?;
    let joined = normalize_bindings(
        function(&file.items, "joined_step", 1)?,
        &[
            "children", "next", "quadrant", "ox", "oy", "ports", "index", "port", "px", "py", "gx",
            "gy", "x", "y", "source",
        ],
    )?;
    Ok(format!(
        "(* Fixed arrays use length guards. The checked 64-bit usize bounds, geometry conversion, and absence of u8 count overflow require corresponding HOL bridge proofs. *)\n{}\n{}",
        step_lower(&step)?,
        joined_lower(&joined)?
    ))
}
