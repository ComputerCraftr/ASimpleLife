//! Check the complete marked observe schedule, composing the source-derived
//! support, initialization, factors and ordered observation selectors.
use std::collections::BTreeMap;
use syn::visit::{self, Visit};
use syn::{Expr, Item, Member, Pat, Stmt};

fn path(e: &Expr, n: &str) -> bool {
    matches!(e, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(n))
}
fn local(s: &Stmt, n: &str) -> bool {
    let Stmt::Local(l) = s else { return false };
    let pat = match &l.pat {
        Pat::Type(t)
            if t.attrs.is_empty()
                && matches!(t.ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("usize")) =>
        {
            t.pat.as_ref()
        }
        p => p,
    };
    l.attrs.is_empty()
        && matches!(pat, Pat::Ident(i) if i.attrs.is_empty() && i.ident==n && i.by_ref.is_none() && i.subpat.is_none())
        && l.init.as_ref().is_some_and(|i| i.diverge.is_none())
}
fn returns_none(i: &syn::ExprIf) -> bool {
    i.attrs.is_empty()
        && i.else_branch.is_none()
        && matches!(i.then_branch.stmts.as_slice(), [Stmt::Expr(Expr::Return(r),Some(_))] if r.attrs.is_empty() && r.expr.as_deref().is_some_and(|e|path(e,"None")))
}

// These expressions can only read local immutable state and call bounded
// primitives. Reject arbitrary calls, macros, assignment, blocks and mutable
// references rather than treating an unfamiliar guard as harmless.
#[derive(Default)]
struct PureGuard {
    invalid: bool,
}
impl<'ast> Visit<'ast> for PureGuard {
    fn visit_expr(&mut self, expr: &'ast Expr) {
        let supported = match expr {
            Expr::Path(p) => p.attrs.is_empty() && p.qself.is_none(),
            Expr::Lit(l) => l.attrs.is_empty(),
            Expr::Paren(p) => p.attrs.is_empty(),
            Expr::Tuple(t) => t.attrs.is_empty(),
            Expr::Unary(u) => u.attrs.is_empty(),
            Expr::Index(i) => i.attrs.is_empty(),
            Expr::Field(f) => f.attrs.is_empty(),
            Expr::Range(r) => r.attrs.is_empty(),
            Expr::Try(t) => t.attrs.is_empty(),
            Expr::Let(l) => l.attrs.is_empty(),
            Expr::Reference(r) => r.attrs.is_empty() && r.mutability.is_none(),
            Expr::Closure(c) => {
                c.attrs.is_empty()
                    && c.lifetimes.is_none()
                    && c.constness.is_none()
                    && c.asyncness.is_none()
                    && c.capture.is_none()
                    && matches!(c.output, syn::ReturnType::Default)
            }
            Expr::Binary(b) => {
                b.attrs.is_empty()
                    && !matches!(
                        b.op,
                        syn::BinOp::AddAssign(_)
                            | syn::BinOp::SubAssign(_)
                            | syn::BinOp::MulAssign(_)
                            | syn::BinOp::DivAssign(_)
                            | syn::BinOp::RemAssign(_)
                            | syn::BinOp::BitXorAssign(_)
                            | syn::BinOp::BitAndAssign(_)
                            | syn::BinOp::BitOrAssign(_)
                            | syn::BinOp::ShlAssign(_)
                            | syn::BinOp::ShrAssign(_)
                    )
            }
            Expr::Call(c) => {
                c.attrs.is_empty()
                    && matches!(c.func.as_ref(),Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.leading_colon.is_none() && (p.path.is_ident("valid_chart") || p.path.segments.len()==2 && p.path.segments[0].ident=="usize" && p.path.segments[1].ident=="from") && p.path.segments.iter().all(|s|matches!(s.arguments,syn::PathArguments::None)))
            }
            Expr::MethodCall(m) => {
                m.attrs.is_empty()
                    && matches!(
                        m.method.to_string().as_str(),
                        "iter"
                            | "filter"
                            | "count"
                            | "len"
                            | "contains"
                            | "checked_sub"
                            | "checked_add"
                            | "checked_mul"
                            | "is_some"
                            | "map"
                            | "sum"
                    )
                    && m.turbofish.is_none()
            }
            _ => false,
        };
        if !supported {
            self.invalid = true;
        }
        visit::visit_expr(self, expr);
    }
}
fn pure(expr: &Expr) -> bool {
    let mut v = PureGuard::default();
    v.visit_expr(expr);
    !v.invalid
}
fn pure_local(s: &Stmt, n: &str) -> bool {
    local(s, n) && matches!(s,Stmt::Local(l) if l.init.as_ref().is_some_and(|i|pure(&i.expr)))
}
fn pure_refusal(s: &Stmt) -> bool {
    matches!(s,Stmt::Expr(Expr::If(i),None) if returns_none(i) && pure(&i.cond))
}

// Interpret the actual bounded usize work expression, including `?` on
// checked arithmetic. Requiring every intermediate to fit u32 establishes
// the same result on supported 32- and 64-bit targets.
fn work_value(expr: &Expr, vars: &BTreeMap<String, u64>) -> Result<u64, String> {
    super::lower_expression(
        expr,
        |e| match e {
            Expr::Try(t) if t.attrs.is_empty() => Ok(vec![&*t.expr]),
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&*p.expr]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&*b.left, &*b.right]),
            Expr::MethodCall(m)
                if m.attrs.is_empty()
                    && m.turbofish.is_none()
                    && m.args.len() == 1
                    && matches!(m.method.to_string().as_str(), "checked_add" | "checked_mul") =>
            {
                Ok(vec![&*m.receiver, &m.args[0]])
            }
            Expr::Path(p)
                if p.attrs.is_empty() && p.qself.is_none() && p.path.get_ident().is_some() =>
            {
                Ok(vec![])
            }
            Expr::Lit(l) if l.attrs.is_empty() => Ok(vec![]),
            _ => Err("FAQ unsupported work expression".into()),
        },
        |e, values: Vec<u64>| {
            let value = match e {
                Expr::Try(_) | Expr::Paren(_) => Some(values[0]),
                Expr::Path(p) => vars.get(&p.path.segments[0].ident.to_string()).copied(),
                Expr::Lit(l) => match &l.lit {
                    syn::Lit::Int(i) if i.suffix().is_empty() => i.base10_parse::<u64>().ok(),
                    _ => None,
                },
                Expr::Binary(b) => match b.op {
                    syn::BinOp::Add(_) => values[0].checked_add(values[1]),
                    syn::BinOp::Mul(_) => values[0].checked_mul(values[1]),
                    _ => None,
                },
                Expr::MethodCall(m) if m.method == "checked_add" => {
                    values[0].checked_add(values[1])
                }
                Expr::MethodCall(m) if m.method == "checked_mul" => {
                    values[0].checked_mul(values[1])
                }
                _ => None,
            };
            value
                .filter(|v| *v <= u64::from(u32::MAX))
                .ok_or_else(|| "FAQ usize work overflow".to_owned())
        },
    )
}

/// Successful schedules are composed only after each existing
/// importer has checked the source's support, port initialization, tick
/// factors, marked writes and caller publication. Guard arithmetic is not
/// modeled here: any of its pure pre-read refusals remains an explicit input.
pub fn translate(source: &str) -> Result<String, String> {
    let support = super::faq_cone::import_support(source)?;
    let layout = super::faq_initialization::import_layout(source)?;
    super::faq_forward::import_factors(source)?;
    super::faq_observations::import_selections(source)?;
    super::faq_response::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut fs = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "observe" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("FAQ observe missing")?;
    if fs.next().is_some() {
        return Err("FAQ observe ambiguity".into());
    }
    let [
        Stmt::Item(Item::Const(_)),
        Stmt::Item(Item::Const(_)),
        chart_guard,
        required,
        Stmt::Expr(Expr::ForLoop(_), None),
        Stmt::Expr(Expr::ForLoop(_), None),
        reads,
        read_guard,
        latent_guard,
        fixed,
        factors,
        work,
        budget_guard,
        current,
        Stmt::Expr(Expr::ForLoop(_), None),
        observations,
        Stmt::Expr(Expr::ForLoop(_), None),
        Stmt::Expr(result, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("FAQ complete schedule shape".into());
    };
    if !pure_refusal(chart_guard)
        || !local(required, "required")
        || !pure_local(reads, "source_reads")
        || !pure_refusal(read_guard)
        || !pure_refusal(latent_guard)
        || !pure_local(fixed, "fixed_reads")
        || !pure_local(factors, "factors")
        || !pure_local(work, "work")
        || !pure_refusal(budget_guard)
        || !local(current, "current")
        || !local(observations, "observations")
    {
        return Err("FAQ schedule guards or bindings".into());
    }
    // These bounded guard expressions are a deliberately narrow supported
    // Rust fragment. A changed condition or count fails closed; none is
    // replaced by an independently handwritten executable implementation.
    let guard_cond = |stmt: &Stmt, expected: &Expr| -> bool {
        matches!(stmt, Stmt::Expr(Expr::If(i), None) if *i.cond == *expected)
    };
    let local_expr = |stmt: &Stmt, expected: &Expr| -> bool {
        matches!(stmt, Stmt::Local(l) if l.init.as_ref().is_some_and(|i| *i.expr == *expected))
    };
    let chart_expr: Expr = syn::parse_quote!(!valid_chart(demand));
    let reads_expr: Expr = syn::parse_quote!(required[0].iter().filter(|&&v| v).count());
    let source_expr: Expr =
        syn::parse_quote!(source_reads.checked_sub(PORTS.len())? != FIXED_SOURCE_READS);
    let latent_if: syn::ExprIf = syn::parse_quote!(if let Some((position, _)) = latent
        && (position.0 >= 16
            || position.1 >= 16
            || !required[0][usize::from(position.1) * 16 + usize::from(position.0)]
            || PORTS.contains(&position))
    {
        return None;
    });
    let fixed_expr: Expr =
        syn::parse_quote!(FIXED_SOURCE_READS.checked_sub(usize::from(latent.is_some()))?);
    let factors_expr: Expr = syn::parse_quote!(
        required[1..]
            .iter()
            .map(|row| row.iter().filter(|&&v| v).count())
            .sum()
    );
    let work_expr: Expr = syn::parse_quote!(
        source_reads
            .checked_add(factors.checked_mul(18)?)?
            .checked_add(6 * 64 + 64 * 32 + 5 * 256 * 2)?
    );
    let budget_expr: Expr = syn::parse_quote!(work > budget);
    if !guard_cond(chart_guard, &chart_expr)
        || !local_expr(reads, &reads_expr)
        || !guard_cond(read_guard, &source_expr)
        || !guard_cond(latent_guard, &latent_if.cond)
        || !local_expr(fixed, &fixed_expr)
        || !local_expr(factors, &factors_expr)
        || !local_expr(work, &work_expr)
        || !guard_cond(budget_guard, &budget_expr)
    {
        return Err("FAQ changed guard or bounded work calculation".into());
    }
    let Expr::Call(c) = result else {
        return Err("FAQ observe return".into());
    };
    if !c.attrs.is_empty() || !path(&c.func, "Some") || c.args.len() != 1 {
        return Err("FAQ observe option".into());
    }
    let Expr::Struct(out) = &c.args[0] else {
        return Err("FAQ observation result".into());
    };
    if !out.attrs.is_empty()
        || out.qself.is_some()
        || !out.path.is_ident("Observations")
        || out.rest.is_some()
        || out.fields.len() != 4
    {
        return Err("FAQ observation result shape".into());
    }
    for (field, value) in [
        ("values", "observations"),
        ("source_reads", "fixed_reads"),
        ("factors", "factors"),
        ("work_bound", "work"),
    ] {
        if !out.fields.iter().any(|f| {
            f.attrs.is_empty()
                && matches!(&f.member,Member::Named(n) if n==field)
                && path(&f.expr, value)
        }) {
            return Err("FAQ observation result field".into());
        }
    }
    let constants: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Const(c) if c.ident == "FIXED_SOURCE_READS" => Some(c),
            _ => None,
        })
        .collect();
    let [constant] = constants.as_slice() else {
        return Err("FAQ fixed source count".into());
    };
    if !constant.attrs.is_empty()
        || !matches!(constant.ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("usize"))
    {
        return Err("FAQ fixed source count type".into());
    }
    let fixed = super::faq_cone::natural(&constant.expr, &BTreeMap::new())?;
    let source_reads = u64::try_from(support[0].iter().filter(|v| **v).count())
        .map_err(|_| "FAQ source count overflow")?;
    let factor_count = u64::try_from(
        support[1..]
            .iter()
            .map(|row| row.iter().filter(|v| **v).count())
            .sum::<usize>(),
    )
    .map_err(|_| "FAQ factor count overflow")?;
    let actual_reads = u64::try_from(
        layout
            .iter()
            .filter(|(_, _, _, port)| port.is_none())
            .count(),
    )
    .map_err(|_| "FAQ fixed reads overflow")?;
    let port_indices = layout
        .iter()
        .filter_map(|(index, _, _, port)| port.map(|_| index.to_string()))
        .collect::<Vec<_>>()
        .join(", ");
    let Stmt::Local(work_local) = work else {
        return Err("FAQ work local".into());
    };
    let work_ast = &work_local.init.as_ref().ok_or("FAQ work expression")?.expr;
    let vars = BTreeMap::from([
        ("source_reads".to_owned(), source_reads),
        ("factors".to_owned(), factor_count),
    ]);
    let total_work = work_value(work_ast, &vars)?;
    let count_valid = source_reads.checked_sub(6) == Some(fixed);
    let guard = if count_valid { "True" } else { "False" };
    Ok(format!(
        r#"definition rust_faq_source_reads :: nat where "rust_faq_source_reads = {source_reads}"
definition rust_faq_factor_count :: nat where "rust_faq_factor_count = {factor_count}"
definition rust_faq_fixed_reads :: nat where "rust_faq_fixed_reads = {fixed}"
definition rust_faq_actual_reads :: nat where "rust_faq_actual_reads = {actual_reads}"
definition rust_faq_required_budget :: nat where "rust_faq_required_budget = {total_work}"
definition rust_faq_preflight :: "bool \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_faq_preflight valid budget = (valid \<and> {guard} \<and> rust_faq_required_budget \<le> budget)"
definition rust_faq_guarded_schedule :: "bool \<Rightarrow> nat \<Rightarrow> 'a \<Rightarrow> 'a option" where
  "rust_faq_guarded_schedule valid budget output = (if rust_faq_preflight valid budget then Some output else None)"
definition rust_faq_reader_calls :: "bool \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_faq_reader_calls valid budget = (if rust_faq_preflight valid budget then rust_faq_actual_reads else 0)"
definition rust_faq_latent_port_indices :: "nat list" where
  "rust_faq_latent_port_indices = [{port_indices}]"
definition rust_faq_latent_preflight :: "bool \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) \<Rightarrow> bool" where
  "rust_faq_latent_preflight valid budget pos =
    (rust_faq_preflight valid budget \<and> fst pos < 16 \<and> snd pos < 16 \<and>
     snd pos * 16 + fst pos \<in> set (rust_faq_required ! 0) \<and>
     snd pos * 16 + fst pos \<notin> set rust_faq_latent_port_indices \<and> 0 < rust_faq_fixed_reads)"
definition rust_faq_latent_schedule :: "bool \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) \<Rightarrow> 'a \<Rightarrow> 'a option" where
  "rust_faq_latent_schedule valid budget pos output =
    (if rust_faq_latent_preflight valid budget pos then Some output else None)"
definition rust_faq_latent_reader_calls :: "bool \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) \<Rightarrow> nat" where
  "rust_faq_latent_reader_calls valid budget pos =
    (if rust_faq_latent_preflight valid budget pos then rust_faq_actual_reads - 1 else 0)"
"#
    ))
}
