//! Typed, bounded lane lowering for the actual parent polynomial kernels.
use std::collections::BTreeMap;
use syn::{BinOp, Expr, FnArg, Item, Pat, Stmt};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Index,
    Value,
    Matrix,
    Jets,
    Literal,
    Cell,
}
#[derive(Clone)]
struct Term {
    kind: Kind,
    hol: String,
    lo: u64,
    hi: u64,
}
type Bindings = BTreeMap<String, Term>;

fn binding(pat: &Pat) -> Result<String, String> {
    match pat {
        Pat::Ident(p)
            if p.attrs.is_empty()
                && p.by_ref.is_none()
                && p.mutability.is_none()
                && p.subpat.is_none() =>
        {
            Ok(p.ident.to_string())
        }
        _ => Err("unsupported polynomial binding".into()),
    }
}
fn bind(env: &mut Bindings, name: String, term: Term) -> Result<(), String> {
    if env.insert(name, term).is_some() {
        return Err("ambiguous polynomial binding".into());
    }
    Ok(())
}

fn lower(expr: &Expr, env: &Bindings) -> Result<Term, String> {
    super::lower_expression::<Term>(
        expr,
        |e| {
            Ok(match e {
                Expr::Paren(p) if p.attrs.is_empty() => vec![p.expr.as_ref()],
                Expr::Binary(b) if b.attrs.is_empty() => vec![b.left.as_ref(), b.right.as_ref()],
                Expr::Index(i) if i.attrs.is_empty() => vec![i.expr.as_ref(), i.index.as_ref()],
                Expr::Unary(u) if u.attrs.is_empty() && matches!(u.op, syn::UnOp::Deref(_)) => {
                    vec![u.expr.as_ref()]
                }
                Expr::Path(_) | Expr::Lit(_) => vec![],
                _ => return Err("unsupported polynomial expression".into()),
            })
        },
        |e, args| match e {
            Expr::Paren(_) => Ok(args[0].clone()),
            Expr::Path(p)
                if p.attrs.is_empty() && p.qself.is_none() && p.path.leading_colon.is_none() =>
            {
                let name = p.path.get_ident().ok_or("polynomial path")?.to_string();
                env.get(&name)
                    .cloned()
                    .ok_or_else(|| "unbound polynomial name".into())
            }
            Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() => {
                    let value = n.base10_parse::<u64>().map_err(|e| e.to_string())?;
                    Ok(Term {
                        kind: Kind::Literal,
                        hol: value.to_string(),
                        lo: value,
                        hi: value,
                    })
                }
                _ => Err("unsupported polynomial literal".into()),
            },
            Expr::Unary(_) if args[0].kind == Kind::Cell => Ok(Term {
                kind: Kind::Value,
                hol: args[0].hol.clone(),
                lo: args[0].lo,
                hi: args[0].hi,
            }),
            Expr::Index(_) => {
                if !matches!(args[1].kind, Kind::Index | Kind::Literal) {
                    return Err("non-usize polynomial index".into());
                }
                let (kind, len) = match args[0].kind {
                    Kind::Matrix => (Kind::Value, 4),
                    Kind::Jets => (Kind::Matrix, 3),
                    _ => return Err("indexing non-array".into()),
                };
                if args[1].hi >= len {
                    return Err("polynomial index may exceed array".into());
                }
                Ok(Term {
                    kind,
                    hol: format!("({} ! {})", args[0].hol, args[1].hol),
                    lo: 0,
                    hi: 65536,
                })
            }
            Expr::Binary(b) => {
                let kind =
                    match (args[0].kind, args[1].kind) {
                        (Kind::Index, Kind::Index | Kind::Literal)
                        | (Kind::Literal, Kind::Index) => Kind::Index,
                        (Kind::Value, Kind::Value | Kind::Literal)
                        | (Kind::Literal, Kind::Value) => Kind::Value,
                        (Kind::Literal, Kind::Literal) => Kind::Literal,
                        _ => return Err("mixed polynomial arithmetic".into()),
                    };
                let op = match b.op {
                    BinOp::Add(_) => "+",
                    BinOp::Mul(_) => "*",
                    BinOp::Rem(_) => "mod",
                    BinOp::BitAnd(_) => "AND",
                    _ => return Err("unsupported polynomial operator".into()),
                };
                if matches!(b.op, BinOp::BitAnd(_)) && kind != Kind::Index {
                    return Err("non-index bit operation".into());
                }
                if matches!(b.op, BinOp::Rem(_)) && kind != Kind::Value {
                    return Err("non-value remainder".into());
                }
                let (lo, hi) = match b.op {
                    BinOp::Add(_) => (
                        args[0].lo.checked_add(args[1].lo),
                        args[0].hi.checked_add(args[1].hi),
                    ),
                    BinOp::Mul(_) => (
                        args[0].lo.checked_mul(args[1].lo),
                        args[0].hi.checked_mul(args[1].hi),
                    ),
                    BinOp::BitAnd(_) => (Some(0), Some(args[0].hi.min(args[1].hi))),
                    BinOp::Rem(_) if args[1].lo == 65537 && args[1].hi == 65537 => {
                        (Some(0), Some(args[0].hi.min(65536)))
                    }
                    BinOp::Rem(_) => return Err("unsupported or zero polynomial divisor".into()),
                    _ => return Err("unsupported interval operation".into()),
                };
                Ok(Term {
                    kind,
                    hol: format!("({} {op} {})", args[0].hol, args[1].hol),
                    lo: lo.ok_or("polynomial lower overflow")?,
                    hi: hi.ok_or("polynomial upper overflow")?,
                })
            }
            _ => Err("unsupported polynomial value".into()),
        },
    )
}

fn donor<'a>(
    file: &'a syn::File,
    name: &str,
    types: &[&str],
) -> Result<(&'a syn::ItemFn, Vec<String>), String> {
    let mut fs = file.items.iter().filter_map(|x| match x {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("polynomial function missing")?;
    if fs.next().is_some()
        || !f.attrs.is_empty()
        || !matches!(f.vis, syn::Visibility::Inherited)
        || f.sig.constness.is_some()
        || f.sig.asyncness.is_some()
        || !matches!(f.sig.safety, syn::Safety::Default)
        || f.sig.abi.is_some()
        || f.sig.variadic.is_some()
        || !f.sig.generics.params.is_empty()
        || f.sig.generics.where_clause.is_some()
        || f.sig.inputs.len() != types.len()
    {
        return Err("unsupported polynomial signature".into());
    }
    let mut names = Vec::new();
    for (arg, expected) in f.sig.inputs.iter().zip(types) {
        let FnArg::Typed(arg) = arg else {
            return Err("polynomial receiver".into());
        };
        let expected_type: syn::Type =
            syn::parse_str(expected).map_err(|e| format!("type: {e}"))?;
        if !arg.attrs.is_empty() || *arg.ty != expected_type {
            return Err("polynomial argument type".into());
        }
        let name = binding(&arg.pat)?;
        if names.contains(&name) {
            return Err("duplicate polynomial argument".into());
        }
        names.push(name);
    }
    let out: syn::ReturnType = syn::parse_quote!(-> Matrix);
    if f.sig.output != out {
        return Err("polynomial result type".into());
    }
    Ok((f, names))
}

fn body<'a>(f: &'a syn::ItemFn, env: &mut Bindings) -> Result<&'a Expr, String> {
    let [Stmt::Expr(Expr::Call(call), None)] = f.block.stmts.as_slice() else {
        return Err("expected array constructor".into());
    };
    let expected: syn::Path = syn::parse_quote!(std::array::from_fn);
    if !call.attrs.is_empty()
        || call.args.len() != 1
        || !matches!(call.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path == expected)
    {
        return Err("unsupported array constructor".into());
    }
    let Expr::Closure(c) = &call.args[0] else {
        return Err("expected lane closure".into());
    };
    if !c.attrs.is_empty()
        || c.inputs.len() != 1
        || c.asyncness.is_some()
        || c.constness.is_some()
        || c.capture.is_some()
        || c.lifetimes.is_some()
        || !matches!(c.output, syn::ReturnType::Default)
    {
        return Err("unsupported lane closure".into());
    }
    bind(
        env,
        binding(&c.inputs[0])?,
        Term {
            kind: Kind::Index,
            hol: "i".into(),
            lo: 0,
            hi: 3,
        },
    )?;
    if let Expr::Block(block) = c.body.as_ref() {
        if !block.attrs.is_empty() || block.label.is_some() {
            return Err("unsupported lane block".into());
        }
        let Some((tail, prefix)) = block.block.stmts.split_last() else {
            return Err("empty lane block".into());
        };
        for stmt in prefix {
            let Stmt::Local(local) = stmt else {
                return Err("unsupported lane statement".into());
            };
            if !local.attrs.is_empty() {
                return Err("configured lane local".into());
            }
            let initial = local.init.as_ref().ok_or("uninitialized lane local")?;
            if initial.diverge.is_some() {
                return Err("divergent lane local".into());
            }
            let term = lower(&initial.expr, env)?;
            bind(env, binding(&local.pat)?, term)?;
        }
        let Stmt::Expr(expr, None) = tail else {
            return Err("missing lane output".into());
        };
        Ok(expr)
    } else {
        Ok(&c.body)
    }
}

fn lower_lanes(file: &syn::File) -> Result<String, String> {
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured polynomial source".into());
    }
    super::check_rust_namespace_allow(
        file,
        &[
            "u64",
            "usize",
            "std",
            "Option",
            "Some",
            "None",
            "FnMut",
            "P",
            "ID",
            "Matrix",
            "Jets",
            "power",
            "ordered_power",
            "multiply",
            "evaluate",
            "cauchy",
        ],
        &[
            ("P", "const"),
            ("ID", "const"),
            ("Matrix", "type"),
            ("Jets", "type"),
            ("power", "fn"),
            ("ordered_power", "fn"),
            ("multiply", "fn"),
            ("evaluate", "fn"),
            ("cauchy", "fn"),
        ],
    )?;
    let mut modulus = file.items.iter().filter_map(|item| match item {
        Item::Const(c) if c.ident == "P" => Some(c),
        _ => None,
    });
    let p = modulus.next().ok_or("missing polynomial modulus")?;
    let expected: syn::ItemConst = syn::parse_quote!(
        const P: u64 = 65_537;
    );
    if modulus.next().is_some() || *p != expected {
        return Err("unsupported polynomial modulus".into());
    }
    for (name, ty) in [
        ("Matrix", syn::parse_quote!([u64; 4])),
        ("Jets", syn::parse_quote!([Matrix; 3])),
    ] {
        let mut aliases = file.items.iter().filter_map(|item| match item {
            Item::Type(t) if t.ident == name => Some(t),
            _ => None,
        });
        let alias = aliases.next().ok_or("missing polynomial array alias")?;
        if aliases.next().is_some()
            || !alias.attrs.is_empty()
            || !matches!(alias.vis, syn::Visibility::Inherited)
            || !alias.generics.params.is_empty()
            || *alias.ty != ty
        {
            return Err("unsupported polynomial array alias".into());
        }
    }
    let (multiply, mul_names) = donor(file, "multiply", &["Matrix", "Matrix"])?;
    let mut mul = Bindings::new();
    bind(
        &mut mul,
        mul_names[0].clone(),
        Term {
            kind: Kind::Matrix,
            hol: "a".into(),
            lo: 0,
            hi: 65536,
        },
    )?;
    bind(
        &mut mul,
        mul_names[1].clone(),
        Term {
            kind: Kind::Matrix,
            hol: "b".into(),
            lo: 0,
            hi: 65536,
        },
    )?;
    bind(
        &mut mul,
        "P".into(),
        Term {
            kind: Kind::Value,
            hol: "65537".into(),
            lo: 65537,
            hi: 65537,
        },
    )?;
    let mul_expr = body(multiply, &mut mul)?;
    let mul_result = lower(mul_expr, &mul)?;
    if mul_result.kind != Kind::Value {
        return Err("multiply lane type".into());
    }
    let (evaluate, eval_names) = donor(file, "evaluate", &["&Jets", "u64"])?;
    let mut eval = Bindings::new();
    bind(
        &mut eval,
        eval_names[0].clone(),
        Term {
            kind: Kind::Jets,
            hol: "a".into(),
            lo: 0,
            hi: 65536,
        },
    )?;
    bind(
        &mut eval,
        eval_names[1].clone(),
        Term {
            kind: Kind::Value,
            hol: "z".into(),
            lo: 0,
            hi: 65536,
        },
    )?;
    bind(
        &mut eval,
        "P".into(),
        Term {
            kind: Kind::Value,
            hol: "65537".into(),
            lo: 65537,
            hi: 65537,
        },
    )?;
    let eval_expr = body(evaluate, &mut eval)?;
    let eval_result = lower(eval_expr, &eval)?;
    if eval_result.kind != Kind::Value {
        return Err("evaluate lane type".into());
    }
    Ok(format!(
        r#"definition rust_parent_poly_multiply :: "nat list \<Rightarrow> nat list \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_poly_multiply a b i = {}"
definition rust_parent_poly_evaluate :: "nat list list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_poly_evaluate a z i = {}"
"#,
        mul_result.hol, eval_result.hol
    ))
}

/// Import the two lane functions on their bounded input domain.
pub fn translate_lanes(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    lower_lanes(&file)
}

/// Check a jet donor independently of the power and projection functions.
pub fn translate_jets(source: &str, parent: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    lower_lanes(&file)?;
    super::parent_jets::lower_jets(&file, parent)
}

/// Check the polynomial donor once, sharing the same syntax and array types.
pub fn translate(source: &str, parent: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    Ok(format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        lower_lanes(&file)?,
        super::parent_jets::lower_jets(&file, parent)?,
        cauchy(&file)?,
        super::parent_modpow::translate(&file)?,
        super::parent_matrix_power::translate(&file)?,
        r#"definition rust_pm_sample :: "nat list list \<Rightarrow> nat list list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat list" where
  "rust_pm_sample a b pairs z = rust_pm_power (rust_pm_mul (rust_pm_eval a z) (rust_pm_eval b z)) pairs""#
    ))
}

/// Import only Cauchy admission and the bounded noncancelled lane.
pub fn translate_cauchy(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    lower_lanes(&file)?;
    cauchy(&file)
}

// Cauchy source extraction; called only after the surrounding module has
// passed the same primitive/alias checks as the lane lowering.
fn abstract_power(
    source: &syn::File,
    name: &str,
    first_type: &str,
    result_type: &str,
) -> Result<(), String> {
    let mut found = source.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = found.next().ok_or("missing abstract power")?;
    if found.next().is_some()
        || !f.attrs.is_empty()
        || !matches!(f.vis, syn::Visibility::Inherited)
        || f.sig.constness.is_some()
        || f.sig.asyncness.is_some()
        || !matches!(f.sig.safety, syn::Safety::Default)
        || f.sig.abi.is_some()
        || f.sig.variadic.is_some()
        || !f.sig.generics.params.is_empty()
        || f.sig.generics.where_clause.is_some()
        || f.sig.inputs.len() != 2
    {
        return Err("unsupported abstract power".into());
    }
    let types = [first_type, "usize"];
    for (arg, expected) in f.sig.inputs.iter().zip(types) {
        let FnArg::Typed(arg) = arg else {
            return Err("power receiver".into());
        };
        let ty: syn::Type = syn::parse_str(expected).map_err(|e| format!("power type: {e}"))?;
        let Pat::Ident(pattern) = arg.pat.as_ref() else {
            return Err("power binding".into());
        };
        if !arg.attrs.is_empty()
            || *arg.ty != ty
            || !pattern.attrs.is_empty()
            || pattern.by_ref.is_some()
            || pattern.mutability.is_none()
            || pattern.subpat.is_some()
        {
            return Err("power argument".into());
        }
    }
    let output: syn::Type =
        syn::parse_str(result_type).map_err(|e| format!("power result: {e}"))?;
    if !matches!(&f.sig.output, syn::ReturnType::Type(_, ty) if **ty == output) {
        return Err("power result type".into());
    }
    Ok(())
}

fn cauchy(source: &syn::File) -> Result<String, String> {
    abstract_power(source, "power", "u64", "u64")?;
    abstract_power(source, "ordered_power", "Matrix", "Matrix")?;
    let mut donors = source.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "cauchy" => Some(f),
        _ => None,
    });
    let f = donors.next().ok_or("missing cauchy")?;
    if donors.next().is_some()
        || !f.attrs.is_empty()
        || !matches!(f.vis, syn::Visibility::Inherited)
    {
        return Err("ambiguous cauchy".into());
    }
    let args: Vec<_> = f.sig.inputs.iter().collect();
    let [a, b, pairs, order, cancel] = args.as_slice() else {
        return Err("cauchy parameters".into());
    };
    let (
        FnArg::Typed(a),
        FnArg::Typed(b),
        FnArg::Typed(pairs),
        FnArg::Typed(order),
        FnArg::Typed(cancel),
    ) = (*a, *b, *pairs, *order, *cancel)
    else {
        return Err("cauchy parameter kinds".into());
    };
    let a: syn::Ident = syn::parse_str(&binding(&a.pat)?).map_err(|_| "a binding")?;
    let b: syn::Ident = syn::parse_str(&binding(&b.pat)?).map_err(|_| "b binding")?;
    let pairs: syn::Ident = syn::parse_str(&binding(&pairs.pat)?).map_err(|_| "pairs binding")?;
    let order: syn::Ident = syn::parse_str(&binding(&order.pat)?).map_err(|_| "order binding")?;
    let Pat::Ident(cpat) = cancel.pat.as_ref() else {
        return Err("cancel binding".into());
    };
    if !cpat.attrs.is_empty()
        || cpat.by_ref.is_some()
        || cpat.mutability.is_none()
        || cpat.subpat.is_some()
    {
        return Err("cancel pattern".into());
    }
    let cancel = &cpat.ident;
    let expected: syn::Signature = syn::parse_quote!(fn cauchy(#a: &Jets, #b: &Jets, #pairs: usize, #order: usize, mut #cancel: impl FnMut() -> bool) -> Option<Matrix>);
    let mut signature = f.sig.clone();
    signature.inputs = signature.inputs.into_iter().collect();
    if signature != expected {
        return Err("unsupported cauchy signature".into());
    }
    let [
        Stmt::Local(degree),
        Stmt::Local(size),
        Stmt::Expr(Expr::If(size_guard), None),
        Stmt::Local(root),
        Stmt::Local(inverse),
        Stmt::Expr(Expr::If(root_guard), None),
        Stmt::Local(step),
        Stmt::Local(zw),
        Stmt::Local(sum),
        Stmt::Expr(Expr::ForLoop(samples), None),
        Stmt::Expr(tail, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("cauchy structure".into());
    };
    let (degree_stmt, size_stmt, root_stmt, inverse_stmt, step_stmt, sum_stmt) =
        (degree, size, root, inverse, step, sum);
    let local = |l: &syn::Local| -> Result<syn::Ident, String> {
        syn::parse_str(&binding(&l.pat)?).map_err(|_| "local identifier".into())
    };
    let degree = local(degree)?;
    let size = local(size)?;
    let root = local(root)?;
    let inverse = local(inverse)?;
    let step = local(step)?;
    let Pat::Tuple(zw_pat) = &zw.pat else {
        return Err("cauchy state pair".into());
    };
    if !zw_pat.attrs.is_empty() {
        return Err("configured cauchy state".into());
    }
    let zw_names: Vec<_> = zw_pat.elems.iter().collect();
    let [z_pat, weight_pat] = zw_names.as_slice() else {
        return Err("cauchy state variables".into());
    };
    let (Pat::Ident(z), Pat::Ident(weight)) = (*z_pat, *weight_pat) else {
        return Err("cauchy state bindings".into());
    };
    if z.mutability.is_none()
        || weight.mutability.is_none()
        || z.by_ref.is_some()
        || weight.by_ref.is_some()
        || z.subpat.is_some()
        || weight.subpat.is_some()
        || !z.attrs.is_empty()
        || !weight.attrs.is_empty()
    {
        return Err("cauchy state pattern".into());
    }
    let z = &z.ident;
    let weight = &weight.ident;
    let Pat::Ident(sum_pat) = &sum.pat else {
        return Err("sum pattern".into());
    };
    if sum_pat.mutability.is_none()
        || sum_pat.by_ref.is_some()
        || sum_pat.subpat.is_some()
        || !sum_pat.attrs.is_empty()
    {
        return Err("sum binding".into());
    }
    let sum = &sum_pat.ident;
    let sample: syn::Ident =
        syn::parse_str(&binding(&samples.pat)?).map_err(|_| "sample identifier")?;
    let names = [
        &a, &b, &pairs, &order, cancel, &degree, &size, &root, &inverse, &step, z, weight, sum,
        &sample,
    ];
    for i in 0..names.len() {
        if names[i + 1..].contains(&names[i])
            || [
                "P",
                "usize",
                "u64",
                "Option",
                "Some",
                "None",
                "FnMut",
                "power",
                "multiply",
                "evaluate",
                "ordered_power",
            ]
            .iter()
            .any(|x| names[i] == *x)
        {
            return Err("cauchy binding shadow".into());
        }
    }
    let expected_degree: Stmt = syn::parse_quote!(let #degree = #pairs.checked_mul(4)?;);
    let expected_size: Stmt =
        syn::parse_quote!(let #size = #degree.checked_add(1)?.checked_next_power_of_two()?;);
    let expected_size_guard: syn::ExprIf =
        syn::parse_quote!(if !(2..=65536).contains(&#size) || #order > #degree { return None; });
    let expected_root: Stmt = syn::parse_quote!(let #root = power(3, 65536 / #size););
    let expected_inverse: Stmt =
        syn::parse_quote!(let #inverse = power(u64::try_from(#size).ok()?, 65535););
    let expected_root_guard: syn::ExprIf = syn::parse_quote!(if power(#root, #size) != 1 || power(#root, #size / 2) != P - 1 || u64::try_from(#size).ok()? * #inverse % P != 1 { return None; });
    let expected_step: Stmt = syn::parse_quote!(let #step = power(#root, #size - #order););
    let expected_zw: Stmt = syn::parse_quote!(let (mut #z, mut #weight) = (1, 1););
    let expected_sum: Stmt = syn::parse_quote!(let mut #sum = [0; 4];);
    let expected_range: Expr = syn::parse_quote!(0..#size);
    if Stmt::Local(degree_stmt.clone()) != expected_degree
        || Stmt::Local(size_stmt.clone()) != expected_size
        || *size_guard != expected_size_guard
        || Stmt::Local(root_stmt.clone()) != expected_root
        || Stmt::Local(inverse_stmt.clone()) != expected_inverse
        || *root_guard != expected_root_guard
        || Stmt::Local(step_stmt.clone()) != expected_step
        || Stmt::Local(zw.clone()) != expected_zw
        || Stmt::Local(sum_stmt.clone()) != expected_sum
        || !samples.attrs.is_empty()
        || samples.label.is_some()
        || *samples.expr != expected_range
    {
        return Err("unsupported cauchy admission".into());
    }
    let [
        Stmt::Expr(Expr::If(cancel_if), None),
        Stmt::Local(value),
        Stmt::Expr(Expr::ForLoop(accumulation), None),
        Stmt::Expr(Expr::Assign(z_assign), Some(_)),
        Stmt::Expr(Expr::Assign(weight_assign), Some(_)),
    ] = samples.body.stmts.as_slice()
    else {
        return Err("cauchy sample body".into());
    };
    let value_stmt = value;
    let value = local(value)?;
    let Pat::Tuple(pair) = accumulation.pat.as_ref() else {
        return Err("accumulator pattern".into());
    };
    if !pair.attrs.is_empty() {
        return Err("configured accumulator pair".into());
    }
    let pair_names: Vec<_> = pair.elems.iter().collect();
    let [slot, entry] = pair_names.as_slice() else {
        return Err("accumulator pair".into());
    };
    let slot: syn::Ident = syn::parse_str(&binding(slot)?).map_err(|_| "slot name")?;
    let entry: syn::Ident = syn::parse_str(&binding(entry)?).map_err(|_| "entry name")?;
    if slot == entry
        || names
            .iter()
            .any(|n| **n == slot || **n == entry || **n == value)
        || value == slot
        || value == entry
    {
        return Err("cauchy loop shadow".into());
    }
    let expected_cancel: syn::ExprIf =
        syn::parse_quote!(if #sample % 64 == 0 && #cancel() { return None; });
    let expected_value: Stmt = syn::parse_quote!(let #value = ordered_power(multiply(evaluate(#a, #z), evaluate(#b, #z)), #pairs););
    let expected_iterator: Expr = syn::parse_quote!(#sum.iter_mut().zip(#value));
    let [Stmt::Expr(Expr::Assign(acc_assign), Some(_))] = accumulation.body.stmts.as_slice() else {
        return Err("cauchy accumulation body".into());
    };
    let expected_acc_lhs: Expr = syn::parse_quote!(*#slot);
    let expected_z_lhs: Expr = syn::parse_quote!(#z);
    let expected_weight_lhs: Expr = syn::parse_quote!(#weight);
    if *cancel_if != expected_cancel
        || Stmt::Local(value_stmt.clone()) != expected_value
        || !accumulation.attrs.is_empty()
        || accumulation.label.is_some()
        || *accumulation.expr != expected_iterator
        || !acc_assign.attrs.is_empty()
        || *acc_assign.left != expected_acc_lhs
        || !z_assign.attrs.is_empty()
        || *z_assign.left != expected_z_lhs
        || !weight_assign.attrs.is_empty()
        || *weight_assign.left != expected_weight_lhs
    {
        return Err("unsupported cauchy sample control".into());
    }
    let Expr::Call(tail_call) = tail else {
        return Err("cauchy result".into());
    };
    let Expr::MethodCall(map) = tail_call.args.first().ok_or("missing cauchy map")? else {
        return Err("cauchy map".into());
    };
    let Expr::Closure(closure) = map.args.first().ok_or("missing map closure")? else {
        return Err("cauchy map closure".into());
    };
    let output: syn::Ident =
        syn::parse_str(&binding(closure.inputs.first().ok_or("map binding")?)?)
            .map_err(|_| "map name")?;
    if names.iter().any(|n| **n == output) || output == slot || output == entry || output == value {
        return Err("map binding shadow".into());
    }
    let expected_tail: Expr = syn::parse_quote!(Some(#sum.map(|#output| #output * #inverse % P)));
    if *tail != expected_tail {
        return Err("unsupported cauchy result map".into());
    }
    let mut env = Bindings::new();
    for (name, hol, kind) in [
        (&slot, "accum_nat", Kind::Cell),
        (&entry, "entry", Kind::Value),
        (weight, "wt_nat", Kind::Value),
        (z, "z", Kind::Value),
        (&root, "w_nat", Kind::Value),
        (&step, "stride_nat", Kind::Value),
    ] {
        bind(
            &mut env,
            name.to_string(),
            Term {
                kind,
                hol: hol.into(),
                lo: 0,
                hi: 65536,
            },
        )?;
    }
    bind(
        &mut env,
        "P".into(),
        Term {
            kind: Kind::Value,
            hol: "65537".into(),
            lo: 65537,
            hi: 65537,
        },
    )?;
    let acc = lower(&acc_assign.right, &env)?;
    let z_next = lower(&z_assign.right, &env)?;
    let weight_next = lower(&weight_assign.right, &env)?;
    if acc.kind != Kind::Value || z_next.kind != Kind::Value || weight_next.kind != Kind::Value {
        return Err("cauchy step types".into());
    }
    let mut finish_env = Bindings::new();
    bind(
        &mut finish_env,
        output.to_string(),
        Term {
            kind: Kind::Value,
            hol: "accum_nat".into(),
            lo: 0,
            hi: 65536,
        },
    )?;
    bind(
        &mut finish_env,
        inverse.to_string(),
        Term {
            kind: Kind::Value,
            hol: "inv_nat".into(),
            lo: 0,
            hi: 65536,
        },
    )?;
    bind(
        &mut finish_env,
        "P".into(),
        Term {
            kind: Kind::Value,
            hol: "65537".into(),
            lo: 65537,
            hi: 65537,
        },
    )?;
    let finish = lower(&closure.body, &finish_env)?;
    if finish.kind != Kind::Value {
        return Err("cauchy finish type".into());
    }
    Ok(format!(
        r#"definition rust_parent_cauchy_size_guard :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_parent_cauchy_size_guard max_deg sample_count d_nat = (2 \<le> sample_count \<and> sample_count \<le> 65536 \<and> d_nat \<le> max_deg)"
definition rust_parent_cauchy_root_guard :: "(nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_parent_cauchy_root_guard pw_fn w_nat sample_count inv_nat = (pw_fn w_nat sample_count = 1 \<and> pw_fn w_nat (sample_count div 2) = 65536 \<and> sample_count * inv_nat mod 65537 = 1)"
definition rust_parent_cauchy_accumulate :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_cauchy_accumulate accum_nat wt_nat entry = {}"
definition rust_parent_cauchy_advance_z :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_cauchy_advance_z z w_nat = {}"
definition rust_parent_cauchy_advance_weight :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_cauchy_advance_weight wt_nat stride_nat = {}"
definition rust_parent_cauchy_finish :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_cauchy_finish accum_nat inv_nat = {}"
primrec rust_parent_cauchy_lane :: "(nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<times> nat \<times> nat" where
  "rust_parent_cauchy_lane eval_fn w_nat stride_nat 0 = (0, 1, 1)"
| "rust_parent_cauchy_lane eval_fn w_nat stride_nat (Suc i) = (let (accum_nat,z,wt_nat) = rust_parent_cauchy_lane eval_fn w_nat stride_nat i in (rust_parent_cauchy_accumulate accum_nat wt_nat (eval_fn z), rust_parent_cauchy_advance_z z w_nat, rust_parent_cauchy_advance_weight wt_nat stride_nat))"
"#,
        acc.hol, z_next.hol, weight_next.hol, finish.hol
    ))
}
