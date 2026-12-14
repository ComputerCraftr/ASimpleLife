//! Source-linked lowering of the 64 tick-six observations into three jets.
use std::collections::BTreeMap;
use syn::{BinOp, Expr, FnArg, Item, Pat, Stmt};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Natural,
    Boolean,
}
#[derive(Clone)]
struct Term {
    kind: Kind,
    hol: String,
    lo: u64,
    hi: u64,
}

fn name(pat: &Pat, mutable: bool) -> Result<syn::Ident, String> {
    match pat {
        Pat::Ident(p)
            if p.attrs.is_empty()
                && p.by_ref.is_none()
                && p.subpat.is_none()
                && p.mutability.is_some() == mutable =>
        {
            Ok(p.ident.clone())
        }
        _ => Err("unsupported jet binding".into()),
    }
}

fn lower(expr: &Expr, env: &BTreeMap<String, Term>) -> Result<Term, String> {
    super::lower_expression::<Term>(
        expr,
        |e| {
            Ok(match e {
                Expr::Paren(p) if p.attrs.is_empty() => vec![p.expr.as_ref()],
                Expr::Binary(b) if b.attrs.is_empty() => vec![b.left.as_ref(), b.right.as_ref()],
                Expr::Call(c) if c.attrs.is_empty() && c.args.len() == 1 => vec![&c.args[0]],
                Expr::Path(_) | Expr::Lit(_) => vec![],
                _ => return Err("unsupported jet expression".into()),
            })
        },
        |e, args| match e {
            Expr::Paren(_) => Ok(args[0].clone()),
            Expr::Path(p)
                if p.attrs.is_empty() && p.qself.is_none() && p.path.leading_colon.is_none() =>
            {
                let id = p.path.get_ident().ok_or("jet path")?.to_string();
                env.get(&id)
                    .cloned()
                    .ok_or_else(|| "unbound jet name".into())
            }
            Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() => {
                    let v = n.base10_parse::<u64>().map_err(|e| e.to_string())?;
                    Ok(Term {
                        kind: Kind::Natural,
                        hol: v.to_string(),
                        lo: v,
                        hi: v,
                    })
                }
                _ => Err("unsupported jet literal".into()),
            },
            Expr::Call(c) => {
                let expected: syn::Path = syn::parse_quote!(u64::from);
                if !matches!(c.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path == expected)
                    || args[0].kind != Kind::Boolean
                {
                    return Err("unsupported jet widening".into());
                }
                Ok(Term {
                    kind: Kind::Natural,
                    hol: format!("(if {} then 1 else 0)", args[0].hol),
                    lo: 0,
                    hi: 1,
                })
            }
            Expr::Binary(b) => {
                if matches!(b.op, BinOp::And(_))
                    && args[0].kind == Kind::Boolean
                    && args[1].kind == Kind::Boolean
                {
                    return Ok(Term {
                        kind: Kind::Boolean,
                        hol: format!("({} \\<and> {})", args[0].hol, args[1].hol),
                        lo: 0,
                        hi: 1,
                    });
                }
                if args[0].kind != Kind::Natural || args[1].kind != Kind::Natural {
                    return Err("mixed jet arithmetic".into());
                }
                let (hol, lo, hi) = match b.op {
                    BinOp::Add(_) => (
                        format!("({} + {})", args[0].hol, args[1].hol),
                        args[0].lo.checked_add(args[1].lo),
                        args[0].hi.checked_add(args[1].hi),
                    ),
                    BinOp::Mul(_) => (
                        format!("({} * {})", args[0].hol, args[1].hol),
                        args[0].lo.checked_mul(args[1].lo),
                        args[0].hi.checked_mul(args[1].hi),
                    ),
                    BinOp::Shr(_) if args[1].lo == args[1].hi && args[1].hi < 64 => {
                        let shift = u32::try_from(args[1].hi).map_err(|_| "shift width")?;
                        let divisor = 1_u64.checked_shl(shift).ok_or("shift overflow")?;
                        (
                            format!("({} div {divisor})", args[0].hol),
                            Some(args[0].lo / divisor),
                            Some(args[0].hi / divisor),
                        )
                    }
                    BinOp::BitAnd(_) if args[1].lo == 1 && args[1].hi == 1 => (
                        format!("({} mod 2)", args[0].hol),
                        Some(0),
                        Some(args[0].hi.min(1)),
                    ),
                    _ => return Err("unsupported jet arithmetic".into()),
                };
                Ok(Term {
                    kind: Kind::Natural,
                    hol,
                    lo: lo.ok_or("jet lower overflow")?,
                    hi: hi.ok_or("jet upper overflow")?,
                })
            }
            _ => Err("unsupported jet value".into()),
        },
    )
}

fn row_index(expr: &Expr, result: &syn::Ident, entry: &syn::Ident) -> Result<usize, String> {
    let Expr::Index(column) = expr else {
        return Err("jet output column".into());
    };
    let Expr::Index(row) = column.expr.as_ref() else {
        return Err("jet output row".into());
    };
    if !column.attrs.is_empty()
        || !row.attrs.is_empty()
        || !matches!(column.index.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(entry))
        || !matches!(row.expr.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(result))
    {
        return Err("jet output target".into());
    }
    match row.index.as_ref() {
        Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
            syn::Lit::Int(n) if n.suffix().is_empty() => {
                n.base10_parse::<usize>().map_err(|e| e.to_string())
            }
            _ => Err("jet row literal".into()),
        },
        _ => Err("jet row index".into()),
    }
}

pub(super) fn lower_jets(file: &syn::File, parent: &str) -> Result<String, String> {
    let imported: Vec<_> = file
        .items
        .iter()
        .filter_map(|x| match x {
            Item::Use(u) => Some(u),
            _ => None,
        })
        .collect();
    let expected_import: syn::ItemUse = syn::parse_quote!(
        use super::marked_parent::{MarkedParent, MarkedParentHandle, ParentAction};
    );
    if imported != [&expected_import] {
        return Err("jet parent action import".into());
    }
    let parent_file = syn::parse_file(parent).map_err(|e| e.to_string())?;
    super::check_rust_namespace_allow(
        &parent_file,
        &["ParentAction", "bool", "u64", "usize"],
        &[("ParentAction", "struct")],
    )?;
    let mut structures = parent_file.items.iter().filter_map(|x| match x {
        Item::Struct(s) if s.ident == "ParentAction" => Some(s),
        _ => None,
    });
    let action = structures.next().ok_or("missing parent action")?;
    if structures.next().is_some()
        || action
            .attrs
            .iter()
            .any(|a| a.path().is_ident("cfg") || a.path().is_ident("cfg_attr"))
        || !action.generics.params.is_empty()
        || action.generics.where_clause.is_some()
    {
        return Err("configured parent action".into());
    }
    let mut case_fields = action
        .fields
        .iter()
        .filter(|field| field.ident.as_ref().is_some_and(|id| id == "cases"));
    let case_field = case_fields.next().ok_or("missing parent cases")?;
    let case_type: syn::Type = syn::parse_quote!([[[bool; 2]; 3]; 64]);
    if case_fields.next().is_some() || !case_field.attrs.is_empty() || case_field.ty != case_type {
        return Err("unsupported parent cases".into());
    }
    let mut functions = file.items.iter().filter_map(|x| match x {
        Item::Fn(f) if f.sig.ident == "jets" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("missing jets")?;
    if functions.next().is_some()
        || !f.attrs.is_empty()
        || !matches!(f.vis, syn::Visibility::Inherited)
    {
        return Err("ambiguous jets".into());
    }
    let inputs: Vec<_> = f.sig.inputs.iter().collect();
    let [input] = inputs.as_slice() else {
        return Err("jets parameter".into());
    };
    let FnArg::Typed(child) = *input else {
        return Err("jets parameter kind".into());
    };
    let child = name(&child.pat, false)?;
    let expected_signature: syn::Signature =
        syn::parse_quote!(fn jets(#child: &ParentAction) -> Jets);
    let mut signature = f.sig.clone();
    signature.inputs = signature.inputs.into_iter().collect();
    if signature != expected_signature {
        return Err("jets signature".into());
    }
    let [
        Stmt::Local(initial),
        Stmt::Expr(Expr::ForLoop(loop_), None),
        Stmt::Expr(tail, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("jets body".into());
    };
    let result = name(&initial.pat, true)?;
    let expected_initial: Stmt = syn::parse_quote!(let mut #result = [[0; 4]; 3];);
    let expected_tail: Expr = syn::parse_quote!(#result);
    let Pat::Tuple(loop_bindings) = loop_.pat.as_ref() else {
        return Err("jets loop bindings".into());
    };
    let loop_items: Vec<_> = loop_bindings.elems.iter().collect();
    let [i, case] = loop_items.as_slice() else {
        return Err("jets loop pair".into());
    };
    let i = name(i, false)?;
    let case = name(case, false)?;
    let expected_iter: Expr = syn::parse_quote!(#child.cases.iter().enumerate());
    if Stmt::Local(initial.clone()) != expected_initial
        || *tail != expected_tail
        || !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !loop_bindings.attrs.is_empty()
        || *loop_.expr != expected_iter
    {
        return Err("unsupported jets loop".into());
    }
    let [
        Stmt::Local(entry),
        Stmt::Local(observation),
        increment0,
        increment1,
        increment2,
    ] = loop_.body.stmts.as_slice()
    else {
        return Err("jets loop body".into());
    };
    let entry_name = name(&entry.pat, false)?;
    let entry_init = entry.init.as_ref().ok_or("uninitialized jet entry")?;
    if !entry.attrs.is_empty() || entry_init.diverge.is_some() {
        return Err("configured jet entry".into());
    }
    let Pat::Slice(pair) = &observation.pat else {
        return Err("jet observation pair".into());
    };
    let pair_items: Vec<_> = pair.elems.iter().collect();
    let [x, y] = pair_items.as_slice() else {
        return Err("jet pair length".into());
    };
    let x = name(x, false)?;
    let y = name(y, false)?;
    let expected_case: Expr = syn::parse_quote!(#case[2]);
    if !observation.attrs.is_empty()
        || !pair.attrs.is_empty()
        || observation
            .init
            .as_ref()
            .is_none_or(|init| init.diverge.is_some() || *init.expr != expected_case)
    {
        return Err("jet observation index".into());
    }
    let names = [&child, &result, &i, &case, &entry_name, &x, &y];
    for index in 0..names.len() {
        if names[index + 1..].contains(&names[index])
            || ["u64", "usize", "bool", "ParentAction", "Jets"]
                .iter()
                .any(|r| names[index] == *r)
        {
            return Err("jet binding shadow".into());
        }
    }
    let mut env = BTreeMap::new();
    env.insert(
        i.to_string(),
        Term {
            kind: Kind::Natural,
            hol: "i".into(),
            lo: 0,
            hi: 63,
        },
    );
    env.insert(
        x.to_string(),
        Term {
            kind: Kind::Boolean,
            hol: "(fst xy)".into(),
            lo: 0,
            hi: 1,
        },
    );
    env.insert(
        y.to_string(),
        Term {
            kind: Kind::Boolean,
            hol: "(snd xy)".into(),
            lo: 0,
            hi: 1,
        },
    );
    let lane = lower(&entry_init.expr, &env)?;
    if lane.kind != Kind::Natural || lane.hi >= 4 {
        return Err("jet lane may be out of bounds".into());
    }
    let mut terms = Vec::new();
    for (expected_row, statement) in [increment0, increment1, increment2].into_iter().enumerate() {
        let Stmt::Expr(Expr::Binary(assignment), Some(_)) = statement else {
            return Err("jet increment statement".into());
        };
        if !assignment.attrs.is_empty()
            || !matches!(assignment.op, BinOp::AddAssign(_))
            || row_index(&assignment.left, &result, &entry_name)? != expected_row
        {
            return Err("jet increment target".into());
        }
        let term = lower(&assignment.right, &env)?;
        if term.kind != Kind::Natural || term.hi.checked_mul(64).is_none() {
            return Err("jet increment overflow".into());
        }
        terms.push(term.hol);
    }
    Ok(format!(
        r#"definition rust_parent_case_lane :: "nat \<Rightarrow> nat" where
  "rust_parent_case_lane i = {}"
definition rust_parent_case_term :: "nat \<Rightarrow> bool \<times> bool \<Rightarrow> nat" where
  "rust_parent_case_term k xy = (if k = 0 then {} else if k = 1 then {} else if k = 2 then {} else 0)"
definition rust_parent_jets :: "(bool \<times> bool) list \<Rightarrow> nat list list" where
  "rust_parent_jets cases = map (\<lambda>k. map (\<lambda>lane. \<Sum>i<length cases. if rust_parent_case_lane i = lane then rust_parent_case_term k (cases ! i) else 0) [0..<4]) [0..<3]"
"#,
        lane.hol, terms[0], terms[1], terms[2]
    ))
}
