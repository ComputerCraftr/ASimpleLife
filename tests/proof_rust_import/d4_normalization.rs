//! Bounded interpreter for the supported normalization-table Rust AST.
use std::collections::BTreeMap;
use syn::{BinOp, Expr, Item, Lit, Pat, Stmt};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Width {
    Infer,
    U8,
    Usize,
    Enum,
}
#[derive(Clone, Copy)]
enum Value {
    Num(u64, Width),
    Bool(bool),
    All,
}

fn number(value: Value) -> Result<(u64, Width), String> {
    match value {
        Value::Num(n, width) => Ok((n, width)),
        _ => Err("expected integer".into()),
    }
}
fn boolean(value: Value) -> Result<bool, String> {
    match value {
        Value::Bool(value) => Ok(value),
        _ => Err("expected boolean".into()),
    }
}
fn unify(a: Width, b: Width) -> Result<Width, String> {
    if a == Width::Infer {
        Ok(b)
    } else if b == Width::Infer || a == b {
        Ok(a)
    } else {
        Err("integer type mismatch".into())
    }
}
fn checked(n: u64, width: Width) -> Result<Value, String> {
    match width {
        Width::U8 if n > 255 => Err("u8 overflow".into()),
        Width::Enum => Err("enum arithmetic".into()),
        _ => Ok(Value::Num(n, width)),
    }
}
fn int(
    expr: &Expr,
    vars: &BTreeMap<String, Value>,
    all: &[u8; 8],
    compose: &[[u8; 8]; 8],
    invalid: u8,
) -> Result<Value, String> {
    super::lower_expression(
        expr,
        |e| match e {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&*p.expr]),
            Expr::Cast(c) if c.attrs.is_empty() => Ok(vec![&*c.expr]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&*b.left, &*b.right]),
            Expr::Index(i) if i.attrs.is_empty() => Ok(vec![&*i.expr, &*i.index]),
            Expr::MethodCall(m)
                if m.attrs.is_empty()
                    && m.method == "then"
                    && m.args.len() == 1
                    && m.turbofish.is_none() =>
            {
                Ok(vec![&*m.receiver, &m.args[0]])
            }
            Expr::Path(p) if p.attrs.is_empty() => Ok(vec![]),
            Expr::Lit(l) if l.attrs.is_empty() => Ok(vec![]),
            _ => Err("unsupported normalization expression".into()),
        },
        |e, v| match e {
            Expr::Paren(_) => Ok(v[0]),
            Expr::Path(p) if p.qself.is_none() && p.path.leading_colon.is_none() => {
                if p.path.is_ident("INVALID_FRAME") {
                    return Ok(Value::Num(u64::from(invalid), Width::U8));
                }
                if p.path.segments.len() == 2
                    && p.path.segments[0].ident == "Symmetry"
                    && p.path.segments[1].ident == "ALL"
                    && p.path
                        .segments
                        .iter()
                        .all(|s| matches!(s.arguments, syn::PathArguments::None))
                {
                    return Ok(Value::All);
                }
                if p.path.segments.len() != 1
                    || !matches!(p.path.segments[0].arguments, syn::PathArguments::None)
                {
                    return Err("unsupported normalization path".into());
                }
                vars.get(&p.path.segments[0].ident.to_string())
                    .copied()
                    .ok_or_else(|| "unknown normalization variable".into())
            }
            Expr::Lit(l) => match &l.lit {
                Lit::Bool(b) => Ok(Value::Bool(b.value)),
                Lit::Int(n) => {
                    let width = match n.suffix() {
                        "" => Width::Infer,
                        "u8" => Width::U8,
                        "usize" => Width::Usize,
                        _ => return Err("unsupported normalization integer type".into()),
                    };
                    checked(n.base10_parse::<u64>().map_err(|e| e.to_string())?, width)
                }
                _ => Err("unsupported normalization literal".into()),
            },
            Expr::Index(_) => {
                let (index, width) = number(v[1])?;
                if !matches!(width, Width::Usize | Width::Infer) {
                    return Err("invalid ALL index type".into());
                }
                let Value::All = v[0] else {
                    return Err("unsupported indexed value".into());
                };
                let index = usize::try_from(index).map_err(|_| "index overflow")?;
                Ok(Value::Num(
                    u64::from(*all.get(index).ok_or("ALL index out of bounds")?),
                    Width::Enum,
                ))
            }
            Expr::MethodCall(_) => {
                let (a, aw) = number(v[0])?;
                let (b, bw) = number(v[1])?;
                if aw != Width::Enum || bw != Width::Enum {
                    return Err("invalid then arguments".into());
                }
                let a = usize::try_from(a).map_err(|_| "enum index")?;
                let b = usize::try_from(b).map_err(|_| "enum index")?;
                Ok(Value::Num(
                    u64::from(
                        *compose
                            .get(a)
                            .and_then(|row| row.get(b))
                            .ok_or("enum index out of bounds")?,
                    ),
                    Width::Enum,
                ))
            }
            Expr::Cast(c) => {
                let (n, _) = number(v[0])?;
                match c.ty.as_ref() {
                    syn::Type::Path(p) if p.path.is_ident("usize") => {
                        Ok(Value::Num(n, Width::Usize))
                    }
                    syn::Type::Path(p) if p.path.is_ident("u8") => {
                        Ok(Value::Num(n & 255, Width::U8))
                    }
                    _ => Err("unsupported normalization cast".into()),
                }
            }
            Expr::Binary(b) => {
                if matches!(b.op, BinOp::And(_)) {
                    let left = boolean(v[0])?;
                    let right = boolean(v[1])?;
                    return Ok(Value::Bool(left && right));
                }
                let (x, a) = number(v[0])?;
                let (y, d) = number(v[1])?;
                let width = if matches!(b.op, BinOp::Shl(_)) {
                    if a == Width::Infer { d } else { a }
                } else {
                    unify(a, d)?
                };
                match b.op {
                    BinOp::Lt(_) => Ok(Value::Bool(x < y)),
                    BinOp::Eq(_) => Ok(Value::Bool(x == y)),
                    BinOp::Ne(_) => Ok(Value::Bool(x != y)),
                    BinOp::BitAnd(_) => checked(x & y, width),
                    BinOp::Add(_) => checked(x.checked_add(y).ok_or("integer overflow")?, width),
                    BinOp::Shl(_) => {
                        let bits = if width == Width::U8 { 8 } else { 64 };
                        if y >= bits {
                            return Err("shift out of range".into());
                        }
                        checked(
                            x.checked_shl(u32::try_from(y).map_err(|_| "shift")?)
                                .ok_or("shift")?,
                            width,
                        )
                    }
                    _ => Err("unsupported normalization binary operation".into()),
                }
            }
            _ => Err("unsupported normalization expression result".into()),
        },
    )
}

enum Task<'a> {
    Stmt(&'a Stmt),
    Loop(&'a syn::ExprWhile),
}

/// Execute only supported source AST; every branch, bound and table write comes
/// from the donor. Unsupported instructions and out-of-domain arithmetic fail.
pub fn import_normalization(source: &str, symmetry: &str) -> Result<[[u8; 8]; 256], String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file
        .attrs
        .iter()
        .any(|attribute| !attribute.path().is_ident("doc"))
    {
        return Err("unsupported occurrence file attributes".into());
    }
    let expected_use: syn::ItemUse = syn::parse_quote!(
        use super::Symmetry;
    );
    use quote::ToTokens;
    if file.items.iter().filter(|item| matches!(item, Item::Use(u) if u.to_token_stream().to_string() == expected_use.to_token_stream().to_string())).count() != 1 {
        return Err("missing unique occurrence symmetry import".into());
    }
    let constants: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Const(c) if c.ident == "INVALID_FRAME" => Some(c),
            _ => None,
        })
        .collect();
    let [sentinel] = constants.as_slice() else {
        return Err("ambiguous invalid frame constant".into());
    };
    if !sentinel.attrs.is_empty()
        || !matches!(sentinel.vis, syn::Visibility::Inherited)
        || !matches!(sentinel.expr.as_ref(), Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit, Lit::Int(_)))
        || !matches!(sentinel.ty.as_ref(), syn::Type::Path(p) if p.path.is_ident("u8"))
    {
        return Err("invalid frame type".into());
    }
    let vars = BTreeMap::new();
    let all = super::d4_composition::import_all(symmetry)?;
    let composition = super::d4_composition::import_composition(symmetry)?;
    let (n, _) = number(int(&sentinel.expr, &vars, &all, &composition, 0)?)?;
    let invalid = u8::try_from(n).map_err(|_| "invalid frame range")?;
    let functions: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == "normalization_table" => Some(f),
            _ => None,
        })
        .collect();
    let [function] = functions.as_slice() else {
        return Err("ambiguous normalization function".into());
    };
    let signature: syn::Signature =
        syn::parse_quote!(const fn normalization_table() -> [[u8; 8]; 256]);
    if !function.attrs.is_empty()
        || function.sig.to_token_stream().to_string() != signature.to_token_stream().to_string()
        || !matches!(function.vis, syn::Visibility::Inherited)
    {
        return Err("unsupported normalization signature".into());
    }
    // Exact binding to the evaluated function, with no alternate table source.
    let bindings: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Const(c) if c.ident == "NORMALIZED_FRAME" => Some(c),
            _ => None,
        })
        .collect();
    let [binding] = bindings.as_slice() else {
        return Err("ambiguous normalized-frame binding".into());
    };
    let expected_type: syn::Type = syn::parse_quote!([[u8; 8]; 256]);
    let expected_call: syn::Expr = syn::parse_quote!(normalization_table());
    if !binding.attrs.is_empty()
        || binding.ty.to_token_stream().to_string() != expected_type.to_token_stream().to_string()
        || binding.expr.to_token_stream().to_string() != expected_call.to_token_stream().to_string()
    {
        return Err("unsupported normalized-frame binding".into());
    }
    let Some(Stmt::Expr(Expr::Path(returned), None)) = function.block.stmts.last() else {
        return Err("missing table return".into());
    };
    if returned.path.segments.len() != 1
        || !returned.attrs.is_empty()
        || !matches!(
            returned.path.segments[0].arguments,
            syn::PathArguments::None
        )
        || returned.qself.is_some()
        || returned.path.leading_colon.is_some()
    {
        return Err("unsupported table return".into());
    }
    let table_name = returned.path.segments[0].ident.to_string();
    let mut table = [[0_u8; 8]; 256];
    let mut initialized = false;
    let mut vars = BTreeMap::<String, Value>::new();
    let mut sites = BTreeMap::<String, (*const syn::Local, bool)>::new();
    let mut tasks: Vec<_> = function.block.stmts[..function.block.stmts.len() - 1]
        .iter()
        .rev()
        .map(Task::Stmt)
        .collect();
    let mut steps = 0_usize;
    while let Some(task) = tasks.pop() {
        steps += 1;
        if steps > 2_000_000 || tasks.len() > 4096 {
            return Err("normalization execution bound exceeded".into());
        }
        match task {
            Task::Loop(w) => {
                if !w.attrs.is_empty() || w.label.is_some() {
                    return Err("unsupported loop".into());
                }
                if boolean(int(&w.cond, &vars, &all, &composition, invalid)?)? {
                    tasks.push(Task::Loop(w));
                    tasks.extend(w.body.stmts.iter().rev().map(Task::Stmt));
                }
            }
            Task::Stmt(Stmt::Local(local)) => {
                if !local.attrs.is_empty() {
                    return Err("configured normalization local".into());
                }
                let Pat::Ident(id) = &local.pat else {
                    return Err("unsupported normalization local pattern".into());
                };
                if id.by_ref.is_some() || id.subpat.is_some() || !id.attrs.is_empty() {
                    return Err("unsupported local binding".into());
                }
                let name = id.ident.to_string();
                if name == "INVALID_FRAME" || name == "Symmetry" {
                    return Err("reserved normalization binding".into());
                }
                let site = std::ptr::from_ref(local);
                if let Some((old, _)) = sites.insert(name.clone(), (site, id.mutability.is_some()))
                    && old != site
                {
                    return Err("shadowed normalization binding".into());
                }
                let init = local
                    .init
                    .as_ref()
                    .ok_or("uninitialized normalization local")?;
                if init.diverge.is_some() {
                    return Err("unsupported local else".into());
                }
                if name == table_name {
                    if initialized {
                        return Err("table initialized twice".into());
                    }
                    let Expr::Repeat(outer) = init.expr.as_ref() else {
                        return Err("unsupported table initialization".into());
                    };
                    if !outer.attrs.is_empty() {
                        return Err("configured table repeat".into());
                    }
                    let Expr::Repeat(inner) = outer.expr.as_ref() else {
                        return Err("unsupported table rows".into());
                    };
                    if !inner.attrs.is_empty() {
                        return Err("configured table row".into());
                    }
                    let (rows, _) = number(int(&outer.len, &vars, &all, &composition, invalid)?)?;
                    let (cols, _) = number(int(&inner.len, &vars, &all, &composition, invalid)?)?;
                    let (value, width) =
                        number(int(&inner.expr, &vars, &all, &composition, invalid)?)?;
                    if rows != 256 || cols != 8 || !matches!(width, Width::U8 | Width::Infer) {
                        return Err("unsupported table dimensions".into());
                    }
                    table = [[u8::try_from(value).map_err(|_| "table value overflow")?; 8]; 256];
                    initialized = true;
                } else {
                    let value = int(&init.expr, &vars, &all, &composition, invalid)?;
                    // Unsuffixed loop counters in this subset are constrained by ALL indexing.
                    let value = match value {
                        Value::Num(n, Width::Infer) => Value::Num(n, Width::Usize),
                        value => value,
                    };
                    vars.insert(name, value);
                }
            }
            Task::Stmt(Stmt::Expr(Expr::While(w), _)) => tasks.push(Task::Loop(w)),
            Task::Stmt(Stmt::Expr(Expr::If(branch), _)) => {
                if !branch.attrs.is_empty() || branch.else_branch.is_some() {
                    return Err("unsupported normalization branch".into());
                }
                if boolean(int(&branch.cond, &vars, &all, &composition, invalid)?)? {
                    tasks.extend(branch.then_branch.stmts.iter().rev().map(Task::Stmt));
                }
            }
            Task::Stmt(Stmt::Expr(Expr::Assign(assign), Some(_))) => {
                if !assign.attrs.is_empty() {
                    return Err("configured assignment".into());
                }
                let value = int(&assign.right, &vars, &all, &composition, invalid)?;
                if let Expr::Path(path) = assign.left.as_ref() {
                    if path.path.segments.len() != 1
                        || !path.attrs.is_empty()
                        || path.qself.is_some()
                        || path.path.leading_colon.is_some()
                        || !matches!(path.path.segments[0].arguments, syn::PathArguments::None)
                    {
                        return Err("unsupported assignment path".into());
                    }
                    let name = path.path.segments[0].ident.to_string();
                    if !sites.get(&name).is_some_and(|(_, mutable)| *mutable) {
                        return Err("assignment to immutable binding".into());
                    }
                    let slot = vars.get_mut(&name).ok_or("unknown assignment")?;
                    match (*slot, value) {
                        (Value::Bool(_), Value::Bool(_))
                        | (Value::Num(_, Width::U8), Value::Num(_, Width::U8))
                        | (Value::Num(_, Width::Usize), Value::Num(_, Width::Usize)) => {
                            *slot = value
                        }
                        _ => return Err("assignment type mismatch".into()),
                    }
                } else if let Expr::Index(col) = assign.left.as_ref() {
                    let Expr::Index(row) = col.expr.as_ref() else {
                        return Err("unsupported table assignment".into());
                    };
                    if !initialized
                        || !col.attrs.is_empty()
                        || !row.attrs.is_empty()
                        || !matches!(row.expr.as_ref(), Expr::Path(path) if path.attrs.is_empty() && path.qself.is_none() && path.path.is_ident(&table_name))
                    {
                        return Err("assignment to unknown table".into());
                    }
                    if !sites.get(&table_name).is_some_and(|(_, mutable)| *mutable) {
                        return Err("assignment to immutable table".into());
                    }
                    let (r, rw) = number(int(&row.index, &vars, &all, &composition, invalid)?)?;
                    let (c, cw) = number(int(&col.index, &vars, &all, &composition, invalid)?)?;
                    if !matches!(rw, Width::Usize | Width::Infer)
                        || !matches!(cw, Width::Usize | Width::Infer)
                    {
                        return Err("invalid table index type".into());
                    }
                    let (v, width) = number(value)?;
                    if width != Width::U8 {
                        return Err("table assignment type mismatch".into());
                    }
                    let r = usize::try_from(r).map_err(|_| "table row")?;
                    let c = usize::try_from(c).map_err(|_| "table column")?;
                    *table
                        .get_mut(r)
                        .and_then(|row| row.get_mut(c))
                        .ok_or("table write out of bounds")? =
                        u8::try_from(v).map_err(|_| "table value")?;
                } else {
                    return Err("unsupported assignment target".into());
                }
            }
            Task::Stmt(Stmt::Expr(Expr::Binary(assign), Some(_)))
                if matches!(assign.op, BinOp::AddAssign(_)) =>
            {
                let Expr::Path(path) = assign.left.as_ref() else {
                    return Err("unsupported increment".into());
                };
                if path.path.segments.len() != 1
                    || !path.attrs.is_empty()
                    || path.qself.is_some()
                    || path.path.leading_colon.is_some()
                    || !matches!(path.path.segments[0].arguments, syn::PathArguments::None)
                {
                    return Err("unsupported increment path".into());
                }
                let name = path.path.segments[0].ident.to_string();
                if !sites.get(&name).is_some_and(|(_, mutable)| *mutable) {
                    return Err("increment of immutable binding".into());
                }
                let (left, width) = number(*vars.get(&name).ok_or("unknown increment")?)?;
                let (right, right_width) =
                    number(int(&assign.right, &vars, &all, &composition, invalid)?)?;
                let width = unify(width, right_width)?;
                vars.insert(
                    name,
                    checked(left.checked_add(right).ok_or("increment overflow")?, width)?,
                );
            }
            _ => return Err("unsupported normalization statement".into()),
        }
    }
    if !initialized {
        return Err("normalization table not initialized".into());
    }
    Ok(table)
}

/// Emit the exact interpreted Rust table; proof of its properties is separate.
pub fn render_normalization(source: &str, symmetry: &str) -> Result<String, String> {
    let table = import_normalization(source, symmetry)?;
    let rows: Vec<_> = table
        .into_iter()
        .map(|row| {
            let entries = row.map(|entry| entry.to_string()).join(", ");
            format!("[{entries}]")
        })
        .collect();
    Ok(format!(
        "definition rust_d4_normalized_table :: \"nat list list\" where\n  \"rust_d4_normalized_table = [{}]\"\n",
        rows.join(", ")
    ))
}

/// Check the module chain which binds `super::Symmetry` to the pinned alias.
pub fn verify_module_links(hashlife: &str, canonical: &str) -> Result<(), String> {
    use quote::ToTokens;
    let top = syn::parse_file(hashlife).map_err(|e| e.to_string())?;
    // Also checks the unique pinned `D4Symmetry as Symmetry` import.
    super::d4_composition::import_fingerprint(hashlife)?;
    let modules: Vec<_> = top
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Mod(item) if item.ident == "canonical" => Some(item),
            _ => None,
        })
        .collect();
    let [parent] = modules.as_slice() else {
        return Err("ambiguous canonical module".into());
    };
    if !parent.attrs.is_empty()
        || parent.content.is_some()
        || !matches!(parent.vis, syn::Visibility::Inherited)
    {
        return Err("unsupported canonical module declaration".into());
    }
    let file = syn::parse_file(canonical).map_err(|e| e.to_string())?;
    if !file.attrs.is_empty() {
        return Err("unsupported canonical file attributes".into());
    }
    let expected_use: syn::ItemUse = syn::parse_quote!(
        use super::*;
    );
    let uses: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Use(item) => Some(item),
            _ => None,
        })
        .collect();
    let [only_use] = uses.as_slice() else {
        return Err("ambiguous canonical imports".into());
    };
    if only_use.to_token_stream().to_string() != expected_use.to_token_stream().to_string() {
        return Err("unsupported canonical import".into());
    }
    if file
        .items
        .iter()
        .any(|item| !matches!(item, Item::Use(_) | Item::Mod(_)))
    {
        return Err("unsupported canonical namespace item".into());
    }
    let occurrence: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Mod(item) if item.ident == "d4_occurrence" => Some(item),
            _ => None,
        })
        .collect();
    let [occurrence] = occurrence.as_slice() else {
        return Err("ambiguous occurrence module".into());
    };
    let cfg: syn::Attribute = syn::parse_quote!(#[cfg(feature = "authoritative-d4")]);
    let allow: syn::Attribute = syn::parse_quote!(#[allow(dead_code)]);
    let attrs = occurrence
        .attrs
        .iter()
        .map(|attr| attr.to_token_stream().to_string())
        .collect::<Vec<_>>();
    if occurrence.content.is_some()
        || !matches!(occurrence.vis, syn::Visibility::Inherited)
        || attrs
            != [
                cfg.to_token_stream().to_string(),
                allow.to_token_stream().to_string(),
            ]
    {
        return Err("unsupported occurrence module declaration".into());
    }
    Ok(())
}
