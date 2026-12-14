//! Source-pinned projection of the public first-hit crop transport.
use syn::{Expr, Item, ItemFn, ItemUse, Pat, Stmt, parse_quote};

fn literal(expr: &Expr) -> Result<usize, String> {
    if let Expr::Lit(l) = expr
        && l.attrs.is_empty()
        && let syn::Lit::Int(value) = &l.lit
        && value.suffix().is_empty()
    {
        return value.base10_parse::<usize>().map_err(|e| e.to_string());
    }
    Err("crop bound must be an integer literal".into())
}
fn loop_bound<'a>(stmt: &'a Stmt, name: &str) -> Result<(&'a syn::ExprForLoop, usize), String> {
    let Stmt::Expr(Expr::ForLoop(each), _) = stmt else {
        return Err("crop loop required".into());
    };
    if !each.attrs.is_empty()
        || each.label.is_some()
        || !matches!(each.pat.as_ref(), Pat::Ident(p) if p.ident == name && p.mutability.is_none() && p.by_ref.is_none() && p.subpat.is_none())
    {
        return Err("unsupported crop loop binding".into());
    }
    let Expr::Range(range) = each.expr.as_ref() else {
        return Err("crop range required".into());
    };
    if !range.attrs.is_empty()
        || !matches!(range.limits, syn::RangeLimits::HalfOpen(_))
        || range.start.as_deref() != Some(&parse_quote!(0))
    {
        return Err("unsupported crop range".into());
    }
    let end = range.end.as_ref().ok_or("crop range missing bound")?;
    Ok((each, literal(end)?))
}
fn same(actual: &Stmt, expected: Stmt, name: &str) -> Result<(), String> {
    if actual != &expected {
        return Err(format!("unsupported crop {name}"));
    }
    Ok(())
}

pub fn render(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let expected_use: ItemUse = parse_quote!(
        use crate::hashlife::scheduler::packed_parent::through_glider::{Demand, FirstHit, physical};
    );
    if file
        .items
        .iter()
        .filter(|item| matches!(item, Item::Use(u) if *u == expected_use))
        .count()
        != 1
    {
        return Err("physical crop helper import changed".into());
    }
    let functions: Vec<&ItemFn> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == "measure" => Some(f),
            _ => None,
        })
        .collect();
    let [function] = functions.as_slice() else {
        return Err("ambiguous first-hit measurement".into());
    };
    let expected_signature: syn::Signature = parse_quote!(fn measure(
        request: &Request,
        words: [u64; 16],
        demand: Demand,
        checkpoint: &mut dyn FnMut(AllocationAuditCheckpoint),
    ) -> Result<(Measurement, bool, u128), String>);
    let expected_visibility: syn::Visibility = parse_quote!(pub(super));
    if function.sig != expected_signature || function.vis != expected_visibility {
        return Err("physical crop caller signature changed".into());
    }
    if function.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || function.sig.asyncness.is_some()
        || !matches!(function.sig.safety, syn::Safety::Default)
        || function.sig.constness.is_some()
        || function.sig.abi.is_some()
    {
        return Err("unsupported first-hit measurement".into());
    }
    let expected: Stmt = parse_quote!(let result = engine.advance_pow2(source, 3););
    let starts: Vec<usize> = function
        .block
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(i, stmt)| (*stmt == expected).then_some(i))
        .collect();
    let [start] = starts.as_slice() else {
        return Err("unique eight-tick source advance required".into());
    };
    let statements = function
        .block
        .stmts
        .get(*start..*start + 6)
        .ok_or("incomplete crop sequence")?;
    same(
        &statements[1],
        parse_quote!(
            if engine.allocation_failed() || engine.arena_epoch != epoch {
                return Err("first-hit crop failed or source epoch changed".into());
            }
        ),
        "epoch guard",
    )?;
    same(
        &statements[2],
        parse_quote!(let physical = physical::admit_seam(demand.physical_seam).ok_or("invalid physical seam")?;),
        "authenticated action",
    )?;
    same(
        &statements[3],
        parse_quote!(let mut transported = [[false; 16]; 16];),
        "buffer shape",
    )?;
    let (rows, row_bound) = loop_bound(&statements[4], "y")?;
    let [column_stmt] = rows.body.stmts.as_slice() else {
        return Err("unsupported crop row body".into());
    };
    let (columns, col_bound) = loop_bound(column_stmt, "x")?;
    let [alive, transform, publication] = columns.body.stmts.as_slice() else {
        return Err("unsupported crop column body".into());
    };
    same(
        alive,
        parse_quote!(let alive = engine.node_cell_alive(result, 0, 0, i64::try_from(x).map_err(|_| "x")?, i64::try_from(y).map_err(|_| "y")?,);),
        "cell reader",
    )?;
    let Stmt::Local(binding) = transform else {
        return Err("crop coordinate binding required".into());
    };
    let expected_pattern: Pat = parse_quote!((tx, ty));
    if !binding.attrs.is_empty() || binding.pat != expected_pattern {
        return Err("unsupported crop coordinate binding".into());
    }
    let Expr::MethodCall(call) = binding
        .init
        .as_ref()
        .ok_or("missing crop action")?
        .expr
        .as_ref()
    else {
        return Err("crop coordinate action required".into());
    };
    let receiver: Expr = parse_quote!(physical.action);
    if !call.attrs.is_empty()
        || call.receiver.as_ref() != &receiver
        || call.method != "transform_coords"
        || call.turbofish.is_some()
        || call.args.len() != 3
        || call.args[0] != parse_quote!(x)
        || call.args[1] != parse_quote!(y)
    {
        return Err("unsupported crop coordinate action".into());
    }
    let extent = literal(&call.args[2])?;
    if row_bound != 16 || col_bound != 16 || extent != 15 {
        return Err("crop geometry changed".into());
    }
    same(
        publication,
        parse_quote!(transported[ty][tx] = alive;),
        "physical publication",
    )?;
    same(
        &statements[5],
        parse_quote!(let elapsed = started.elapsed().as_nanos();),
        "timed boundary",
    )?;
    Ok(format!(
        "definition rust_physical_crop_width :: nat where \"rust_physical_crop_width = {row_bound}\"\ndefinition rust_physical_crop_extent :: nat where \"rust_physical_crop_extent = {extent}\"\ndefinition rust_physical_crop_coord :: \"nat \\<Rightarrow> int \\<Rightarrow> int \\<Rightarrow> (int \\<times> int)\" where \"rust_physical_crop_coord action x y = rust_d4_coordinate action (int rust_physical_crop_extent) x y\"\n"
    ))
}
