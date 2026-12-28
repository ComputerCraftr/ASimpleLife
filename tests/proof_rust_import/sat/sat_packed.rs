//! Lower the packed closed-action body into an explicit per-lane model.
//! The semantics of external `wide` primitives are a separate trust boundary.
use syn::{BinOp, Expr, Item, Pat, Stmt};

fn path(expr: &Expr, expected: &str) -> bool {
    match expected {
        "u64x4 :: from_array" => {
            super::syntax_path::expression_path(expr, &["u64x4", "from_array"])
        }
        "u64x4 :: splat" => super::syntax_path::expression_path(expr, &["u64x4", "splat"]),
        "u64x4 :: ZERO" => super::syntax_path::expression_path(expr, &["u64x4", "ZERO"]),
        _ => super::syntax_path::expression_path(expr, &[expected]),
    }
}
fn local<'a>(stmt: &'a Stmt, name: &str, mutable: bool) -> Result<&'a Expr, String> {
    let Stmt::Local(local) = stmt else {
        return Err("packed local required".into());
    };
    let Pat::Ident(id) = &local.pat else {
        return Err("packed local pattern".into());
    };
    let init = local.init.as_ref().ok_or("packed initializer")?;
    if !local.attrs.is_empty()
        || !id.attrs.is_empty()
        || id.ident != name
        || id.mutability.is_some() != mutable
        || id.by_ref.is_some()
        || id.subpat.is_some()
        || init.diverge.is_some()
    {
        return Err("packed local binding".into());
    }
    Ok(&init.expr)
}
fn call(expr: &Expr, name: &str, input: &str) -> bool {
    matches!(expr, Expr::Call(c) if c.attrs.is_empty() && path(&c.func,name) && c.args.len()==1 && path(&c.args[0],input))
}
fn assign<'a>(stmt: &'a Stmt, name: &str) -> Result<(&'static str, &'a Expr), String> {
    let Stmt::Expr(Expr::Binary(b), Some(_)) = stmt else {
        return Err("packed update required".into());
    };
    if !b.attrs.is_empty() || !path(&b.left, name) {
        return Err("packed update target".into());
    }
    let op = match b.op {
        BinOp::BitOrAssign(_) => "OR",
        BinOp::BitAndAssign(_) => "AND",
        BinOp::BitXorAssign(_) => "XOR",
        _ => return Err("packed update operator".into()),
    };
    Ok((op, &b.right))
}

pub fn translate(source: &str) -> Result<String, String> {
    super::sat_scalar::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    for item in &file.items {
        let name = match item {
            Item::Mod(x) => Some(&x.ident),
            Item::Type(x) => Some(&x.ident),
            Item::Struct(x) => Some(&x.ident),
            Item::Enum(x) => Some(&x.ident),
            Item::Union(x) => Some(&x.ident),
            _ => None,
        };
        if matches!(item, Item::Trait(_) | Item::Impl(_))
            || name.is_some_and(|n| n == "wide" || n == "u64x4")
        {
            return Err("packed external namespace".into());
        }
    }
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "advance_packed" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("packed function missing")?;
    let expected: syn::Signature =
        syn::parse_quote!(fn advance_packed(tiles: [u64;4], odd: bool) -> Option<[u64;4]>);
    if functions.next().is_some()
        || !f.attrs.is_empty()
        || !matches!(f.vis, syn::Visibility::Inherited)
        || f.sig != expected
    {
        return Err("packed signature".into());
    }
    let [
        lanes,
        admitted,
        alternate,
        Stmt::Expr(Expr::ForLoop(loop_), None),
        Stmt::Expr(tail, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("packed body".into());
    };
    if !call(
        local(lanes, "lanes", false)?,
        "u64x4 :: from_array",
        "tiles",
    ) || !path(local(admitted, "admitted", true)?, "u64x4 :: ZERO")
        || !path(local(alternate, "alternate", true)?, "u64x4 :: ZERO")
    {
        return Err("packed initial vectors".into());
    }
    if !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || !matches!(loop_.pat.as_ref(), Pat::Tuple(p) if p.attrs.is_empty() && p.elems.len()==2 && matches!(&p.elems[0], Pat::Ident(i) if i.ident=="current" && i.attrs.is_empty() && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none()) && matches!(&p.elems[1], Pat::Ident(i) if i.ident=="next" && i.attrs.is_empty() && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none()))
        || !path(&loop_.expr, "PHASES")
    {
        return Err("packed phase loop".into());
    }
    let [matches_stmt, admit_stmt, Stmt::Expr(Expr::If(select), None)] =
        loop_.body.stmts.as_slice()
    else {
        return Err("packed phase body".into());
    };
    let Expr::MethodCall(compare) = local(matches_stmt, "matches", false)? else {
        return Err("packed compare".into());
    };
    if !compare.attrs.is_empty()
        || compare.method != "simd_eq"
        || compare.turbofish.is_some()
        || !path(&compare.receiver, "lanes")
        || compare.args.len() != 1
        || !call(&compare.args[0], "u64x4 :: splat", "current")
    {
        return Err("packed equality operation".into());
    }
    let (admit_op, admit_rhs) = assign(admit_stmt, "admitted")?;
    if !path(admit_rhs, "matches")
        || !select.attrs.is_empty()
        || select.else_branch.is_some()
        || !path(&select.cond, "odd")
    {
        return Err("packed mask guard".into());
    }
    let [update] = select.then_branch.stmts.as_slice() else {
        return Err("packed alternate body".into());
    };
    let (alternate_op, alternate_rhs) = assign(update, "alternate")?;
    let Expr::Binary(combine) = alternate_rhs else {
        return Err("packed alternate expression".into());
    };
    let combine_op = match combine.op {
        BinOp::BitAnd(_) => "AND",
        BinOp::BitOr(_) => "OR",
        BinOp::BitXor(_) => "XOR",
        _ => return Err("packed alternate operator".into()),
    };
    if !combine.attrs.is_empty()
        || !path(&combine.left, "matches")
        || !call(&combine.right, "u64x4 :: splat", "next")
    {
        return Err("packed alternate operands".into());
    }
    let Expr::MethodCall(then_) = tail else {
        return Err("packed then".into());
    };
    let Expr::MethodCall(all) = then_.receiver.as_ref() else {
        return Err("packed all".into());
    };
    if !then_.attrs.is_empty()
        || then_.method != "then"
        || then_.turbofish.is_some()
        || then_.args.len() != 1
        || !all.attrs.is_empty()
        || all.method != "all"
        || all.turbofish.is_some()
        || !all.args.is_empty()
        || !path(&all.receiver, "admitted")
    {
        return Err("packed guard chain".into());
    }
    let Expr::Closure(closure) = &then_.args[0] else {
        return Err("packed return closure".into());
    };
    let Expr::If(result) = closure.body.as_ref() else {
        return Err("packed return branch".into());
    };
    if !closure.attrs.is_empty()
        || closure.lifetimes.is_some()
        || closure.constness.is_some()
        || closure.asyncness.is_some()
        || closure.capture.is_some()
        || !closure.inputs.is_empty()
        || !matches!(closure.output, syn::ReturnType::Default)
        || !result.attrs.is_empty()
        || !path(&result.cond, "odd")
    {
        return Err("packed return closure signature".into());
    }
    let [Stmt::Expr(Expr::MethodCall(array), None)] = result.then_branch.stmts.as_slice() else {
        return Err("packed return array".into());
    };
    let Some((_, otherwise)) = &result.else_branch else {
        return Err("packed return else".into());
    };
    let Expr::Block(other) = otherwise.as_ref() else {
        return Err("packed return else block".into());
    };
    if !array.attrs.is_empty()
        || array.method != "to_array"
        || array.turbofish.is_some()
        || !array.args.is_empty()
        || !path(&array.receiver, "alternate")
        || !other.attrs.is_empty()
        || other.label.is_some()
        || !matches!(other.block.stmts.as_slice(),[Stmt::Expr(e,None)] if path(e,"tiles"))
    {
        return Err("packed return values".into());
    }
    Ok(format!(
        r#"definition rust_sat_packed_lane_step :: "64 word \<Rightarrow> bool \<Rightarrow> (64 word \<times> 64 word) \<Rightarrow> (64 word \<times> 64 word) \<Rightarrow> (64 word \<times> 64 word)" where
  "rust_sat_packed_lane_step tile is_odd state phase = (case (state,phase) of ((admitted,alternate),(current,next_tile)) \<Rightarrow> (let matches = (if tile = current then NOT 0 else 0) in (admitted {admit_op} matches, if is_odd then alternate {alternate_op} (matches {combine_op} next_tile) else alternate)))"

definition rust_sat_packed_lane :: "64 word \<Rightarrow> bool \<Rightarrow> 64 word option" where
  "rust_sat_packed_lane tile is_odd = (let lane = foldl (rust_sat_packed_lane_step tile is_odd) (0,0) rust_sat_phases in if fst lane = NOT 0 then Some (if is_odd then snd lane else tile) else None)"

definition rust_sat_advance_packed_model :: "64 word list \<Rightarrow> bool \<Rightarrow> 64 word list option" where
  "rust_sat_advance_packed_model tiles is_odd = (if length tiles = 4 then foldr (\<lambda>tile acc. case (rust_sat_packed_lane tile is_odd, acc) of (Some value, Some rest) \<Rightarrow> Some (value # rest) | _ \<Rightarrow> None) tiles (Some []) else None)"
"#
    ))
}
