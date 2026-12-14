//! Narrow syntax-directed lowering of occurrence `normalized` and `transform`.
//! Checked accessor failures use `None` in HOL, corresponding to Rust panics.
use syn::{BinOp, Expr, ImplItem, Item, Pat, Stmt};
fn guard(branch: &syn::ExprIf) -> Result<String, String> {
    if !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || branch.then_branch.stmts.len() != 1
    {
        return Err("unsupported occurrence branch".into());
    }
    let Expr::Binary(binary) = branch.cond.as_ref() else {
        return Err("unsupported occurrence condition".into());
    };
    if !binary.attrs.is_empty()
        || !matches!(binary.left.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident("stabilizer"))
    {
        return Err("unsupported occurrence condition input".into());
    }
    let value = match binary.right.as_ref() {
        Expr::Path(path)
            if path.attrs.is_empty()
                && path.qself.is_none()
                && super::syntax_path::plain_path(&path.path, &["u8", "MAX"]) =>
        {
            255_u64
        }
        Expr::Lit(literal) if literal.attrs.is_empty() => match &literal.lit {
            syn::Lit::Int(value) if value.suffix().is_empty() || value.suffix() == "u8" => {
                value.base10_parse::<u64>().map_err(|e| e.to_string())?
            }
            _ => return Err("unsupported occurrence guard literal".into()),
        },
        _ => return Err("unsupported occurrence guard value".into()),
    };
    if value > 255 {
        return Err("occurrence guard out of u8 range".into());
    }
    let op = match binary.op {
        BinOp::Eq(_) => "=",
        BinOp::Ne(_) => "\\<noteq>",
        _ => return Err("unsupported occurrence guard operation".into()),
    };
    Ok(format!("(stabilizer {op} {value})"))
}

fn returned(branch: &syn::ExprIf) -> Result<&Expr, String> {
    let Stmt::Expr(Expr::Return(ret), Some(_)) = &branch.then_branch.stmts[0] else {
        return Err("unsupported occurrence branch return".into());
    };
    if !ret.attrs.is_empty() {
        return Err("configured occurrence return".into());
    }
    ret.expr
        .as_deref()
        .ok_or_else(|| "missing occurrence return value".into())
}

fn call_args<'a>(
    expr: &'a Expr,
    name: &[&str],
    count: usize,
) -> Result<&'a syn::punctuated::Punctuated<Expr, syn::token::Comma>, String> {
    let Expr::Call(call) = expr else {
        return Err("unsupported occurrence call".into());
    };
    if !call.attrs.is_empty()
        || call.args.len() != count
        || !matches!(call.func.as_ref(), Expr::Path(path) if path.attrs.is_empty() && path.qself.is_none() && super::syntax_path::plain_path(&path.path, name))
    {
        return Err("unsupported occurrence call target".into());
    }
    Ok(&call.args)
}
fn local(statement: &Stmt) -> Result<(String, &Expr), String> {
    let Stmt::Local(local) = statement else {
        return Err("unsupported occurrence local".into());
    };
    if !local.attrs.is_empty() {
        return Err("configured occurrence local".into());
    }
    let Pat::Ident(pattern) = &local.pat else {
        return Err("unsupported occurrence binding".into());
    };
    if !pattern.attrs.is_empty()
        || pattern.by_ref.is_some()
        || pattern.mutability.is_some()
        || pattern.subpat.is_some()
    {
        return Err("unsupported occurrence binding".into());
    }
    let init = local
        .init
        .as_ref()
        .ok_or("missing occurrence local value")?;
    if init.diverge.is_some() {
        return Err("unsupported occurrence local else".into());
    }
    Ok((pattern.ident.to_string(), &init.expr))
}
fn self_method(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::MethodCall(m) if m.attrs.is_empty() && m.method == name && m.args.is_empty() && m.turbofish.is_none()
        && matches!(m.receiver.as_ref(), Expr::Path(path) if path.attrs.is_empty() && path.qself.is_none() && path.path.is_ident("self")))
}
fn cast_frame(expr: &Expr) -> bool {
    matches!(expr, Expr::Cast(c) if c.attrs.is_empty() && self_method(&c.expr, "frame")
        && matches!(c.ty.as_ref(), syn::Type::Path(t) if t.qself.is_none() && t.path.is_ident("usize")))
}
fn usize_from(expr: &Expr, name: &str) -> bool {
    call_args(expr, &["usize", "from"], 1).is_ok_and(|args| matches!(&args[0], Expr::Path(path) if path.attrs.is_empty() && path.qself.is_none() && path.path.is_ident(name)))
}
fn path(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}

pub fn render_methods(source: &str) -> Result<String, String> {
    super::d4_occurrence_new::verify_namespace(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let implementations: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(imp)
                if imp.trait_.is_none()
                    && super::d4_composition::named_type(&imp.self_ty, "Occurrence") =>
            {
                Some(imp)
            }
            _ => None,
        })
        .collect();
    let [implementation] = implementations.as_slice() else {
        return Err("ambiguous occurrence implementation".into());
    };
    if !implementation.attrs.is_empty() {
        return Err("configured occurrence implementation".into());
    }
    let mut normalized = None;
    let mut transform = None;
    for member in &implementation.items {
        if let ImplItem::Fn(method) = member {
            let slot = if method.sig.ident == "normalized" {
                &mut normalized
            } else if method.sig.ident == "transform" {
                &mut transform
            } else {
                continue;
            };
            if slot.replace(method).is_some() {
                return Err("ambiguous occurrence method".into());
            }
        }
    }
    let normalized = normalized.ok_or("missing normalized method")?;
    let transform = transform.ok_or("missing transform method")?;
    let norm_sig: syn::Signature =
        syn::parse_quote!(fn normalized(self, stabilizer: u8) -> Option<Self>);
    let trans_sig: syn::Signature =
        syn::parse_quote!(fn transform(self, action: Symmetry, stabilizer: u8) -> Option<Self>);
    for (method, sig) in [(normalized, norm_sig), (transform, trans_sig)] {
        if !method.attrs.is_empty()
            || method.vis != syn::parse_quote!(pub(super))
            || method.sig != sig
        {
            return Err("unsupported occurrence method signature".into());
        }
    }
    if normalized.block.stmts.len() != 5 {
        return Err("unsupported normalization statements".into());
    }
    let Stmt::Expr(Expr::If(first), _) = &normalized.block.stmts[0] else {
        return Err("missing first normalization guard".into());
    };
    let Stmt::Expr(Expr::If(second), _) = &normalized.block.stmts[1] else {
        return Err("missing second normalization guard".into());
    };
    let first_guard = guard(first)?;
    let second_guard = guard(second)?;
    let first_args = call_args(returned(first)?, &["Some"], 1)?;
    if !path(&first_args[0], "self") {
        return Err("unsupported first normalization return".into());
    }
    let second_args = call_args(returned(second)?, &["Self", "new"], 2)?;
    if !self_method(&second_args[0], "orbit") {
        return Err("unsupported second normalization orbit".into());
    }
    let Expr::Path(identity) = &second_args[1] else {
        return Err("unsupported second normalization frame".into());
    };
    let names = [
        "Identity",
        "Rotate90",
        "Rotate180",
        "Rotate270",
        "MirrorX",
        "MirrorXRotate90",
        "MirrorXRotate180",
        "MirrorXRotate270",
    ];
    if !identity.attrs.is_empty()
        || identity.qself.is_some()
        || identity.path.leading_colon.is_some()
        || identity.path.segments.len() != 2
        || identity.path.segments[0].ident != "Symmetry"
        || identity
            .path
            .segments
            .iter()
            .any(|p| !matches!(p.arguments, syn::PathArguments::None))
    {
        return Err("unsupported second normalization frame path".into());
    }
    let second_frame = names
        .iter()
        .position(|name| identity.path.segments[1].ident == *name)
        .ok_or("unknown second normalization frame")?;
    let (code_name, code_expr) = local(&normalized.block.stmts[2])?;
    let Expr::Index(col) = code_expr else {
        return Err("unsupported normalization table index".into());
    };
    let Expr::Index(row) = col.expr.as_ref() else {
        return Err("unsupported normalization table row".into());
    };
    if !col.attrs.is_empty()
        || !row.attrs.is_empty()
        || !path(&row.expr, "NORMALIZED_FRAME")
        || !usize_from(&row.index, "stabilizer")
        || !cast_frame(&col.index)
    {
        return Err("unsupported normalization table access".into());
    }
    let (frame_name, frame_expr) = local(&normalized.block.stmts[3])?;
    if code_name == frame_name
        || [
            "self",
            "stabilizer",
            "action",
            "NORMALIZED_FRAME",
            "Symmetry",
            "Some",
            "None",
            "Self",
            "u8",
            "usize",
        ]
        .contains(&code_name.as_str())
        || [
            "self",
            "stabilizer",
            "action",
            "NORMALIZED_FRAME",
            "Symmetry",
            "Some",
            "None",
            "Self",
            "u8",
            "usize",
        ]
        .contains(&frame_name.as_str())
    {
        return Err("shadowed occurrence local".into());
    }
    let Expr::Unary(deref) = frame_expr else {
        return Err("unsupported frame dereference".into());
    };
    if !deref.attrs.is_empty() || !matches!(deref.op, syn::UnOp::Deref(_)) {
        return Err("unsupported frame dereference".into());
    }
    let Expr::Try(try_expr) = deref.expr.as_ref() else {
        return Err("missing frame option propagation".into());
    };
    let Expr::MethodCall(get) = try_expr.expr.as_ref() else {
        return Err("unsupported frame lookup".into());
    };
    if !try_expr.attrs.is_empty()
        || !get.attrs.is_empty()
        || get.method != "get"
        || get.turbofish.is_some()
        || get.args.len() != 1
        || !matches!(get.receiver.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && super::syntax_path::plain_path(&p.path, &["Symmetry", "ALL"]))
        || !usize_from(&get.args[0], &code_name)
    {
        return Err("unsupported frame lookup".into());
    }
    let Stmt::Expr(last, None) = &normalized.block.stmts[4] else {
        return Err("unsupported normalization tail".into());
    };
    let last_args = call_args(last, &["Self", "new"], 2)?;
    if !self_method(&last_args[0], "orbit") || !path(&last_args[1], &frame_name) {
        return Err("unsupported normalization result".into());
    }
    if transform.block.stmts.len() != 1 {
        return Err("unsupported transform statements".into());
    }
    let Stmt::Expr(Expr::MethodCall(norm_call), None) = &transform.block.stmts[0] else {
        return Err("unsupported transform result".into());
    };
    if !norm_call.attrs.is_empty()
        || norm_call.method != "normalized"
        || norm_call.turbofish.is_some()
        || norm_call.args.len() != 1
        || !path(&norm_call.args[0], "stabilizer")
    {
        return Err("unsupported transform normalization".into());
    }
    let Expr::Try(try_new) = norm_call.receiver.as_ref() else {
        return Err("missing transform option propagation".into());
    };
    if !try_new.attrs.is_empty() {
        return Err("configured transform propagation".into());
    }
    let args = call_args(&try_new.expr, &["Self", "new"], 2)?;
    if !self_method(&args[0], "orbit") {
        return Err("unsupported transform orbit".into());
    }
    let Expr::MethodCall(then) = &args[1] else {
        return Err("unsupported transform composition".into());
    };
    if !then.attrs.is_empty()
        || then.method != "then"
        || then.turbofish.is_some()
        || then.args.len() != 1
    {
        return Err("unsupported transform composition call".into());
    }
    let (left, right) = if path(&then.receiver, "action") && self_method(&then.args[0], "frame") {
        ("action", "old_frame")
    } else if self_method(&then.receiver, "frame") && path(&then.args[0], "action") {
        ("old_frame", "action")
    } else {
        return Err("unsupported transform composition inputs".into());
    };
    Ok(format!(
        concat!(
            "definition rust_occurrence_normalized :: \"64 word \\<Rightarrow> nat \\<Rightarrow> 64 word option\" where\n",
            "  \"rust_occurrence_normalized raw stabilizer = (if {first_guard} then Some raw else if {second_guard} then (case rust_occurrence_orbit raw of None \\<Rightarrow> None | Some orbit \\<Rightarrow> rust_occurrence_new orbit {second_frame}) else (case rust_occurrence_frame raw of None \\<Rightarrow> None | Some old_frame \\<Rightarrow> (let code = rust_d4_normalized_table ! stabilizer ! old_frame in if code < 8 then (case rust_occurrence_orbit raw of None \\<Rightarrow> None | Some orbit \\<Rightarrow> rust_occurrence_new orbit (rust_d4_all ! code)) else None)))\"\n\n",
            "definition rust_occurrence_transform :: \"64 word \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> 64 word option\" where\n",
            "  \"rust_occurrence_transform raw action stabilizer = (case rust_occurrence_orbit raw of None \\<Rightarrow> None | Some orbit \\<Rightarrow> (case rust_occurrence_frame raw of None \\<Rightarrow> None | Some old_frame \\<Rightarrow> (case rust_occurrence_new orbit (rust_d4_composition_table ! {left} ! {right}) of None \\<Rightarrow> None | Some next \\<Rightarrow> rust_occurrence_normalized next stabilizer)))\"\n"
        ),
        first_guard = first_guard,
        second_guard = second_guard,
        second_frame = second_frame,
        left = left,
        right = right
    ))
}
