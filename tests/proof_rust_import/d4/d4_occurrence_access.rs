//! Typed lowering for checked occurrence orbit and frame accessors.
use syn::{BinOp, Expr, ImplItem, Item, Stmt};

fn invariant_argument<'a>(expr: &'a Expr, target: &[&str]) -> Result<&'a Expr, String> {
    let Expr::MethodCall(method) = expr else {
        return Err("unsupported checked accessor".into());
    };
    if !method.attrs.is_empty()
        || method.method != "or_invariant"
        || method.turbofish.is_some()
        || method.args.len() != 1
        || !matches!(&method.args[0], Expr::Lit(lit) if lit.attrs.is_empty() && matches!(lit.lit, syn::Lit::Str(_)))
    {
        return Err("unsupported accessor invariant".into());
    }
    let Expr::Call(call) = method.receiver.as_ref() else {
        return Err("unsupported accessor conversion".into());
    };
    if !call.attrs.is_empty()
        || call.args.len() != 1
        || !matches!(call.func.as_ref(), Expr::Path(path) if path.attrs.is_empty() && path.qself.is_none() && super::syntax_path::plain_path(&path.path, target))
    {
        return Err("unsupported accessor conversion".into());
    }
    Ok(&call.args[0])
}

fn raw_binary(expr: &Expr, operation: &str) -> Result<u64, String> {
    let Expr::Binary(binary) = expr else {
        return Err("unsupported raw accessor expression".into());
    };
    if !binary.attrs.is_empty()
        || !match operation {
            "shr" => matches!(binary.op, BinOp::Shr(_)),
            "and" => matches!(binary.op, BinOp::BitAnd(_)),
            _ => false,
        }
    {
        return Err("unsupported raw accessor operator".into());
    }
    if !matches!(binary.left.as_ref(), Expr::Field(field) if field.attrs.is_empty()
        && matches!(&field.member, syn::Member::Unnamed(index) if index.index == 0)
        && matches!(field.base.as_ref(), Expr::Path(path) if path.attrs.is_empty() && path.path.is_ident("self")))
    {
        return Err("unsupported raw accessor receiver".into());
    }
    let Expr::Lit(literal) = binary.right.as_ref() else {
        return Err("unsupported raw accessor operand".into());
    };
    let syn::Lit::Int(integer) = &literal.lit else {
        return Err("noninteger raw accessor operand".into());
    };
    if !literal.attrs.is_empty() || !integer.suffix().is_empty() {
        return Err("unsupported raw accessor literal".into());
    }
    let value = integer.base10_parse::<u64>().map_err(|e| e.to_string())?;
    if operation == "shr" && value >= 64 {
        return Err("accessor shift out of range".into());
    }
    Ok(value)
}

pub fn render_accessors(source: &str) -> Result<String, String> {
    super::d4_occurrence_new::verify_namespace(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let implementations: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(item)
                if item.trait_.is_none()
                    && super::d4_composition::named_type(&item.self_ty, "Occurrence") =>
            {
                Some(item)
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
    let mut orbit = None;
    let mut frame = None;
    for member in &implementation.items {
        if let ImplItem::Fn(method) = member {
            let slot = if method.sig.ident == "orbit" {
                &mut orbit
            } else if method.sig.ident == "frame" {
                &mut frame
            } else {
                continue;
            };
            if slot.replace(method).is_some() {
                return Err("duplicate occurrence accessor".into());
            }
        }
    }
    let orbit = orbit.ok_or("missing orbit accessor")?;
    let frame = frame.ok_or("missing frame accessor")?;
    let orbit_signature: syn::Signature = syn::parse_quote!(fn orbit(self) -> u32);
    let frame_signature: syn::Signature = syn::parse_quote!(fn frame(self) -> Symmetry);
    for (method, signature) in [(orbit, orbit_signature), (frame, frame_signature)] {
        if !method.attrs.is_empty()
            || method.vis != syn::parse_quote!(pub(super))
            || method.sig != signature
            || method.block.stmts.len() != 1
        {
            return Err("unsupported accessor signature".into());
        }
    }
    let Stmt::Expr(orbit_body, None) = &orbit.block.stmts[0] else {
        return Err("unsupported orbit body".into());
    };
    let shift = raw_binary(invariant_argument(orbit_body, &["u32", "try_from"])?, "shr")?;
    let Stmt::Expr(Expr::Index(index), None) = &frame.block.stmts[0] else {
        return Err("unsupported frame body".into());
    };
    if !index.attrs.is_empty()
        || !matches!(index.expr.as_ref(), Expr::Path(path) if path.attrs.is_empty() && path.qself.is_none() && super::syntax_path::plain_path(&path.path, &["Symmetry", "ALL"]))
    {
        return Err("unsupported frame array".into());
    }
    let mask = raw_binary(
        invariant_argument(&index.index, &["usize", "try_from"])?,
        "and",
    )?;
    Ok(format!(
        concat!(
            "definition rust_occurrence_orbit :: \"64 word \\<Rightarrow> 32 word option\" where\n",
            "  \"rust_occurrence_orbit raw = (if unat (drop_bit {shift} raw) < 2^32 then Some (ucast (drop_bit {shift} raw)) else None)\"\n\n",
            "definition rust_occurrence_frame :: \"64 word \\<Rightarrow> nat option\" where\n",
            "  \"rust_occurrence_frame raw = (if unat (raw AND (of_nat {mask} :: 64 word)) < 8 then Some (rust_d4_all ! unat (raw AND (of_nat {mask} :: 64 word))) else None)\"\n"
        ),
        shift = shift,
        mask = mask
    ))
}
