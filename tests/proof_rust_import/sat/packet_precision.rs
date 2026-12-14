//! Source-derived fixed-width parameters for the bounded packet kernel.
use syn::{BinOp, Expr, Item};

fn number(expr: &Expr) -> Result<i128, String> {
    super::lower_expression::<i128>(
        expr,
        |node| {
            Ok(match node {
                Expr::Paren(p) if p.attrs.is_empty() => vec![p.expr.as_ref()],
                Expr::Binary(b) if b.attrs.is_empty() => vec![b.left.as_ref(), b.right.as_ref()],
                Expr::Lit(l) if l.attrs.is_empty() => vec![],
                _ => return Err("unsupported packet constant expression".into()),
            })
        },
        |node, args| match node {
            Expr::Paren(_) => Ok(args[0]),
            Expr::Lit(l) => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() => {
                    n.base10_parse().map_err(|e: syn::Error| e.to_string())
                }
                _ => Err("unsupported packet literal".into()),
            },
            Expr::Binary(b) => match b.op {
                BinOp::Shl(_) => 1_i128
                    .checked_shl(u32::try_from(args[1]).map_err(|_| "packet shift")?)
                    .filter(|factor| *factor > 0)
                    .and_then(|factor| args[0].checked_mul(factor)),
                BinOp::Add(_) => args[0].checked_add(args[1]),
                BinOp::Sub(_) => args[0].checked_sub(args[1]),
                BinOp::Mul(_) => args[0].checked_mul(args[1]),
                _ => return Err("unsupported packet operator".into()),
            }
            .ok_or_else(|| "packet constant overflow".into()),
            _ => Err("unsupported packet expression".into()),
        },
    )
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured packet source".into());
    }
    super::check_rust_namespace_allow(
        &file,
        &["Q", "MODULUS", "RECOVERY_SCALE"],
        &[
            ("Q", "const"),
            ("MODULUS", "const"),
            ("RECOVERY_SCALE", "const"),
        ],
    )?;
    let mut values = Vec::new();
    for (name, ty) in [
        ("Q", "usize"),
        ("MODULUS", "i128"),
        ("RECOVERY_SCALE", "i128"),
    ] {
        let mut constants = file.items.iter().filter_map(|i| match i {
            Item::Const(c) if c.ident == name => Some(c),
            _ => None,
        });
        let c = constants.next().ok_or("missing packet constant")?;
        if constants.next().is_some()
            || !c.attrs.is_empty()
            || !matches!(c.vis, syn::Visibility::Inherited)
            || !matches!(c.ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident(ty))
        {
            return Err("ambiguous packet constant".into());
        }
        values.push(number(&c.expr)?);
    }
    if values != [12, 1_i128 << 39, 1_i128 << 34] {
        return Err("unsupported packet precision".into());
    }
    Ok(format!(
        "definition rust_packet_q :: nat where \"rust_packet_q = {}\"\ndefinition rust_packet_modulus :: nat where \"rust_packet_modulus = {}\"\ndefinition rust_packet_scale :: nat where \"rust_packet_scale = {}\"\n",
        values[0], values[1], values[2]
    ))
}
