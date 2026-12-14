//! Typed source-expression lowering for the parent fold.
use syn::{BinOp, Expr};

/// Lower source u16 arithmetic to HOL naturals. The caller must separately
/// prove each source operation stays in range.
pub fn lower(root: &Expr, a: &str, b: &str, coefficient: &str) -> Result<String, String> {
    super::lower_expression::<String>(
        root,
        |e| {
            Ok(match e {
                Expr::Paren(p) if p.attrs.is_empty() => vec![p.expr.as_ref()],
                Expr::Binary(x) if x.attrs.is_empty() => vec![x.left.as_ref(), x.right.as_ref()],
                Expr::Call(c) if c.attrs.is_empty() && c.args.len() == 1 => vec![],
                Expr::Path(_) | Expr::Lit(_) => vec![],
                _ => return Err("unsupported parent arithmetic".into()),
            })
        },
        |e, args| match e {
            Expr::Paren(_) => Ok(args[0].clone()),
            Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() => {
                if p.path.is_ident(a) {
                    Ok("a".into())
                } else if p.path.is_ident(b) {
                    Ok("b".into())
                } else {
                    Err("unknown parent arithmetic binding".into())
                }
            }
            Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() => {
                    let v: u16 = n.base10_parse().map_err(|_| "literal outside u16")?;
                    Ok(v.to_string())
                }
                _ => Err("unsupported integer literal".into()),
            },
            Expr::Call(c) => {
                let Expr::Path(p) = c.func.as_ref() else {
                    return Err("indirect conversion".into());
                };
                let expected: syn::Path = syn::parse_quote!(u16::from);
                if !p.attrs.is_empty()
                    || p.qself.is_some()
                    || p.path != expected
                    || !matches!(&c.args[0], Expr::Path(x) if x.attrs.is_empty() && x.qself.is_none() && x.path.is_ident(coefficient))
                {
                    return Err("coefficient conversion changed".into());
                }
                Ok("c".into())
            }
            Expr::Binary(x) => {
                let op = match x.op {
                    BinOp::Add(_) => "+",
                    BinOp::Mul(_) => "*",
                    BinOp::Rem(_) => "mod",
                    _ => return Err("unsupported arithmetic".into()),
                };
                Ok(format!("({} {op} {})", args[0], args[1]))
            }
            _ => Err("unsupported parent arithmetic".into()),
        },
    )
}
