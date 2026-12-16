//! Extract the actual pooled segment offsets from the typed Rust syntax.
use super::gc_reserved::method_item_with_attrs;
use syn::{BinOp, Expr, Stmt, parse_quote};

fn lower_offset(root: &Expr, binder: &syn::Ident) -> Result<String, String> {
    super::lower_expression::<String>(
        root,
        |e| {
            Ok(match e {
                Expr::Paren(e) if e.attrs.is_empty() => vec![&e.expr],
                Expr::Binary(e) if e.attrs.is_empty() => vec![&e.left, &e.right],
                Expr::Path(_) | Expr::Lit(_) => vec![],
                _ => return Err("unsupported pooled offset".into()),
            })
        },
        |e, terms| match e {
            Expr::Paren(_) => Ok(terms[0].clone()),
            Expr::Path(p)
                if p.attrs.is_empty()
                    && p.qself.is_none()
                    && p.path.get_ident() == Some(binder) =>
            {
                Ok("base".into())
            }
            Expr::Path(p)
                if p.attrs.is_empty()
                    && p.qself.is_none()
                    && p.path.is_ident("NODE_SEGMENT_LEN") =>
            {
                Ok("4096".into())
            }
            Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() => Ok(n
                    .base10_parse::<u32>()
                    .map_err(|_| "pool offset literal")?
                    .to_string()),
                _ => Err("unsupported pool offset literal".into()),
            },
            Expr::Binary(b) => {
                let op = match b.op {
                    BinOp::Add(_) => "+",
                    BinOp::Mul(_) => "*",
                    BinOp::Div(_) => "div",
                    _ => return Err("unsupported pool offset operator".into()),
                };
                Ok(format!("({} {op} {})", terms[0], terms[1]))
            }
            _ => Err("unsupported pooled offset term".into()),
        },
    )
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let poll = method_item_with_attrs(&file, "PreparedNodeSegment", "poll", &[])?;
    let expected_sig: syn::Signature = parse_quote!(fn poll(&mut self, budget: &mut usize, receipt: &mut NodeAllocationReceipt, #[cfg(feature = "pooled-loader-scratch")] pool: &mut super::block_pool::BlockPool,) -> Result<Option<NodeSegment>, ()>);
    let expected_vis: syn::Visibility = parse_quote!(pub(super));
    if poll.sig != expected_sig || poll.vis != expected_vis {
        return Err("segment poll signature changed".into());
    }
    let Some(Stmt::Expr(Expr::Call(ok), None)) = poll.block.stmts.last() else {
        return Err("segment poll return changed".into());
    };
    if *ok.func != parse_quote!(Ok) || ok.args.len() != 1 {
        return Err("segment result changed".into());
    }
    let Expr::Call(some) = &ok.args[0] else {
        return Err("segment optional result changed".into());
    };
    if *some.func != parse_quote!(Some) || some.args.len() != 1 {
        return Err("segment optional result changed".into());
    }
    let Expr::Struct(segment) = &some.args[0] else {
        return Err("segment construction changed".into());
    };
    if !segment.path.is_ident("NodeSegment") || segment.rest.is_some() {
        return Err("segment constructor changed".into());
    }
    let fields = [
        ("population_los", "PopulationColumn"),
        ("population_his", "PopulationColumn"),
        ("nes", "ChildColumn"),
        ("sws", "ChildColumn"),
        ("ses", "ChildColumn"),
        ("nws", "ChildColumn"),
        ("remap", "ChildColumn"),
        ("levels", "ByteColumn"),
        ("mark_words", "PopulationColumn"),
        ("flags", "ByteColumn"),
        ("orbit_words", "U32Column"),
        ("generations", "U32Column"),
    ];
    let feature: syn::Attribute = parse_quote!(#[cfg(feature = "pooled-loader-scratch")]);
    let mut output = String::new();
    for (field, column) in fields {
        let mut matching = segment.fields.iter().filter(|f| {
            matches!(&f.member, syn::Member::Named(id) if id == field)
                && f.attrs == [feature.clone()]
        });
        let f = matching
            .next()
            .ok_or_else(|| format!("missing pooled field {field}"))?;
        if matching.next().is_some() {
            return Err(format!("duplicate pooled field {field}"));
        }
        let Expr::Match(m) = &f.expr else {
            return Err(format!("field {field} branch"));
        };
        if *m.expr != parse_quote!(self.pool_offset) || m.arms.len() != 2 {
            return Err(format!("field {field} selector"));
        }
        let Some(arm) = m.arms.first() else {
            return Err("missing pooled arm".into());
        };
        let syn::Pat::TupleStruct(pattern) = &arm.pat else {
            return Err("pooled pattern".into());
        };
        if !pattern.path.is_ident("Some") || pattern.elems.len() != 1 {
            return Err("pooled some pattern".into());
        }
        let syn::Pat::Ident(id) = &pattern.elems[0] else {
            return Err("pooled base binding".into());
        };
        let body = match arm.body.as_ref() {
            Expr::Block(b) if b.attrs.is_empty() && b.label.is_none() => {
                match b.block.stmts.as_slice() {
                    [Stmt::Expr(expr, None)] => expr,
                    _ => return Err("pooled branch block".into()),
                }
            }
            expr => expr,
        };
        let Expr::Call(call) = body else {
            return Err("pooled column constructor".into());
        };
        let Expr::Path(path) = call.func.as_ref() else {
            return Err("pooled constructor path".into());
        };
        if path.path.segments.len() != 3
            || path.path.segments[0].ident != "super"
            || path.path.segments[1].ident != column
            || path.path.segments[2].ident != "Pooled"
            || call.args.len() != 1
        {
            return Err(format!("wrong pooled column {field}"));
        }
        let expr = lower_offset(&call.args[0], &id.ident)?;
        output.push_str(&format!("definition rust_gc_pool_offset_{field} :: \"nat \\<Rightarrow> nat\" where\n  \"rust_gc_pool_offset_{field} base = {expr}\"\n"));
    }
    Ok(output)
}
