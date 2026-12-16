//! Compare initialized pooled regions with the actual returned segment fields.
//! This checks local layout correspondence only, not data values or owner liveness.
use super::gc_reserved::method_item_with_attrs;
use std::collections::BTreeMap;
use syn::{Expr, Stmt, parse::Parser, parse_quote};

fn affine(expr: &Expr, binder: &syn::Ident) -> Result<(u64, u64), String> {
    super::lower_expression::<(u64, u64)>(
        expr,
        |e| match e {
            Expr::Paren(x) if x.attrs.is_empty() => Ok(vec![&x.expr]),
            Expr::Binary(x) if x.attrs.is_empty() => Ok(vec![&x.left, &x.right]),
            Expr::Path(_) | Expr::Lit(_) => Ok(vec![]),
            _ => Err("unsupported pooled region expression".into()),
        },
        |e, terms| match e {
            Expr::Paren(_) => Ok(terms[0]),
            Expr::Path(p)
                if p.attrs.is_empty()
                    && p.qself.is_none()
                    && p.path.get_ident() == Some(binder) =>
            {
                Ok((1, 0))
            }
            Expr::Path(p)
                if p.attrs.is_empty()
                    && p.qself.is_none()
                    && p.path.is_ident("NODE_SEGMENT_LEN") =>
            {
                Ok((0, 4096))
            }
            Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() => {
                    Ok((0, n.base10_parse().map_err(|_| "region literal")?))
                }
                _ => Err("unsupported region literal".into()),
            },
            Expr::Binary(b) => {
                let (ac, av) = terms[0];
                let (bc, bv) = terms[1];
                match b.op {
                    syn::BinOp::Add(_) => Ok((
                        ac.checked_add(bc).ok_or("coefficient overflow")?,
                        av.checked_add(bv).ok_or("offset overflow")?,
                    )),
                    syn::BinOp::Mul(_) if ac == 0 => Ok((
                        bc.checked_mul(av).ok_or("coefficient overflow")?,
                        bv.checked_mul(av).ok_or("offset overflow")?,
                    )),
                    syn::BinOp::Mul(_) if bc == 0 => Ok((
                        ac.checked_mul(bv).ok_or("coefficient overflow")?,
                        av.checked_mul(bv).ok_or("offset overflow")?,
                    )),
                    syn::BinOp::Div(_) if ac == 0 && bc == 0 && bv != 0 => Ok((0, av / bv)),
                    _ => Err("nonlinear or unsafe region expression".into()),
                }
            }
            _ => Err("unsupported region term".into()),
        },
    )
}

fn macro_of(stmt: &Stmt) -> Option<&syn::Macro> {
    match stmt {
        Stmt::Macro(m) => Some(&m.mac),
        Stmt::Expr(Expr::Macro(m), _) => Some(&m.mac),
        _ => None,
    }
}
fn args(mac: &syn::Macro) -> Result<Vec<Expr>, String> {
    syn::punctuated::Punctuated::<Expr, syn::Token![,]>::parse_terminated
        .parse2(mac.tokens.clone())
        .map(|values| values.into_iter().collect())
        .map_err(|e| e.to_string())
}

pub fn translate(source: &str, arena_source: &str) -> Result<String, String> {
    let arena = syn::parse_file(arena_source).map_err(|e| e.to_string())?;
    super::gc_pool_address::verify_segment_constants(&arena)?;
    // The exact checked local macro and poll signature must also be accepted.
    super::gc_pool_init::translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let poll = method_item_with_attrs(&file, "PreparedNodeSegment", "poll", &[])?;
    let mut selectors = poll.block.stmts.iter().filter_map(|stmt| match stmt {
        Stmt::Expr(Expr::Match(m), _) if *m.expr == parse_quote!(self.step) => Some(m),
        _ => None,
    });
    let selector = selectors.next().ok_or("missing segment step selector")?;
    if selectors.next().is_some() {
        return Err("ambiguous segment step selector".into());
    }
    if selector.arms.len() != 15 {
        return Err("changed segment step count".into());
    }
    let fingerprint: syn::Arm = parse_quote!(
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        8 => initialize!(fingerprints, u64, NODE_SEGMENT_LEN, 0),
    );
    let compact: syn::Arm = parse_quote!(
        #[cfg(feature = "compact-arena-fingerprint")]
        8 => { if *budget == 0 { return Ok(None); } *budget -= 1; self.step += 1; return Ok(None); }
    );
    let final_arm: syn::Arm = parse_quote!(_ => {});
    if selector.arms[8] != fingerprint
        || selector.arms[9] != compact
        || selector.arms[14] != final_arm
    {
        return Err("changed segment special steps".into());
    }
    let feature: syn::Attribute = parse_quote!(#[cfg(feature = "pooled-loader-scratch")]);
    let mut initialized = BTreeMap::new();
    let mut pooled_steps = Vec::new();
    for arm in &selector.arms {
        let Expr::Block(outer) = arm.body.as_ref() else {
            continue;
        };
        let Some(Stmt::Expr(Expr::If(guard), _)) = outer.block.stmts.first() else {
            continue;
        };
        if guard.attrs != [feature.clone()] {
            continue;
        }
        if !arm.attrs.is_empty() || outer.block.stmts.len() != 2 {
            return Err("changed pooled step structure".into());
        }
        let syn::Pat::Lit(step) = &arm.pat else {
            return Err("nonliteral pooled step".into());
        };
        let syn::Lit::Int(step) = &step.lit else {
            return Err("noninteger pooled step".into());
        };
        pooled_steps.push(
            step.base10_parse::<u8>()
                .map_err(|_| "pooled step overflow")?,
        );
        if guard.else_branch.is_some() {
            return Err("pooled guard else".into());
        }
        let Expr::Let(binding) = guard.cond.as_ref() else {
            return Err("pooled guard binding".into());
        };
        if *binding.expr != parse_quote!(self.pool_offset) {
            return Err("pooled guard source".into());
        }
        let syn::Pat::TupleStruct(pattern) = binding.pat.as_ref() else {
            return Err("pooled guard pattern".into());
        };
        if !pattern.path.is_ident("Some") || pattern.elems.len() != 1 {
            return Err("pooled guard some".into());
        }
        let syn::Pat::Ident(base) = &pattern.elems[0] else {
            return Err("pooled guard variable".into());
        };
        let mut nested = guard.then_branch.stmts.iter();
        let first = nested.next().ok_or("missing pooled region")?;
        let (offset, call_stmt) = if let Stmt::Local(local) = first {
            if local.pat != parse_quote!(offset) {
                return Err("pooled offset variable".into());
            }
            let Some(init) = &local.init else {
                return Err("pooled offset binding".into());
            };
            let Expr::Try(try_) = init.expr.as_ref() else {
                return Err("pooled offset try".into());
            };
            let Expr::MethodCall(ok) = try_.expr.as_ref() else {
                return Err("pooled offset result".into());
            };
            if ok.method != "ok_or" || ok.args.len() != 1 || ok.args[0] != parse_quote!(()) {
                return Err("pooled offset error".into());
            }
            let Expr::MethodCall(add) = ok.receiver.as_ref() else {
                return Err("pooled offset add".into());
            };
            if add.method != "checked_add"
                || add.args.len() != 1
                || !matches!(add.receiver.as_ref(), Expr::Path(p) if p.path.get_ident() == Some(&base.ident))
            {
                return Err("pooled checked base".into());
            }
            let (coefficient, value) = affine(&add.args[0], &base.ident)?;
            if coefficient != 0 {
                return Err("pooled offset uses base twice".into());
            }
            (value, nested.next().ok_or("missing pooled initializer")?)
        } else {
            (0, first)
        };
        if nested.next().is_some() {
            return Err("extra pooled initialization statement".into());
        }
        let call = macro_of(call_stmt).ok_or("missing pool macro")?;
        if !call.path.is_ident("initialize_pool") {
            return Err("wrong pool macro".into());
        }
        let call_args = args(call)?;
        if call_args.len() != 3 || call_args[0] != parse_quote!(offset) {
            return Err("pooled macro arguments".into());
        }
        let (coefficient, length) = affine(&call_args[1], &base.ident)?;
        if coefficient != 0 || length == 0 {
            return Err("pooled region length".into());
        }
        let fallback = outer
            .block
            .stmts
            .last()
            .and_then(macro_of)
            .ok_or("missing owned fallback")?;
        if !fallback.path.is_ident("initialize") {
            return Err("wrong owned fallback".into());
        }
        let expected: syn::Macro = match pooled_steps.last().copied() {
            Some(0) => parse_quote!(initialize!(levels, u8, NODE_SEGMENT_LEN, 0)),
            Some(1) => parse_quote!(initialize!(population_los, u64, NODE_SEGMENT_LEN, 0)),
            Some(2) => parse_quote!(initialize!(population_his, u64, NODE_SEGMENT_LEN, 0)),
            Some(3) => parse_quote!(initialize!(flags, u8, NODE_SEGMENT_LEN, 0)),
            Some(4) => parse_quote!(initialize!(
                nws,
                NodeId,
                NODE_SEGMENT_LEN,
                NodeId::default()
            )),
            Some(5) => parse_quote!(initialize!(
                nes,
                NodeId,
                NODE_SEGMENT_LEN,
                NodeId::default()
            )),
            Some(6) => parse_quote!(initialize!(
                sws,
                NodeId,
                NODE_SEGMENT_LEN,
                NodeId::default()
            )),
            Some(7) => parse_quote!(initialize!(
                ses,
                NodeId,
                NODE_SEGMENT_LEN,
                NodeId::default()
            )),
            Some(9) => parse_quote!(initialize!(orbit_words, u32, NODE_SEGMENT_LEN, 0)),
            Some(10) => parse_quote!(initialize!(mark_words, u64, NODE_SEGMENT_LEN / 64, 0)),
            Some(11) => parse_quote!(initialize!(remap, NodeId, NODE_SEGMENT_LEN, NodeId::MAX)),
            Some(12) => parse_quote!(initialize!(generations, u32, NODE_SEGMENT_LEN, 0)),
            _ => return Err("unexpected initialization step".into()),
        };
        // Parse macro arguments as expressions to avoid relying on token spacing.
        if args(fallback)? != args(&expected)? {
            return Err("changed owned initialization arguments".into());
        }
        let fill: Expr = if pooled_steps.last() == Some(&11) {
            parse_quote!(u64::MAX)
        } else {
            parse_quote!(0)
        };
        if call_args[2] != fill {
            return Err("changed pooled initialization value".into());
        }
        let owned = args(fallback)?;
        let Some(Expr::Path(field)) = owned.first() else {
            return Err("owned column name".into());
        };
        let field = field
            .path
            .get_ident()
            .ok_or("qualified owned column")?
            .to_string();
        if initialized.insert(field, (offset, length)).is_some() {
            return Err("duplicate pooled initialization field".into());
        }
    }
    if pooled_steps != [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12] {
        return Err("missing or reordered pooled steps".into());
    }
    let Some(Stmt::Expr(Expr::Call(ok), None)) = poll.block.stmts.last() else {
        return Err("segment return".into());
    };
    let Some(Expr::Call(some)) = ok.args.first() else {
        return Err("segment option".into());
    };
    let Some(Expr::Struct(segment)) = some.args.first() else {
        return Err("segment construction".into());
    };
    if !ok.func.eq(&parse_quote!(Ok))
        || !some.func.eq(&parse_quote!(Some))
        || !segment.path.is_ident("NodeSegment")
        || segment.rest.is_some()
    {
        return Err("changed segment result".into());
    }
    let mut published = BTreeMap::new();
    for field in &segment.fields {
        if field.attrs != [feature.clone()] {
            continue;
        }
        let syn::Member::Named(name) = &field.member else {
            return Err("pooled field name".into());
        };
        let Expr::Match(choice) = &field.expr else {
            return Err("pooled field selector".into());
        };
        if *choice.expr != parse_quote!(self.pool_offset) || choice.arms.len() != 2 {
            return Err("pooled field choice".into());
        }
        let syn::Pat::TupleStruct(pattern) = &choice.arms[0].pat else {
            return Err("pooled field pattern".into());
        };
        if !pattern.path.is_ident("Some") || pattern.elems.len() != 1 {
            return Err("pooled field some".into());
        }
        let syn::Pat::Ident(base) = &pattern.elems[0] else {
            return Err("pooled field binder".into());
        };
        let body = match choice.arms[0].body.as_ref() {
            Expr::Block(block) => match block.block.stmts.as_slice() {
                [Stmt::Expr(expr, None)] => expr,
                _ => return Err("pooled field block".into()),
            },
            expr => expr,
        };
        let Expr::Call(call) = body else {
            return Err("pooled field constructor".into());
        };
        let Expr::Path(path) = call.func.as_ref() else {
            return Err("pooled constructor path".into());
        };
        if path.path.segments.len() != 3
            || path.path.segments[0].ident != "super"
            || path.path.segments[2].ident != "Pooled"
            || call.args.len() != 1
        {
            return Err("pooled constructor kind".into());
        }
        let (coefficient, offset) = affine(&call.args[0], &base.ident)?;
        if coefficient != 1 || published.insert(name.to_string(), offset).is_some() {
            return Err("pooled field address".into());
        }
    }
    if initialized.len() != published.len()
        || initialized
            .iter()
            .any(|(field, (offset, _))| published.get(field) != Some(offset))
    {
        return Err("pooled initialization/publication layout mismatch".into());
    }
    let mut intervals: Vec<_> = initialized.values().copied().collect();
    intervals.sort_unstable();
    if intervals
        .iter()
        .any(|(start, len)| start.checked_add(*len).is_none_or(|end| end > 23616))
        || intervals
            .windows(2)
            .any(|pair| pair[0].0 + pair[0].1 > pair[1].0)
    {
        return Err("pooled initialization intervals overlap or escape claim".into());
    }
    use std::fmt::Write as _;
    let mut result = String::from(
        "definition rust_gc_initialized_intervals :: \"(nat \\<times> nat) list\" where\n  \"rust_gc_initialized_intervals = [",
    );
    for (i, (start, len)) in intervals.iter().enumerate() {
        if i != 0 {
            result.push_str(", ");
        }
        write!(&mut result, "({start},{len})").map_err(|e| e.to_string())?;
    }
    result.push_str("]\"\n");
    Ok(result)
}
