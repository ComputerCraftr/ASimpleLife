//! Bit-origin lowering for the cold parent screen. Every stage is a permutation.
use syn::{Expr, Item, parse_quote};

fn routes(expression: &Expr) -> Result<Vec<usize>, String> {
    let mut ops = Vec::new();
    let mut expr = expression;
    loop {
        if *expr == parse_quote!(word) {
            break;
        }
        if let Expr::MethodCall(call) = expr {
            let inner = &call.receiver;
            if *expr == parse_quote!(#inner.reverse_bits()) {
                ops.push(0);
                expr = inner;
                continue;
            }
        }
        if let Expr::Call(call) = expr
            && let Some(inner) = call.args.first()
        {
            if *expr == parse_quote!(mx(#inner)) {
                ops.push(1);
            } else if *expr == parse_quote!(transpose(#inner)) {
                ops.push(2);
            } else {
                return Err("unsupported corner call".into());
            }
            expr = inner;
            continue;
        }
        return Err("unsupported framed corner expression".into());
    }
    // Trace reads from the outermost operation to the input.
    let mut result: Vec<usize> = (0..64).collect();
    for op in ops {
        for i in &mut result {
            if op == 0 {
                *i = 63 - *i;
                continue;
            }
            for shift in [16, 4, 1] {
                let low = |bit: usize| {
                    if op == 1 {
                        bit & shift == 0
                    } else {
                        bit & (3 * shift) == shift
                    }
                };
                let a = low(*i);
                let b = *i >= shift && low(*i - shift);
                if (a && b) || (a && *i + shift >= 64) {
                    return Err("overlapping corner swap".into());
                }
                if a {
                    *i += shift;
                } else if b {
                    *i -= shift;
                }
            }
        }
    }
    Ok(result)
}

pub(super) fn function<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ItemFn, String> {
    let mut matches = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = matches
        .next()
        .ok_or_else(|| format!("missing corner function {name}"))?;
    if matches.next().is_some() {
        return Err(format!("ambiguous corner function {name}"));
    }
    Ok(f)
}

pub(super) fn check_primitives(file: &syn::File) -> Result<(), String> {
    let expected: syn::File = parse_quote! {
    const fn mask(shift: u32) -> u64 {
        let mut result = 0;
        let mut bit = 0;
        while bit < 64 {
            if bit & shift == 0 {
                result |= 1_u64 << bit;
            }
            bit += 1;
        }
        result
    }

    const fn transpose_mask(shift: u32) -> u64 {
        let mut result = 0;
        let mut bit = 0;
        while bit < 64 {
            if bit & (3 * shift) == shift {
                result |= 1_u64 << bit;
            }
            bit += 1;
        }
        result
    }

    #[inline]
    fn swap(word: u64, shift: u32, mask: u64) -> u64 {
        let moved = (word ^ (word >> shift)) & mask;
        word ^ moved ^ (moved << shift)
    }

    #[inline]
    fn mx(x: u64) -> u64 {
        swap(swap(swap(x, 1, mask(1)), 4, mask(4)), 16, mask(16))
    }
    #[inline]
    pub(in crate::hashlife) fn transpose(x: u64) -> u64 {
        swap(
            swap(swap(x, 1, transpose_mask(1)), 4, transpose_mask(4)),
            16,
            transpose_mask(16),
        )
    }

        };
    for item in &expected.items {
        let Item::Fn(f) = item else {
            return Err("expected corner primitive".into());
        };
        if function(file, &f.sig.ident.to_string())? != f {
            return Err("corner primitive changed".into());
        }
    }
    Ok(())
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    check_primitives(&file)?;
    let f = function(&file, "framed_corner")?;
    let [_, syn::Stmt::Expr(Expr::Match(body), None)] = f.block.stmts.as_slice() else {
        return Err("missing corner match".into());
    };
    let signature: syn::Signature =
        parse_quote!(fn framed_corner(word:u64,frame:crate::hashlife::Symmetry)->u64);
    if f.sig != signature
        || *body.expr != parse_quote!(frame)
        || !body.attrs.is_empty()
        || body.arms.len() != 8
        || f.block.stmts[0]
            != parse_quote!(
                use crate::hashlife::Symmetry;
            )
    {
        return Err("corner match signature changed".into());
    }
    let mut words = Vec::new();
    for (arm, name) in body.arms.iter().zip([
        "Identity",
        "Rotate90",
        "Rotate180",
        "Rotate270",
        "MirrorX",
        "MirrorXRotate90",
        "MirrorXRotate180",
        "MirrorXRotate270",
    ]) {
        let id = syn::parse_str::<syn::Ident>(name).map_err(|e| e.to_string())?;
        if !arm.attrs.is_empty() || arm.pat != parse_quote!(Symmetry::#id) {
            return Err("corner action order changed".into());
        }
        words.push(routes(&arm.body)?);
    }
    Ok(format!(
        "definition rust_corner_routes :: \"nat list list\" where\n  \"rust_corner_routes = {words:?}\"\n"
    ))
}
