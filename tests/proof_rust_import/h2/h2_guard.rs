//! Narrow source-derived lowering for the bounded H2 mask program.
use quote::ToTokens;
use std::collections::BTreeMap;
use syn::visit::{self, Visit};
use syn::{BinOp, Expr, Item, Lit, Pat, Stmt};

pub(super) fn expression(
    expr: &Expr,
    vars: &BTreeMap<String, u64>,
    width: u32,
) -> Result<u64, String> {
    super::lower_expression(
        expr,
        |e| match e {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&*p.expr]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&*b.left, &*b.right]),
            Expr::Lit(l) if l.attrs.is_empty() => Ok(vec![]),
            Expr::Path(p) if p.attrs.is_empty() => Ok(vec![]),
            _ => Err("unsupported H2 integer expression".into()),
        },
        |e, v| match e {
            Expr::Paren(_) => Ok(v[0]),
            Expr::Lit(v) => match &v.lit {
                Lit::Int(n)
                    if n.suffix().is_empty() || n.suffix() == "u32" || n.suffix() == "u64" =>
                {
                    if width == 32 && n.suffix() == "u64" {
                        return Err("wrong literal type".into());
                    }
                    let value = n
                        .base10_parse::<u64>()
                        .map_err(|e| format!("invalid H2 literal: {e}"))?;
                    if width == 32 && value > u64::from(u32::MAX) {
                        return Err("u32 literal overflow".into());
                    }
                    Ok(value)
                }
                _ => Err("unsupported H2 literal".into()),
            },
            Expr::Path(p)
                if p.qself.is_none()
                    && p.path.leading_colon.is_none()
                    && p.path.segments.len() == 1
                    && matches!(p.path.segments[0].arguments, syn::PathArguments::None) =>
            {
                vars.get(&p.path.segments[0].ident.to_string())
                    .copied()
                    .ok_or_else(|| "unknown H2 variable".into())
            }
            Expr::Binary(b) => {
                let x = v[0];
                let y = v[1];
                let limit = if width == 32 {
                    u64::from(u32::MAX)
                } else {
                    u64::MAX
                };
                let result = match b.op {
                    BinOp::Add(_) => x.checked_add(y),
                    BinOp::Sub(_) => x.checked_sub(y),
                    BinOp::Mul(_) => x.checked_mul(y),
                    BinOp::BitAnd(_) => Some(x & y),
                    BinOp::BitOr(_) => Some(x | y),
                    BinOp::Div(_) => x.checked_div(y),
                    BinOp::Rem(_) => x.checked_rem(y),
                    BinOp::Shl(_) => u32::try_from(y)
                        .ok()
                        .filter(|n| *n < width)
                        .and_then(|n| x.checked_shl(n)),
                    BinOp::Shr(_) => u32::try_from(y)
                        .ok()
                        .filter(|n| *n < width)
                        .and_then(|n| x.checked_shr(n)),
                    _ => return Err("unsupported H2 integer operator".into()),
                }
                .filter(|value| *value <= limit)
                .ok_or_else(|| "H2 arithmetic out of range".to_string())?;
                Ok(result)
            }
            _ => Err("unsupported H2 expression".into()),
        },
    )
}

struct Matches<'a> {
    matches: Vec<&'a syn::ExprMatch>,
}
impl<'a> Visit<'a> for Matches<'a> {
    fn visit_expr_match(&mut self, item: &'a syn::ExprMatch) {
        self.matches.push(item);
        visit::visit_expr_match(self, item);
    }
}

fn body_is(actual: &syn::Block, expected: &str) -> Result<(), String> {
    let template: syn::Block =
        syn::parse_str(expected).map_err(|e| format!("bad importer template: {e}"))?;
    if actual.to_token_stream().to_string() == template.to_token_stream().to_string() {
        Ok(())
    } else {
        Err("unsupported H2 control flow".into())
    }
}

// Replace only the match arms for the fixed loop-shape check. The actual arms
// remain in the original AST and are independently evaluated below.
struct EraseArms;
impl syn::visit_mut::VisitMut for EraseArms {
    fn visit_expr_match_mut(&mut self, node: &mut syn::ExprMatch) {
        node.arms = vec![syn::parse_quote!(_ => (0, 0))];
    }
}

pub struct GuardMasks {
    pub base: u64,
    pub morton: [u64; 8],
}

pub fn import_masks(source: &str) -> Result<GuardMasks, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut mask = None;
    let mut morton = None;
    let mut transformed = None;
    let mut masks = None;
    let mut guard = None;
    for item in &file.items {
        let previous = match item {
            Item::Const(c) if c.ident == "H2_EMPTY_MASK" => mask.replace(c).map(|c| &c.ident),
            Item::Const(c) if c.ident == "H2_MORTON_MASKS" => masks.replace(c).map(|c| &c.ident),
            Item::Fn(f) if f.sig.ident == "morton_index" => morton.replace(f).map(|f| &f.sig.ident),
            Item::Fn(f) if f.sig.ident == "transformed_morton_mask" => {
                transformed.replace(f).map(|f| &f.sig.ident)
            }
            Item::Fn(f) if f.sig.ident == "h2_leaf_empty" => guard.replace(f).map(|f| &f.sig.ident),
            _ => None,
        };
        if let Some(name) = previous {
            return Err(format!("duplicate H2 declaration {name}"));
        }
    }
    let mask = mask.ok_or("missing H2 mask")?;
    if !matches!(&*mask.ty, syn::Type::Path(t) if t.path.is_ident("u64")) || !mask.attrs.is_empty()
    {
        return Err("invalid mask declaration".into());
    }
    if !matches!(&*mask.expr, Expr::Lit(l) if matches!(&l.lit, Lit::Int(n) if n.suffix().is_empty() || n.suffix() == "u64"))
    {
        return Err("unsupported base mask initializer".into());
    }
    let base = expression(&mask.expr, &BTreeMap::new(), 64)?;
    let morton = morton.ok_or("missing Morton function")?;
    let morton_signature: syn::Signature =
        syn::parse_str("const fn morton_index(x: u32, y: u32) -> u32")
            .map_err(|e| format!("signature: {e}"))?;
    if morton.sig.to_token_stream().to_string() != morton_signature.to_token_stream().to_string()
        || !morton.attrs.is_empty()
    {
        return Err("unsupported Morton signature".into());
    }
    let [Stmt::Expr(morton_expr, None)] = morton.block.stmts.as_slice() else {
        return Err("unsupported Morton body".into());
    };
    let transformed = transformed.ok_or("missing H2 transform")?;
    let transform_signature: syn::Signature =
        syn::parse_str("const fn transformed_morton_mask(action: u8) -> u64")
            .map_err(|e| format!("signature: {e}"))?;
    if transformed.sig.to_token_stream().to_string()
        != transform_signature.to_token_stream().to_string()
        || !transformed.attrs.is_empty()
    {
        return Err("unsupported transform signature".into());
    }
    let mut matches = Matches { matches: vec![] };
    matches.visit_block(&transformed.block);
    let [selection] = matches.matches.as_slice() else {
        return Err("expected one action match".into());
    };
    let mut checked = (*transformed.block).clone();
    syn::visit_mut::VisitMut::visit_block_mut(&mut EraseArms, &mut checked);
    body_is(
        &checked,
        r#"{ let mut result = 0_u64; let mut y = 0_u32; while y < 8 { let mut x = 0_u32; while x < 8 { if H2_EMPTY_MASK & (1_u64 << (y * 8 + x)) != 0 { let (a,b) = match action { _ => (0,0) }; result |= 1_u64 << (63 - morton_index(a,b)); } x += 1; } y += 1; } result }"#,
    )?;
    let masks = masks.ok_or("missing mask array")?;
    if !masks.attrs.is_empty()
        || !matches!(&*masks.ty,
        syn::Type::Array(a) if matches!(&*a.elem, syn::Type::Path(t) if t.path.is_ident("u64"))
            && matches!(&a.len, Expr::Lit(l) if matches!(&l.lit, Lit::Int(n) if n.base10_parse::<u64>().ok()==Some(8))))
    {
        return Err("unsupported mask array type".into());
    }
    if selection
        .arms
        .iter()
        .any(|arm| !arm.attrs.is_empty() || !matches!(&arm.pat, Pat::Wild(_) | Pat::Lit(_)))
    {
        return Err("unsupported action pattern".into());
    }
    let Expr::Array(array) = &*masks.expr else {
        return Err("unsupported mask array".into());
    };
    if array.elems.len() != 8 {
        return Err("wrong mask count".into());
    }
    let mut output = [0; 8];
    for (slot, call) in output.iter_mut().zip(&array.elems) {
        let Expr::Call(call) = call else {
            return Err("unsupported mask call".into());
        };
        if !matches!(&*call.func, Expr::Path(p) if p.path.is_ident("transformed_morton_mask"))
            || call.args.len() != 1
        {
            return Err("invalid mask call".into());
        }
        let action = expression(&call.args[0], &BTreeMap::new(), 32)?;
        if action >= 8 {
            return Err("invalid action".into());
        }
        let arm = selection
            .arms
            .iter()
            .find(|arm| match &arm.pat {
                Pat::Lit(l) => {
                    matches!(&l.lit, Lit::Int(n) if n.base10_parse::<u64>().ok()==Some(action))
                }
                Pat::Wild(_) => true,
                _ => false,
            })
            .ok_or("missing action arm")?;
        let Expr::Tuple(pair) = &*arm.body else {
            return Err("unsupported action tuple".into());
        };
        if pair.elems.len() != 2 {
            return Err("invalid action tuple".into());
        }
        let mut transformed_mask = 0u64;
        for y in 0..8u64 {
            for x in 0..8u64 {
                if base & (1u64 << (y * 8 + x)) == 0 {
                    continue;
                }
                let vars = BTreeMap::from([("x".to_string(), x), ("y".to_string(), y)]);
                let a = expression(&pair.elems[0], &vars, 32)?;
                let b = expression(&pair.elems[1], &vars, 32)?;
                if a >= 8 || b >= 8 {
                    return Err("transform coordinate out of bounds".into());
                }
                let vars = BTreeMap::from([("x".to_string(), a), ("y".to_string(), b)]);
                let position = expression(morton_expr, &vars, 32)?;
                if position >= 64 {
                    return Err("Morton index out of bounds".into());
                }
                transformed_mask |= 1u64 << (63 - position);
            }
        }
        *slot = transformed_mask;
    }
    let guard = guard.ok_or("missing H2 predicate")?;
    if guard.sig.constness.is_some()
        || guard.sig.asyncness.is_some()
        || !matches!(guard.sig.safety, syn::Safety::Default)
        || guard.sig.abi.is_some()
        || guard.sig.variadic.is_some()
        || guard.sig.generics.where_clause.is_some()
        || !guard.sig.generics.params.is_empty()
        || guard.attrs.iter().any(|a| !a.path().is_ident("doc"))
    {
        return Err("unsupported guard signature".into());
    }
    let mut inputs = guard.sig.inputs.iter();
    let Some(syn::FnArg::Typed(input)) = inputs.next() else {
        return Err("invalid guard arguments".into());
    };
    if inputs.next().is_some() {
        return Err("invalid guard arguments".into());
    }
    let Pat::Ident(input_name) = &*input.pat else {
        return Err("invalid guard input".into());
    };
    if !input.attrs.is_empty()
        || !input_name.attrs.is_empty()
        || input_name.by_ref.is_some()
        || input_name.mutability.is_some()
        || input_name.subpat.is_some()
        || !matches!(&*input.ty, syn::Type::Path(t) if t.path.is_ident("u64"))
        || !matches!(&guard.sig.output, syn::ReturnType::Type(_, ty) if matches!(&**ty, syn::Type::Path(t) if t.path.is_ident("bool")))
    {
        return Err("invalid guard types".into());
    }
    let [Stmt::Expr(Expr::MethodCall(any), None)] = guard.block.stmts.as_slice() else {
        return Err("invalid guard body".into());
    };
    if !any.attrs.is_empty()
        || any.method != "any"
        || any.args.len() != 1
        || any.turbofish.is_some()
    {
        return Err("invalid guard any call".into());
    }
    let Expr::MethodCall(iter) = &*any.receiver else {
        return Err("invalid mask iterator".into());
    };
    if !iter.attrs.is_empty()
        || iter.method != "iter"
        || !iter.args.is_empty()
        || iter.turbofish.is_some()
        || !matches!(&*iter.receiver, Expr::Path(path) if path.path.is_ident("H2_MORTON_MASKS"))
    {
        return Err("invalid mask iterator".into());
    }
    let Expr::Closure(closure) = &any.args[0] else {
        return Err("invalid any closure".into());
    };
    let mut closure_inputs = closure.inputs.iter();
    let Some(Pat::Ident(mask_name)) = closure_inputs.next() else {
        return Err("invalid any closure input".into());
    };
    if closure_inputs.next().is_some() {
        return Err("invalid any closure input".into());
    }
    if !closure.attrs.is_empty()
        || closure.capture.is_some()
        || closure.asyncness.is_some()
        || closure.constness.is_some()
        || closure.lifetimes.is_some()
        || !matches!(closure.output, syn::ReturnType::Default)
        || !mask_name.attrs.is_empty()
        || mask_name.by_ref.is_some()
        || mask_name.ident == input_name.ident
        || mask_name.mutability.is_some()
        || mask_name.subpat.is_some()
    {
        return Err("ambiguous guard bindings".into());
    }
    let Expr::Binary(eq) = &*closure.body else {
        return Err("invalid guard comparison".into());
    };
    if !eq.attrs.is_empty()
        || !matches!(eq.op, BinOp::Eq(_))
        || expression(&eq.right, &BTreeMap::new(), 64)? != 0
    {
        return Err("invalid guard comparison".into());
    }
    let Expr::Binary(and) = &*eq.left else {
        return Err("invalid guard intersection".into());
    };
    let Expr::Unary(not) = &*and.right else {
        return Err("invalid guard mask".into());
    };
    if !and.attrs.is_empty()
        || !not.attrs.is_empty()
        || !matches!(and.op, BinOp::BitAnd(_))
        || !matches!(not.op, syn::UnOp::Not(_))
        || !matches!(&*and.left, Expr::Path(p) if p.path.is_ident(&input_name.ident))
        || !matches!(&*not.expr, Expr::Path(p) if p.path.is_ident(&mask_name.ident))
    {
        return Err("invalid guard bindings or operations".into());
    }
    Ok(GuardMasks {
        base,
        morton: output,
    })
}

pub fn translate(source: &str) -> Result<String, String> {
    let GuardMasks { base, morton } = import_masks(source)?;
    let elements = morton
        .iter()
        .map(|n| format!("{n} :: 64 word"))
        .collect::<Vec<_>>()
        .join(", ");
    Ok(format!(
        r#"definition rust_h2_base_mask :: "64 word" where "rust_h2_base_mask = {base}"

definition rust_h2_masks :: "64 word list" where "rust_h2_masks = [{elements}]"

definition rust_h2_leaf_empty :: "64 word \<Rightarrow> bool" where
  "rust_h2_leaf_empty bits \<longleftrightarrow> (\<exists>m \<in> set rust_h2_masks. bits AND NOT m = 0)"
"#
    ))
}
