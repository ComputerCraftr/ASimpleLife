//! Checked lowering of the scalar modular power loop on bounded u64 inputs.
use super::monge_schedule::binding;
use syn::{Expr, FnArg, Item, Pat, Stmt};

pub fn translate(file: &syn::File) -> Result<String, String> {
    let mut fs = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "power" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("missing scalar power")?;
    if fs.next().is_some() || !f.attrs.is_empty() || !matches!(f.vis, syn::Visibility::Inherited) {
        return Err("ambiguous scalar power".into());
    }
    let args: Vec<_> = f.sig.inputs.iter().collect();
    let [base, exponent] = args.as_slice() else {
        return Err("power arguments".into());
    };
    let (FnArg::Typed(base), FnArg::Typed(exponent)) = (*base, *exponent) else {
        return Err("power argument kinds".into());
    };
    let (Pat::Ident(base), Pat::Ident(exponent)) = (base.pat.as_ref(), exponent.pat.as_ref())
    else {
        return Err("power binding".into());
    };
    if base.mutability.is_none()
        || exponent.mutability.is_none()
        || !base.attrs.is_empty()
        || !exponent.attrs.is_empty()
        || base.by_ref.is_some()
        || exponent.by_ref.is_some()
        || base.subpat.is_some()
        || exponent.subpat.is_some()
    {
        return Err("power binding modifiers".into());
    }
    let base = &base.ident;
    let exponent = &exponent.ident;
    let expected: syn::Signature =
        syn::parse_quote!(fn power(mut #base: u64, mut #exponent: usize) -> u64);
    let mut actual = f.sig.clone();
    actual.inputs = actual.inputs.into_iter().collect();
    if actual != expected
        || base == exponent
        || ["P", "u64", "usize", "power"]
            .iter()
            .any(|x| base == *x || exponent == *x)
    {
        return Err("power signature or shadow".into());
    }
    let [
        Stmt::Local(initial),
        Stmt::Expr(Expr::While(loop_), None),
        Stmt::Expr(tail, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("power body".into());
    };
    let (result, init) = binding(initial, true)?;
    let result: syn::Ident = syn::parse_str(&result).map_err(|_| "power result")?;
    if &result == base
        || &result == exponent
        || ["P", "u64", "usize", "power"].iter().any(|x| result == *x)
    {
        return Err("power result shadow".into());
    }
    let expected_initial: Expr = syn::parse_quote!(1);
    let expected_condition: Expr = syn::parse_quote!(#exponent > 0);
    let expected_tail: Expr = syn::parse_quote!(#result);
    let expected_if: Stmt =
        syn::parse_quote!(if #exponent & 1 != 0 { #result = #result * #base % P; });
    let expected_square: Stmt = syn::parse_quote!(#base = #base * #base % P;);
    let expected_shift: Stmt = syn::parse_quote!(#exponent >>= 1;);
    if *init != expected_initial
        || !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || *loop_.cond != expected_condition
        || loop_.body.stmts != [expected_if, expected_square, expected_shift]
        || *tail != expected_tail
    {
        return Err("unsupported scalar power loop".into());
    }
    Ok(r#"primrec rust_parent_mod_pow_loop :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_mod_pow_loop 0 base n acc = acc"
| "rust_parent_mod_pow_loop (Suc fuel) base n acc = (if n = 0 then acc else rust_parent_mod_pow_loop fuel (base * base mod 65537) (n div 2) (if odd n then acc * base mod 65537 else acc))"
definition rust_parent_mod_pow :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_mod_pow base n = rust_parent_mod_pow_loop n base n 1"
"#.into())
}
