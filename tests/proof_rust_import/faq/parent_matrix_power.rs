//! Source-linked ordered 2x2 parent matrix powering and sample composition.
use super::monge_schedule::binding;
use syn::{Expr, FnArg, Item, Pat, Stmt};

pub fn translate(file: &syn::File) -> Result<String, String> {
    super::check_rust_namespace_allow(
        file,
        &["ID", "Matrix", "usize", "multiply", "ordered_power"],
        &[
            ("ID", "const"),
            ("Matrix", "type"),
            ("multiply", "fn"),
            ("ordered_power", "fn"),
        ],
    )?;
    let mut constants = file.items.iter().filter_map(|item| match item {
        Item::Const(c) if c.ident == "ID" => Some(c),
        _ => None,
    });
    let identity = constants.next().ok_or("missing matrix identity")?;
    let expected_identity: syn::ItemConst = syn::parse_quote!(
        const ID: Matrix = [1, 0, 0, 1];
    );
    if constants.next().is_some() || *identity != expected_identity {
        return Err("unsupported matrix identity".into());
    }
    let mut fs = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "ordered_power" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("missing ordered matrix power")?;
    if fs.next().is_some() || !f.attrs.is_empty() || !matches!(f.vis, syn::Visibility::Inherited) {
        return Err("ambiguous ordered matrix power".into());
    }
    let args: Vec<_> = f.sig.inputs.iter().collect();
    let [matrix, exponent] = args.as_slice() else {
        return Err("matrix power arguments".into());
    };
    let (FnArg::Typed(matrix), FnArg::Typed(exponent)) = (*matrix, *exponent) else {
        return Err("matrix power argument kinds".into());
    };
    let (Pat::Ident(matrix), Pat::Ident(exponent)) = (matrix.pat.as_ref(), exponent.pat.as_ref())
    else {
        return Err("matrix power bindings".into());
    };
    if matrix.mutability.is_none()
        || exponent.mutability.is_none()
        || !matrix.attrs.is_empty()
        || !exponent.attrs.is_empty()
        || matrix.by_ref.is_some()
        || exponent.by_ref.is_some()
        || matrix.subpat.is_some()
        || exponent.subpat.is_some()
    {
        return Err("matrix power modifiers".into());
    }
    let matrix = &matrix.ident;
    let exponent = &exponent.ident;
    let expected: syn::Signature =
        syn::parse_quote!(fn ordered_power(mut #matrix: Matrix, mut #exponent: usize) -> Matrix);
    let mut actual = f.sig.clone();
    actual.inputs = actual.inputs.into_iter().collect();
    if actual != expected
        || matrix == exponent
        || ["ID", "Matrix", "usize", "multiply", "ordered_power"]
            .iter()
            .any(|x| matrix == *x || exponent == *x)
    {
        return Err("matrix power signature or shadow".into());
    }
    let [
        Stmt::Local(initial),
        Stmt::Expr(Expr::While(loop_), None),
        Stmt::Expr(tail, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("matrix power body".into());
    };
    let (acc, init) = binding(initial, true)?;
    let acc: syn::Ident = syn::parse_str(&acc).map_err(|_| "matrix power accumulator")?;
    if &acc == matrix
        || &acc == exponent
        || ["ID", "Matrix", "usize", "multiply", "ordered_power"]
            .iter()
            .any(|x| acc == *x)
    {
        return Err("matrix power accumulator shadow".into());
    }
    let expected_initial: Expr = syn::parse_quote!(ID);
    let expected_condition: Expr = syn::parse_quote!(#exponent > 0);
    let expected_tail: Expr = syn::parse_quote!(#acc);
    let expected_if: Stmt =
        syn::parse_quote!(if #exponent & 1 != 0 { #acc = multiply(#acc, #matrix); });
    let expected_shift: Stmt = syn::parse_quote!(#exponent >>= 1;);
    let expected_square: Stmt =
        syn::parse_quote!(if #exponent != 0 { #matrix = multiply(#matrix, #matrix); });
    if *init != expected_initial
        || !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || *loop_.cond != expected_condition
        || loop_.body.stmts != [expected_if, expected_shift, expected_square]
        || *tail != expected_tail
    {
        return Err("unsupported ordered matrix power loop".into());
    }
    Ok(r#"definition rust_pm_id :: "nat list" where
  "rust_pm_id = [1, 0, 0, 1]"
definition rust_pm_mul :: "nat list \<Rightarrow> nat list \<Rightarrow> nat list" where
  "rust_pm_mul a b = map (rust_parent_poly_multiply a b) [0, 1, 2, 3]"
primrec rust_pm_loop :: "nat \<Rightarrow> nat list \<Rightarrow> nat \<Rightarrow> nat list \<Rightarrow> nat list" where
  "rust_pm_loop 0 a n acc = acc"
| "rust_pm_loop (Suc fuel) a n acc = (if n = 0 then acc else rust_pm_loop fuel (if n div 2 = 0 then a else rust_pm_mul a a) (n div 2) (if odd n then rust_pm_mul acc a else acc))"
definition rust_pm_power :: "nat list \<Rightarrow> nat \<Rightarrow> nat list" where
  "rust_pm_power a n = rust_pm_loop n a n rust_pm_id"
definition rust_pm_eval :: "nat list list \<Rightarrow> nat \<Rightarrow> nat list" where
  "rust_pm_eval a z = map (rust_parent_poly_evaluate a z) [0, 1, 2, 3]"
"#.into())
}

/// Validate a standalone parser fixture against the same source contract.
pub fn translate_source(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    translate(&file)
}
