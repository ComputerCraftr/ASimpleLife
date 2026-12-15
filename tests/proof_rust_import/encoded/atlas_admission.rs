//! Typed lowering of the actual collar and one-tick Life predicates.
use super::atlas_arithmetic::{check_const, function, lower, parameter_names};
use syn::Stmt;

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    check_const(&file, "SIDE", 7)?;
    let border = function(&file, "atlas_border")?;
    let life = function(&file, "atlas_life")?;
    let border_names = parameter_names(border, 2)?;
    let life_names = parameter_names(life, 2)?;
    let [x, y] = border_names.as_slice() else {
        return Err("border names".into());
    };
    let [alive, neighbors] = life_names.as_slice() else {
        return Err("Life names".into());
    };
    let expected_border: syn::Signature =
        syn::parse_quote!(fn atlas_border(#x: usize, #y: usize) -> bool);
    let expected_life: syn::Signature =
        syn::parse_quote!(fn atlas_life(#alive: bool, #neighbors: usize) -> bool);
    let mut border_sig = border.sig.clone();
    let mut life_sig = life.sig.clone();
    border_sig.inputs = border_sig.inputs.into_iter().collect();
    life_sig.inputs = life_sig.inputs.into_iter().collect();
    if border_sig != expected_border || life_sig != expected_life {
        return Err("atlas admission signature".into());
    }
    let [Stmt::Expr(border_expr, None)] = border.block.stmts.as_slice() else {
        return Err("border body".into());
    };
    let [Stmt::Expr(life_expr, None)] = life.block.stmts.as_slice() else {
        return Err("Life body".into());
    };
    let border = lower(
        border_expr,
        &[("SIDE", "7"), (&x.to_string(), "x"), (&y.to_string(), "y")],
    )?;
    let life = lower(
        life_expr,
        &[
            (&alive.to_string(), "alive"),
            (&neighbors.to_string(), "neighbors"),
        ],
    )?;
    Ok(format!(
        "definition rust_atlas_border :: \"nat \\<Rightarrow> nat \\<Rightarrow> bool\" where\n  \"rust_atlas_border x y = {border}\"\ndefinition rust_atlas_life :: \"bool \\<Rightarrow> nat \\<Rightarrow> bool\" where\n  \"rust_atlas_life alive neighbors = {life}\"\n"
    ))
}
