//! Source-checked lowering of the atlas's bounded ordered event loop.
use super::atlas_arithmetic::{check_count, function, parameter_names};
use syn::{Expr, Pat, Stmt};

fn local_name(stmt: &Stmt, mutable: bool) -> Result<syn::Ident, String> {
    let Stmt::Local(local) = stmt else {
        return Err("atlas trace local".into());
    };
    let Pat::Ident(id) = &local.pat else {
        return Err("atlas trace pattern".into());
    };
    if !local.attrs.is_empty()
        || !id.attrs.is_empty()
        || id.by_ref.is_some()
        || id.subpat.is_some()
        || id.mutability.is_some() != mutable
    {
        return Err("unsupported atlas trace binding".into());
    }
    Ok(id.ident.clone())
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    check_count(&file)?;
    let f = function(&file, "atlas_trace")?;
    let parameters = parameter_names(f, 4)?;
    let [marks, weights, prior, reverse] = parameters.as_slice() else {
        return Err("atlas trace parameters".into());
    };
    let expected_sig: syn::Signature = syn::parse_quote!(fn atlas_trace(#marks: [bool; COUNT], #weights: [u8; COUNT], #prior: u8, #reverse: bool) -> (Option<u8>, u8));
    let mut actual_sig = f.sig.clone();
    actual_sig.inputs = actual_sig.inputs.into_iter().collect();
    if actual_sig != expected_sig {
        return Err("atlas trace signature".into());
    }
    let [state, first, Stmt::Expr(Expr::ForLoop(event), None), tail] = f.block.stmts.as_slice()
    else {
        return Err("atlas trace control".into());
    };
    let value = local_name(state, true)?;
    let hit = local_name(first, true)?;
    let Pat::Ident(tick) = event.pat.as_ref() else {
        return Err("atlas trace loop variable".into());
    };
    if !tick.attrs.is_empty()
        || tick.by_ref.is_some()
        || tick.mutability.is_some()
        || tick.subpat.is_some()
        || !event.attrs.is_empty()
        || event.label.is_some()
    {
        return Err("atlas trace loop form".into());
    }
    let t = &tick.ident;
    let [index_stmt, _, _] = event.body.stmts.as_slice() else {
        return Err("atlas trace loop body".into());
    };
    let index = local_name(index_stmt, false)?;
    let all = [marks, weights, prior, reverse, &value, &hit, t, &index];
    for (i, name) in all.iter().enumerate() {
        if *name == "COUNT" || all[i + 1..].contains(name) {
            return Err("ambiguous atlas trace binding".into());
        }
    }
    let expected_initial: Stmt = syn::parse_quote!(let mut #value = #prior;);
    let expected_first: Stmt = syn::parse_quote!(let mut #hit = None;);
    let expected_range: Expr = syn::parse_quote!(0..COUNT);
    let expected_loop: syn::Block = syn::parse_quote!({
        let #index = if #reverse { COUNT - 1 - #t } else { #t };
        #value = atlas_step(#value, #marks[#index], #weights[#index]);
        if #value != 0 && #hit.is_none() { #hit = u8::try_from(#t + 1).ok(); }
    });
    let expected_tail = Stmt::Expr(syn::parse_quote!((#hit, #value)), None);
    if *state != expected_initial
        || *first != expected_first
        || *event.expr != expected_range
        || event.body != expected_loop
        || *tail != expected_tail
    {
        return Err("unsupported atlas trace semantics".into());
    }
    Ok(r#"definition rust_atlas_trace :: "bool list \<Rightarrow> nat list \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat option \<times> nat" where
  "rust_atlas_trace marks weights prior reverse = foldl (\<lambda>(first, value) t.
    let i = (if reverse then 11 - t else t);
        next = rust_atlas_step value (marks ! i) (weights ! i)
    in (if next \<noteq> 0 \<and> first = None then Some (t + 1) else first, next))
    (None, prior) [0..<12]"
"#.into())
}
