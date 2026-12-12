//! Decode the packed inlet assignments at the two actual observe calls.
use super::monge_schedule::binding;
use syn::{Expr, Item, Stmt, parse_quote};

fn word(e: &Expr) -> Result<u64, String> {
    if *e == parse_quote!(u64::MAX) {
        return Ok(u64::MAX);
    }
    if let Expr::Lit(l) = e
        && l.attrs.is_empty()
        && let syn::Lit::Int(i) = &l.lit
        && matches!(i.suffix(), "" | "u64")
    {
        return i.base10_parse().map_err(|e| e.to_string());
    }
    Err("unsupported inlet mask".into())
}

fn masks(stmt: &Stmt) -> Result<String, String> {
    let Stmt::Local(l) = stmt else {
        return Err("missing inlet binding".into());
    };
    let (name, Expr::Array(a)) = binding(l, false)? else {
        return Err("inlet array".into());
    };
    if name != "ports" || !a.attrs.is_empty() || a.elems.len() != 6 {
        return Err("expected six ports".into());
    }
    Ok(a.elems
        .iter()
        .map(|e| word(e).map(|n| n.to_string()))
        .collect::<Result<Vec<_>, _>>()?
        .join(", "))
}

fn observation(stmt: &Stmt, values: &Stmt, carry: bool) -> Result<(), String> {
    let latent: Expr = if carry {
        parse_quote!(None)
    } else {
        parse_quote!(Some(((6, 6), latent)))
    };
    let mask: Expr = if carry {
        parse_quote!(0xf)
    } else {
        parse_quote!(u64::from(u32::MAX))
    };
    if *stmt
        != parse_quote!(let observation = faq_four_tick::observe(demand.chart, budget, ports, #latent, read)?;)
        || *values
            != parse_quote!(let values = observation.values.map(|row| row.map(|mask| mask & #mask));)
    {
        return Err("changed physical inlet, latent position or output mask".into());
    }
    Ok(())
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut fs = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == "solve" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("missing Monge solve")?;
    if fs.next().is_some()
        || !f.attrs.is_empty()
        || file.attrs.iter().any(|a| !a.path().is_ident("doc"))
    {
        return Err("ambiguous Monge solve".into());
    }
    let [
        _,
        Stmt::Expr(Expr::If(branch), None),
        ports,
        Stmt::Local(latent),
        observe,
        values,
        _,
        _,
        _,
        _,
        _,
    ] = f.block.stmts.as_slice()
    else {
        return Err("unexpected solve body".into());
    };
    let [_, carry_ports, carry_observe, carry_values, _, _, _, _, _] =
        branch.then_branch.stmts.as_slice()
    else {
        return Err("unexpected carry body".into());
    };
    let (name, expr) = binding(latent, false)?;
    if name != "latent"
        || !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || *branch.cond != parse_quote!(demand.carry_sector)
    {
        return Err("changed sector".into());
    }
    observation(observe, values, false)?;
    observation(carry_observe, carry_values, true)?;
    let ordinary = masks(ports)?;
    let carried = masks(carry_ports)?;
    let latent = word(expr)?;
    Ok(format!(
        r#"definition rust_monge_ports :: "bool \<Rightarrow> 64 word list" where
  "rust_monge_ports carry = (if carry then [{carried}] else [{ordinary}])"
definition rust_monge_latent :: "bool \<Rightarrow> ((nat \<times> nat) \<times> 64 word) option" where
  "rust_monge_latent carry = (if carry then None else Some ((6,6),{latent}))"
"#
    ))
}
