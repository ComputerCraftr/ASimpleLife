//! Typed lowering of the atlas's bounded destination and observation steps.
use syn::{BinOp, Expr, Item, ItemFn};

pub(super) fn function<'a>(file: &'a syn::File, name: &str) -> Result<&'a ItemFn, String> {
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let result = found.next().ok_or("atlas helper missing")?;
    if found.next().is_some()
        || !result.attrs.is_empty()
        || !matches!(result.vis, syn::Visibility::Inherited)
    {
        return Err("ambiguous atlas helper".into());
    }
    Ok(result)
}

pub(super) fn parameter_names(f: &ItemFn, n: usize) -> Result<Vec<syn::Ident>, String> {
    if f.sig.inputs.len() != n {
        return Err("atlas argument count".into());
    }
    let mut names = Vec::new();
    for arg in &f.sig.inputs {
        let syn::FnArg::Typed(arg) = arg else {
            return Err("atlas receiver".into());
        };
        let syn::Pat::Ident(id) = arg.pat.as_ref() else {
            return Err("atlas argument pattern".into());
        };
        if !id.attrs.is_empty()
            || id.by_ref.is_some()
            || id.mutability.is_some()
            || id.subpat.is_some()
            || id.ident == "COUNT"
            || id.ident == "SIDE"
            || names.contains(&id.ident)
        {
            return Err("ambiguous atlas binding".into());
        }
        names.push(id.ident.clone());
    }
    Ok(names)
}

pub(super) fn lower(root: &Expr, vars: &[(&str, &str)]) -> Result<String, String> {
    super::lower_expression::<String>(
        root,
        |e| {
            Ok(match e {
                Expr::Paren(p) if p.attrs.is_empty() => vec![p.expr.as_ref()],
                Expr::Binary(b) if b.attrs.is_empty() => vec![b.left.as_ref(), b.right.as_ref()],
                Expr::If(i) if i.attrs.is_empty() && i.else_branch.is_some() => {
                    let [syn::Stmt::Expr(yes, None)] = i.then_branch.stmts.as_slice() else {
                        return Err("atlas if body".into());
                    };
                    vec![
                        i.cond.as_ref(),
                        yes,
                        i.else_branch.as_ref().ok_or("atlas else")?.1.as_ref(),
                    ]
                }
                Expr::Block(b) if b.attrs.is_empty() && b.label.is_none() => {
                    let [syn::Stmt::Expr(value, None)] = b.block.stmts.as_slice() else {
                        return Err("atlas block".into());
                    };
                    vec![value]
                }
                Expr::Call(c) if c.attrs.is_empty() && c.args.len() == 1 => vec![&c.args[0]],
                Expr::Path(_) | Expr::Lit(_) => vec![],
                _ => return Err("unsupported atlas expression".into()),
            })
        },
        |e, args| match e {
            Expr::Paren(_) | Expr::Block(_) => Ok(args[0].clone()),
            Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() => {
                let name = p.path.get_ident().ok_or("atlas path")?.to_string();
                if name == "COUNT" {
                    return Ok("12".into());
                }
                vars.iter()
                    .find(|(rust, _)| *rust == name)
                    .map(|(_, hol)| (*hol).to_owned())
                    .ok_or("unknown atlas variable".into())
            }
            Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() => Ok(n
                    .base10_parse::<u8>()
                    .map_err(|_| "atlas literal")?
                    .to_string()),
                _ => Err("atlas literal kind".into()),
            },
            Expr::Binary(b) => {
                let op = match b.op {
                    BinOp::Add(_) => "+",
                    BinOp::Rem(_) => "mod",
                    BinOp::Sub(_) => "-",
                    BinOp::Eq(_) => "=",
                    BinOp::Or(_) => "\\<or>",
                    BinOp::And(_) => "\\<and>",
                    _ => return Err("atlas operator".into()),
                };
                Ok(format!("({} {op} {})", args[0], args[1]))
            }
            Expr::If(_) => Ok(format!(
                "(if {} then {} else {})",
                args[0], args[1], args[2]
            )),
            Expr::Call(c) if matches!(c.func.as_ref(), Expr::Path(p) if p.qself.is_none() && p.path == syn::parse_quote!(usize::from)) => {
                Ok(args[0].clone())
            }
            _ => Err("unsupported atlas operand".into()),
        },
    )
}

pub(super) fn check_const(file: &syn::File, name: &str, value: u8) -> Result<(), String> {
    let mut counts = file.items.iter().filter_map(|item| match item {
        Item::Const(c) if c.ident == name => Some(c),
        _ => None,
    });
    let count = counts.next().ok_or("missing atlas constant")?;
    let Expr::Lit(literal) = count.expr.as_ref() else {
        return Err("atlas constant expression".into());
    };
    let syn::Lit::Int(number) = &literal.lit else {
        return Err("atlas constant literal".into());
    };
    if counts.next().is_some()
        || !count.attrs.is_empty()
        || !matches!(count.vis, syn::Visibility::Inherited)
        || *count.ty != syn::parse_quote!(usize)
        || !literal.attrs.is_empty()
        || !number.suffix().is_empty()
        || number.base10_parse::<u8>().ok() != Some(value)
    {
        return Err("atlas constant changed".into());
    }
    Ok(())
}

pub(super) fn check_count(file: &syn::File) -> Result<(), String> {
    check_const(file, "COUNT", 12)
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    check_count(&file)?;
    let dest = function(&file, "atlas_destination")?;
    let step = function(&file, "atlas_step")?;
    let dest_names = parameter_names(dest, 2)?;
    let step_names = parameter_names(step, 3)?;
    let [source, shift] = dest_names.as_slice() else {
        return Err("destination names".into());
    };
    let [value, mark, weight] = step_names.as_slice() else {
        return Err("observation names".into());
    };
    let expected_dest: syn::Signature =
        syn::parse_quote!(fn atlas_destination(#source: usize, #shift: u8) -> usize);
    let expected_step: syn::Signature =
        syn::parse_quote!(fn atlas_step(#value: u8, #mark: bool, #weight: u8) -> u8);
    let mut dest_sig = dest.sig.clone();
    let mut step_sig = step.sig.clone();
    dest_sig.inputs = dest_sig.inputs.into_iter().collect();
    step_sig.inputs = step_sig.inputs.into_iter().collect();
    if dest_sig != expected_dest || step_sig != expected_step {
        return Err("atlas signature changed".into());
    }
    let [syn::Stmt::Expr(destination, None)] = dest.block.stmts.as_slice() else {
        return Err("atlas destination body".into());
    };
    let [syn::Stmt::Expr(observation, None)] = step.block.stmts.as_slice() else {
        return Err("atlas observation body".into());
    };
    let destination = lower(
        destination,
        &[
            (&source.to_string(), "source"),
            (&shift.to_string(), "shift"),
        ],
    )?;
    let observation = lower(
        observation,
        &[
            (&value.to_string(), "value"),
            (&mark.to_string(), "mark"),
            (&weight.to_string(), "weight"),
        ],
    )?;
    Ok(format!(
        "definition rust_atlas_destination :: \"nat \\<Rightarrow> nat \\<Rightarrow> nat\" where\n  \"rust_atlas_destination source shift = {destination}\"\ndefinition rust_atlas_step :: \"nat \\<Rightarrow> bool \\<Rightarrow> nat \\<Rightarrow> nat\" where\n  \"rust_atlas_step value mark weight = {observation}\"\n"
    ))
}
