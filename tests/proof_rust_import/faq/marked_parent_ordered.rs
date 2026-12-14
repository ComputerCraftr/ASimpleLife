//! Checked lowering for the bounded ordered parent fold.
use syn::{Expr, FnArg, Item, Pat, Stmt};

fn id(p: &Pat, mutable: bool) -> Result<syn::Ident, String> {
    match p {
        Pat::Ident(x)
            if x.attrs.is_empty()
                && x.by_ref.is_none()
                && x.subpat.is_none()
                && x.mutability.is_some() == mutable =>
        {
            Ok(x.ident.clone())
        }
        _ => Err("unsupported binding".into()),
    }
}

pub fn update(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let reserved = ["u8", "u16", "usize", "Option", "None", "Some"];
    for item in &file.items {
        let declared = match item {
            Item::Fn(x) => Some(&x.sig.ident),
            Item::Const(x) => Some(&x.ident),
            Item::Static(x) => Some(&x.ident),
            Item::Type(x) => Some(&x.ident),
            Item::Struct(x) => Some(&x.ident),
            Item::Enum(x) => Some(&x.ident),
            Item::Union(x) => Some(&x.ident),
            Item::Trait(x) => Some(&x.ident),
            Item::TraitAlias(x) => Some(&x.ident),
            Item::Mod(x) => Some(&x.ident),
            _ => None,
        };
        if declared.is_some_and(|n| reserved.iter().any(|r| n == *r))
            || matches!(
                item,
                Item::Macro(_) | Item::ExternCrate(_) | Item::ForeignMod(_) | Item::Verbatim(_)
            )
        {
            return Err("ordered namespace shadow".into());
        }
        if let Item::Use(u) = item {
            let mut pending = vec![&u.tree];
            while let Some(tree) = pending.pop() {
                match tree {
                    syn::UseTree::Path(p) => pending.push(&p.tree),
                    syn::UseTree::Group(g) => pending.extend(&g.items),
                    syn::UseTree::Name(n) if reserved.iter().any(|r| n.ident == *r) => {
                        return Err("ordered import shadow".into());
                    }
                    syn::UseTree::Rename(n) if reserved.iter().any(|r| n.rename == *r) => {
                        return Err("ordered import shadow".into());
                    }
                    syn::UseTree::Glob(_) => return Err("ordered glob import".into()),
                    _ => (),
                }
            }
        }
    }
    let mut donors = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "ordered" => Some(f),
        _ => None,
    });
    let f = donors.next().ok_or("ordered missing")?;
    if donors.next().is_some()
        || !f.attrs.is_empty()
        || !matches!(f.vis, syn::Visibility::Inherited)
    {
        return Err("ambiguous ordered".into());
    }
    let inputs: Vec<_> = f.sig.inputs.iter().collect();
    let [p0, p1, p2] = inputs.as_slice() else {
        return Err("ordered parameters".into());
    };
    let (FnArg::Typed(p0), FnArg::Typed(p1), FnArg::Typed(p2)) = (*p0, *p1, *p2) else {
        return Err("ordered parameter kinds".into());
    };
    let coefficients = id(&p0.pat, false)?;
    let prior = id(&p1.pat, false)?;
    let reverse = id(&p2.pat, false)?;
    let expected_sig: syn::Signature = syn::parse_quote!(fn ordered<const N: usize>(#coefficients: [u8; N], #prior: [u8; 2], #reverse: bool) -> (Option<u8>, [u8; 2]));
    let mut actual_sig = f.sig.clone();
    actual_sig.inputs = actual_sig.inputs.into_iter().collect();
    if actual_sig != expected_sig {
        return Err("unsupported ordered signature".into());
    }
    let [
        Stmt::Local(initial),
        Stmt::Local(first),
        Stmt::Expr(Expr::ForLoop(loop_), None),
        Stmt::Expr(tail, None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("unsupported ordered body".into());
    };
    let Pat::Tuple(states) = &initial.pat else {
        return Err("state pattern".into());
    };
    let bindings: Vec<_> = states.elems.iter().collect();
    let [pa, pb] = bindings.as_slice() else {
        return Err("state pair".into());
    };
    let a = id(pa, true)?;
    let b = id(pb, true)?;
    let first_name = id(&first.pat, true)?;
    let index = id(&loop_.pat, false)?;
    let [
        Stmt::Local(coefficient),
        Stmt::Expr(Expr::Assign(assignment), Some(_)),
        Stmt::Expr(Expr::If(hit), None),
    ] = loop_.body.stmts.as_slice()
    else {
        return Err("ordered loop shape".into());
    };
    let c = id(&coefficient.pat, false)?;
    let names = [
        &coefficients,
        &prior,
        &reverse,
        &a,
        &b,
        &first_name,
        &index,
        &c,
    ];
    for i in 0..names.len() {
        if names[i + 1..].contains(&names[i])
            || names[i] == "N"
            || reserved.iter().any(|r| names[i] == *r)
        {
            return Err("ambiguous ordered binding".into());
        }
    }
    let Stmt::Local(expected_initial): Stmt =
        syn::parse_quote!(let (mut #a, mut #b) = (u16::from(#prior[0]), u16::from(#prior[1]));)
    else {
        return Err("initial pattern".into());
    };
    let Stmt::Local(expected_first): Stmt = syn::parse_quote!(let mut #first_name = None;) else {
        return Err("first pattern".into());
    };
    let expected_iter: Expr = syn::parse_quote!(0..N);
    let Stmt::Local(expected_coefficient): Stmt =
        syn::parse_quote!(let #c = #coefficients[if #reverse { N - 1 - #index } else { #index }];)
    else {
        return Err("coefficient pattern".into());
    };
    let expected_lhs: Expr = syn::parse_quote!((#a, #b));
    let expected_tail: Expr = syn::parse_quote!((#first_name, [u8::try_from(#a).unwrap_or(0), u8::try_from(#b).unwrap_or(0)]));
    let expected_hit: syn::ExprIf = syn::parse_quote!(if #a == 3 && #first_name.is_none() { #first_name = u8::try_from(#index + 1).ok(); });
    let Expr::Tuple(rhs) = assignment.right.as_ref() else {
        return Err("ordered simultaneous result".into());
    };
    let expected_b: Expr = syn::parse_quote!(#a);
    let mut actual_tail = tail.clone();
    if let Expr::Tuple(tuple) = &mut actual_tail {
        tuple.elems = std::mem::take(&mut tuple.elems).into_iter().collect();
    }
    if *initial != expected_initial
        || *first != expected_first
        || *loop_.expr != expected_iter
        || !loop_.attrs.is_empty()
        || loop_.label.is_some()
        || *coefficient != expected_coefficient
        || !assignment.attrs.is_empty()
        || *assignment.left != expected_lhs
        || !rhs.attrs.is_empty()
        || rhs.elems.len() != 2
        || rhs.elems[1] != expected_b
        || *hit != expected_hit
        || actual_tail != expected_tail
    {
        return Err("unsupported ordered control flow".into());
    }
    let step = super::marked_parent_arithmetic::lower(
        &rhs.elems[0],
        &a.to_string(),
        &b.to_string(),
        &c.to_string(),
    )?;
    let bounded_update: Expr = syn::parse_quote!((#a * u16::from(#c) + #b) % 25);
    if rhs.elems[0] != bounded_update {
        return Err("unsupported parent arithmetic bounds".into());
    }
    Ok(format!(
        r#"definition rust_parent_step :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_parent_step a b c = {step}"
fun rust_parent_fold :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option \<Rightarrow> 8 word list \<Rightarrow> nat option \<times> nat \<times> nat" where
  "rust_parent_fold i a b first [] = (first, a, b)"
| "rust_parent_fold i a b first (c # cs) = (let next = rust_parent_step a b (unat c); hit = (if next = 3 \<and> first = None then Some (i + 1) else first) in rust_parent_fold (i+1) next a hit cs)"
definition rust_parent_ordered :: "8 word list \<Rightarrow> 8 word \<Rightarrow> 8 word \<Rightarrow> bool \<Rightarrow> nat option \<times> nat \<times> nat" where
  "rust_parent_ordered cs a b reverse = rust_parent_fold 0 (unat a) (unat b) None (if reverse then rev cs else cs)"
"#
    ))
}
