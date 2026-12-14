//! Narrow, fail-closed import of the bounded planar circuit adapter and mask.
use syn::{ImplItem, Item, Stmt};

// Reuse the repository's scope-aware normalizer; do not introduce another
// syntax visitor for alpha-equivalent bodies.
#[path = "../../../src/test_support/source_policy/source_policy_duplicates_alpha.rs"]
mod alpha;

pub fn translate(planar: &str, faq: &str) -> Result<String, String> {
    // The widened adapter calls the separately lowered, checked FAQ circuit.
    super::faq_circuit::translate(faq)?;
    let faq_file = syn::parse_file(faq).map_err(|e| e.to_string())?;
    for item in &faq_file.items {
        let name = match item {
            Item::Type(x) => Some(&x.ident),
            Item::Struct(x) => Some(&x.ident),
            Item::Enum(x) => Some(&x.ident),
            Item::Union(x) => Some(&x.ident),
            Item::Trait(x) => Some(&x.ident),
            Item::Mod(x) => Some(&x.ident),
            Item::Const(x) => Some(&x.ident),
            Item::Static(x) => Some(&x.ident),
            Item::Fn(x) => Some(&x.sig.ident),
            _ => None,
        };
        if name.is_some_and(|n| n == "u16") {
            return Err("shadowed planar word type".into());
        }
    }
    let mut wrappers = faq_file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "next_cell_16" => Some(f),
        _ => None,
    });
    let wrapper = wrappers.next().ok_or("missing planar adapter")?;
    let expected_wrapper: syn::ItemFn = syn::parse_quote! {
        #[cfg(feature = "experimental-future")]
        pub(in crate::hashlife) fn next_cell_16(center: u16, neighbours: [u16; 8]) -> u16 {
            let bytes = next_cell(u64::from(center), neighbours.map(u64::from)).to_le_bytes();
            u16::from_le_bytes([bytes[0], bytes[1]])
        }
    };
    if wrappers.next().is_some()
        || wrapper.vis != expected_wrapper.vis
        || wrapper
            .attrs
            .iter()
            .filter(|a| !a.path().is_ident("doc"))
            .ne(expected_wrapper.attrs.iter())
        || alpha::alpha_pair(&wrapper.sig, &wrapper.block).is_none()
        || alpha::alpha_pair(&wrapper.sig, &wrapper.block)
            != alpha::alpha_pair(&expected_wrapper.sig, &expected_wrapper.block)
    {
        return Err("unsupported planar circuit adapter".into());
    }
    let file = syn::parse_file(planar).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured planar module".into());
    }
    let expected_uses: [syn::ItemUse; 4] = [
        syn::parse_quote!(
            use super::HashLifeSession;
        ),
        syn::parse_quote!(
            use crate::bitgrid::Coord;
        ),
        syn::parse_quote!(
            use crate::hashlife::scheduler::packed_parent::faq_four_tick::next_cell_16;
        ),
        syn::parse_quote!(
            use std::sync::atomic::{AtomicU64, Ordering};
        ),
    ];
    let uses: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Use(u) => Some(u),
            _ => None,
        })
        .collect();
    if !uses.into_iter().eq(expected_uses.iter()) {
        return Err("unsupported planar imports".into());
    }
    for item in &file.items {
        let name = match item {
            Item::Type(x) => Some(&x.ident),
            Item::Struct(x) => Some(&x.ident),
            Item::Enum(x) => Some(&x.ident),
            Item::Union(x) => Some(&x.ident),
            Item::Trait(x) => Some(&x.ident),
            Item::Mod(x) => Some(&x.ident),
            Item::Const(x) => Some(&x.ident),
            Item::Static(x) => Some(&x.ident),
            Item::Fn(x) => Some(&x.sig.ident),
            _ => None,
        };
        if name.is_some_and(|n| {
            [
                "u16",
                "u64",
                "Option",
                "Some",
                "None",
                "HashLifeSession",
                "next_cell_16",
            ]
            .iter()
            .any(|s| n == *s)
        }) {
            return Err("shadowed planar binding".into());
        }
        if matches!(
            item,
            Item::Macro(_) | Item::ForeignMod(_) | Item::ExternCrate(_) | Item::Verbatim(_)
        ) {
            return Err("unsupported planar namespace".into());
        }
    }
    let mut masks = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "demanded_assignments" => Some(f),
        _ => None,
    });
    let mask = masks.next().ok_or("missing planar demand mask")?;
    let expected_mask: syn::ItemFn = syn::parse_quote! {
        fn demanded_assignments(marks: [u16; 4], demand: &[Option<bool>; 4]) -> u16 {
            demand.iter().zip(marks).fold(u16::MAX, |bits, (wanted, observed)| {
                bits & match wanted {
                    Option::None => u16::MAX,
                    Some(true) => observed,
                    Some(false) => !observed,
                }
            })
        }
    };
    if masks.next().is_some()
        || mask.attrs != expected_mask.attrs
        || mask.vis != expected_mask.vis
        || alpha::alpha_pair(&mask.sig, &mask.block).is_none()
        || alpha::alpha_pair(&mask.sig, &mask.block)
            != alpha::alpha_pair(&expected_mask.sig, &expected_mask.block)
    {
        return Err("unsupported planar demand mask".into());
    }
    let mut methods = Vec::new();
    for item in &file.items {
        if let Item::Impl(implementation) = item {
            for member in &implementation.items {
                if let ImplItem::Fn(method) = member
                    && method.sig.ident == "planar_tick_one"
                {
                    if !implementation.attrs.is_empty()
                        || implementation.trait_.is_some()
                        || !matches!(implementation.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeSession"))
                    {
                        return Err("configured planar impl".into());
                    }
                    methods.push(method);
                }
            }
        }
    }
    let [method] = methods.as_slice() else {
        return Err("ambiguous planar query".into());
    };
    if method.attrs.iter().any(|attr| !attr.path().is_ident("doc")) {
        return Err("configured planar query".into());
    }
    let assignment: syn::Stmt = syn::parse_quote!(output[m] = next_cell_16(center, neighbours););
    let loops: Vec<_> = method
        .block
        .stmts
        .iter()
        .filter_map(|s| match s {
            Stmt::Expr(syn::Expr::ForLoop(f), _) if f.body.stmts.last() == Some(&assignment) => {
                Some(f)
            }
            _ => None,
        })
        .collect();
    let final_mask: syn::Stmt =
        syn::parse_quote!(let assignments = demanded_assignments(output, &demand););
    if loops.len() != 1
        || method
            .block
            .stmts
            .iter()
            .filter(|s| **s == final_mask)
            .count()
            != 1
    {
        return Err("planar caller circuit or demand wiring changed".into());
    }
    let locals: Vec<_> = method
        .block
        .stmts
        .iter()
        .filter_map(|s| match s {
            Stmt::Local(l) if matches!(&l.pat, syn::Pat::Ident(i) if i.ident == "lanes") => Some(l),
            _ => None,
        })
        .collect();
    let [local] = locals.as_slice() else {
        return Err("ambiguous planar lane masks".into());
    };
    if !local.attrs.is_empty()
        || !matches!(&local.pat, syn::Pat::Ident(i) if i.attrs.is_empty() && i.mutability.is_none() && i.by_ref.is_none() && i.subpat.is_none())
        || local.init.as_ref().is_none_or(|i| i.diverge.is_some())
    {
        return Err("unsupported planar lane binding".into());
    }
    let Some(syn::Expr::Array(array)) = local.init.as_ref().map(|i| i.expr.as_ref()) else {
        return Err("invalid planar lane masks".into());
    };
    if !array.attrs.is_empty() {
        return Err("configured planar lanes".into());
    }
    let values: Vec<u16> = array
        .elems
        .iter()
        .map(|e| match e {
            syn::Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
                syn::Lit::Int(i) if matches!(i.suffix(), "" | "u16") => {
                    i.base10_parse::<u16>().map_err(|e| e.to_string())
                }
                _ => Err("invalid lane literal".into()),
            },
            _ => Err("invalid lane expression".into()),
        })
        .collect::<Result<_, _>>()?;
    if values.len() != 4 {
        return Err("invalid planar lane count".into());
    }
    Ok(format!(
        r#"
definition rust_planar_lanes :: "16 word list" where
  "rust_planar_lanes = [{}, {}, {}, {}]"

definition rust_planar_next :: "16 word \<Rightarrow> 16 word list \<Rightarrow> 16 word" where
  "rust_planar_next center ns = ucast (rust_faq_next_cell (ucast center) (map ucast ns))"

definition rust_planar_demand :: "16 word list \<Rightarrow> bool option list \<Rightarrow> 16 word" where
  "rust_planar_demand marks demand = foldl (\<lambda>bits (wanted, observed).
      bits AND (case wanted of None \<Rightarrow> -1 | Some True \<Rightarrow> observed | Some False \<Rightarrow> NOT observed))
    (-1) (zip demand marks)"
"#,
        values[0], values[1], values[2], values[3]
    ))
}
