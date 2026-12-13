//! Source-pinned memo key/publication projection. Source stability across equal
//! identities and absence of additional external writers remain assumptions.
use syn::{Expr, ImplItem, Item, Member, Stmt, parse_quote};

pub fn translate(session: &str, donor: &str, runtime: &str) -> Result<String, String> {
    // Reuse the public caller importer: it checks the seven comparisons, physical
    // reader arguments, cancellation, result mutation, and guarded publication.
    super::faq_session::translate(session)?;
    let donor = syn::parse_file(donor).map_err(|e| e.to_string())?;
    let runtime = syn::parse_file(runtime).map_err(|e| e.to_string())?;
    let find_struct = |name: &str| -> Result<&syn::ItemStruct, String> {
        let mut found = donor.items.iter().filter_map(|item| match item {
            Item::Struct(s) if s.ident == name => Some(s),
            _ => None,
        });
        let result = found.next().ok_or_else(|| format!("missing {name}"))?;
        if found.next().is_some() {
            return Err(format!("ambiguous {name}"));
        }
        Ok(result)
    };
    let demand = find_struct("Demand")?;
    let demand_expected: syn::ItemStruct = parse_quote! {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(in crate::hashlife) struct Demand {
            pub(in crate::hashlife) frame: u8,
            pub(in crate::hashlife) seam: [u8; 6],
            pub(in crate::hashlife) marks: [(u8, u8); 2],
            pub(in crate::hashlife) weights: [u8; 2],
        }
    };
    if demand.fields != demand_expected.fields || demand.attrs != demand_expected.attrs {
        return Err("demand equality fields".into());
    }
    let memo = find_struct("Memo")?;
    let expected: syn::ItemStruct = parse_quote! {
        pub(in crate::hashlife) struct Memo {
            pub(in crate::hashlife) owner: NodeId,
    pub(in crate::hashlife) owner_generation: u32,
            pub(in crate::hashlife) epoch: u64,
            pub(in crate::hashlife) generation: u64,
            pub(in crate::hashlife) source_origin: (Coord, Coord),
            pub(in crate::hashlife) chart_origin: (Coord, Coord),
            pub(in crate::hashlife) demand: Demand,
            pub(in crate::hashlife) response: Response,
        }
    };
    if memo.fields != expected.fields {
        return Err("memo fields changed".into());
    }
    let mut defaults = runtime.items.iter().filter_map(|item| match item {
        Item::Impl(i) if i.trait_.as_ref().is_some_and(|(p,_)| p.is_ident("Default"))
            && matches!(i.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("ConstraintSeparatorOptions")) => Some(i), _ => None,
    });
    let default = defaults.next().ok_or("missing memo default")?;
    if defaults.next().is_some() {
        return Err("ambiguous memo default".into());
    }
    let mut methods = default.items.iter().filter_map(|i| match i {
        ImplItem::Fn(f) if f.sig.ident == "default" => Some(f),
        _ => None,
    });
    let method = methods.next().ok_or("missing default method")?;
    let [Stmt::Expr(Expr::Struct(value), None)] = method.block.stmts.as_slice() else {
        return Err("default value".into());
    };
    let fields: Vec<_> = value
        .fields
        .iter()
        .filter(|f| matches!(&f.member, Member::Named(i) if i=="faq_memo"))
        .collect();
    if methods.next().is_some()
        || value.rest.is_some()
        || !value.path.is_ident("Self")
        || fields.len() != 1
        || fields[0].expr != parse_quote!(None)
    {
        return Err("memo default not empty".into());
    }
    // Exact source pin for the explicit experimental-state invalidation. This
    // proves what this call does; callers and the full arena lifecycle remain
    // separate obligations.
    let owners: Vec<_> = runtime.items.iter().filter_map(|item| match item {
        Item::Impl(i) if i.trait_.is_none() && matches!(i.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("ExperimentalState")) => Some(i),
        _ => None,
    }).collect();
    let invalidators: Vec<_> = owners
        .iter()
        .flat_map(|i| i.items.iter())
        .filter_map(|item| match item {
            ImplItem::Fn(f) if f.sig.ident == "invalidate" => Some(f),
            _ => None,
        })
        .collect();
    let expected: syn::ImplItemFn = parse_quote! {
        pub(in crate::hashlife) fn invalidate(&mut self) {
            self.clear_tickets();
            self.inputs.fill(None);
            self.last_leaf = None;
            self.registry = Registry::default();
            #[cfg(any(test, feature = "experimental-future"))]
            { self.constraint_separator.faq_memo = None; }
        }
    };
    let [actual] = invalidators.as_slice() else {
        return Err("FAQ invalidation namespace".into());
    };
    if owners.iter().any(|i| !i.attrs.is_empty())
        || !actual.attrs.is_empty()
        || actual.vis != expected.vis
        || actual.sig != expected.sig
        || actual.block != expected.block
    {
        return Err("FAQ invalidation boundary changed".into());
    }
    Ok(r#"record ('owner,'origin,'demand) rust_faq_memo_key =
  faq_owner :: 'owner
  faq_owner_generation :: nat
  faq_epoch :: nat
  faq_generation :: nat
  faq_source_origin :: 'origin
  faq_chart_origin :: 'origin
  faq_demand :: 'demand

definition rust_faq_memo_valid :: "((('o,'p,'d) rust_faq_memo_key) \<Rightarrow> 'a) \<Rightarrow> ((('o,'p,'d) rust_faq_memo_key) \<times> 'a) option \<Rightarrow> bool" where
  "rust_faq_memo_valid spec memo = (case memo of None \<Rightarrow> True | Some (key,value) \<Rightarrow> value = spec key)"
definition rust_faq_memo_lookup :: "((('o,'p,'d) rust_faq_memo_key) \<times> 'a) option \<Rightarrow> (('o,'p,'d) rust_faq_memo_key) \<Rightarrow> bool \<Rightarrow> 'a option" where
  "rust_faq_memo_lookup memo key cancelled = (if cancelled then None else case memo of None \<Rightarrow> None | Some (stored,value) \<Rightarrow> if stored = key then Some value else None)"
definition rust_faq_hit_response :: "'a \<Rightarrow> 'a \<times> nat \<times> nat \<times> nat \<times> bool" where
  "rust_faq_hit_response payload = (payload,0,0,1,True)"
definition rust_faq_memo_invalidate :: "'a option \<Rightarrow> 'a option" where
  "rust_faq_memo_invalidate memo = None"
definition rust_faq_memo_publish :: "((('o,'p,'d) rust_faq_memo_key) \<times> 'a) option \<Rightarrow> (('o,'p,'d) rust_faq_memo_key) \<Rightarrow> 'a \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> ((('o,'p,'d) rust_faq_memo_key) \<times> 'a) option" where
  "rust_faq_memo_publish memo key value epoch_ok cancelled = (if epoch_ok \<and> \<not> cancelled then Some (key,value) else memo)"
"#.into())
}
