use syn::{ImplItem, Item};

pub(super) fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut found = file.items.iter().filter_map(|item| match item { Item::Impl(i) if i.trait_.is_none() && matches!(i.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine")) => Some(&i.items), _ => None }).flatten().filter_map(|item| match item { ImplItem::Fn(f) if f.sig.ident == name => Some(f), _ => None });
    let f = found.next().ok_or_else(|| format!("missing {name}"))?;
    if found.next().is_some() {
        return Err(format!("ambiguous {name}"));
    }
    Ok(f)
}
