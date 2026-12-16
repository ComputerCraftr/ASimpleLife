//! Checked Rust namespace boundary.
/// Reject declarations and imports that shadow primitive names used by a typed donor.
pub(crate) fn check_rust_namespace(file: &syn::File, reserved: &[&str]) -> Result<(), String> {
    check_rust_namespace_allow(file, reserved, &[])
}

pub(crate) fn check_rust_namespace_allow(
    file: &syn::File,
    reserved: &[&str],
    allowed: &[(&str, &str)],
) -> Result<(), String> {
    use syn::Item;
    for item in &file.items {
        let declared = match item {
            Item::Fn(x) => Some((&x.sig.ident, "fn")),
            Item::Const(x) => Some((&x.ident, "const")),
            Item::Static(x) => Some((&x.ident, "static")),
            Item::Type(x) => Some((&x.ident, "type")),
            Item::Struct(x) => Some((&x.ident, "struct")),
            Item::Enum(x) => Some((&x.ident, "enum")),
            Item::Union(x) => Some((&x.ident, "union")),
            Item::Trait(x) => Some((&x.ident, "trait")),
            Item::TraitAlias(x) => Some((&x.ident, "trait_alias")),
            Item::Mod(x) => Some((&x.ident, "mod")),
            _ => None,
        };
        if declared.is_some_and(|(n, kind)| {
            reserved.iter().any(|r| n == *r)
                && !allowed
                    .iter()
                    .any(|(a, expected)| n == *a && kind == *expected)
        }) || matches!(
            item,
            Item::Macro(_) | Item::ExternCrate(_) | Item::ForeignMod(_) | Item::Verbatim(_)
        ) {
            return Err("Rust namespace shadow".into());
        }
        if let Item::Use(u) = item {
            let mut pending = vec![&u.tree];
            while let Some(tree) = pending.pop() {
                match tree {
                    syn::UseTree::Path(p) => pending.push(&p.tree),
                    syn::UseTree::Group(g) => pending.extend(&g.items),
                    syn::UseTree::Name(n) if reserved.iter().any(|r| n.ident == *r) => {
                        return Err("Rust import shadow".into());
                    }
                    syn::UseTree::Rename(n) if reserved.iter().any(|r| n.rename == *r) => {
                        return Err("Rust import shadow".into());
                    }
                    syn::UseTree::Glob(_) => return Err("Rust glob import".into()),
                    _ => (),
                }
            }
        }
    }
    Ok(())
}
