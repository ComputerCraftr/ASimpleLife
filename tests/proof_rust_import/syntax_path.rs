//! Shared checks for unqualified Rust expression paths.

pub(super) fn expression_path(expr: &syn::Expr, names: &[&str]) -> bool {
    matches!(expr, syn::Expr::Path(path)
        if path.attrs.is_empty()
            && path.qself.is_none()
            && plain_path(&path.path, names))
}

pub(super) fn plain_path(path: &syn::Path, names: &[&str]) -> bool {
    path.leading_colon.is_none()
        && path.segments.len() == names.len()
        && path.segments.iter().zip(names).all(|(segment, name)| {
            segment.ident == *name && matches!(segment.arguments, syn::PathArguments::None)
        })
}

#[cfg(test)]
mod tests {
    use super::expression_path;

    #[test]
    fn expression_paths_check_segments_namespaces_and_generic_arguments() -> Result<(), syn::Error>
    {
        let ordinary: syn::Expr = syn::parse_quote!(module::operation);
        let spaced: syn::Expr = syn::parse_str("module /* boundary */ :: operation")?;
        let other: syn::Expr = syn::parse_quote!(other::operation);
        let absolute: syn::Expr = syn::parse_quote!(::module::operation);
        let qualified: syn::Expr = syn::parse_quote!(<Thing as Trait>::operation);
        let generic: syn::Expr = syn::parse_quote!(module::operation::<u8>);
        for accepted in [&ordinary, &spaced] {
            assert!(expression_path(accepted, &["module", "operation"]));
        }
        for refused in [&other, &absolute, &qualified, &generic] {
            assert!(!expression_path(refused, &["module", "operation"]));
        }
        Ok(())
    }
}
