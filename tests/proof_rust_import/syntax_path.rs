//! Shared checks for unqualified Rust expression paths.

pub(super) fn expression_path(expr: &syn::Expr, names: &[&str]) -> bool {
    matches!(expr, syn::Expr::Path(path)
        if path.attrs.is_empty()
            && path.qself.is_none()
            && path.path.leading_colon.is_none()
            && path.path.segments.len() == names.len()
            && path.path.segments.iter().zip(names).all(|(segment, name)|
                segment.ident == *name && matches!(segment.arguments, syn::PathArguments::None)))
}
