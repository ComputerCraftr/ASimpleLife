//! Narrow syntax-directed lowering of the Rust D4 coordinate method.
use quote::ToTokens;
use syn::{BinOp, Expr, ImplItem, Item, Stmt};

const NAMES: [&str; 8] = [
    "Identity",
    "Rotate90",
    "Rotate180",
    "Rotate270",
    "MirrorX",
    "MirrorXRotate90",
    "MirrorXRotate180",
    "MirrorXRotate270",
];

fn tokens<T: ToTokens>(value: &T) -> String {
    value.to_token_stream().to_string()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coordinate {
    X,
    Y,
    MaxMinusX,
    MaxMinusY,
}

fn coordinate(expr: &Expr) -> Result<Coordinate, String> {
    match expr {
        Expr::Path(path) if path.attrs.is_empty() && path.path.is_ident("x") => Ok(Coordinate::X),
        Expr::Path(path) if path.attrs.is_empty() && path.path.is_ident("y") => Ok(Coordinate::Y),
        Expr::Binary(binary)
            if binary.attrs.is_empty()
                && matches!(binary.op, BinOp::Sub(_))
                && matches!(binary.left.as_ref(), Expr::Path(path) if path.path.is_ident("max") && path.attrs.is_empty()) =>
        {
            match binary.right.as_ref() {
                Expr::Path(path) if path.path.is_ident("x") && path.attrs.is_empty() => {
                    Ok(Coordinate::MaxMinusX)
                }
                Expr::Path(path) if path.path.is_ident("y") && path.attrs.is_empty() => {
                    Ok(Coordinate::MaxMinusY)
                }
                _ => Err("unsupported coordinate subtraction".into()),
            }
        }
        _ => Err("unsupported coordinate expression".into()),
    }
}

pub fn import_coordinates(source: &str) -> Result<[[Coordinate; 2]; 8], String> {
    // Also validates enum declarations and the composition method in this donor.
    super::d4_composition::import_composition(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut methods = Vec::new();
    for item in &file.items {
        let Item::Impl(imp) = item else { continue };
        if tokens(&imp.self_ty) != "D4Symmetry" || imp.trait_.is_some() {
            continue;
        }
        for member in &imp.items {
            if let ImplItem::Fn(method) = member
                && method.sig.ident == "transform_coords"
            {
                if !imp.attrs.is_empty() {
                    return Err("configured coordinate implementation".into());
                }
                methods.push(method);
            }
        }
    }
    let [method] = methods.as_slice() else {
        return Err("ambiguous coordinate method".into());
    };
    let signature: syn::Signature = syn::parse_quote!(fn transform_coords(self, x: usize, y: usize, max: usize) -> (usize, usize));
    if !method.attrs.is_empty()
        || tokens(&method.sig) != tokens(&signature)
        || tokens(&method.vis) != "pub (crate)"
        || method.block.stmts.len() != 1
    {
        return Err("unsupported coordinate signature".into());
    }
    let Stmt::Expr(Expr::Match(selection), None) = &method.block.stmts[0] else {
        return Err("unsupported coordinate body".into());
    };
    if !selection.attrs.is_empty()
        || !matches!(selection.expr.as_ref(), Expr::Path(p) if p.path.is_ident("self"))
        || selection.arms.len() != 8
    {
        return Err("unsupported coordinate match".into());
    }
    let mut result = [None; 8];
    for arm in &selection.arms {
        if !arm.attrs.is_empty() {
            return Err("configured coordinate arm".into());
        }
        let syn::Pat::Path(path) = &arm.pat else {
            return Err("unsupported coordinate pattern".into());
        };
        if path.qself.is_some()
            || path.path.leading_colon.is_some()
            || path.path.segments.len() != 2
            || path.path.segments[0].ident != "Self"
            || path
                .path
                .segments
                .iter()
                .any(|p| !matches!(p.arguments, syn::PathArguments::None))
        {
            return Err("unsupported coordinate variant".into());
        }
        let index = NAMES
            .iter()
            .position(|name| path.path.segments[1].ident == *name)
            .ok_or("unknown coordinate variant")?;
        let Expr::Tuple(pair) = arm.body.as_ref() else {
            return Err("unsupported coordinate result".into());
        };
        if !pair.attrs.is_empty() || pair.elems.len() != 2 {
            return Err("invalid coordinate pair".into());
        }
        let value = [coordinate(&pair.elems[0])?, coordinate(&pair.elems[1])?];
        if result[index].replace(value).is_some() {
            return Err("duplicate coordinate arm".into());
        }
    }
    result
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| "incomplete coordinate match".to_string())?
        .try_into()
        .map_err(|_| "invalid coordinate count".into())
}

pub fn render_coordinates(source: &str) -> Result<String, String> {
    fn hol(c: Coordinate) -> &'static str {
        match c {
            Coordinate::X => "x",
            Coordinate::Y => "y",
            Coordinate::MaxMinusX => "l-x",
            Coordinate::MaxMinusY => "l-y",
        }
    }
    let values = import_coordinates(source)?;
    let mut definition = String::from(
        "definition rust_d4_coordinate :: \"nat \\<Rightarrow> int \\<Rightarrow> int \\<Rightarrow> int \\<Rightarrow> (int \\<times> int)\" where\n  \"rust_d4_coordinate i l x y = ",
    );
    for (i, pair) in values.into_iter().enumerate() {
        definition.push_str(&format!(
            "(if i = {i} then ({},{}) else ",
            hol(pair[0]),
            hol(pair[1])
        ));
    }
    definition.push_str("(x,y)))))))))\"\n");
    Ok(definition)
}
