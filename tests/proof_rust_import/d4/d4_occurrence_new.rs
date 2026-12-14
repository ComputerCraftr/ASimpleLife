//! Typed lowering of the Rust occurrence constructor, separate from its table.
use syn::{BinOp, Expr, ImplItem, Item, Stmt};

#[derive(Clone)]
enum Term {
    Word32(String),
    Word64(String),
    Bool(String),
    Shift(u32),
}

fn operand_shape(expr: &Expr) -> Result<Vec<&Expr>, String> {
    match expr {
        Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
        Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
        Expr::Call(c)
            if c.attrs.is_empty()
                && c.args.len() == 1
                && matches!(c.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && super::syntax_path::plain_path(&p.path, &["u64", "from"])) =>
        {
            Ok(vec![&c.args[0]])
        }
        Expr::MethodCall(m)
            if m.attrs.is_empty()
                && m.method == "fingerprint_code"
                && m.args.is_empty()
                && m.turbofish.is_none() =>
        {
            Ok(vec![&m.receiver])
        }
        Expr::Path(p) if p.attrs.is_empty() => Ok(vec![]),
        Expr::Lit(l) if l.attrs.is_empty() => Ok(vec![]),
        _ => Err("unsupported occurrence constructor expression".into()),
    }
}

fn lower(expr: &Expr) -> Result<Term, String> {
    super::lower_expression(
        expr,
        operand_shape,
        |expr, operands: Vec<Term>| match expr {
            Expr::Paren(_) => Ok(operands[0].clone()),
            Expr::Path(path) if path.qself.is_none() && path.path.is_ident("orbit") => {
                Ok(Term::Word32("orbit".into()))
            }
            Expr::Path(path)
                if path.qself.is_none()
                    && super::syntax_path::plain_path(&path.path, &["u32", "MAX"]) =>
            {
                Ok(Term::Word32("(4294967295 :: 32 word)".into()))
            }
            Expr::Path(path) if path.qself.is_none() && path.path.is_ident("frame") => {
                Ok(Term::Shift(u32::MAX))
            }
            Expr::Lit(lit) => match &lit.lit {
                syn::Lit::Int(value) if value.suffix().is_empty() => {
                    let value = value.base10_parse::<u32>().map_err(|e| e.to_string())?;
                    if value >= 64 {
                        return Err("occurrence shift out of range".into());
                    }
                    Ok(Term::Shift(value))
                }
                _ => Err("unsupported occurrence literal".into()),
            },
            Expr::Call(_) => match &operands[0] {
                Term::Word32(value) => Ok(Term::Word64(format!("(ucast {value} :: 64 word)"))),
                _ => Err("unsupported u64 conversion".into()),
            },
            Expr::MethodCall(_) => match &operands[0] {
                Term::Shift(u32::MAX) => Ok(Term::Word64(
                    "(of_nat (rust_d4_fingerprints ! frame) :: 64 word)".into(),
                )),
                _ => Err("unsupported fingerprint receiver".into()),
            },
            Expr::Binary(binary) => match (&binary.op, &operands[0], &operands[1]) {
                (BinOp::Ne(_), Term::Word32(a), Term::Word32(b)) => {
                    Ok(Term::Bool(format!("({a} \\<noteq> {b})")))
                }
                (BinOp::Eq(_), Term::Word32(a), Term::Word32(b)) => {
                    Ok(Term::Bool(format!("({a} = {b})")))
                }
                (BinOp::BitOr(_), Term::Word64(a), Term::Word64(b)) => {
                    Ok(Term::Word64(format!("({a} OR {b})")))
                }
                (BinOp::Shl(_), Term::Word64(a), Term::Shift(n)) if *n < 64 => {
                    Ok(Term::Word64(format!("(push_bit {n} {a})")))
                }
                _ => Err("unsupported occurrence binary operation".into()),
            },
            _ => Err("unsupported occurrence expression".into()),
        },
    )
}

pub fn render_new(source: &str) -> Result<String, String> {
    verify_namespace(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let structs: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Struct(item) if item.ident == "Occurrence" => Some(item),
            _ => None,
        })
        .collect();
    let [structure] = structs.as_slice() else {
        return Err("ambiguous occurrence type".into());
    };
    let syn::Fields::Unnamed(fields) = &structure.fields else {
        return Err("unsupported occurrence layout".into());
    };
    if !structure.attrs.iter().all(|a| a.path().is_ident("derive"))
        || structure.vis != syn::parse_quote!(pub(super))
        || !structure.generics.params.is_empty()
        || structure.generics.where_clause.is_some()
        || fields.unnamed.len() != 1
        || !fields.unnamed[0].attrs.is_empty()
        || !matches!(fields.unnamed[0].vis, syn::Visibility::Inherited)
        || !matches!(&fields.unnamed[0].ty, syn::Type::Path(p) if p.path.is_ident("u64"))
    {
        return Err("unsupported occurrence word layout".into());
    }
    let mut methods = Vec::new();
    for item in &file.items {
        let Item::Impl(imp) = item else { continue };
        if !super::d4_composition::named_type(&imp.self_ty, "Occurrence") || imp.trait_.is_some() {
            continue;
        }
        for member in &imp.items {
            if let ImplItem::Fn(method) = member
                && method.sig.ident == "new"
            {
                if !imp.attrs.is_empty() {
                    return Err("configured occurrence implementation".into());
                }
                methods.push(method);
            }
        }
    }
    let [method] = methods.as_slice() else {
        return Err("ambiguous occurrence constructor".into());
    };
    let signature: syn::Signature =
        syn::parse_quote!(fn new(orbit: u32, frame: Symmetry) -> Option<Self>);
    if !method.attrs.is_empty()
        || method.sig != signature
        || method.vis != syn::parse_quote!(pub(super))
        || method.block.stmts.len() != 1
    {
        return Err("unsupported occurrence constructor signature".into());
    }
    let Stmt::Expr(Expr::MethodCall(then), None) = &method.block.stmts[0] else {
        return Err("unsupported occurrence constructor".into());
    };
    if !then.attrs.is_empty()
        || then.method != "then"
        || then.args.len() != 1
        || then.turbofish.is_some()
    {
        return Err("unsupported occurrence option guard".into());
    }
    let Term::Bool(condition) = lower(&then.receiver)? else {
        return Err("invalid constructor condition".into());
    };
    let Expr::Closure(closure) = &then.args[0] else {
        return Err("unsupported constructor closure".into());
    };
    if !closure.attrs.is_empty()
        || !closure.inputs.is_empty()
        || closure.capture.is_some()
        || closure.asyncness.is_some()
        || closure.constness.is_some()
        || closure.lifetimes.is_some()
        || !matches!(closure.output, syn::ReturnType::Default)
    {
        return Err("unsupported constructor closure".into());
    }
    let Expr::Call(constructor) = closure.body.as_ref() else {
        return Err("unsupported occurrence construction".into());
    };
    if !constructor.attrs.is_empty()
        || constructor.args.len() != 1
        || !matches!(constructor.func.as_ref(), Expr::Path(path) if path.attrs.is_empty() && path.qself.is_none() && path.path.is_ident("Self"))
    {
        return Err("unsupported occurrence construction".into());
    }
    let Term::Word64(value) = lower(&constructor.args[0])? else {
        return Err("invalid occurrence word".into());
    };
    Ok(format!(
        "definition rust_occurrence_new :: \"32 word \\<Rightarrow> nat \\<Rightarrow> 64 word option\" where\n  \"rust_occurrence_new orbit frame = (if {condition} then Some {value} else None)\"\n"
    ))
}

/// Reject additional module-level declarations that could shadow primitive
/// types, the source-bound symmetry alias, or the occurrence constructor.
pub fn verify_namespace(source: &str) -> Result<(), String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file
        .attrs
        .iter()
        .any(|attribute| !attribute.path().is_ident("doc"))
    {
        return Err("unsupported occurrence file attributes".into());
    }
    let expected_symmetry: syn::ItemUse = syn::parse_quote!(
        use super::Symmetry;
    );
    let expected_required: syn::ItemUse = syn::parse_quote!(
        use crate::RequiredExt;
    );
    let expected_test: syn::Attribute = syn::parse_quote!(#[cfg(test)]);
    let mut seen = [0_u8; 11];
    for item in &file.items {
        let slot = match item {
            Item::Use(item) if *item == expected_symmetry => 0,
            Item::Use(item) if *item == expected_required => 1,
            Item::Const(item) if item.ident == "INVALID_FRAME" => 2,
            Item::Const(item) if item.ident == "NORMALIZED_FRAME" => 3,
            Item::Fn(item) if item.sig.ident == "normalization_table" => 4,
            Item::Struct(item) if item.ident == "Occurrence" => 5,
            Item::Impl(item)
                if item.trait_.is_none()
                    && super::d4_composition::named_type(&item.self_ty, "Occurrence") =>
            {
                6
            }
            Item::Mod(item)
                if item.ident == "tests"
                    && item.attrs.len() == 1
                    && item.attrs[0] == expected_test =>
            {
                7
            }
            // d4_uniform validates the complete AST of all three pullback items.
            Item::Fn(item) if item.sig.ident == "pullback_normalization_table" => 8,
            Item::Const(item) if item.ident == "NORMALIZED_PULLBACK" => 9,
            Item::Fn(item) if item.sig.ident == "normalized_pullback" => 10,
            _ => return Err("unsupported occurrence namespace item".into()),
        };
        seen[slot] = seen[slot]
            .checked_add(1)
            .ok_or("duplicate occurrence declaration")?;
    }
    if seen != [1; 11] {
        return Err("missing or ambiguous occurrence namespace".into());
    }
    Ok(())
}
