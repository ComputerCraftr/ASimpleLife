//! Fail-closed extraction of the physical packet source geometry.
use syn::{Expr, ImplItem, Item, Stmt, parse_quote};

fn ports(file: &syn::File, name: &str) -> Result<[u64; 4], String> {
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Const(value) if value.ident == name => Some(value),
        _ => None,
    });
    let value = found.next().ok_or("missing packet port list")?;
    if found.next().is_some()
        || !value.attrs.is_empty()
        || !matches!(value.vis, syn::Visibility::Inherited)
        || *value.ty != parse_quote!([usize; 4])
    {
        return Err("unsupported packet port declaration".into());
    }
    let Expr::Array(array) = value.expr.as_ref() else {
        return Err("packet ports must be an array".into());
    };
    if !array.attrs.is_empty() || array.elems.len() != 4 {
        return Err("packet port count".into());
    }
    let mut result = [0_u64; 4];
    for (slot, expr) in result.iter_mut().zip(&array.elems) {
        let Expr::Lit(lit) = expr else {
            return Err("packet port literal".into());
        };
        let syn::Lit::Int(n) = &lit.lit else {
            return Err("packet port integer".into());
        };
        if !lit.attrs.is_empty() || !n.suffix().is_empty() {
            return Err("packet port type".into());
        }
        *slot = n.base10_parse().map_err(|_| "packet port value")?;
    }
    if result.iter().any(|&p| p >= 64) || (0..4).any(|i| result[..i].contains(&result[i])) {
        return Err("packet ports must be distinct word indices".into());
    }
    Ok(result)
}

fn methods(file: &syn::File) -> Result<Vec<&syn::ImplItemFn>, String> {
    let mut out = Vec::new();
    for item in &file.items {
        if let Item::Impl(imp) = item
            && matches!(imp.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("SourcePair"))
        {
            if !imp.attrs.is_empty() || imp.trait_.is_some() || !imp.generics.params.is_empty() {
                return Err("unsupported packet source implementation".into());
            }
            out.extend(imp.items.iter().filter_map(|item| match item {
                ImplItem::Fn(f) => Some(f),
                _ => None,
            }));
        }
    }
    Ok(out)
}

fn method<'a>(methods: &[&'a syn::ImplItemFn], name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut found = methods.iter().copied().filter(|f| f.sig.ident == name);
    let function = found
        .next()
        .ok_or_else(|| format!("missing packet source {name}"))?;
    if found.next().is_some() || !function.attrs.is_empty() {
        return Err(format!("ambiguous packet source {name}"));
    }
    Ok(function)
}

fn check_source_constructor(methods: &[&syn::ImplItemFn]) -> Result<(), String> {
    let new = method(methods, "new")?;
    let correlated = method(methods, "correlated")?;
    let new_sig: syn::Signature = parse_quote!(fn new(left: u64, right: u64) -> Option<Self>);
    let correlated_sig: syn::Signature =
        parse_quote!(fn correlated(left: u64, right: u64) -> Option<Self>);
    if new.sig != new_sig
        || correlated.sig != correlated_sig
        || new.vis != parse_quote!(pub(in crate::hashlife))
        || correlated.vis != new.vis
        || new.block.stmts
            != [Stmt::Expr(
                parse_quote!(Self::with_ports(left, right, PORTS)),
                None,
            )]
        || correlated.block.stmts
            != [Stmt::Expr(
                parse_quote!(Self::with_ports(left, right, CORRELATED_PORTS)),
                None,
            )]
    {
        return Err("changed packet constructor or port selection".into());
    }
    let f = method(methods, "with_ports")?;
    let signature: syn::Signature =
        parse_quote!(fn with_ports(left: u64, right: u64, ports: [usize; 4]) -> Option<Self>);
    let [guard, Stmt::Local(local), returned] = f.block.stmts.as_slice() else {
        return Err("changed packet factor construction".into());
    };
    if f.sig != signature
        || !matches!(f.vis, syn::Visibility::Inherited)
        || *guard
            != parse_quote!(
                if ports.iter().any(|&bit| ((left ^ right) >> bit) & 1 != 0) {
                    return None;
                }
            )
        || *returned != Stmt::Expr(parse_quote!(Some(Self { factors })), None)
        || local.pat != parse_quote!(factors)
        || !local.attrs.is_empty()
    {
        return Err("changed packet source guard".into());
    }
    let init = local.init.as_ref().ok_or("missing packet factors")?;
    let Expr::MethodCall(map) = init.expr.as_ref() else {
        return Err("packet side map".into());
    };
    if init.diverge.is_some()
        || !map.attrs.is_empty()
        || map.method != "map"
        || map.turbofish.is_some()
        || *map.receiver != parse_quote!([left, right])
        || map.args.len() != 1
    {
        return Err("packet side map changed".into());
    }
    let Expr::Closure(side) = &map.args[0] else {
        return Err("packet side closure".into());
    };
    if side.inputs.len() != 1
        || side.inputs[0] != parse_quote!(word)
        || !side.attrs.is_empty()
        || side.capture.is_some()
        || side.asyncness.is_some()
        || side.constness.is_some()
    {
        return Err("packet side closure changed".into());
    }
    let Expr::Block(body) = side.body.as_ref() else {
        return Err("packet side block".into());
    };
    let [Stmt::Expr(Expr::Call(call), None)] = body.block.stmts.as_slice() else {
        return Err("packet array construction".into());
    };
    if !call.attrs.is_empty()
        || *call.func != parse_quote!(std::array::from_fn)
        || call.args.len() != 1
    {
        return Err("packet receiver constructor".into());
    }
    let Expr::Closure(receiver) = &call.args[0] else {
        return Err("packet receiver closure".into());
    };
    if receiver.inputs.len() != 1
        || receiver.inputs[0] != parse_quote!(output)
        || !receiver.attrs.is_empty()
        || receiver.capture.is_some()
        || receiver.asyncness.is_some()
        || receiver.constness.is_some()
    {
        return Err("packet receiver closure changed".into());
    }
    let Expr::Block(block) = receiver.body.as_ref() else {
        return Err("packet receiver block".into());
    };
    let [x, y, input, neighbours, n, loop_, factor] = block.block.stmts.as_slice() else {
        return Err("packet receiver statements".into());
    };
    if *x != parse_quote!(let x = output % 4 + 2;)
        || *y != parse_quote!(let y = output / 4 + 2;)
        || *input
            != parse_quote!(let input = |index: usize| match ports.iter().position(|&port| port == index) { Some(port) => Input::Shared(port), None => Input::Fixed((word >> index) & 1 != 0), };)
        || *neighbours != parse_quote!(let mut neighbours = [Input::Fixed(false); 8];)
        || *n != parse_quote!(let mut n = 0;)
        || *loop_
            != parse_quote!(for yy in y - 1..=y + 1 {
                for xx in x - 1..=x + 1 {
                    if xx != x || yy != y {
                        neighbours[n] = input(8 * yy + xx);
                        n += 1;
                    }
                }
            })
        || *factor
            != Stmt::Expr(
                parse_quote!(LifeFactor {
                    center: input(8 * y + x),
                    neighbours,
                }),
                None,
            )
    {
        return Err("changed packet coordinates, shared ports, neighbours, or factor".into());
    }
    Ok(())
}

pub fn extract_ports(source: &str) -> Result<([u64; 4], [u64; 4]), String> {
    if source.len() > 1_000_000 {
        return Err("packet source too large".into());
    }
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured packet module".into());
    }
    let expected_input: syn::ItemEnum = parse_quote! {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Input { Fixed(bool), Shared(usize), }
    };
    let expected_factor: syn::ItemStruct = parse_quote! {
        #[derive(Clone, Copy)]
        struct LifeFactor { center: Input, neighbours: [Input; 8], }
    };
    let expected_pair: syn::ItemStruct = parse_quote! {
        pub(in crate::hashlife) struct SourcePair { factors: [[LifeFactor; 16]; 2], }
    };
    let mut input = 0;
    let mut factor = 0;
    let mut pair = 0;
    for item in &file.items {
        let declared = match item {
            Item::Fn(f) => Some(&f.sig.ident),
            Item::Const(c) => Some(&c.ident),
            Item::Static(s) => Some(&s.ident),
            Item::Union(u) => Some(&u.ident),
            Item::Trait(t) => Some(&t.ident),
            _ => None,
        };
        if declared.is_some_and(|name| {
            [
                "Input",
                "LifeFactor",
                "SourcePair",
                "Option",
                "Some",
                "None",
                "u64",
                "usize",
                "std",
            ]
            .iter()
            .any(|s| name == *s)
        }) {
            return Err("shadowed packet binding".into());
        }
        match item {
            Item::Enum(e) if e.ident == "Input" => {
                if *e != expected_input {
                    return Err("changed packet input type".into());
                }
                input += 1;
            }
            Item::Struct(s) if s.ident == "LifeFactor" => {
                if *s != expected_factor {
                    return Err("changed packet factor type".into());
                }
                factor += 1;
            }
            Item::Struct(s) if s.ident == "SourcePair" => {
                if *s != expected_pair {
                    return Err("changed packet pair type".into());
                }
                pair += 1;
            }
            Item::Use(_)
            | Item::Macro(_)
            | Item::ForeignMod(_)
            | Item::ExternCrate(_)
            | Item::Verbatim(_) => return Err("unsupported packet namespace".into()),
            Item::Type(t)
                if [
                    "Input",
                    "LifeFactor",
                    "SourcePair",
                    "Option",
                    "u64",
                    "usize",
                    "std",
                ]
                .iter()
                .any(|n| t.ident == *n) =>
            {
                return Err("shadowed packet type".into());
            }
            Item::Mod(m)
                if ["Input", "LifeFactor", "SourcePair", "Option", "std"]
                    .iter()
                    .any(|n| m.ident == *n) =>
            {
                return Err("shadowed packet module".into());
            }
            _ => (),
        }
    }
    if (input, factor, pair) != (1, 1, 1) {
        return Err("packet type declarations missing or duplicated".into());
    }
    let independent = ports(&file, "PORTS")?;
    let correlated = ports(&file, "CORRELATED_PORTS")?;
    check_source_constructor(&methods(&file)?)?;
    Ok((independent, correlated))
}

pub fn translate(source: &str) -> Result<String, String> {
    let (independent, correlated) = extract_ports(source)?;
    let list = |values: [u64; 4]| values.map(|v| v.to_string()).join(", ");
    Ok(format!(
        r#"definition rust_packet_independent_ports :: "nat list" where
  "rust_packet_independent_ports = [{}]"

definition rust_packet_correlated_ports :: "nat list" where
  "rust_packet_correlated_ports = [{}]"
"#,
        list(independent),
        list(correlated)
    ))
}
