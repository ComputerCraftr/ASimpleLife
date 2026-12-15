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

fn nested_receivers(stmt: &Stmt) -> Result<&[Stmt], String> {
    let Stmt::Expr(Expr::ForLoop(side), None) = stmt else {
        return Err("packet side loop".into());
    };
    if !side.attrs.is_empty()
        || side.label.is_some()
        || side.pat != parse_quote!(side)
        || *side.expr != parse_quote!(0..2)
    {
        return Err("changed packet side traversal".into());
    }
    let [Stmt::Expr(Expr::ForLoop(receivers), None)] = side.body.stmts.as_slice() else {
        return Err("packet receiver loop".into());
    };
    if !receivers.attrs.is_empty()
        || receivers.label.is_some()
        || receivers.pat != parse_quote!((receiver, factor))
        || *receivers.expr != parse_quote!(self.factors[side].iter().enumerate())
    {
        return Err("changed packet receiver traversal".into());
    }
    Ok(&receivers.body.stmts)
}

fn check_aggregation(methods: &[&syn::ImplItemFn]) -> Result<(), String> {
    let independent = method(methods, "ports")?;
    let correlated = method(methods, "correlated_ports")?;
    let independent_sig: syn::Signature = parse_quote!(fn ports(&self) -> Option<Ports>);
    let correlated_sig: syn::Signature =
        parse_quote!(fn correlated_ports(&self) -> Option<CorrelatedPorts>);
    if independent.sig != independent_sig
        || correlated.sig != correlated_sig
        || independent.vis != parse_quote!(pub(in crate::hashlife))
        || correlated.vis != independent.vis
    {
        return Err("changed packet aggregation signature".into());
    }
    let [outputs, seen, fixed, loop_, guard, returned] = independent.block.stmts.as_slice() else {
        return Err("changed independent aggregation".into());
    };
    if *outputs != parse_quote!(let mut outputs = [[[false; 2]; 4]; 2];)
        || *seen != parse_quote!(let mut seen = [[None; 4]; 2];)
        || *fixed != parse_quote!(let mut fixed = [[false; 16]; 2];)
        || *guard
            != parse_quote!(
                if seen[0] != seen[1] || seen[0].iter().any(Option::is_none) {
                    return None;
                }
            )
        || *returned
            != Stmt::Expr(
                parse_quote!(Some(Ports {
                    left: outputs[0],
                    right: outputs[1],
                    fixed_disagreement: fixed[0] != fixed[1],
                })),
                None,
            )
    {
        return Err("changed independent accumulation or return".into());
    }
    let [port, scan, eval, store] = nested_receivers(loop_)? else {
        return Err("changed independent receiver".into());
    };
    if *port != parse_quote!(let mut port = None;)
        || *scan
            != parse_quote!(for input in
                std::iter::once(&factor.center).chain(factor.neighbours.iter())
            {
                if let Input::Shared(id) = *input {
                    if id >= 4 || port.is_some() {
                        return None;
                    }
                    port = Some(id);
                }
            })
        || *eval
            != parse_quote!(let eval = |bit| {
            let value = |input| match input { Input::Fixed(v) => v, Input::Shared(_) => bit, };
            let count = factor.neighbours.iter().filter(|&&v| value(v)).count();
            count == 3 || (count == 2 && value(factor.center))
        };)
        || *store
            != parse_quote!(if let Some(id) = port {
                if seen[side][id].replace(receiver).is_some() {
                    return None;
                }
                outputs[side][id] = [eval(false), eval(true)];
            } else {
                fixed[side][receiver] = eval(false);
            })
    {
        return Err("changed independent source factor readout".into());
    }
    let [joint, unary, fixed, loop_, returned] = correlated.block.stmts.as_slice() else {
        return Err("changed correlated aggregation".into());
    };
    if *joint != parse_quote!(let mut joint = [[[false; 2]; 4]; 2];)
        || *unary != parse_quote!(let mut unary = [[[false; 2]; 2]; 2];)
        || *fixed != parse_quote!(let mut fixed = [[false; 16]; 2];)
        || *returned
            != Stmt::Expr(
                parse_quote!(Some(CorrelatedPorts {
                    left: joint[0],
                    right: joint[1],
                    unary_left: unary[0],
                    unary_right: unary[1],
                    fixed_disagreement: fixed[0] != fixed[1],
                })),
                None,
            )
    {
        return Err("changed correlated accumulation or return".into());
    }
    let [mask, scan, expected, guard, eval, store] = nested_receivers(loop_)? else {
        return Err("changed correlated receiver".into());
    };
    if *mask != parse_quote!(let mut mask = 0_u8;)
        || *scan
            != parse_quote!(for input in
                std::iter::once(&factor.center).chain(factor.neighbours.iter())
            {
                if let Input::Shared(id) = *input {
                    if id >= 4 || mask & (1 << id) != 0 {
                        return None;
                    }
                    mask |= 1 << id;
                }
            })
        || *expected
            != parse_quote!(let expected = match receiver { 0 => 3, 1 => 2, 12 => 4, 15 => 8, _ => 0, };)
        || *guard
            != parse_quote!(if mask != expected {
                return None;
            })
        || *eval
            != parse_quote!(let eval = |assignment: u8| {
            let value = |input| match input { Input::Fixed(v) => v, Input::Shared(id) => assignment & (1 << id) != 0, };
            let count = factor.neighbours.iter().filter(|&&v| value(v)).count();
            count == 3 || (count == 2 && value(factor.center))
        };)
        || *store
            != parse_quote!(match receiver {
                0 | 1 => {
                    for (assignment, output) in joint[side].iter_mut().enumerate() {
                        output[receiver] = eval(u8::try_from(assignment).ok()?);
                    }
                }
                12 | 15 => {
                    let port = usize::from(receiver == 15);
                    unary[side][port] = [eval(0), eval(1 << (port + 2))];
                }
                _ => fixed[side][receiver] = eval(0),
            })
    {
        return Err("changed correlated source factor readout".into());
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
    let expected_ports: syn::ItemStruct = parse_quote! {
        pub(in crate::hashlife) struct Ports {
            pub(in crate::hashlife) left: [[bool; 2]; 4],
            pub(in crate::hashlife) right: [[bool; 2]; 4],
            pub(in crate::hashlife) fixed_disagreement: bool,
        }
    };
    let expected_correlated: syn::ItemStruct = parse_quote! {
        pub(in crate::hashlife) struct CorrelatedPorts {
            pub(in crate::hashlife) left: [[bool; 2]; 4],
            pub(in crate::hashlife) right: [[bool; 2]; 4],
            pub(in crate::hashlife) unary_left: [[bool; 2]; 2],
            pub(in crate::hashlife) unary_right: [[bool; 2]; 2],
            pub(in crate::hashlife) fixed_disagreement: bool,
        }
    };
    let mut input = 0;
    let mut factor = 0;
    let mut pair = 0;
    let mut ports_type = 0;
    let mut correlated_type = 0;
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
                "Ports",
                "CorrelatedPorts",
                "Option",
                "Some",
                "None",
                "u64",
                "u8",
                "bool",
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
            Item::Struct(s) if s.ident == "Ports" => {
                if *s != expected_ports {
                    return Err("changed packet result type".into());
                }
                ports_type += 1;
            }
            Item::Struct(s) if s.ident == "CorrelatedPorts" => {
                if *s != expected_correlated {
                    return Err("changed correlated result type".into());
                }
                correlated_type += 1;
            }
            Item::Struct(s)
                if [
                    "Option", "Some", "None", "u64", "u8", "bool", "usize", "std",
                ]
                .iter()
                .any(|n| s.ident == *n) =>
            {
                return Err("shadowed packet struct".into());
            }
            Item::Enum(e)
                if [
                    "LifeFactor",
                    "SourcePair",
                    "Ports",
                    "CorrelatedPorts",
                    "Option",
                    "Some",
                    "None",
                    "u64",
                    "u8",
                    "bool",
                    "usize",
                    "std",
                ]
                .iter()
                .any(|n| e.ident == *n) =>
            {
                return Err("shadowed packet enum".into());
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
                    "Ports",
                    "CorrelatedPorts",
                    "Option",
                    "Some",
                    "None",
                    "u64",
                    "u8",
                    "bool",
                    "usize",
                    "std",
                ]
                .iter()
                .any(|n| t.ident == *n) =>
            {
                return Err("shadowed packet type".into());
            }
            Item::Mod(m)
                if [
                    "Input",
                    "LifeFactor",
                    "SourcePair",
                    "Ports",
                    "CorrelatedPorts",
                    "Option",
                    "std",
                ]
                .iter()
                .any(|n| m.ident == *n) =>
            {
                return Err("shadowed packet module".into());
            }
            _ => (),
        }
    }
    if (input, factor, pair, ports_type, correlated_type) != (1, 1, 1, 1, 1) {
        return Err("packet type declarations missing or duplicated".into());
    }
    let independent = ports(&file, "PORTS")?;
    let correlated = ports(&file, "CORRELATED_PORTS")?;
    let source_methods = methods(&file)?;
    check_source_constructor(&source_methods)?;
    check_aggregation(&source_methods)?;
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

definition packet_source_cell :: "64 word \<Rightarrow> nat list \<Rightarrow> 8 word \<Rightarrow> nat \<Rightarrow> bool" where
  "packet_source_cell word ports assignment index =
    (if index \<in> set ports then bit assignment (length (takeWhile (\<lambda>p. p \<noteq> index) ports)) else bit word index)"

definition packet_input_indices :: "nat \<Rightarrow> nat list" where
  "packet_input_indices receiver =
    (let x = receiver mod 4 + 2; y = receiver div 4 + 2 in
      [8*(y-1)+(x-1), 8*(y-1)+x, 8*(y-1)+(x+1),
       8*y+(x-1), 8*y+x, 8*y+(x+1),
       8*(y+1)+(x-1), 8*(y+1)+x, 8*(y+1)+(x+1)])"

definition packet_source_factor :: "64 word \<Rightarrow> nat list \<Rightarrow> 8 word \<Rightarrow> nat \<Rightarrow> bool" where
  "packet_source_factor word ports assignment receiver =
    (let x = receiver mod 4 + 2; y = receiver div 4 + 2;
         get = packet_source_cell word ports assignment;
         ns = [get (8*(y-1)+(x-1)), get (8*(y-1)+x), get (8*(y-1)+(x+1)),
           get (8*y+(x-1)), get (8*y+(x+1)),
           get (8*(y+1)+(x-1)), get (8*(y+1)+x), get (8*(y+1)+(x+1))];
         n = length (filter id ns) in
      n = 3 \<or> (n = 2 \<and> get (8*y+x)))"
"#,
        list(independent),
        list(correlated)
    ))
}
