//! Lower the bounded receiver geometry from the checked Rust factor builder.
use syn::{Expr, Item, Stmt, parse_quote};

#[derive(Debug, PartialEq, Eq)]
pub struct Geometry {
    pub start: u64,
    pub end: u64,
    pub middle: u64,
    pub ports: [(u64, u64); 4],
}

fn number(expr: &Expr) -> Result<u64, String> {
    let Expr::Lit(lit) = expr else {
        return Err("expected integer literal".into());
    };
    let syn::Lit::Int(value) = &lit.lit else {
        return Err("expected integer literal".into());
    };
    if !lit.attrs.is_empty() || !value.suffix().is_empty() {
        return Err("configured or suffixed geometry literal".into());
    }
    value
        .base10_parse()
        .map_err(|_| "invalid geometry integer".into())
}

fn geometry(expr: &Expr) -> Result<Geometry, String> {
    let Expr::Tuple(tuple) = expr else {
        return Err("expected geometry tuple".into());
    };
    if !tuple.attrs.is_empty() || tuple.elems.len() != 4 {
        return Err("geometry arity".into());
    }
    let Expr::Array(ports) = &tuple.elems[3] else {
        return Err("expected four ports".into());
    };
    if !ports.attrs.is_empty() || ports.elems.len() != 4 {
        return Err("port arity".into());
    }
    let mut result = [(0, 0); 4];
    for (out, input) in result.iter_mut().zip(&ports.elems) {
        let Expr::Tuple(pair) = input else {
            return Err("expected coordinate pair".into());
        };
        if !pair.attrs.is_empty() || pair.elems.len() != 2 {
            return Err("coordinate arity".into());
        }
        *out = (number(&pair.elems[0])?, number(&pair.elems[1])?);
    }
    Ok(Geometry {
        start: number(&tuple.elems[0])?,
        end: number(&tuple.elems[1])?,
        middle: number(&tuple.elems[2])?,
        ports: result,
    })
}

pub fn extract(source: &str) -> Result<[Geometry; 2], String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Fn(function) if function.sig.ident == "construct" => Some(function),
        _ => None,
    });
    let function = found.next().ok_or("missing factor builder")?;
    if found.next().is_some() || function.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("ambiguous or configured factor builder".into());
    }
    let Some(Stmt::Local(local)) = function.block.stmts.first() else {
        return Err("missing geometry binding".into());
    };
    if local.pat != parse_quote!((start, end, middle, ports)) {
        return Err("changed geometry binding".into());
    }
    let Some(init) = &local.init else {
        return Err("missing geometry initializer".into());
    };
    if init.diverge.is_some() {
        return Err("unexpected geometry fallback".into());
    }
    let Expr::Match(choice) = init.expr.as_ref() else {
        return Err("geometry is not a level match".into());
    };
    if *choice.expr != parse_quote!(level) || choice.arms.len() != 3 || !choice.attrs.is_empty() {
        return Err("changed geometry dispatch".into());
    }
    if choice.arms.iter().any(|arm| !arm.attrs.is_empty())
        || choice.arms[0].pat != parse_quote!(4)
        || choice.arms[1].pat != parse_quote!(5)
        || choice.arms[2].pat != parse_quote!(_)
        || *choice.arms[2].body != parse_quote!(return None)
    {
        return Err("changed level or fallback arm".into());
    }
    Ok([
        geometry(&choice.arms[0].body)?,
        geometry(&choice.arms[1].body)?,
    ])
}

fn lower_source_bit(source: &str) -> Result<&'static str, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Fn(function) if function.sig.ident == "source_bit" => Some(function),
        _ => None,
    });
    let function = found.next().ok_or("missing source bit reader")?;
    let signature: syn::Signature =
        parse_quote!(fn source_bit(words: [u64; 2], level: u32, x: usize, y: usize) -> bool);
    if found.next().is_some() || !function.attrs.is_empty() || function.sig != signature {
        return Err("changed source bit reader signature".into());
    }
    let stmts = &function.block.stmts;
    if stmts.len() != 6
        || stmts[0] != parse_quote!(let x = x % 16;)
        || stmts[1] != parse_quote!(let mut y = y % 16;)
        || stmts[2]
            != parse_quote!(if level == 4 {
                y %= 8;
            } else if y >= 8 {
                y = 15 - y;
            })
        || stmts[3]
            != parse_quote!(let spread = |v: usize| (v & 1) | ((v & 2) << 1) | ((v & 4) << 2);)
        || stmts[4] != parse_quote!(let offset = spread(x & 7) | (spread(y) << 1);)
        || !matches!(&stmts[5], Stmt::Expr(expr, None) if *expr == parse_quote!(words[x >> 3] & (1_u64 << (63 - offset)) != 0))
    {
        return Err("changed source bit address or value".into());
    }
    Ok(r#"
definition rust_parent_spread :: "nat \<Rightarrow> nat" where
  "rust_parent_spread v = v mod 2 + 4 * ((v div 2) mod 2) + 16 * ((v div 4) mod 2)"

definition rust_parent_source_bit :: "64 word \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_parent_source_bit w0 w1 level x y =
    (let xx = x mod 16; yy = y mod 16;
         sy = (if level = 4 then yy mod 8 else if yy \<ge> 8 then 15 - yy else yy);
         offset = rust_parent_spread (xx mod 8) + 2 * rust_parent_spread sy
     in bit (if xx div 8 = 0 then w0 else w1) (63 - offset))"
"#)
}

fn lower_receiver(source: &str) -> Result<&'static str, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(function) if function.sig.ident == "receiver_live" => Some(function),
        _ => None,
    });
    let function = functions.next().ok_or("missing Life receiver")?;
    let signature: syn::Signature =
        parse_quote!(fn receiver_live(neighbors: u32, center: bool) -> bool);
    if functions.next().is_some()
        || function.sig != signature
        || function.attrs.len() != 1
        || !function.attrs[0].path().is_ident("inline")
        || function.block.stmts.len() != 1
        || !matches!(&function.block.stmts[0], Stmt::Expr(expr, None) if *expr == parse_quote!(neighbors == 3 || (neighbors == 2 && center)))
    {
        return Err("changed Life receiver".into());
    }
    Ok(r#"
definition rust_parent_receiver_live :: "nat \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_parent_receiver_live neighbors center \<longleftrightarrow>
    neighbors = 3 \<or> (neighbors = 2 \<and> center)"
"#)
}

fn lower_find_port(source: &str) -> Result<&'static str, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(function) if function.sig.ident == "find_port" => Some(function),
        _ => None,
    });
    let function = functions.next().ok_or("missing shared port lookup")?;
    let mut signature: syn::Signature = parse_quote!(fn find_port<F: FnMut() -> bool>(ports: &[(usize, usize); 4], position: (usize, usize), meter: &mut Meter<F>) -> Option<Option<usize>>);
    let mut actual_signature = function.sig.clone();
    if !signature.inputs.trailing_punct() {
        signature.inputs.push_punct(Default::default());
    }
    if !actual_signature.inputs.trailing_punct() {
        actual_signature.inputs.push_punct(Default::default());
    }
    if functions.next().is_some() || !function.attrs.is_empty() || actual_signature != signature {
        return Err("changed shared port lookup signature".into());
    }
    let [
        Stmt::Expr(Expr::ForLoop(traversal), None),
        Stmt::Expr(tail, None),
    ] = function.block.stmts.as_slice()
    else {
        return Err("changed shared port traversal".into());
    };
    if !traversal.attrs.is_empty()
        || traversal.label.is_some()
        || traversal.pat != parse_quote!((index, &candidate))
        || *traversal.expr != parse_quote!(ports.iter().enumerate())
        || traversal.body.stmts
            != [
                parse_quote!(meter.charge()?;),
                parse_quote!(if candidate == position {
                    return Some(Some(index));
                }),
            ]
        || *tail != parse_quote!(Some(None))
    {
        return Err("changed shared port lookup behavior".into());
    }
    Ok(r#"
fun rust_parent_find_port :: "'a list \<Rightarrow> 'a \<Rightarrow> nat option" where
  "rust_parent_find_port [] position = None"
| "rust_parent_find_port (candidate # rest) position =
     (if candidate = position then Some 0 else map_option Suc (rust_parent_find_port rest position))"
"#)
}

fn lower_accumulator(source: &str) -> Result<&'static str, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(function) if function.sig.ident == "accumulate_receiver" => Some(function),
        _ => None,
    });
    let function = functions.next().ok_or("missing receiver accumulator")?;
    let mut signature: syn::Signature = parse_quote!(fn accumulate_receiver<F: FnMut() -> bool>(result: &mut CorrelatedPorts, shared: u8, fixed: u32, center: bool, right: bool, meter: &mut Meter<F>) -> Option<()>);
    let mut actual_signature = function.sig.clone();
    if !signature.inputs.trailing_punct() {
        signature.inputs.push_punct(Default::default());
    }
    if !actual_signature.inputs.trailing_punct() {
        actual_signature.inputs.push_punct(Default::default());
    }
    if functions.next().is_some() || !function.attrs.is_empty() || actual_signature != signature {
        return Err("changed accumulator signature".into());
    }
    let [
        Stmt::Expr(Expr::Match(choice), None),
        Stmt::Expr(tail, None),
    ] = function.block.stmts.as_slice()
    else {
        return Err("changed accumulator control flow".into());
    };
    if !choice.attrs.is_empty()
        || *choice.expr != parse_quote!(shared)
        || choice.arms.len() != 5
        || *tail != parse_quote!(Some(()))
        || choice.arms.iter().any(|arm| !arm.attrs.is_empty())
    {
        return Err("changed accumulator decision".into());
    }
    let arms = &choice.arms;
    let syn::Pat::Guard(guard) = &arms[0].pat else {
        return Err("missing fixed receiver guard".into());
    };
    if !guard.attrs.is_empty()
        || *guard.pat != parse_quote!(0)
        || *guard.guard != parse_quote!(receiver_live(fixed, center))
        || *arms[0].body != parse_quote!(return None)
        || arms[1].pat != parse_quote!(0)
        || *arms[1].body != parse_quote!({})
        || arms[2].pat != parse_quote!(1..=3)
        || arms[3].pat != parse_quote!(4 | 8)
        || arms[4].pat != parse_quote!(_)
        || *arms[4].body != parse_quote!(return None)
    {
        return Err("changed receiver cases or refusal".into());
    }
    let Expr::Block(joint) = arms[2].body.as_ref() else {
        return Err("missing joint block".into());
    };
    let [Stmt::Expr(Expr::ForLoop(traversal), None)] = joint.block.stmts.as_slice() else {
        return Err("changed joint traversal".into());
    };
    if !joint.attrs.is_empty()
        || joint.label.is_some()
        || !traversal.attrs.is_empty()
        || traversal.label.is_some()
        || traversal.pat != parse_quote!((bits, pair))
        || *traversal.expr != parse_quote!((0_u8..4).zip(&mut result.left))
        || traversal.body.stmts
            != [
                parse_quote!(meter.charge()?;),
                parse_quote!(pair[usize::from(right)] |= receiver_live(fixed + (shared & bits).count_ones(), center);),
            ]
    {
        return Err("changed joint receiver update".into());
    }
    let Expr::Block(unary) = arms[3].body.as_ref() else {
        return Err("missing unary block".into());
    };
    if !unary.attrs.is_empty()
        || unary.label.is_some()
        || unary.block.stmts
            != [
                parse_quote!(meter.charge()?;),
                parse_quote!(meter.charge()?;),
                parse_quote!(let i = usize::from(shared == 8);),
                parse_quote!(result.unary_left[i] = [receiver_live(fixed, center), receiver_live(fixed + 1, center),];),
            ]
    {
        return Err("changed unary receiver update".into());
    }
    Ok(r#"
datatype rust_parent_receiver_class = ParentFixed | ParentJoint | ParentUnary0 | ParentUnary1 | ParentRefused

definition rust_parent_receiver_classify :: "nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> rust_parent_receiver_class" where
  "rust_parent_receiver_classify shared fixed center =
    (if shared = 0 then (if rust_parent_receiver_live fixed center then ParentRefused else ParentFixed)
     else if shared \<le> 3 then ParentJoint
     else if shared = 4 then ParentUnary0 else if shared = 8 then ParentUnary1 else ParentRefused)"

definition rust_parent_joint_response :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_parent_joint_response shared bits fixed center =
    rust_parent_receiver_live (fixed + (\<Sum>i<2. if bit shared i \<and> bit bits i then 1 else 0)) center"
"#)
}

fn only_loop<'a>(stmt: &'a Stmt, label: &str) -> Result<&'a syn::ExprForLoop, String> {
    let Stmt::Expr(Expr::ForLoop(value), None) = stmt else {
        return Err(format!("missing {label} loop"));
    };
    if !value.attrs.is_empty() || value.label.is_some() {
        return Err(format!("configured {label} loop"));
    }
    Ok(value)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Domain {
    Receiver,
    Admission,
}

fn block_value(block: &syn::Block) -> Result<&Expr, String> {
    let [Stmt::Expr(tail, None)] = block.stmts.as_slice() else {
        return Err("expected pure parent expression".into());
    };
    Ok(tail)
}

// Keep the AST borrowed, and emit HOL in source order. The two expression
// domains share traversal but have disjoint bindings and operator sets.
pub(crate) fn lower_expression(root: &Expr, domain: Domain) -> Result<String, String> {
    enum Task<'a> {
        Visit(&'a Expr),
        Print(&'static str),
    }
    use Task::{Print, Visit};
    let reflection: Expr = parse_quote!(
        meta.stabilizer & (1 << (crate::hashlife::Symmetry::MirrorXRotate180 as u8)) != 0
    );
    let mut out = String::new();
    let mut pending = vec![Visit(root)];
    while let Some(task) = pending.pop() {
        let expr = match task {
            Print(text) => {
                out.push_str(text);
                continue;
            }
            Visit(expr) => expr,
        };
        match expr {
            Expr::Block(b) if b.attrs.is_empty() && b.label.is_none() => {
                pending.push(Visit(block_value(&b.block)?))
            }
            Expr::If(i) if domain == Domain::Receiver && i.attrs.is_empty() => {
                let Some((_, otherwise)) = &i.else_branch else {
                    return Err("mask branch lacks else".into());
                };
                pending.extend([
                    Print(")"),
                    Visit(otherwise),
                    Print(" else "),
                    Visit(block_value(&i.then_branch)?),
                    Print(" then "),
                    Visit(&i.cond),
                    Print("(if "),
                ]);
            }
            _ if domain == Domain::Admission && expr == &reflection => out.push_str("vertical"),
            Expr::Binary(b) if b.attrs.is_empty() => {
                let op = match (domain, &b.op) {
                    (Domain::Admission, syn::BinOp::And(_)) => " \\<and> ",
                    (Domain::Admission, syn::BinOp::Eq(_)) => {
                        let a = child_binding(&b.left)?;
                        let b = child_binding(&b.right)?;
                        out.push_str(&format!("({a} = {b})"));
                        continue;
                    }
                    (Domain::Receiver, syn::BinOp::Eq(_)) => " = ",
                    (Domain::Receiver, syn::BinOp::Or(_)) => " \\<or> ",
                    (Domain::Receiver, syn::BinOp::Add(_)) => " + ",
                    (Domain::Receiver, syn::BinOp::Sub(_)) => " - ",
                    _ => return Err("unsupported parent operator".into()),
                };
                pending.extend([
                    Print(")"),
                    Visit(&b.right),
                    Print(op),
                    Visit(&b.left),
                    Print("("),
                ]);
            }
            Expr::Path(path)
                if domain == Domain::Receiver && path.attrs.is_empty() && path.qself.is_none() =>
            {
                let n = path
                    .path
                    .get_ident()
                    .ok_or("qualified mask name")?
                    .to_string();
                out.push_str(match n.as_str() {
                    "end" => "upper_bound",
                    "x" | "y" | "start" | "middle" => &n,
                    _ => return Err("unsupported mask name".into()),
                });
            }
            Expr::Lit(_) if domain == Domain::Receiver => out.push_str(&number(expr)?.to_string()),
            _ => return Err("unsupported parent expression".into()),
        }
    }
    Ok(out)
}

fn lower_receiver_mask(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let mut found = file.items.iter().filter_map(|item| match item {
        Item::Fn(function) if function.sig.ident == "receiver_mask" => Some(function),
        _ => None,
    });
    let function = found.next().ok_or("missing receiver mask")?;
    let signature: syn::Signature = parse_quote!(fn receiver_mask(x: usize, y: usize, start: usize, end: usize, middle: usize) -> u8);
    if found.next().is_some()
        || function.sig != signature
        || function.attrs.len() != 1
        || !function.attrs[0].path().is_ident("inline")
    {
        return Err("changed receiver mask signature".into());
    }
    let [Stmt::Expr(expr, None)] = function.block.stmts.as_slice() else {
        return Err("changed receiver mask body".into());
    };
    let body = lower_expression(expr, Domain::Receiver)?;
    Ok(format!(
        "definition rust_parent_receiver_mask :: \"nat \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> nat\" where\n  \"rust_parent_receiver_mask x y start upper_bound middle = {}\"\n",
        body
    ))
}

fn lower_traversal(source: &str) -> Result<&'static str, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(function) if function.sig.ident == "construct" => Some(function),
        _ => None,
    });
    let function = functions.next().ok_or("missing receiver traversal")?;
    let mut signature: syn::Signature = parse_quote!(fn construct<F: FnMut() -> bool>(words: [u64; 2], level: u32, meter: &mut Meter<F>) -> Option<CorrelatedPorts>);
    let mut actual = function.sig.clone();
    if !signature.inputs.trailing_punct() {
        signature.inputs.push_punct(Default::default());
    }
    if !actual.inputs.trailing_punct() {
        actual.inputs.push_punct(Default::default());
    }
    if functions.next().is_some() || actual != signature || !function.attrs.is_empty() {
        return Err("changed receiver traversal signature".into());
    }
    let [_, initial, rows, cancelled, Stmt::Expr(tail, None)] = function.block.stmts.as_slice()
    else {
        return Err("changed receiver traversal sequence".into());
    };
    let expected_initial: Stmt = parse_quote!(let mut result = CorrelatedPorts {
        left: [[false; 2]; 4], right: [[false; 2]; 4], unary_left: [[false; 2]; 2],
        unary_right: [[false; 2]; 2], fixed_disagreement: false,
    };);
    if *initial != expected_initial
        || *cancelled
            != parse_quote!(if (meter.cancel)() {
                return None;
            })
        || *tail != parse_quote!(Some(result))
    {
        return Err("changed receiver initialization or cancellation".into());
    }
    let rows = only_loop(rows, "receiver row")?;
    if rows.pat != parse_quote!(y)
        || *rows.expr != parse_quote!(start..end)
        || rows.body.stmts.len() != 1
    {
        return Err("changed receiver row range".into());
    }
    let columns = only_loop(&rows.body.stmts[0], "receiver column")?;
    if columns.pat != parse_quote!(x)
        || *columns.expr != parse_quote!(start..end)
        || columns.body.stmts.len() != 7
    {
        return Err("changed receiver column range".into());
    }
    let body = &columns.body.stmts;
    if body[0] != parse_quote!(meter.charge()?;)
        || body[1] != parse_quote!(let mut fixed = 0;)
        || body[2] != parse_quote!(meter.charge()?;)
        || body[3] != parse_quote!(let shared = receiver_mask(x, y, start, end, middle);)
        || body[5] != parse_quote!(let center = source_bit(words, level, x, y);)
        || body[6]
            != parse_quote!(accumulate_receiver(&mut result, shared, fixed, center, x >= middle, meter)?;)
    {
        return Err("changed receiver preparation or accumulation".into());
    }
    let vertical = only_loop(&body[4], "neighbor row")?;
    if vertical.pat != parse_quote!(v)
        || *vertical.expr != parse_quote!(y - 1..=y + 1)
        || vertical.body.stmts.len() != 1
    {
        return Err("changed neighbor row".into());
    }
    let horizontal = only_loop(&vertical.body.stmts[0], "neighbor column")?;
    if horizontal.pat != parse_quote!(u)
        || *horizontal.expr != parse_quote!(x - 1..=x + 1)
        || horizontal.body.stmts.len() != 3
    {
        return Err("changed neighbor column".into());
    }
    let neighbor = &horizontal.body.stmts;
    if neighbor[0]
        != parse_quote!(if (u, v) == (x, y) {
            continue;
        })
        || neighbor[1]
            != parse_quote!(let is_port = shared != 0 && find_port(&ports, (u, v), meter)?.is_some();)
        || neighbor[2]
            != parse_quote!(if !is_port {
                meter.charge()?;
                fixed += u32::from(source_bit(words, level, u, v));
            })
    {
        return Err("changed shared or fixed neighbor accumulation".into());
    }
    Ok(r#"
definition rust_parent_neighbor_positions :: "nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) list" where
  "rust_parent_neighbor_positions x y =
     [(x-1,y-1),(x,y-1),(x+1,y-1),(x-1,y),
      (x+1,y),(x-1,y+1),(x,y+1),(x+1,y+1)]"

definition rust_parent_shared_mask :: "(nat \<times> nat) list \<Rightarrow> (nat \<times> nat) list \<Rightarrow> nat" where
  "rust_parent_shared_mask ports neighbors =
     foldl (\<lambda>mask p. case rust_parent_find_port ports p of None \<Rightarrow> mask | Some i \<Rightarrow> mask OR 2^i) 0 neighbors"

definition rust_parent_fixed_count :: "64 word \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) list \<Rightarrow> (nat \<times> nat) list \<Rightarrow> nat" where
  "rust_parent_fixed_count w0 w1 level ports neighbors =
     sum_list (map (\<lambda>p. if rust_parent_find_port ports p = None \<and> rust_parent_source_bit w0 w1 level (fst p) (snd p) then 1 else 0) neighbors)"

definition rust_parent_receiver_inputs :: "64 word \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) list \<Rightarrow> (nat \<times> nat \<times> bool \<times> bool) list" where
  "rust_parent_receiver_inputs w0 w1 level first upper_bound middle ports =
     concat (map (\<lambda>y. map (\<lambda>x. let ns = rust_parent_neighbor_positions x y in
       (rust_parent_shared_mask ports ns, rust_parent_fixed_count w0 w1 level ports ns,
        rust_parent_source_bit w0 w1 level x y, middle \<le> x)) [first..<upper_bound]) [first..<upper_bound])"
"#)
}

pub fn translate(source: &str) -> Result<String, String> {
    let [a, b] = extract(source)?;
    let bit_reader = lower_source_bit(source)?;
    let receiver = lower_receiver(source)?;
    let port_lookup = lower_find_port(source)?;
    let accumulator = lower_accumulator(source)?;
    let traversal = lower_traversal(source)?;
    let receiver_mask = lower_receiver_mask(source)?;
    fn row(name: &str, g: &Geometry) -> String {
        let ports = g.ports.map(|(x, y)| format!("({x},{y})")).join(",");
        format!(
            "definition {name} :: \"nat \\<times> nat \\<times> nat \\<times> (nat \\<times> nat) list\" where\n  \"{name} = ({},{},{},[{}])\"\n",
            g.start, g.end, g.middle, ports
        )
    }
    Ok(format!(
        "{}{}{}{}{}{}{}{}",
        row("rust_extinction_level4", &a),
        row("rust_extinction_level5", &b),
        bit_reader,
        receiver,
        port_lookup,
        accumulator,
        traversal,
        receiver_mask
    ))
}

fn child_binding(expr: &Expr) -> Result<&'static str, String> {
    let Expr::Path(p) = expr else {
        return Err("expected framed occurrence".into());
    };
    ["nw", "ne", "sw", "se"]
        .into_iter()
        .find(|s| p.qself.is_none() && p.attrs.is_empty() && p.path.is_ident(*s))
        .ok_or("unbound child".into())
}
