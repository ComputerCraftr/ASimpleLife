//! Source-linked constants for the bounded encoded-port decoder.
use quote::ToTokens;
use syn::{Expr, Item, Lit};

fn verify_module(source: &str, name: &str) -> Result<(), String> {
    let file = syn::parse_file(source).map_err(|err| err.to_string())?;
    let mut declarations = file.items.iter().filter_map(|item| match item {
        Item::Mod(m) if m.ident == name => Some(m),
        _ => None,
    });
    let module = declarations.next().ok_or("missing encoded donor module")?;
    let expected: syn::Attribute =
        syn::parse_quote!(#[cfg(any(test, feature = "experimental-future"))]);
    if declarations.next().is_some()
        || module.content.is_some()
        || module.unsafety.is_some()
        || !file.attrs.iter().all(|attr| attr.path().is_ident("doc"))
        || !matches!(module.attrs.as_slice(), [attr]
            if attr.to_token_stream().to_string() == expected.to_token_stream().to_string())
    {
        return Err(format!(
            "configuration or path changed for encoded module {name}"
        ));
    }
    Ok(())
}

pub fn cycle(source: &str, parent: &str) -> Result<[u8; 12], String> {
    let parse = |s: &str| syn::parse_file(s).map_err(|err| err.to_string());
    verify_module(parent, "port_transport")?;
    let file = parse(source)?;
    let docs_only = |attrs: &[syn::Attribute]| attrs.iter().all(|a| a.path().is_ident("doc"));
    let definitions: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Const(c) if c.ident == "ENCODED_CYCLE" => Some(c),
            _ => None,
        })
        .collect();
    let [declaration] = definitions.as_slice() else {
        return Err("missing or ambiguous encoded cycle".into());
    };
    let expected: syn::Type = syn::parse_quote!([u8; 12]);
    if !docs_only(&file.attrs)
        || !docs_only(&declaration.attrs)
        || declaration.ty.to_token_stream().to_string() != expected.to_token_stream().to_string()
    {
        return Err("encoded cycle must be unconditional [u8; 12]".into());
    }
    let Expr::Array(values) = declaration.expr.as_ref() else {
        return Err("encoded cycle must be a fixed literal array".into());
    };
    if !values.attrs.is_empty() || values.elems.len() != 12 {
        return Err("encoded cycle must have twelve labels".into());
    }
    let read = |e: &Expr| match e {
        Expr::Lit(expr) if expr.attrs.is_empty() => match &expr.lit {
            Lit::Int(n) if n.suffix().is_empty() || n.suffix() == "u8" => {
                n.base10_parse::<u8>().map_err(|e| e.to_string())
            }
            _ => Err("encoded cycle label must be a byte literal".into()),
        },
        _ => Err("encoded cycle label must be a byte literal".into()),
    };
    let mut labels = [0; 12];
    for (label, expr) in labels.iter_mut().zip(&values.elems) {
        *label = read(expr)?;
    }
    Ok(labels)
}

pub fn render_cycle(source: &str, parent: &str) -> Result<String, String> {
    let values = cycle(source, parent)?.map(|v| v.to_string()).join(", ");
    Ok(format!(
        r#"
definition rust_encoded_cycle :: "8 word list" where
  "rust_encoded_cycle = [{values}]"
"#
    ))
}
use syn::{BinOp, ExprCall, ExprMethodCall, FnArg, Pat, ReturnType, Stmt};

fn path(expr: &Expr, segments: &[&str]) -> bool {
    matches!(expr, Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none()
    && p.path.leading_colon.is_none() && p.path.segments.len() == segments.len()
    && p.path.segments.iter().zip(segments).all(|(actual, expected)| {
        actual.ident == *expected && matches!(actual.arguments, syn::PathArguments::None)
    }))
}

fn binding(pat: &Pat) -> Result<String, String> {
    match pat {
        Pat::Ident(p)
            if p.attrs.is_empty()
                && p.by_ref.is_none()
                && p.mutability.is_none()
                && p.subpat.is_none() =>
        {
            Ok(p.ident.to_string())
        }
        _ => Err("unsupported encoded variable binding".into()),
    }
}

fn local(stmt: &Stmt) -> Result<(String, &Expr), String> {
    let Stmt::Local(local) = stmt else {
        return Err("expected encoded local".into());
    };
    let init = local.init.as_ref().ok_or("expected encoded initializer")?;
    if !local.attrs.is_empty() || init.diverge.is_some() {
        return Err("unsupported encoded local attributes".into());
    }
    Ok((binding(&local.pat)?, &init.expr))
}

fn closure(expr: &Expr) -> Result<(&Pat, &Expr), String> {
    let Expr::Closure(c) = expr else {
        return Err("expected encoded closure".into());
    };
    if !c.attrs.is_empty()
        || c.lifetimes.is_some()
        || c.constness.is_some()
        || c.asyncness.is_some()
        || c.capture.is_some()
        || c.inputs.len() != 1
        || !matches!(c.output, ReturnType::Default)
    {
        return Err("unsupported encoded closure".into());
    }
    Ok((&c.inputs[0], &c.body))
}

fn method<'a>(e: &'a Expr, expected: &str, args: usize) -> Result<&'a ExprMethodCall, String> {
    match e {
        Expr::MethodCall(m)
            if m.attrs.is_empty()
                && m.turbofish.is_none()
                && m.method == expected
                && m.args.len() == args =>
        {
            Ok(m)
        }
        _ => Err(format!("expected encoded {expected}")),
    }
}

fn call<'a>(e: &'a Expr, names: &[&str], args: usize) -> Result<&'a ExprCall, String> {
    match e {
        Expr::Call(c) if c.attrs.is_empty() && c.args.len() == args && path(&c.func, names) => {
            Ok(c)
        }
        _ => Err(format!("expected encoded {} call", names.join("::"))),
    }
}

fn propagated(expr: &Expr) -> Result<&Expr, String> {
    match expr {
        Expr::Try(t) if t.attrs.is_empty() => Ok(&t.expr),
        _ => Err("encoded decoder must propagate failure".into()),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sort {
    Index(u64),
    Byte,
    Bool,
    Array(u64),
}

#[derive(Clone)]
struct Term(Sort, String);

fn literal(e: &Expr) -> Result<u64, String> {
    match e {
        Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
            Lit::Int(n) if n.suffix().is_empty() || n.suffix() == "usize" => {
                n.base10_parse().map_err(|e| e.to_string())
            }
            _ => Err("unsupported encoded index literal".into()),
        },
        _ => Err("expected encoded index literal".into()),
    }
}
fn lower(expr: &Expr, bindings: &[(&str, Sort, &str)]) -> Result<Term, String> {
    super::lower_expression(
        expr,
        |expr| match expr {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Index(i) if i.attrs.is_empty() => Ok(vec![&i.expr, &i.index]),
            Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() => Ok(vec![]),
            Expr::Lit(l) if l.attrs.is_empty() => Ok(vec![]),
            _ => Err("unsupported encoded expression".into()),
        },
        |expr, args: Vec<Term>| match expr {
            Expr::Paren(_) => Ok(args[0].clone()),
            Expr::Path(_) if path(expr, &["ENCODED_CYCLE"]) => {
                Ok(Term(Sort::Array(12), "rust_encoded_cycle".into()))
            }
            Expr::Path(_) => bindings
                .iter()
                .find(|(key, _, _)| path(expr, &[*key]))
                .map(|(_, kind, hol)| Term(*kind, (*hol).into()))
                .ok_or_else(|| "unbound encoded variable".into()),
            Expr::Lit(_) => {
                let n = literal(expr)?;
                Ok(Term(Sort::Index(n), n.to_string()))
            }
            Expr::Index(_) => match (args[0].0, args[1].0) {
                (Sort::Array(length), Sort::Index(hi)) if hi < length => {
                    Ok(Term(Sort::Byte, format!("({} ! {})", args[0].1, args[1].1)))
                }
                _ => Err("encoded array access exceeds fixed length".into()),
            },
            Expr::Binary(b) => {
                let (a, rhs) = (&args[0], &args[1]);
                let (kind, op) = match (&b.op, a.0, rhs.0) {
                    (BinOp::Eq(_), Sort::Byte, Sort::Byte) => (Sort::Bool, "="),
                    (BinOp::Ne(_), Sort::Byte, Sort::Byte) => (Sort::Bool, "\\<noteq>"),
                    (BinOp::Add(_), Sort::Index(a), Sort::Index(b)) => (
                        Sort::Index(a.checked_add(b).ok_or("Rust index sum overflows")?),
                        "+",
                    ),
                    (BinOp::Rem(_), Sort::Index(_), Sort::Index(_)) => (
                        Sort::Index(
                            literal(&b.right)?
                                .checked_sub(1)
                                .ok_or("Rust remainder by zero")?,
                        ),
                        "mod",
                    ),
                    _ => return Err("unsupported encoded operator or types".into()),
                };
                Ok(Term(kind, format!("({} {op} {})", a.1, rhs.1)))
            }
            _ => Err("unsupported encoded expression".into()),
        },
    )
}

fn distinct_bindings(names: &[&str]) -> Result<(), String> {
    if names
        .iter()
        .enumerate()
        .any(|(i, n)| *n == "ENCODED_CYCLE" || names[..i].contains(n))
    {
        return Err("ambiguous encoded variable".into());
    }
    Ok(())
}

fn offset_predicate(expr: &Expr, frame: &str) -> Result<String, String> {
    let position = method(propagated(expr)?, "position", 1)?;
    let iter = method(&position.receiver, "iter", 0)?;
    if !path(&iter.receiver, &["ENCODED_CYCLE"]) {
        return Err("encoded position must iterate the pinned cycle".into());
    }
    let (pat, body) = closure(&position.args[0])?;
    let Pat::Reference(label) = pat else {
        return Err("expected borrowed encoded label".into());
    };
    if !label.attrs.is_empty() || label.mutability.is_some() {
        return Err("unsupported encoded label borrow".into());
    }
    let label = binding(&label.pat)?;
    distinct_bindings(&[frame, &label])?;
    let bindings = [
        (frame, Sort::Array(4), "frame"),
        (&label, Sort::Byte, "(rust_encoded_cycle ! search_index)"),
    ];
    let Term(Sort::Bool, predicate) = lower(body, &bindings)? else {
        return Err("encoded position predicate must be boolean".into());
    };
    Ok(predicate)
}
fn finite_range(expr: &Expr) -> Result<(u64, u64), String> {
    let expr = match expr {
        Expr::Paren(p) if p.attrs.is_empty() => p.expr.as_ref(),
        other => other,
    };
    let Expr::Range(r) = expr else {
        return Err("expected encoded index range".into());
    };
    if !r.attrs.is_empty() || !matches!(r.limits, syn::RangeLimits::HalfOpen(_)) {
        return Err("unsupported encoded range".into());
    }
    let start = literal(r.start.as_deref().ok_or("encoded range start missing")?)?;
    let end = literal(r.end.as_deref().ok_or("encoded range end missing")?)?;
    if start >= end || end > 4 {
        return Err("encoded closure range outside frame".into());
    }
    Ok((start, end))
}

fn guard(stmt: &Stmt, frame: &str, offset: &str) -> Result<(u64, u64, String), String> {
    let Stmt::Expr(Expr::If(branch), _) = stmt else {
        return Err("expected encoded rejection guard".into());
    };
    if !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || !matches!(branch.then_branch.stmts.as_slice(), [Stmt::Expr(Expr::Return(r), Some(_))]
          if r.attrs.is_empty() && r.expr.as_deref().is_some_and(|e| path(e, &["None"])))
    {
        return Err("encoded guard must reject".into());
    }
    let Expr::Unary(not) = branch.cond.as_ref() else {
        return Err("expected negated encoded guard".into());
    };
    if !not.attrs.is_empty() || !matches!(not.op, syn::UnOp::Not(_)) {
        return Err("unsupported encoded guard operator".into());
    }
    let all = method(&not.expr, "all", 1)?;
    let (start, end) = finite_range(&all.receiver)?;
    let (pat, body) = closure(&all.args[0])?;
    let index = binding(pat)?;
    distinct_bindings(&[frame, offset, &index])?;
    let bindings = [
        (frame, Sort::Array(4), "frame"),
        (offset, Sort::Index(11), "offset"),
        (&index, Sort::Index(end - 1), "guard_index"),
    ];
    let Term(Sort::Bool, predicate) = lower(body, &bindings)? else {
        return Err("encoded guard must return a boolean".into());
    };
    Ok((start, end, predicate))
}

fn chart_expr(expr: &Expr, offset: &str) -> Result<String, String> {
    let array = call(expr, &["std", "array", "from_fn"], 1)?;
    let (pat, body) = closure(&array.args[0])?;
    let index = binding(pat)?;
    distinct_bindings(&[offset, &index])?;
    let unwrap = method(body, "unwrap_or", 1)?;
    if !path(&unwrap.args[0], &["u8", "MAX"]) {
        return Err("unsupported overflow value for encoded chart".into());
    }
    let cast = call(&unwrap.receiver, &["u8", "try_from"], 1)?;
    let bindings = [
        (offset, Sort::Index(11), "offset"),
        (&index, Sort::Index(3), "chart_index"),
    ];
    let Term(Sort::Index(_), chart) = lower(&cast.args[0], &bindings)? else {
        return Err("encoded chart must convert an index".into());
    };
    Ok(chart)
}

fn output(stmt: &Stmt, offset: &str, chart: &str) -> Result<(), String> {
    let Stmt::Expr(expr, None) = stmt else {
        return Err("expected encoded return value".into());
    };
    let some = call(expr, &["Some"], 1)?;
    let Expr::Tuple(tuple) = &some.args[0] else {
        return Err("encoded output must be a pair".into());
    };
    if !tuple.attrs.is_empty() || tuple.elems.len() != 2 || !path(&tuple.elems[1], &[chart]) {
        return Err("unsupported encoded return tuple".into());
    }
    let ok = method(propagated(&tuple.elems[0])?, "ok", 0)?;
    let cast = call(&ok.receiver, &["u8", "try_from"], 1)?;
    if !path(&cast.args[0], &[offset]) {
        return Err("unsupported encoded return offset".into());
    }
    Ok(())
}
pub fn render_decoder(source: &str, parent: &str) -> Result<String, String> {
    let cycle = render_cycle(source, parent)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let reserved = ["Some", "None", "std", "u8"];
    if file.items.iter().any(|item| match item {
        Item::Fn(f) => reserved.iter().any(|n| f.sig.ident == *n),
        Item::Const(c) => reserved.iter().any(|n| c.ident == *n),
        Item::Mod(m) => {
            m.ident != "tests"
                || !matches!(m.attrs.as_slice(), [a] if a.path().is_ident("cfg")
                && a.parse_args::<syn::Ident>().is_ok_and(|arg| arg == "test"))
        }
        _ => true,
    }) {
        return Err("unsupported encoded module namespace".into());
    }
    let functions: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == "encoded_chart" => Some(f),
            _ => None,
        })
        .collect();
    let [function] = functions.as_slice() else {
        return Err("missing or ambiguous encoded decoder".into());
    };
    let sig = &function.sig;
    let Some(FnArg::Typed(input)) = sig.inputs.first() else {
        return Err("missing encoded decoder input".into());
    };
    let mut normalized = sig.clone();
    let normalized_input: FnArg = syn::parse_quote!(frame: [u8; 4]);
    let expected: syn::Signature =
        syn::parse_quote!(fn encoded_chart(frame: [u8; 4]) -> Option<(u8, [u8; 4])>);
    normalized.inputs = std::iter::once(normalized_input).collect();
    let expected_input: syn::Type = syn::parse_quote!([u8; 4]);
    if sig.inputs.len() != 1
        || !input.attrs.is_empty()
        || input.ty.to_token_stream().to_string() != expected_input.to_token_stream().to_string()
        || normalized.to_token_stream().to_string() != expected.to_token_stream().to_string()
        || !function.attrs.iter().all(|a| a.path().is_ident("doc"))
    {
        return Err("unsupported encoded decoder signature".into());
    }
    let frame = binding(&input.pat)?;
    let [offset, condition, chart, returned] = function.block.stmts.as_slice() else {
        return Err("unsupported encoded decoder control flow".into());
    };
    let (offset_id, position) = local(offset)?;
    let (chart_id, chart_value) = local(chart)?;
    distinct_bindings(&[&frame, &offset_id, &chart_id])?;
    let find = offset_predicate(position, &frame)?;
    let (start, end, predicate) = guard(condition, &frame, &offset_id)?;
    let mapped = chart_expr(chart_value, &offset_id)?;
    output(returned, &offset_id, &chart_id)?;
    Ok(format!(
        r#"{cycle}
definition rust_encoded_chart :: "8 word list \<Rightarrow> (8 word \<times> 8 word list) option" where
  "rust_encoded_chart frame = (if length frame \<noteq> 4 then None else
    (case List.find (\<lambda>search_index. {find}) [0..<length rust_encoded_cycle] of
      None \<Rightarrow> None
    | Some offset \<Rightarrow>
        if list_all (\<lambda>guard_index. {predicate}) [{start}..<{end}] then
          (if offset < 256 then Some (of_nat offset,
            map (\<lambda>chart_index. let n = {mapped} in if n < 256 then of_nat n else 255)
                [0..<4]) else None)
        else None))"
"#
    ))
}
pub fn render_glider_positions(source: &str, parent: &str) -> Result<String, String> {
    verify_module(parent, "through_glider")?;
    let file = syn::parse_file(source).map_err(|err| err.to_string())?;
    if !file.attrs.iter().all(|a| a.path().is_ident("doc")) {
        return Err("configured through-glider source".into());
    }
    let gather = |name: &str, length: usize, ty: syn::Type| -> Result<String, String> {
        let mut constants = file.items.iter().filter_map(|item| match item {
            Item::Const(c) if c.ident == name => Some(c),
            _ => None,
        });
        let declaration = constants
            .next()
            .ok_or("through-glider coordinates missing")?;
        if constants.next().is_some()
            || !declaration.attrs.iter().all(|a| a.path().is_ident("doc"))
            || declaration.ty.to_token_stream().to_string() != ty.to_token_stream().to_string()
        {
            return Err("configured or mistyped through-glider coordinates".into());
        }
        let Expr::Array(array) = declaration.expr.as_ref() else {
            return Err("through-glider coordinates must be a fixed literal array".into());
        };
        if !array.attrs.is_empty() || array.elems.len() != length {
            return Err("unexpected through-glider coordinate count".into());
        }
        let mut entries = Vec::with_capacity(length);
        for expr in &array.elems {
            let Expr::Tuple(pair) = expr else {
                return Err("through-glider coordinate must be a pair".into());
            };
            if !pair.attrs.is_empty() || pair.elems.len() != 2 {
                return Err("invalid through-glider coordinate pair".into());
            }
            let (x, y) = (literal(&pair.elems[0])?, literal(&pair.elems[1])?);
            if x >= 32 || y >= 32 {
                return Err("through-glider coordinates exceed the fixed parent".into());
            }
            entries.push(format!("({x},{y})"));
        }
        Ok(entries.join(", "))
    };
    let ports = gather("PORTS", 4, syn::parse_quote!([(usize, usize); 4]))?;
    let glider = gather("GLIDER", 5, syn::parse_quote!([(usize, usize); 5]))?;
    Ok(format!(
        r#"
definition rust_glider_ports :: "(int \<times> int) list" where
  "rust_glider_ports = [{ports}]"

definition rust_glider_seed :: "(int \<times> int) list" where
  "rust_glider_seed = [{glider}]"
"#
    ))
}

#[cfg(test)]
mod tests {
    use super::{render_decoder, render_glider_positions};

    const SOURCE: &str =
        include_str!("../../../src/hashlife/scheduler/packed_parent/port_transport.rs");
    const PARENT: &str = include_str!("../../../src/hashlife/scheduler/packed_parent.rs");

    #[test]
    fn glider_import_checks_actual_seed_and_port_literals() -> Result<(), String> {
        let source =
            include_str!("../../../src/hashlife/scheduler/packed_parent/through_glider.rs");
        let original = render_glider_positions(source, PARENT)?;
        let altered = source.replacen("(8, 8)", "(8, 9)", 1);
        assert_ne!(original, render_glider_positions(&altered, PARENT)?);
        let invalid = source.replacen("(8, 8)", "(8, 32)", 1);
        assert!(render_glider_positions(&invalid, PARENT).is_err());
        Ok(())
    }

    #[test]
    fn encoded_decoder_import_checks_structure_and_arithmetic() -> Result<(), String> {
        let original = render_decoder(SOURCE, PARENT)?;
        let rename = SOURCE
            .replace("let offset = ENCODED_CYCLE", "let sector = ENCODED_CYCLE")
            .replace("offset + i", "sector /* chart */ + i")
            .replace("try_from(offset)", "try_from(sector)");
        assert_eq!(original, render_decoder(&rename, PARENT)?);
        let wrong_chart = SOURCE.replacen("(offset + i) % 4", "(offset + i) % 3", 1);
        assert_ne!(original, render_decoder(&wrong_chart, PARENT)?);
        let wrong_label = SOURCE.replacen("label == frame[0]", "label == frame[1]", 1);
        assert_ne!(original, render_decoder(&wrong_label, PARENT)?);
        let invalid_index = SOURCE.replacen("label == frame[0]", "label == frame[4]", 1);
        assert!(render_decoder(&invalid_index, PARENT).is_err());
        let changed_module =
            PARENT.replace("mod port_transport;", "#[cfg(any())] mod port_transport;");
        assert!(render_decoder(SOURCE, &changed_module).is_err());
        let configured = SOURCE.replacen(
            "pub(super) fn encoded_chart",
            "#[cfg(any())] pub(super) fn encoded_chart",
            1,
        );
        assert!(render_decoder(&configured, PARENT).is_err());
        Ok(())
    }
}
