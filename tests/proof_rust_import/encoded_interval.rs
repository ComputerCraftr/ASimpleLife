//! Typed import of the bounded four-channel Rust interval update.
pub mod caller;

use quote::ToTokens;
use std::collections::BTreeMap;
use syn::{BinOp, Expr, FnArg, Item, Pat, Stmt};

#[derive(Clone)]
enum Term {
    State,
    Demand,
    Frame,
    Covector,
    Word8(String),
    Word16(String),
    Signed16(String),
    Integer(String),
    Index(String),
    Number(u64),
}

fn tokens<T: ToTokens>(item: &T) -> String {
    item.to_token_stream().to_string()
}

fn name(pat: &Pat) -> Result<(String, bool), String> {
    match pat {
        Pat::Ident(p) if p.attrs.is_empty() && p.by_ref.is_none() && p.subpat.is_none() => {
            Ok((p.ident.to_string(), p.mutability.is_some()))
        }
        _ => Err("unsupported interval binding".into()),
    }
}

fn local(stmt: &Stmt) -> Result<(String, bool, &Expr), String> {
    let Stmt::Local(local) = stmt else {
        return Err("interval local required".into());
    };
    if !local.attrs.is_empty() {
        return Err("configured interval local".into());
    }
    let (binding, mutable) = name(&local.pat)?;
    let init = local.init.as_ref().ok_or("missing interval initializer")?;
    if init.diverge.is_some() {
        return Err("unsupported interval else".into());
    }
    Ok((binding, mutable, &init.expr))
}

fn expression(expr: &Expr, env: &BTreeMap<String, Term>) -> Result<Term, String> {
    super::lower_expression(
        expr,
        |node| match node {
            Expr::Paren(p) if p.attrs.is_empty() => Ok(vec![&p.expr]),
            Expr::Field(f) if f.attrs.is_empty() => Ok(vec![&f.base]),
            Expr::Index(i) if i.attrs.is_empty() => Ok(vec![&i.expr, &i.index]),
            Expr::Binary(b) if b.attrs.is_empty() => Ok(vec![&b.left, &b.right]),
            Expr::Call(c)
                if c.attrs.is_empty()
                    && c.args.len() == 1
                    && matches!(c.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && tokens(&p.path) == "i32 :: from") =>
            {
                Ok(vec![c.args.first().ok_or("missing conversion")?])
            }
            Expr::Path(p)
                if p.attrs.is_empty() && p.qself.is_none() && p.path.get_ident().is_some() =>
            {
                Ok(vec![])
            }
            Expr::Lit(l) if l.attrs.is_empty() => Ok(vec![]),
            _ => Err("unsupported interval expression".into()),
        },
        |node, args: Vec<Term>| match node {
            Expr::Paren(_) => Ok(args[0].clone()),
            Expr::Path(p) => env
                .get(&p.path.get_ident().ok_or("bad interval path")?.to_string())
                .cloned()
                .ok_or_else(|| "unbound interval name".into()),
            Expr::Lit(l) => match &l.lit {
                syn::Lit::Int(n) if n.suffix().is_empty() => Ok(Term::Number(
                    n.base10_parse().map_err(|e: syn::Error| e.to_string())?,
                )),
                _ => Err("unsupported interval literal".into()),
            },
            Expr::Field(f) => match (&args[0], &f.member) {
                (Term::State, syn::Member::Named(field)) if field == "channels" => {
                    Ok(Term::Word8("input_channels".into()))
                }
                (Term::State, syn::Member::Named(field)) if field == "prior" => {
                    Ok(Term::Word16("input_prior".into()))
                }
                (Term::Demand, syn::Member::Named(field)) if field == "covector" => {
                    Ok(Term::Covector)
                }
                (Term::Demand, syn::Member::Named(field)) if field == "modulus" => {
                    Ok(Term::Word16("modulus".into()))
                }
                _ => Err("unsupported interval field".into()),
            },
            Expr::Index(_) => match (&args[0], &args[1]) {
                (Term::Covector, Term::Index(i)) => Ok(Term::Signed16(format!("(covector ! {i})"))),
                _ => Err("unsupported interval index".into()),
            },
            Expr::Call(_) => match &args[0] {
                Term::Word8(w) | Term::Word16(w) => Ok(Term::Integer(format!("(int (unat {w}))"))),
                Term::Signed16(w) => Ok(Term::Integer(format!("(sint {w})"))),
                _ => Err("unsupported signed conversion".into()),
            },
            Expr::Binary(b) => match (&b.op, &args[0], &args[1]) {
                (BinOp::Shr(_), Term::Word8(a), Term::Word8(b)) => {
                    Ok(Term::Word8(format!("(drop_bit (unat {b}) {a})")))
                }
                (BinOp::Shl(_), Term::Word8(a), Term::Index(b)) => {
                    Ok(Term::Word8(format!("(push_bit {b} {a})")))
                }
                (BinOp::BitAnd(_), Term::Word8(a), Term::Number(b)) if *b <= 255 => {
                    Ok(Term::Word8(format!("({a} AND ({b} :: 8 word))")))
                }
                (BinOp::Add(_), Term::Integer(a), Term::Integer(b)) => {
                    Ok(Term::Integer(format!("({a} + {b})")))
                }
                (BinOp::Mul(_), Term::Integer(a), Term::Integer(b)) => {
                    Ok(Term::Integer(format!("({a} * {b})")))
                }
                _ => Err("unsupported interval binary operation".into()),
            },
            _ => Err("unsupported interval value".into()),
        },
    )
}

fn insert(env: &mut BTreeMap<String, Term>, name: String, term: Term) -> Result<(), String> {
    const RESERVED: &[&str] = &["i32", "u8", "u16", "usize", "Some", "None", "frame", "sint"];
    if RESERVED.contains(&name.as_str()) && name != "frame" || env.insert(name, term).is_some() {
        return Err("shadowed interval binding".into());
    }
    Ok(())
}

fn word8(value: Term) -> Result<String, String> {
    match value {
        Term::Word8(value) => Ok(value),
        _ => Err("interval word type required".into()),
    }
}
fn integer(value: Term) -> Result<String, String> {
    match value {
        Term::Integer(value) => Ok(value),
        _ => Err("interval integer type required".into()),
    }
}

fn verify_struct(file: &syn::File, name: &str, expected: &[(&str, &str)]) -> Result<(), String> {
    let definitions: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Struct(item) if item.ident == name => Some(item),
            _ => None,
        })
        .collect();
    let [definition] = definitions.as_slice() else {
        return Err(format!("ambiguous interval {name}"));
    };
    if definition
        .attrs
        .iter()
        .any(|a| !a.path().is_ident("derive") && !a.path().is_ident("doc"))
        || !definition.generics.params.is_empty()
        || definition.generics.where_clause.is_some()
    {
        return Err("configured interval structure".into());
    }
    let syn::Fields::Named(fields) = &definition.fields else {
        return Err("named interval fields required".into());
    };
    if fields.named.len() != expected.len() {
        return Err("unexpected interval fields".into());
    }
    for (field, (field_name, field_type)) in fields.named.iter().zip(expected) {
        if !field.attrs.is_empty()
            || !field.ident.as_ref().is_some_and(|id| id == field_name)
            || tokens(&field.ty) != *field_type
        {
            return Err("unsupported interval field type".into());
        }
    }
    Ok(())
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.items.iter().any(|item| matches!(item, Item::Use(_))) {
        return Err("interval imports may shadow primitive bindings".into());
    }
    if file.items.iter().any(|item| match item {
        Item::Mod(item) => ["i32", "u16", "u8"].contains(&item.ident.to_string().as_str()),
        Item::Struct(item) => ["i32", "u16", "u8"].contains(&item.ident.to_string().as_str()),
        Item::Type(item) => ["i32", "u16", "u8"].contains(&item.ident.to_string().as_str()),
        _ => false,
    }) {
        return Err("interval primitive type shadowed".into());
    }
    verify_struct(
        &file,
        "Continuation",
        &[("channels", "u8"), ("prior", "u16")],
    )?;
    verify_struct(
        &file,
        "Demand",
        &[
            ("frames", "[[u8 ; 4] ; 2]"),
            ("covector", "[i16 ; 4]"),
            ("modulus", "u16"),
            ("prior", "u16"),
            ("physical_seam", "[u8 ; 4]"),
        ],
    )?;
    let functions: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == "apply_interval" => Some(f),
            _ => None,
        })
        .collect();
    let [function] = functions.as_slice() else {
        return Err("ambiguous interval donor".into());
    };
    if function.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || function.sig.constness.is_some()
        || function.sig.asyncness.is_some()
        || !matches!(function.sig.safety, syn::Safety::Default)
        || function.sig.abi.is_some()
        || function.sig.variadic.is_some()
        || !function.sig.generics.params.is_empty()
        || function.sig.generics.where_clause.is_some()
        || tokens(&function.sig.output) != "-> Continuation"
    {
        return Err("unsupported interval signature".into());
    }
    let expected_types = ["Continuation", "[u8 ; 4]", "Demand"];
    let mut env = BTreeMap::new();
    for (arg, (ty, term)) in function
        .sig
        .inputs
        .iter()
        .zip(
            expected_types
                .into_iter()
                .zip([Term::State, Term::Frame, Term::Demand]),
        )
    {
        let FnArg::Typed(arg) = arg else {
            return Err("unsupported interval argument".into());
        };
        if !arg.attrs.is_empty() || tokens(&arg.ty) != ty {
            return Err("invalid interval argument type".into());
        }
        let (binding, mutable) = name(&arg.pat)?;
        if mutable {
            return Err("mutable interval argument".into());
        }
        insert(&mut env, binding, term)?;
    }
    if function.sig.inputs.len() != 3 {
        return Err("wrong interval argument count".into());
    }
    let [
        channels,
        observation,
        Stmt::Expr(Expr::ForLoop(loop_), _),
        prior,
        Stmt::Expr(Expr::Struct(result), None),
    ] = function.block.stmts.as_slice()
    else {
        return Err("unsupported interval statements".into());
    };
    let (channels_name, channels_mut, channels_init) = local(channels)?;
    let (observation_name, observation_mut, observation_init) = local(observation)?;
    if !channels_mut
        || !observation_mut
        || tokens(channels_init) != "0_u8"
        || tokens(observation_init) != "0_i32"
    {
        return Err("unsupported interval accumulators".into());
    }
    insert(
        &mut env,
        channels_name.clone(),
        Term::Word8("channels".into()),
    )?;
    insert(
        &mut env,
        observation_name.clone(),
        Term::Integer("observation".into()),
    )?;
    let Pat::Tuple(tuple) = loop_.pat.as_ref() else {
        return Err("interval enumeration required".into());
    };
    let patterns = tuple.elems.iter().collect::<Vec<_>>();
    let [index, Pat::Reference(reference)] = patterns.as_slice() else {
        return Err("interval enumeration pattern required".into());
    };
    let (index_name, index_mut) = name(index)?;
    let (source_name, source_mut) = name(&reference.pat)?;
    if !tuple.attrs.is_empty()
        || !reference.attrs.is_empty()
        || index_mut
        || source_mut
        || reference.mutability.is_some()
        || !loop_.attrs.is_empty()
        || loop_.label.is_some()
    {
        return Err("unsupported interval enumeration".into());
    }
    let Expr::MethodCall(enumerate) = loop_.expr.as_ref() else {
        return Err("enumerate required".into());
    };
    let Expr::MethodCall(iter) = enumerate.receiver.as_ref() else {
        return Err("frame iteration required".into());
    };
    if !enumerate.attrs.is_empty()
        || !iter.attrs.is_empty()
        || enumerate.method != "enumerate"
        || !enumerate.args.is_empty()
        || enumerate.turbofish.is_some()
        || iter.method != "iter"
        || !iter.args.is_empty()
        || iter.turbofish.is_some()
        || !matches!(expression(&iter.receiver, &env), Ok(Term::Frame))
    {
        return Err("unsupported interval iteration".into());
    }
    insert(&mut env, index_name.clone(), Term::Index("i".into()))?;
    insert(&mut env, source_name, Term::Word8("(frame ! i)".into()))?;
    let [
        value_stmt,
        Stmt::Expr(Expr::Binary(channel_update), Some(_)),
        Stmt::Expr(Expr::Binary(observation_update), Some(_)),
    ] = loop_.body.stmts.as_slice()
    else {
        return Err("unsupported interval loop statements".into());
    };
    let (value_name, value_mut, value_expr) = local(value_stmt)?;
    if value_mut {
        return Err("mutable interval value".into());
    }
    let value = word8(expression(value_expr, &env)?)?;
    if value != "((drop_bit (unat (frame ! i)) input_channels) AND (1 :: 8 word))" {
        return Err("interval value must be one source bit".into());
    }
    insert(&mut env, value_name, Term::Word8("value".into()))?;
    if !channel_update.attrs.is_empty()
        || !observation_update.attrs.is_empty()
        || !matches!(channel_update.op, BinOp::BitOrAssign(_))
        || !matches!(channel_update.left.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(&channels_name))
        || !matches!(observation_update.op, BinOp::AddAssign(_))
        || !matches!(observation_update.left.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(&observation_name))
    {
        return Err("unsupported interval mutation".into());
    }
    let channel_add = word8(expression(&channel_update.right, &env)?)?;
    let observation_add = integer(expression(&observation_update.right, &env)?)?;
    if channel_add != "(push_bit i value)"
        || observation_add != "((int (unat value)) * (sint (covector ! i)))"
    {
        return Err("unsupported interval contribution".into());
    }
    let (prior_name, prior_mut, prior_expr) = local(prior)?;
    if prior_mut {
        return Err("mutable prior".into());
    }
    let Expr::MethodCall(rem) = prior_expr else {
        return Err("remainder required".into());
    };
    if !rem.attrs.is_empty()
        || rem.method != "rem_euclid"
        || rem.args.len() != 1
        || rem.turbofish.is_some()
    {
        return Err("unsupported remainder".into());
    }
    let numerator = integer(expression(&rem.receiver, &env)?)?;
    let modulus = integer(expression(
        rem.args.first().ok_or("missing modulus")?,
        &env,
    )?)?;
    if numerator != "((int (unat input_prior)) + observation)" || modulus != "(int (unat modulus))"
    {
        return Err("unsupported interval remainder operands".into());
    }
    insert(
        &mut env,
        prior_name.clone(),
        Term::Integer("remainder".into()),
    )?;
    if !result.attrs.is_empty()
        || result.qself.is_some()
        || !result.path.is_ident("Continuation")
        || result.rest.is_some()
        || result.fields.len() != 2
    {
        return Err("unsupported interval return".into());
    }
    let mut got_channels = false;
    let mut got_prior = false;
    for field in &result.fields {
        if !field.attrs.is_empty() {
            return Err("configured interval return field".into());
        }
        match &field.member {
            syn::Member::Named(id) if id == "channels" => {
                got_channels =
                    matches!(expression(&field.expr, &env), Ok(Term::Word8(c)) if c == "channels");
            }
            syn::Member::Named(id) if id == "prior" => {
                let Expr::MethodCall(m) = &field.expr else {
                    return Err("prior conversion required".into());
                };
                let Expr::Call(c) = m.receiver.as_ref() else {
                    return Err("prior try_from required".into());
                };
                got_prior = m.attrs.is_empty()
                    && c.attrs.is_empty()
                    && m.method == "unwrap_or"
                    && m.args.len() == 1
                    && m.turbofish.is_none()
                    && tokens(m.args.first().ok_or("missing default")?) == "0"
                    && matches!(c.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && tokens(&p.path) == "u16 :: try_from")
                    && c.args.len() == 1
                    && matches!(c.args.first(), Some(Expr::Path(p)) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(&prior_name));
            }
            _ => return Err("unsupported return field".into()),
        }
    }
    if !got_channels || !got_prior {
        return Err("missing interval return fields".into());
    }
    Ok(format!(
        r#"
definition rust_interval_step :: "8 word \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> nat \<Rightarrow> (8 word \<times> int) \<Rightarrow> (8 word \<times> int)" where
  "rust_interval_step input_channels frame covector i accum =
    (case accum of (channels,observation) \<Rightarrow>
      (let value = {value} in (channels OR {channel_add}, observation + {observation_add})))"

definition rust_apply_interval :: "8 word \<Rightarrow> 16 word \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> (8 word \<times> 16 word) option" where
  "rust_apply_interval input_channels input_prior frame covector modulus =
    (if length frame \<noteq> 4 \<or> length covector \<noteq> 4 \<or> unat modulus = 0 \<or>
       (\<exists>i<4. unat (frame ! i) \<ge> 8) then None
     else let (channels,observation) = foldl (\<lambda>accum i. rust_interval_step input_channels frame covector i accum) ((0 :: 8 word), (0 :: int)) [0..<4];
              remainder = {numerator} mod {modulus}
          in Some (channels, (if 0 \<le> remainder \<and> remainder < 65536 then of_int remainder else 0)))"
"#
    ))
}

fn scalar_zero(expr: &Expr) -> bool {
    matches!(expr, Expr::Lit(lit) if lit.attrs.is_empty()
        && matches!(&lit.lit, syn::Lit::Int(value) if value.suffix().is_empty()
            && value.base10_parse::<u8>().ok() == Some(0)))
}

fn is_path(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(path) if path.attrs.is_empty() && path.qself.is_none()
        && path.path.is_ident(name))
}

fn prior_is_zero(expr: &Expr, binding: &str) -> bool {
    matches!(expr, Expr::Binary(binary) if binary.attrs.is_empty()
        && matches!(binary.op, BinOp::Eq(_)) && scalar_zero(&binary.right)
        && matches!(binary.left.as_ref(), Expr::Field(field) if field.attrs.is_empty()
            && matches!(&field.member, syn::Member::Named(id) if id == "prior")
            && is_path(&field.base, binding)))
}

fn bit_mask_update(statement: &Stmt, masks: &str, slot: u8, mask: &str) -> bool {
    let Stmt::Expr(Expr::Binary(assign), Some(_)) = statement else {
        return false;
    };
    let Expr::Index(index) = assign.left.as_ref() else {
        return false;
    };
    let Expr::Binary(shift) = assign.right.as_ref() else {
        return false;
    };
    assign.attrs.is_empty()
        && matches!(assign.op, BinOp::BitOrAssign(_))
        && index.attrs.is_empty()
        && is_path(&index.expr, masks)
        && matches!(index.index.as_ref(), Expr::Lit(lit) if lit.attrs.is_empty()
            && matches!(&lit.lit, syn::Lit::Int(value) if value.suffix().is_empty()
                && value.base10_parse::<u8>().ok() == Some(slot)))
        && shift.attrs.is_empty()
        && matches!(shift.op, BinOp::Shl(_))
        && matches!(shift.left.as_ref(), Expr::Lit(lit) if lit.attrs.is_empty()
            && matches!(&lit.lit, syn::Lit::Int(value) if value.suffix() == "u16"
                && value.base10_parse::<u16>().ok() == Some(1)))
        && is_path(&shift.right, mask)
}

/// Lower the actual first-hit no-hit branch. The caller's source guard,
/// chart decoding, enclosing loop, and final observation are separate imports.
pub fn translate_nohit(source: &str) -> Result<String, String> {
    translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let functions: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(function) if function.sig.ident == "first_hit" => Some(function),
            _ => None,
        })
        .collect();
    let [function] = functions.as_slice() else {
        return Err("ambiguous first-hit donor".into());
    };
    if function.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || function.sig.constness.is_some()
        || function.sig.asyncness.is_some()
        || !matches!(function.sig.safety, syn::Safety::Default)
        || function.sig.abi.is_some()
        || function.sig.variadic.is_some()
        || !function.sig.generics.params.is_empty()
        || function.sig.generics.where_clause.is_some()
        || function.sig.inputs.len() != 2
        || tokens(&function.sig.output) != "-> Option < FirstHit >"
    {
        return Err("unsupported first-hit signature".into());
    }
    let mut arguments = Vec::new();
    for (argument, expected_type) in function.sig.inputs.iter().zip(["[u64 ; 16]", "Demand"]) {
        let FnArg::Typed(argument) = argument else {
            return Err("unsupported first-hit argument".into());
        };
        if !argument.attrs.is_empty() || tokens(&argument.ty) != expected_type {
            return Err("unsupported first-hit argument type".into());
        }
        let (binding, mutable) = name(&argument.pat)?;
        if mutable || arguments.contains(&binding) {
            return Err("ambiguous first-hit argument".into());
        }
        arguments.push(binding);
    }
    let [
        _,
        frames_stmt,
        masks_stmt,
        _,
        Stmt::Expr(Expr::ForLoop(iteration), _),
        _,
        _,
    ] = function.block.stmts.as_slice()
    else {
        return Err("unsupported first-hit statements".into());
    };
    let (frames, mutable, frames_expr) = local(frames_stmt)?;
    let Expr::Array(frame_values) = frames_expr else {
        return Err("first-hit chart array required".into());
    };
    if mutable || !frame_values.attrs.is_empty() || frame_values.elems.len() != 2 {
        return Err("unsupported first-hit chart array".into());
    }
    for (position, value) in frame_values.elems.iter().enumerate() {
        let Expr::Try(checked) = value else {
            return Err("checked chart required".into());
        };
        if !checked.attrs.is_empty()
            || !matches!(checked.expr.as_ref(), Expr::Call(call)
            if call.attrs.is_empty() && is_path(&call.func, "chart_frame") && call.args.len() == 1
            && matches!(&call.args[0], Expr::Index(index) if index.attrs.is_empty()
                && matches!(index.expr.as_ref(), Expr::Field(field) if field.attrs.is_empty()
                    && matches!(&field.member, syn::Member::Named(id) if id == "frames")
                    && is_path(&field.base, &arguments[1]))
                && matches!(index.index.as_ref(), Expr::Lit(lit) if lit.attrs.is_empty()
                    && matches!(&lit.lit, syn::Lit::Int(n) if n.suffix().is_empty()
                        && n.base10_parse::<usize>().ok() == Some(position)))))
        {
            return Err("unsupported checked chart".into());
        }
    }
    let (masks, mutable, initial_masks) = local(masks_stmt)?;
    if !mutable || tokens(initial_masks) != "[0_u16 ; 2]" {
        return Err("unsupported first-hit masks".into());
    }
    let (mask, mutable) = name(&iteration.pat)?;
    if mutable
        || !iteration.attrs.is_empty()
        || iteration.label.is_some()
        || tokens(&iteration.expr) != "0_u8 .. 16"
    {
        return Err("unsupported first-hit iteration".into());
    }
    let [initial_stmt, first_stmt, second_stmt, _] = iteration.body.stmts.as_slice() else {
        return Err("unsupported first-hit loop".into());
    };
    let (initial, initial_mutable, initial_expr) = local(initial_stmt)?;
    let Expr::Struct(initial_value) = initial_expr else {
        return Err("initial continuation required".into());
    };
    if initial_mutable
        || !initial_value.attrs.is_empty()
        || initial_value.rest.is_some()
        || !initial_value.path.is_ident("Continuation")
        || initial_value.fields.len() != 2
        || !initial_value.fields.iter().any(|f| {
            f.attrs.is_empty()
                && matches!(&f.member, syn::Member::Named(id) if id == "channels")
                && is_path(&f.expr, &mask)
        })
        || !initial_value.fields.iter().any(|f| {
            f.attrs.is_empty()
                && matches!(&f.member, syn::Member::Named(id) if id == "prior")
                && matches!(&f.expr, Expr::Field(field) if field.attrs.is_empty()
                && matches!(&field.member, syn::Member::Named(id) if id == "prior")
                && is_path(&field.base, &arguments[1]))
        })
    {
        return Err("unsupported initial continuation".into());
    }
    let (first, mutable, first_expr) = local(first_stmt)?;
    if mutable
        || !matches!(first_expr, Expr::Call(call) if call.attrs.is_empty()
        && matches!(call.func.as_ref(), Expr::Path(path) if path.attrs.is_empty()
            && path.qself.is_none() && path.path.is_ident("apply_interval"))
        && call.args.len() == 3
        && call.args.first().is_some_and(|arg| is_path(arg, &initial))
        && call.args.last().is_some_and(|arg| is_path(arg, &arguments[1]))
        && matches!(&call.args[1], Expr::Index(index) if index.attrs.is_empty()
            && is_path(&index.expr, &frames)
            && matches!(index.index.as_ref(), Expr::Lit(lit) if lit.attrs.is_empty()
                && matches!(&lit.lit, syn::Lit::Int(n) if n.suffix().is_empty()
                    && n.base10_parse::<u8>().ok() == Some(0)))))
    {
        return Err("unsupported first interval binding".into());
    }
    let (_, mutable, second_expr) = local(second_stmt)?;
    let Expr::If(branch) = second_expr else {
        return Err("first-hit continuation branch required".into());
    };
    if mutable || !branch.attrs.is_empty() || !prior_is_zero(&branch.cond, &first) {
        return Err("unsupported no-hit condition".into());
    }
    let Some((_, else_branch)) = &branch.else_branch else {
        return Err("no-hit else required".into());
    };
    if !matches!(else_branch.as_ref(), Expr::Block(block) if block.attrs.is_empty()
        && matches!(block.block.stmts.as_slice(), [Stmt::Expr(value, None)] if is_path(value, "None")))
    {
        return Err("unsupported no-hit else".into());
    }
    let [
        first_mask,
        next_stmt,
        Stmt::Expr(Expr::If(inner), _),
        Stmt::Expr(Expr::Call(some), None),
    ] = branch.then_branch.stmts.as_slice()
    else {
        return Err("unsupported no-hit branch".into());
    };
    if !bit_mask_update(first_mask, &masks, 0, &mask) {
        return Err("unsupported first no-hit mask".into());
    }
    let (next, mutable, next_expr) = local(next_stmt)?;
    let Expr::Call(next_call) = next_expr else {
        return Err("next interval call required".into());
    };
    if mutable
        || !next_call.attrs.is_empty()
        || !is_path(&next_call.func, "apply_interval")
        || next_call.args.len() != 3
        || !next_call
            .args
            .first()
            .is_some_and(|arg| is_path(arg, &first))
        || !next_call
            .args
            .last()
            .is_some_and(|arg| is_path(arg, &arguments[1]))
    {
        return Err("unsupported next interval call".into());
    }
    let Expr::Index(next_frame) = &next_call.args[1] else {
        return Err("next chart index required".into());
    };
    if !next_frame.attrs.is_empty()
        || !is_path(&next_frame.expr, &frames)
        || !matches!(next_frame.index.as_ref(), Expr::Lit(lit) if lit.attrs.is_empty()
            && matches!(&lit.lit, syn::Lit::Int(n) if n.suffix().is_empty()
                && n.base10_parse::<u8>().ok() == Some(1)))
    {
        return Err("unsupported next chart".into());
    }
    if !inner.attrs.is_empty()
        || inner.else_branch.is_some()
        || !prior_is_zero(&inner.cond, &next)
        || !matches!(inner.then_branch.stmts.as_slice(), [stmt] if bit_mask_update(stmt, &masks, 1, &mask))
    {
        return Err("unsupported second no-hit condition".into());
    }
    if !some.attrs.is_empty()
        || !is_path(&some.func, "Some")
        || some.args.len() != 1
        || !matches!(some.args.first(), Some(Expr::Field(field)) if field.attrs.is_empty()
            && matches!(&field.member, syn::Member::Named(id) if id == "prior")
            && is_path(&field.base, &next))
    {
        return Err("unsupported no-hit result".into());
    }
    let mut bindings = arguments;
    bindings.extend([frames, masks, mask, initial, first, next]);
    bindings.sort();
    if bindings.windows(2).any(|pair| pair[0] == pair[1])
        || bindings.iter().any(|name| {
            ["apply_interval", "Some", "None", "u8", "u16", "i32"].contains(&name.as_str())
        })
    {
        return Err("shadowed first-hit binding".into());
    }
    Ok(r#"
definition rust_first_interval :: "8 word \<Rightarrow> 16 word \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> (8 word \<times> 16 word) option" where
  "rust_first_interval inlet initial_prior first_frame covector modulus =
    rust_apply_interval inlet initial_prior first_frame covector modulus"

definition rust_nohit_branch :: "8 word \<Rightarrow> 16 word \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> 8 word \<Rightarrow> (16 word \<times> 16 word \<times> 16 word option) option" where
  "rust_nohit_branch first_channels first_prior next_frame covector modulus mask_a mask_b inlet =
    (if unat inlet \<ge> 16 then None else
      if first_prior = 0 then
        (case rust_apply_interval first_channels first_prior next_frame covector modulus of
           None \<Rightarrow> None
         | Some (next_channels,next_prior) \<Rightarrow>
             Some (mask_a OR push_bit (unat inlet) (1 :: 16 word),
               (if next_prior = 0 then mask_b OR push_bit (unat inlet) (1 :: 16 word) else mask_b),
               Some next_prior))
      else Some (mask_a, mask_b, None))"
"#.into())
}

/// Import the rejecting physical-seam clause of the caller's admission guard.
/// The remainder of the guard and source authentication are not modeled here.
pub fn translate_seam(source: &str) -> Result<String, String> {
    translate(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let funcs: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == "authenticate_demand" => Some(f),
            _ => None,
        })
        .collect();
    let [function] = funcs.as_slice() else {
        return Err("ambiguous seam guard".into());
    };
    if function.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || function.sig.constness.is_some()
        || function.sig.asyncness.is_some()
        || !matches!(function.sig.safety, syn::Safety::Default)
        || function.sig.abi.is_some()
        || !function.sig.generics.params.is_empty()
        || function.sig.generics.where_clause.is_some()
        || function.sig.inputs.len() != 2
        || function.block.stmts.len() != 4
    {
        return Err("unsupported seam guard".into());
    }
    let FnArg::Typed(words_argument) = &function.sig.inputs[0] else {
        return Err("source words required".into());
    };
    let (words, words_mutable) = name(&words_argument.pat)?;
    if words_mutable || tokens(&words_argument.ty) != "[u64 ; 16]" {
        return Err("unsupported source words".into());
    }
    let FnArg::Typed(argument) = &function.sig.inputs[1] else {
        return Err("seam demand required".into());
    };
    let (demand, mutable) = name(&argument.pat)?;
    if mutable || tokens(&argument.ty) != "Demand" {
        return Err("unsupported seam demand".into());
    }
    let (encoded, encoded_mutable, encoded_expr) = local(&function.block.stmts[0])?;
    if encoded_mutable
        || !matches!(encoded_expr, Expr::MethodCall(map) if map.attrs.is_empty()
        && map.method == "map" && map.turbofish.is_none() && map.args.len() == 1
        && matches!(map.receiver.as_ref(), Expr::Field(f) if f.attrs.is_empty()
            && matches!(&f.member, syn::Member::Named(id) if id == "frames") && is_path(&f.base, &demand))
        && matches!(&map.args[0], Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none()
            && p.path.leading_colon.is_none() && p.path.segments.len() == 3
            && p.path.segments[0].ident == "super" && p.path.segments[1].ident == "port_transport"
            && p.path.segments[2].ident == "encoded_chart"))
    {
        return Err("encoded chart lookup required".into());
    }
    let is_encoded_option = |expr: &Expr, expected: usize| {
        matches!(expr, Expr::MethodCall(m) if m.attrs.is_empty() && m.method == "is_some"
            && m.turbofish.is_none() && m.args.is_empty()
            && matches!(m.receiver.as_ref(), Expr::Index(i) if i.attrs.is_empty()
                && is_path(&i.expr, &encoded)
                && matches!(i.index.as_ref(), Expr::Lit(l) if l.attrs.is_empty()
                    && matches!(&l.lit, syn::Lit::Int(n) if n.suffix().is_empty()
                        && n.base10_parse::<usize>().ok() == Some(expected)))))
    };
    if !matches!(&function.block.stmts[1], Stmt::Expr(Expr::If(early), _)
        if early.attrs.is_empty() && early.else_branch.is_none()
        && matches!(early.cond.as_ref(), Expr::Binary(b) if b.attrs.is_empty()
            && matches!(b.op, BinOp::Ne(_)) && is_encoded_option(&b.left, 0)
            && is_encoded_option(&b.right, 1))
        && matches!(early.then_branch.stmts.as_slice(), [Stmt::Expr(Expr::Return(ret), _)]
            if ret.attrs.is_empty() && ret.expr.as_ref().is_some_and(|v| is_path(v, "None"))))
    {
        return Err("mixed encoded chart refusal required".into());
    }
    if !matches!(&function.block.stmts[3], Stmt::Expr(Expr::Call(call), None)
        if call.attrs.is_empty() && is_path(&call.func, "authenticate") && call.args.len() == 1
            && is_path(&call.args[0], &words))
    {
        return Err("packed source authentication required".into());
    }
    let Stmt::Expr(Expr::If(branch), _) = &function.block.stmts[2] else {
        return Err("seam branch required".into());
    };
    if !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || !matches!(branch.then_branch.stmts.as_slice(), [Stmt::Expr(Expr::Return(ret), _)]
            if ret.attrs.is_empty() && ret.expr.as_ref().is_some_and(|v| is_path(v, "None")))
    {
        return Err("unsupported seam refusal".into());
    }
    // Bind the complete refusing condition, not just its first seam clause:
    // otherwise a later operand could return a forged Some before source authentication.
    let expected_guard: Expr = syn::parse_str(&format!(
        "{demand}.physical_seam != [0, 1, 2, 3] || {demand}.modulus < 2 || \
         {demand}.modulus > 256 || !{demand}.modulus.is_power_of_two() || \
         {demand}.prior == 0 || {demand}.prior >= {demand}.modulus || \
         {demand}.frames.into_iter().any(|frame| chart_frame(frame).is_none()) || \
         {demand}.covector.iter().map(|&v| i32::from(v)).sum::<i32>()\
         .rem_euclid(i32::from({demand}.modulus)) != 0"
    ))
    .map_err(|e| format!("invalid expected guard: {e}"))?;
    if branch.cond.as_ref() != &expected_guard {
        return Err("unsupported demand guard".into());
    }
    let mut clause = branch.cond.as_ref();
    while let Expr::Binary(binary) = clause {
        if binary.attrs.is_empty() && matches!(binary.op, BinOp::Or(_)) {
            clause = &binary.left;
        } else {
            break;
        }
    }
    let Expr::Binary(compare) = clause else {
        return Err("seam comparison required".into());
    };
    if !compare.attrs.is_empty()
        || !matches!(compare.op, BinOp::Ne(_))
        || !matches!(compare.left.as_ref(), Expr::Field(field) if field.attrs.is_empty()
            && matches!(&field.member, syn::Member::Named(id) if id == "physical_seam")
            && is_path(&field.base, &demand))
    {
        return Err("unsupported physical seam comparison".into());
    }
    let Expr::Array(expected) = compare.right.as_ref() else {
        return Err("seam array required".into());
    };
    if !expected.attrs.is_empty() || expected.elems.len() != 4 || !expected.elems.iter().enumerate().all(|(i, e)| {
        matches!(e, Expr::Lit(lit) if lit.attrs.is_empty() && matches!(&lit.lit, syn::Lit::Int(n)
            if n.suffix().is_empty() && n.base10_parse::<usize>().ok() == Some(i)))
    }) { return Err("unsupported physical seam".into()); }
    Ok(r#"
definition rust_encoded_seam_refuses :: "8 word list \<Rightarrow> bool" where
  "rust_encoded_seam_refuses seam = (seam \<noteq> [0, 1, 2, 3])"
"#
    .into())
}

/// Import only the final two-value first-hit selection in the actual caller.
pub fn translate_first_hit(source: &str) -> Result<String, String> {
    translate_nohit(source)?;
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let functions: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == "first_hit" => Some(f),
            _ => None,
        })
        .collect();
    let [function] = functions.as_slice() else {
        return Err("ambiguous first-hit caller".into());
    };
    let [
        _,
        _,
        _,
        source_values_stmt,
        _,
        values_stmt,
        Stmt::Expr(Expr::Call(result), None),
    ] = function.block.stmts.as_slice()
    else {
        return Err("unsupported first-hit caller result".into());
    };
    let (source_values, mutable, initial) = local(source_values_stmt)?;
    if !mutable || !is_path(initial, "None") {
        return Err("unsupported initial source values".into());
    }
    let (values, mutable, value_expr) = local(values_stmt)?;
    if mutable
        || !matches!(value_expr, Expr::Try(t) if t.attrs.is_empty() && is_path(&t.expr, &source_values))
    {
        return Err("unsupported selected source values".into());
    }
    if !result.attrs.is_empty() || !is_path(&result.func, "Some") || result.args.len() != 1 {
        return Err("unsupported first-hit result".into());
    }
    let Expr::Struct(record) = &result.args[0] else {
        return Err("first-hit record required".into());
    };
    if !record.attrs.is_empty() || !record.path.is_ident("FirstHit") || record.rest.is_some() {
        return Err("unsupported first-hit record".into());
    }
    let fields: Vec<_> = record
        .fields
        .iter()
        .filter(|f| matches!(&f.member, syn::Member::Named(id) if id == "first_hit"))
        .collect();
    let [field] = fields.as_slice() else {
        return Err("ambiguous first-hit field".into());
    };
    let Expr::MethodCall(and_then) = &field.expr else {
        return Err("first-hit conversion required".into());
    };
    if !field.attrs.is_empty()
        || !and_then.attrs.is_empty()
        || and_then.method != "and_then"
        || and_then.turbofish.is_some()
        || and_then.args.len() != 1
    {
        return Err("unsupported first-hit conversion".into());
    }
    let Expr::MethodCall(position) = and_then.receiver.as_ref() else {
        return Err("position required".into());
    };
    if !position.attrs.is_empty()
        || position.method != "position"
        || position.turbofish.is_some()
        || position.args.len() != 1
        || !matches!(position.receiver.as_ref(), Expr::MethodCall(iter) if iter.attrs.is_empty()
            && iter.method == "iter" && iter.turbofish.is_none() && iter.args.is_empty() && is_path(&iter.receiver, &values))
    {
        return Err("unsupported first-hit position".into());
    }
    let Expr::Closure(predicate) = &position.args[0] else {
        return Err("first-hit predicate required".into());
    };
    if !predicate.attrs.is_empty()
        || predicate.inputs.len() != 1
        || predicate.asyncness.is_some()
        || predicate.constness.is_some()
        || !matches!(predicate.output, syn::ReturnType::Default)
        || predicate.capture.is_some()
        || predicate.lifetimes.is_some()
    {
        return Err("unsupported first-hit predicate".into());
    }
    let Pat::Reference(reference) = &predicate.inputs[0] else {
        return Err("reference predicate required".into());
    };
    let (observation, mutable) = name(&reference.pat)?;
    if mutable
        || !reference.attrs.is_empty()
        || reference.mutability.is_some()
        || !matches!(predicate.body.as_ref(), Expr::Binary(compare) if compare.attrs.is_empty()
            && matches!(compare.op, BinOp::Ne(_)) && is_path(&compare.left, &observation)
            && matches!(compare.right.as_ref(), Expr::Lit(lit) if lit.attrs.is_empty()
                && matches!(&lit.lit, syn::Lit::Int(n) if n.suffix().is_empty() && n.base10_parse::<u8>().ok() == Some(0))))
    {
        return Err("unsupported first-hit test".into());
    }
    let Expr::Closure(convert) = &and_then.args[0] else {
        return Err("index conversion required".into());
    };
    if !convert.attrs.is_empty()
        || convert.inputs.len() != 1
        || convert.asyncness.is_some()
        || convert.constness.is_some()
        || !matches!(convert.output, syn::ReturnType::Default)
        || convert.capture.is_some()
        || convert.lifetimes.is_some()
    {
        return Err("unsupported index conversion".into());
    }
    let (index, mutable) = name(&convert.inputs[0])?;
    if mutable
        || !matches!(convert.body.as_ref(), Expr::MethodCall(ok) if ok.attrs.is_empty()
        && ok.method == "ok" && ok.turbofish.is_none() && ok.args.is_empty()
        && matches!(ok.receiver.as_ref(), Expr::Call(call) if call.attrs.is_empty() && call.args.len() == 1
            && is_path(&call.args[0], &index) && matches!(call.func.as_ref(), Expr::Path(path)
                if path.attrs.is_empty() && path.qself.is_none() && path.path.leading_colon.is_none()
                && path.path.segments.len() == 2 && path.path.segments[0].ident == "u8"
                && path.path.segments[1].ident == "try_from")))
    {
        return Err("unsupported index conversion".into());
    }
    Ok(r#"
definition rust_two_value_first_hit :: "16 word \<Rightarrow> 16 word \<Rightarrow> 8 word option" where
  "rust_two_value_first_hit first_value second_value =
     (if first_value \<noteq> 0 then Some 0 else if second_value \<noteq> 0 then Some 1 else None)"
"#.into())
}
