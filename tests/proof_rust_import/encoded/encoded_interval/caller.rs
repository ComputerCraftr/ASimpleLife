//! Source-linked extraction of the selected inlet's ordered two-residue receipt.
use super::{admission::translate_first_hit, is_path, local, name};
use syn::{BinOp, Expr, FnArg, Item, Stmt};

fn field(expr: &Expr, base: &str, member: &str) -> bool {
    matches!(expr, Expr::Field(f) if f.attrs.is_empty() && is_path(&f.base, base)
        && matches!(&f.member, syn::Member::Named(id) if id == member))
}

fn index(expr: &Expr, base: &str, number: usize) -> bool {
    matches!(expr, Expr::Index(i) if i.attrs.is_empty() && is_path(&i.expr, base)
        && matches!(i.index.as_ref(), Expr::Lit(lit) if lit.attrs.is_empty()
            && matches!(&lit.lit, syn::Lit::Int(n) if n.suffix().is_empty()
                && n.base10_parse::<usize>().ok() == Some(number))))
}

/// Bind the source receipt to the first and second actual interval calls,
/// including the composed-frame fallback when the first interval has hit.
pub fn translate(source: &str) -> Result<String, String> {
    translate_first_hit(source)?;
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
        return Err("ambiguous receipt caller".into());
    };
    let FnArg::Typed(words_arg) = &function.sig.inputs[0] else {
        return Err("missing source words".into());
    };
    let (words, _) = name(&words_arg.pat)?;
    let FnArg::Typed(arg) = &function.sig.inputs[1] else {
        return Err("missing demand".into());
    };
    let (demand, _) = name(&arg.pat)?;
    let [
        source_stmt,
        frames_stmt,
        masks_stmt,
        selected_stmt,
        Stmt::Expr(Expr::ForLoop(iter), _),
        values_stmt,
        Stmt::Expr(Expr::Call(output), None),
    ] = function.block.stmts.as_slice()
    else {
        return Err("unsupported receipt caller".into());
    };
    let (source_mask, _, source_expr) = local(source_stmt)?;
    if !matches!(source_expr, Expr::Try(t) if t.attrs.is_empty()
        && matches!(t.expr.as_ref(), Expr::Call(c) if c.attrs.is_empty() && is_path(&c.func, "authenticate_demand")
            && c.args.len() == 2 && is_path(&c.args[0], &words) && is_path(&c.args[1], &demand)))
    {
        return Err("source authentication required".into());
    }
    let (frames, _, _) = local(frames_stmt)?;
    let (masks, _, _) = local(masks_stmt)?;
    let (values, _, _) = local(values_stmt)?;
    if !output.attrs.is_empty() || !is_path(&output.func, "Some") || output.args.len() != 1 {
        return Err("first-hit publication required".into());
    }
    let Expr::Struct(record) = &output.args[0] else {
        return Err("first-hit record required".into());
    };
    if !record.attrs.is_empty()
        || !record.path.is_ident("FirstHit")
        || record.rest.is_some()
        || ![
            ("source_mask", source_mask.as_str()),
            ("values", values.as_str()),
            ("no_hit_masks", masks.as_str()),
        ]
        .iter()
        .all(|(label, binding)| {
            record
                .fields
                .iter()
                .filter(|f| {
                    f.attrs.is_empty()
                        && matches!(&f.member, syn::Member::Named(id) if id == *label)
                        && is_path(&f.expr, binding)
                })
                .count()
                == 1
        })
    {
        return Err("source receipt publication required".into());
    }
    let (selected, _, _) = local(selected_stmt)?;
    let (mask, _) = name(&iter.pat)?;
    let [_, first_stmt, second_stmt, Stmt::Expr(Expr::If(chosen), _)] = iter.body.stmts.as_slice()
    else {
        return Err("receipt loop required".into());
    };
    let (first, _, _) = local(first_stmt)?;
    let (second, _, _) = local(second_stmt)?;
    if !chosen.attrs.is_empty()
        || chosen.else_branch.is_some()
        || !matches!(chosen.cond.as_ref(), Expr::Binary(b) if b.attrs.is_empty() && matches!(b.op, BinOp::Eq(_))
            && is_path(&b.left, &mask) && is_path(&b.right, &source_mask))
    {
        return Err("source-mask selection required".into());
    }
    let [last_stmt, Stmt::Expr(Expr::Assign(assign), Some(_))] =
        chosen.then_branch.stmts.as_slice()
    else {
        return Err("unsupported selected receipt".into());
    };
    let (last, mutable, fallback) = local(last_stmt)?;
    if mutable
        || !matches!(fallback, Expr::MethodCall(call) if call.attrs.is_empty()
        && call.method == "unwrap_or_else" && call.turbofish.is_none() && is_path(&call.receiver, &second)
        && call.args.len() == 1)
    {
        return Err("ordered receipt fallback required".into());
    }
    let Expr::MethodCall(fallback) = fallback else {
        return Err("ordered receipt fallback required".into());
    };
    let Expr::Closure(closure) = &fallback.args[0] else {
        return Err("fallback closure required".into());
    };
    if !closure.attrs.is_empty()
        || !closure.inputs.is_empty()
        || closure.asyncness.is_some()
        || closure.constness.is_some()
        || closure.capture.is_some()
        || closure.lifetimes.is_some()
        || !matches!(closure.output, syn::ReturnType::Default)
    {
        return Err("unsupported fallback closure".into());
    }
    let Expr::Block(body) = closure.body.as_ref() else {
        return Err("fallback block required".into());
    };
    let [composed_stmt, Stmt::Expr(Expr::Field(last_prior), None)] = body.block.stmts.as_slice()
    else {
        return Err("unsupported composed receipt".into());
    };
    let (composed, mutable, composition) = local(composed_stmt)?;
    if mutable {
        return Err("mutable composed frame".into());
    }
    verify_composition(composition, &frames)?;
    if !last_prior.attrs.is_empty()
        || !matches!(&last_prior.member, syn::Member::Named(id) if id == "prior")
    {
        return Err("fallback prior required".into());
    }
    let Expr::Call(call) = last_prior.base.as_ref() else {
        return Err("fallback interval required".into());
    };
    if !call.attrs.is_empty()
        || !is_path(&call.func, "apply_interval")
        || call.args.len() != 3
        || !is_path(&call.args[1], &composed)
        || !is_path(&call.args[2], &demand)
    {
        return Err("unsupported fallback interval".into());
    }
    let Expr::Struct(initial) = &call.args[0] else {
        return Err("fallback state required".into());
    };
    if !initial.attrs.is_empty()
        || !initial.path.is_ident("Continuation")
        || initial.rest.is_some()
        || initial.fields.len() != 2
        || !initial.fields.iter().any(|f| {
            f.attrs.is_empty()
                && matches!(&f.member, syn::Member::Named(id) if id == "channels")
                && is_path(&f.expr, &mask)
        })
        || !initial.fields.iter().any(|f| {
            f.attrs.is_empty()
                && matches!(&f.member, syn::Member::Named(id) if id == "prior")
                && field(&f.expr, &first, "prior")
        })
    {
        return Err("fallback carry required".into());
    }
    if !assign.attrs.is_empty()
        || !is_path(&assign.left, &selected)
        || !matches!(assign.right.as_ref(), Expr::Call(some) if some.attrs.is_empty() && is_path(&some.func, "Some") && some.args.len() == 1
            && matches!(&some.args[0], Expr::Array(values) if values.attrs.is_empty() && values.elems.len() == 2
                && field(&values.elems[0], &first, "prior") && is_path(&values.elems[1], &last)))
    {
        return Err("ordered source receipt required".into());
    }
    Ok(r#"
definition rust_caller_values :: "8 word \<Rightarrow> 16 word \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> (16 word \<times> 16 word) option" where
  "rust_caller_values inlet prior left_frame right_frame covector modulus =
    (case rust_apply_interval inlet prior left_frame covector modulus of
       None \<Rightarrow> None
     | Some (first_channels, first_prior) \<Rightarrow>
       (let second = (if first_prior = 0 then
          rust_apply_interval first_channels first_prior right_frame covector modulus
        else rust_apply_interval inlet first_prior (map (\<lambda>i. left_frame ! unat i) right_frame) covector modulus)
        in case second of None \<Rightarrow> None | Some (last_channels, last_prior) \<Rightarrow> Some (first_prior, last_prior)))"

definition rust_mask_step :: "16 word \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> (16 word \<times> 16 word) option \<Rightarrow> 8 word \<Rightarrow> (16 word \<times> 16 word) option" where
  "rust_mask_step prior left_frame right_frame covector modulus masks inlet =
    (case masks of None \<Rightarrow> None | Some (mask_a, mask_b) \<Rightarrow>
      (case rust_apply_interval inlet prior left_frame covector modulus of None \<Rightarrow> None
       | Some (channels, first_prior) \<Rightarrow>
         (case rust_nohit_branch channels first_prior right_frame covector modulus mask_a mask_b inlet of
            None \<Rightarrow> None | Some (next_a, next_b, receipt) \<Rightarrow> Some (next_a, next_b))))"

definition rust_mask_fold :: "16 word \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> (16 word \<times> 16 word) option" where
  "rust_mask_fold prior left_frame right_frame covector modulus =
    foldl (rust_mask_step prior left_frame right_frame covector modulus)
      (Some (0, 0)) (map (of_nat :: nat \<Rightarrow> 8 word) [0..<16])"
"#.into())
}

fn verify_composition(expr: &Expr, frames: &str) -> Result<(), String> {
    let Expr::Call(call) = expr else {
        return Err("frame composition required".into());
    };
    if !call.attrs.is_empty()
        || call.args.len() != 1
        || !matches!(call.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none()
            && p.path.leading_colon.is_none() && p.path.segments.len() == 3
            && p.path.segments[0].ident == "std" && p.path.segments[1].ident == "array" && p.path.segments[2].ident == "from_fn")
    {
        return Err("unsupported composition constructor".into());
    }
    let Expr::Closure(closure) = &call.args[0] else {
        return Err("composition closure required".into());
    };
    if !closure.attrs.is_empty()
        || closure.inputs.len() != 1
        || closure.asyncness.is_some()
        || closure.constness.is_some()
        || closure.capture.is_some()
        || closure.lifetimes.is_some()
        || !matches!(closure.output, syn::ReturnType::Default)
    {
        return Err("unsupported composition closure".into());
    }
    let (i, mutable) = name(&closure.inputs[0])?;
    if mutable {
        return Err("mutable composition index".into());
    }
    let Expr::Index(outer) = closure.body.as_ref() else {
        return Err("outer frame index required".into());
    };
    if !outer.attrs.is_empty() || !index(&outer.expr, frames, 0) {
        return Err("outer frame required".into());
    }
    let Expr::Call(convert) = outer.index.as_ref() else {
        return Err("frame index conversion required".into());
    };
    if !convert.attrs.is_empty()
        || convert.args.len() != 1
        || !matches!(convert.func.as_ref(), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none()
            && p.path.leading_colon.is_none() && p.path.segments.len() == 2
            && p.path.segments[0].ident == "usize" && p.path.segments[1].ident == "from")
        || !matches!(&convert.args[0], Expr::Index(inner) if inner.attrs.is_empty()
            && index(&inner.expr, frames, 1) && is_path(&inner.index, &i))
    {
        return Err("relative frame composition required".into());
    }
    Ok(())
}
