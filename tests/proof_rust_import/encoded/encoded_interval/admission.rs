use super::{
    BinOp, Expr, FnArg, Item, Pat, Stmt, is_path, local, name, translate, translate_nohit,
};

/// Import the rejecting physical-seam clause of the caller's admission guard.
/// Check the surrounding guards and the return of the source authenticator.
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
    if words_mutable || *words_argument.ty != syn::parse_quote!([u64; 16]) {
        return Err("unsupported source words".into());
    }
    let FnArg::Typed(argument) = &function.sig.inputs[1] else {
        return Err("seam demand required".into());
    };
    let (demand, mutable) = name(&argument.pat)?;
    if mutable || *argument.ty != syn::parse_quote!(Demand) {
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
definition rust_encoded_scalar_admission :: "8 word list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> 'a option \<Rightarrow> 'a option" where
  "rust_encoded_scalar_admission seam prior modulus mixed power_ok bad_chart bad_observer source =
    (if mixed \<or> seam \<noteq> [0,1,2,3] \<or> modulus < 2 \<or> modulus > 256 \<or> \<not> power_ok \<or>
      prior = 0 \<or> prior \<ge> modulus \<or> bad_chart \<or> bad_observer then None else source)"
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
