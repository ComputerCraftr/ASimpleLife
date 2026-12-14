//! Source-linked, bounded import of the four-patch packed source admission.
use quote::ToTokens;
use syn::{BinOp, Expr, FnArg, Item, ItemFn, Pat, Stmt};

fn strip(mut e: &Expr) -> &Expr {
    while let Expr::Paren(p) = e {
        if !p.attrs.is_empty() {
            break;
        }
        e = &p.expr;
    }
    e
}
fn path(e: &Expr, name: &str) -> bool {
    matches!(strip(e), Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(name))
}
fn n(e: &Expr, value: u64, suffix: &str) -> bool {
    matches!(strip(e), Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Int(i)
        if i.suffix()==suffix && i.base10_parse::<u64>().ok()==Some(value)))
}
fn binary(
    e: &Expr,
    op: fn(&BinOp) -> bool,
    a: impl Fn(&Expr) -> bool,
    b: impl Fn(&Expr) -> bool,
) -> bool {
    matches!(strip(e), Expr::Binary(x) if x.attrs.is_empty() && op(&x.op) && a(&x.left) && b(&x.right))
}
fn add(e: &Expr, a: impl Fn(&Expr) -> bool, b: impl Fn(&Expr) -> bool) -> bool {
    binary(e, |o| matches!(o, BinOp::Add(_)), a, b)
}
fn mul(e: &Expr, a: impl Fn(&Expr) -> bool, b: impl Fn(&Expr) -> bool) -> bool {
    binary(e, |o| matches!(o, BinOp::Mul(_)), a, b)
}
fn div(e: &Expr, a: impl Fn(&Expr) -> bool, b: impl Fn(&Expr) -> bool) -> bool {
    binary(e, |o| matches!(o, BinOp::Div(_)), a, b)
}
fn rem(e: &Expr, a: impl Fn(&Expr) -> bool, b: impl Fn(&Expr) -> bool) -> bool {
    binary(e, |o| matches!(o, BinOp::Rem(_)), a, b)
}
fn idx(e: &Expr, base: &str, index: impl Fn(&Expr) -> bool) -> bool {
    matches!(strip(e),Expr::Index(i) if i.attrs.is_empty() && path(&i.expr,base) && index(&i.index))
}
fn name(p: &Pat, mutable: bool) -> Result<String, String> {
    match p {
        Pat::Ident(i)
            if i.attrs.is_empty()
                && i.by_ref.is_none()
                && i.mutability.is_some() == mutable
                && i.subpat.is_none() =>
        {
            Ok(i.ident.to_string())
        }
        _ => Err("unsupported source binding".into()),
    }
}
fn local(stmt: &Stmt, mutable: bool) -> Result<(String, &Expr), String> {
    let Stmt::Local(l) = stmt else {
        return Err("source local required".into());
    };
    let init = l.init.as_ref().ok_or("source initializer required")?;
    if !l.attrs.is_empty() || init.diverge.is_some() {
        return Err("unsupported source local".into());
    }
    Ok((name(&l.pat, mutable)?, &init.expr))
}
fn func<'a>(file: &'a syn::File, label: &str) -> Result<&'a ItemFn, String> {
    let found: Vec<_> = file
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) if f.sig.ident == label => Some(f),
            _ => None,
        })
        .collect();
    let [f] = found.as_slice() else {
        return Err(format!("ambiguous {label}"));
    };
    if f.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || f.sig.asyncness.is_some()
        || f.sig.constness.is_some()
        || !matches!(f.sig.safety, syn::Safety::Default)
        || f.sig.abi.is_some()
        || f.sig.variadic.is_some()
    {
        return Err(format!("configured {label}"));
    }
    Ok(f)
}
fn packed_index(e: &Expr, x: &str, y: &str, side: impl Fn(&Expr) -> bool) -> bool {
    add(
        e,
        |a| mul(a, |a| div(a, |a| path(a, y), |a| n(a, 8, "")), &side),
        |b| div(b, |a| path(a, x), |a| n(a, 8, "")),
    )
}
fn packed_bit(e: &Expr, x: &str, y: &str) -> bool {
    binary(
        e,
        |o| matches!(o, BinOp::Shl(_)),
        |a| n(a, 1, "u64"),
        |b| {
            add(
                b,
                |a| {
                    mul(
                        a,
                        |a| rem(a, |a| path(a, y), |a| n(a, 8, "")),
                        |b| n(b, 8, ""),
                    )
                },
                |b| rem(b, |a| path(a, x), |a| n(a, 8, "")),
            )
        },
    )
}
fn verify_put(file: &syn::File) -> Result<(), String> {
    let f = func(file, "put")?;
    let expected: syn::Signature = syn::parse_quote!(fn put<const N: usize>(tiles: &mut [u64; N], side: usize, x: usize, y: usize));
    if f.sig.to_token_stream().to_string() != expected.to_token_stream().to_string() {
        return Err("unsupported packed put signature".into());
    }
    let [Stmt::Expr(Expr::Binary(assign), Some(_))] = f.block.stmts.as_slice() else {
        return Err("packed put update required".into());
    };
    if !assign.attrs.is_empty()
        || !matches!(assign.op, BinOp::BitOrAssign(_))
        || !idx(&assign.left, "tiles", |e| {
            packed_index(e, "x", "y", |e| path(e, "side"))
        })
        || !packed_bit(&assign.right, "x", "y")
    {
        return Err("unsupported packed put action".into());
    }
    Ok(())
}
fn verify_auth(file: &syn::File) -> Result<(), String> {
    let f = func(file, "authenticate")?;
    let args: Vec<_> = f.sig.inputs.iter().collect();
    let [FnArg::Typed(words_arg)] = args.as_slice() else {
        return Err("packed words argument required".into());
    };
    let expected_ty: syn::Type = syn::parse_quote!([u64; 16]);
    let expected_result: syn::ReturnType = syn::parse_quote!(-> Option<u8>);
    if !words_arg.attrs.is_empty()
        || words_arg.ty.to_token_stream().to_string() != expected_ty.to_token_stream().to_string()
        || f.sig.output.to_token_stream().to_string()
            != expected_result.to_token_stream().to_string()
        || !f.sig.generics.params.is_empty()
        || f.sig.generics.where_clause.is_some()
    {
        return Err("unsupported source signature".into());
    }
    let words = name(&words_arg.pat, false)?;
    let [
        expected_stmt,
        mask_stmt,
        Stmt::Expr(Expr::ForLoop(outer), _),
        Stmt::Expr(Expr::MethodCall(result), None),
    ] = f.block.stmts.as_slice()
    else {
        return Err("unsupported source admission body".into());
    };
    let (expected, init) = local(expected_stmt, true)?;
    if !matches!(strip(init),Expr::Repeat(a) if a.attrs.is_empty() && n(&a.expr,0,"u64") && n(&a.len,16,""))
    {
        return Err("expected source must start empty".into());
    }
    let (mask, initial_mask) = local(mask_stmt, true)?;
    if !n(initial_mask, 0, "u8") {
        return Err("mask must start empty".into());
    }
    let Pat::Tuple(pair) = outer.pat.as_ref() else {
        return Err("enumerated port pattern required".into());
    };
    let port_patterns: Vec<_> = pair.elems.iter().collect();
    let [i_pat, Pat::Tuple(coords)] = port_patterns.as_slice() else {
        return Err("port pattern required".into());
    };
    if !pair.attrs.is_empty() || !coords.attrs.is_empty() || coords.elems.len() != 2 {
        return Err("unsupported port pattern".into());
    }
    let i = name(i_pat, false)?;
    let px = name(&coords.elems[0], false)?;
    let py = name(&coords.elems[1], false)?;
    if !outer.attrs.is_empty()
        || outer.label.is_some()
        || !matches!(strip(&outer.expr), Expr::MethodCall(enumerate)
        if enumerate.attrs.is_empty() && enumerate.method=="enumerate" && enumerate.turbofish.is_none() && enumerate.args.is_empty()
        && matches!(strip(&enumerate.receiver),Expr::MethodCall(iter) if iter.attrs.is_empty() && iter.method=="into_iter" && iter.turbofish.is_none() && iter.args.is_empty() && path(&iter.receiver,"PORTS")))
    {
        return Err("unsupported port iteration".into());
    }
    let [
        marker_x_stmt,
        marker_stmt,
        Stmt::Expr(Expr::If(skip), _),
        Stmt::Expr(Expr::Binary(update), Some(_)),
        Stmt::Expr(Expr::ForLoop(inner), _),
    ] = outer.body.stmts.as_slice()
    else {
        return Err("unsupported source port body".into());
    };
    let (marker_x, marker_x_expr) = local(marker_x_stmt, false)?;
    if !add(marker_x_expr, |e| path(e, &px), |e| n(e, 1, "")) {
        return Err("unsupported marker x".into());
    }
    let (marker, marker_expr) = local(marker_stmt, false)?;
    if !binary(
        marker_expr,
        |o| matches!(o, BinOp::BitAnd(_)),
        |e| {
            idx(e, &words, |e| {
                packed_index(e, &marker_x, &py, |e| n(e, 4, ""))
            })
        },
        |e| packed_bit(e, &marker_x, &py),
    ) {
        return Err("unsupported marker read".into());
    }
    if !skip.attrs.is_empty()
        || skip.else_branch.is_some()
        || !binary(
            &skip.cond,
            |o| matches!(o, BinOp::Eq(_)),
            |e| path(e, &marker),
            |e| n(e, 0, ""),
        )
        || !matches!(skip.then_branch.stmts.as_slice(),[Stmt::Expr(Expr::Continue(c),Some(_))] if c.attrs.is_empty() && c.label.is_none())
    {
        return Err("unsupported marker branch".into());
    }
    if !update.attrs.is_empty()
        || !matches!(update.op, BinOp::BitOrAssign(_))
        || !path(&update.left, &mask)
        || !binary(
            &update.right,
            |o| matches!(o, BinOp::Shl(_)),
            |e| n(e, 1, ""),
            |e| path(e, &i),
        )
    {
        return Err("unsupported source mask update".into());
    }
    let Pat::Tuple(inner_pair) = inner.pat.as_ref() else {
        return Err("seed pattern required".into());
    };
    if !inner_pair.attrs.is_empty() || inner_pair.elems.len() != 2 {
        return Err("unsupported seed pattern".into());
    }
    let x = name(&inner_pair.elems[0], false)?;
    let y = name(&inner_pair.elems[1], false)?;
    if !inner.attrs.is_empty() || inner.label.is_some() || !path(&inner.expr, "GLIDER") {
        return Err("seed iteration required".into());
    }
    let [Stmt::Expr(Expr::Call(put), Some(_))] = inner.body.stmts.as_slice() else {
        return Err("packed seed put required".into());
    };
    if !put.attrs.is_empty()
        || !path(&put.func, "put")
        || put.args.len() != 4
        || !matches!(&put.args[0],Expr::Reference(r) if r.attrs.is_empty() && r.mutability.is_some() && path(&r.expr,&expected))
        || !n(&put.args[1], 4, "")
        || !add(&put.args[2], |e| path(e, &px), |e| path(e, &x))
        || !add(&put.args[3], |e| path(e, &py), |e| path(e, &y))
    {
        return Err("unsupported seed placement".into());
    }
    if !result.attrs.is_empty()
        || result.method != "then_some"
        || result.turbofish.is_some()
        || result.args.len() != 1
        || !path(&result.args[0], &mask)
        || !binary(
            &result.receiver,
            |o| matches!(o, BinOp::Eq(_)),
            |e| path(e, &words),
            |e| path(e, &expected),
        )
    {
        return Err("exact complete packed equality required".into());
    }
    let mut names = vec![words, expected, mask, i, px, py, marker_x, marker, x, y];
    names.sort();
    if names.windows(2).any(|w| w[0] == w[1])
        || names
            .iter()
            .any(|s| ["PORTS", "GLIDER", "put"].contains(&s.as_str()))
    {
        return Err("shadowed source binding".into());
    }
    Ok(())
}

/// Lower the validated packed writer and complete-source equality admission.
/// The port and seed constants are imported separately by `encoded_port`.
pub fn render(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    if file.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("configured source donor".into());
    }
    verify_put(&file)?;
    verify_auth(&file)?;
    let solve = func(&file, "solve")?;
    let expected: ItemFn = syn::parse_quote! {
        pub(super) fn solve(words: [u64; 16], ticks: u8) -> Option<([u64; 4], u8)> {
            let shift = match ticks { 4 => 1, 8 => 2, _ => return None, };
            let mask = authenticate(words)?;
            let mut crop = [0_u64; 4];
            for (i, (px, py)) in PORTS.into_iter().enumerate() {
                if mask & (1 << i) == 0 {continue;}
                for (x,y) in GLIDER {
                    put(&mut crop, 2, px + x + shift - 8, py + y + shift - 8);
                }
            }
            Some((crop,mask))
        }
    };
    if solve.sig != expected.sig || solve.block != expected.block {
        return Err("unsupported encoded crop or horizon".into());
    }
    Ok(r#"
definition rust_source_cells :: "8 word \<Rightarrow> (int \<times> int) list" where
  "rust_source_cells inlet_bits = concat (map (\<lambda>i.
    if bit inlet_bits i then map (\<lambda>(x,y). (fst (rust_glider_ports ! i) + x, snd (rust_glider_ports ! i) + y)) rust_glider_seed
    else []) [0..<4])"

definition rust_source_pack :: "(int \<times> int) list \<Rightarrow> 64 word list" where
  "rust_source_pack cells = map (\<lambda>tile. foldl (\<lambda>packed (x,y).
      if nat (y div 8) * 4 + nat (x div 8) = tile then
        packed OR push_bit (nat (y mod 8) * 8 + nat (x mod 8)) (1 :: 64 word)
      else packed) 0 cells) [0..<16]"

definition rust_source_expected :: "8 word \<Rightarrow> 64 word list" where
  "rust_source_expected inlet_bits = rust_source_pack (rust_source_cells inlet_bits)"

definition rust_source_marker_mask :: "64 word list \<Rightarrow> 8 word" where
  "rust_source_marker_mask parent_words = foldl (\<lambda>inlet_bits i.
    let x = fst (rust_glider_ports ! i) + 1; y = snd (rust_glider_ports ! i) in
    if bit (parent_words ! (nat (y div 8) * 4 + nat (x div 8))) (nat (y mod 8) * 8 + nat (x mod 8))
    then inlet_bits OR push_bit i (1 :: 8 word) else inlet_bits) 0 [0..<4]"

definition rust_source_authenticate :: "64 word list \<Rightarrow> 8 word option" where
  "rust_source_authenticate parent_words = (if length parent_words \<noteq> 16 then None else
    let inlet_bits = rust_source_marker_mask parent_words in
    if parent_words = rust_source_expected inlet_bits then Some inlet_bits else None)"

definition rust_glider_crop :: "8 word \<Rightarrow> int \<Rightarrow> 64 word list" where
  "rust_glider_crop inlet_bits d = map (\<lambda>tile. foldl (\<lambda>packed (px,py).
    let x = px + d - 8; y = py + d - 8 in
      if nat (y div 8) * 2 + nat (x div 8) = tile then
        packed OR push_bit (nat (y mod 8) * 8 + nat (x mod 8)) (1 :: 64 word)
      else packed) 0 (rust_source_cells inlet_bits)) [0..<4]"

definition rust_glider_solve :: "64 word list \<Rightarrow> nat \<Rightarrow> (64 word list \<times> 8 word) option" where
  "rust_glider_solve words n =
    (if n = 4 \<or> n = 8 then map_option (\<lambda>inlet_bits. (rust_glider_crop inlet_bits (if n = 4 then 1 else 2),inlet_bits))
       (rust_source_authenticate words) else None)"
"#.into())
}
