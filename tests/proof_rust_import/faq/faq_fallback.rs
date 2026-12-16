//! Import the per-iteration FAQ optimized-or-literal fallback decision.
use syn::{Expr, Item, Pat, Stmt};

fn path(e: &Expr, s: &str) -> bool {
    matches!(e,Expr::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(s))
}
fn local<'a>(s: &'a Stmt, expected: &str) -> Option<&'a Expr> {
    let Stmt::Local(l) = s else { return None };
    if !l.attrs.is_empty()
        || !matches!(&l.pat,Pat::Ident(i) if i.attrs.is_empty() && i.ident==expected && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
    {
        return None;
    }
    l.init
        .as_ref()
        .filter(|i| i.diverge.is_none())
        .map(|i| i.expr.as_ref())
}
fn method<'a>(
    e: &'a Expr,
    receiver: &str,
    name: &str,
    args: usize,
) -> Option<&'a syn::ExprMethodCall> {
    let Expr::MethodCall(m) = e else { return None };
    (m.attrs.is_empty()
        && m.method == name
        && m.turbofish.is_none()
        && m.args.len() == args
        && path(&m.receiver, receiver))
    .then_some(m)
}
fn call<'a>(e: &'a Expr, function: &str, count: usize) -> Option<&'a syn::ExprCall> {
    let Expr::Call(c) = e else { return None };
    (c.attrs.is_empty() && path(&c.func, function) && c.args.len() == count).then_some(c)
}
fn question(e: &Expr) -> Option<&Expr> {
    match e {
        Expr::Try(t) if t.attrs.is_empty() => Some(&t.expr),
        _ => None,
    }
}
fn reference(e: &Expr, expected: &str) -> bool {
    matches!(e,Expr::Reference(r) if r.attrs.is_empty() && r.mutability.is_none() && path(&r.expr,expected))
}
fn error(e: &Expr, receiver: &str, msg: &str) -> bool {
    method(e,receiver,"ok_or",1).is_some_and(|m|matches!(&m.args[0],Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Str(s) if s.value()==msg)))
}
fn pattern(p: &Pat, variant: &str, variable: Option<&str>) -> bool {
    match (p, variable) {
        (Pat::Ident(i), None) => {
            i.attrs.is_empty()
                && i.ident == variant
                && i.by_ref.is_none()
                && i.mutability.is_none()
                && i.subpat.is_none()
        }
        (Pat::Path(p), None) => p.attrs.is_empty() && p.qself.is_none() && p.path.is_ident(variant),
        (Pat::TupleStruct(p), Some(v)) => {
            p.attrs.is_empty()
                && p.qself.is_none()
                && p.path.is_ident(variant)
                && p.elems.len() == 1
                && matches!(&p.elems[0],Pat::Ident(i) if i.attrs.is_empty() && i.ident==v && i.by_ref.is_none() && i.mutability.is_none() && i.subpat.is_none())
        }
        _ => false,
    }
}

/// Emit the exact choice and optional chart-cache dataflow, with solver,
/// sampling, and literal evaluation abstracted as fallible inputs.
/// Recognize only the simultaneous 16x16 stencil. The two counts are read
/// from the source rather than supplied by the independent HOL Life rule.
pub(super) fn literal_counts(literal: &syn::ItemFn) -> Result<(u8, u8), String> {
    fn body(block: &syn::Block, expected: syn::Pat, range: Expr) -> Result<&syn::Block, String> {
        let mut loops = block.stmts.iter().filter_map(|stmt| match stmt {
            Stmt::Expr(Expr::ForLoop(f), None) if *f.pat == expected => Some(f),
            _ => None,
        });
        let f = loops.next().ok_or("missing scalar loop")?;
        if loops.next().is_some() || !f.attrs.is_empty() || f.label.is_some() || *f.expr != range {
            return Err("ambiguous scalar loop or range".into());
        }
        Ok(&f.body)
    }
    use syn::parse_quote;
    let assignment = body(
        &literal.block,
        parse_quote!(assignment),
        parse_quote!(0_u8..64),
    )?;
    let [
        guard,
        board,
        populate,
        ports_write,
        pair,
        _,
        run,
        coefficients,
        forward,
        reverse,
    ] = assignment.stmts.as_slice()
    else {
        return Err("literal assignment publication shape".into());
    };
    let expected_guard: Stmt = parse_quote! {
        if !(2..=4).contains(&assignment.count_ones()) { continue; }
    };
    let expected_board: Stmt = parse_quote!(let mut board = [[false;16];16];);
    let expected_populate: Stmt = parse_quote! {
        for (y,row) in board.iter_mut().enumerate() {
            for (x,cell) in row.iter_mut().enumerate() {
                *cell = words[crate::hashlife::tile_layout::slot(2, x, y)] & (1_u64 << crate::hashlife::tile_layout::bit(x, y)) != 0;
            }
        }
    };
    let expected_ports: Stmt = parse_quote! {
        for (i,(x,y)) in ports.into_iter().enumerate() {
            board[y][x] = assignment & (1 << i) != 0;
        }
    };
    let expected_run: Stmt = parse_quote! {
        let run = |cs: [u8;2]| {
            let mut row = [1_u16,2_u16];
            for (i,c) in cs.into_iter().enumerate() {
                row = [(row[0] * u16::from(c) + row[1]) % 25,row[0]];
                if row[0] == 3 { return u8::try_from(i+1).unwrap_or(0); }
            }
            0
        };
    };
    if *guard != expected_guard
        || *board != expected_board
        || *populate != expected_populate
        || *ports_write != expected_ports
        || *pair != parse_quote!(let mut pair = [0_u8;2];)
        || *run != expected_run
        || *coefficients != parse_quote!(output.coefficients[usize::from(assignment)] = pair;)
        || *forward != parse_quote!(output.forward[usize::from(assignment)] = run(pair);)
        || *reverse
            != parse_quote!(output.reverse[usize::from(assignment)] = run([pair[1],pair[0]]);)
    {
        return Err("literal assignment dataflow".into());
    }
    let ticks = body(assignment, parse_quote!(tick), parse_quote!(1..=4))?;
    let [init, rows, publish, readout] = ticks.stmts.as_slice() else {
        return Err("scalar tick schedule".into());
    };
    let row = body(ticks, parse_quote!(y), parse_quote!(1..15))?;
    let cells = body(row, parse_quote!(x), parse_quote!(1..15))?;
    let [_, _, Stmt::Expr(Expr::Assign(write), _)] = cells.stmts.as_slice() else {
        return Err("scalar cell assignment".into());
    };
    let Expr::Binary(rule) = write.right.as_ref() else {
        return Err("scalar rule".into());
    };
    let Expr::Binary(birth) = rule.left.as_ref() else {
        return Err("scalar birth".into());
    };
    let Expr::Paren(and) = rule.right.as_ref() else {
        return Err("scalar survival".into());
    };
    let Expr::Binary(and) = and.expr.as_ref() else {
        return Err("scalar conjunction".into());
    };
    let Expr::Binary(survival) = and.left.as_ref() else {
        return Err("scalar count".into());
    };
    let b = &birth.right;
    let k = &survival.right;
    let expected: Stmt = parse_quote! {
        for y in 1..15 {
            for x in 1..15 {
                let mut n = 0;
                for dy in 0..3 {
                    for dx in 0..3 {
                        if (dx, dy) != (1, 1) {
                            n += u8::from(board[y + dy - 1][x + dx - 1]);
                        }
                    }
                }
                next[y][x] = n == #b || (n == #k && board[y][x]);
            }
        }
    };
    if *rows != expected
        || *init != parse_quote!(let mut next = [[false; 16]; 16];)
        || *publish != parse_quote!(board = next;)
        || *readout
            != parse_quote! {
                if tick == 2 || tick == 4 {
                    let weight: u32 = marks.into_iter().zip(demand.weights)
                        .map(|((x,y),w)| u32::from(board[y][x]) * u32::from(w)).sum();
                    pair[tick / 2 - 1] = u8::try_from((weight * weight.saturating_sub(1) / 2) % 25).ok()?;
                }
            }
    {
        return Err("scalar stencil or publication".into());
    }
    let [
        initial_guard,
        transform,
        marks,
        marks_guard,
        ports,
        output,
        _,
        returned,
    ] = literal.block.stmts.as_slice()
    else {
        return Err("literal outer schedule".into());
    };
    if *initial_guard
        != parse_quote! { if demand.frame >= 8 || demand.seam != [0,1,2,3,4,5] { return None; } }
        || *transform
            != parse_quote! { let transform = |(mut x,mut y): (usize,usize)| {
                if demand.frame & 1 != 0 { x = 15 - x; }
                for _ in 0..demand.frame / 2 { (x,y) = (15-y,x); }
                (x,y)
            }; }
        || *marks != parse_quote!(let marks = [(6,7),(8,7)].map(transform);)
        || *marks_guard
            != parse_quote! { if demand.marks != marks.map(|(x,y)| {
                (u8::try_from(x).unwrap_or(255),u8::try_from(y).unwrap_or(255),)
            }) { return None; } }
        || *ports
            != parse_quote!(let ports = [(5,4),(9,4),(5,7),(9,7),(5,10),(9,10)].map(transform);)
        || *output
            != parse_quote! { let mut output = Response {
                forward: [255;64], reverse: [255;64], coefficients: [[0;2];64],
                source_reads: 0, factors: 0, work_bound: 0, cache_hit: false,
            }; }
        || *returned != Stmt::Expr(parse_quote!(Some(output)), None)
    {
        return Err("literal chart guard or result fields".into());
    }
    let count = |value: &Expr| match value {
        Expr::Lit(syn::ExprLit {
            attrs,
            lit: syn::Lit::Int(n),
        }) if attrs.is_empty() && n.suffix().is_empty() => n.base10_parse::<u8>().ok(),
        _ => None,
    };
    Ok((
        count(b).ok_or("birth count")?,
        count(k).ok_or("survival count")?,
    ))
}

pub fn translate(source: &str, session: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let shared = syn::parse_file(session).map_err(|e| e.to_string())?;
    let linked: syn::ItemUse = syn::parse_quote! {
        pub(super) use crate::hashlife::session::{faq_literal as literal, faq_sample_chart as sample_chart,};
    };
    if file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Use(u) => Some(u),
            _ => None,
        })
        .filter(|u| **u == linked)
        .count()
        != 1
    {
        return Err("FAQ shared literal/sample link changed".into());
    }
    let samples: Vec<_> = shared
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) if f.sig.ident == "sample_chart" => Some(f),
            _ => None,
        })
        .collect();
    let expected_sample: syn::ItemFn = syn::parse_quote! {
        pub(in crate::hashlife) fn sample_chart(session: &HashLifeSession, origin: (i64,i64),) -> Result<[u64;4],String> {
            let mut words = [0_u64;4];
            for y in 0..16_usize {
                for x in 0..16_usize {
                    let px = origin.0.checked_add(i64::try_from(x).map_err(|_| "chart x")?).ok_or("chart x")?;
                    let py = origin.1.checked_add(i64::try_from(y).map_err(|_| "chart y")?).ok_or("chart y")?;
                    if session.sample_cell(px,py).ok_or("chart source unavailable")? {
                        words[crate::hashlife::tile_layout::slot(2, x, y)] |= 1_u64 << crate::hashlife::tile_layout::bit(x, y);
                    }
                }
            }
            Ok(words)
        }
    };
    if !matches!(samples.as_slice(), [sample] if **sample == expected_sample) {
        return Err("literal physical chart sampling changed".into());
    }
    let mut functions = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == "measure" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("FAQ workload measure")?;
    if functions.next().is_some() || f.attrs.iter().any(|a| !a.path().is_ident("doc")) {
        return Err("FAQ workload namespace".into());
    }
    let expected_literal: syn::Signature =
        syn::parse_quote!(fn literal(words: [u64; 4], demand: Demand) -> Option<Response>);
    let literals: Vec<_> = shared
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) if f.sig.ident == "literal" => Some(f),
            _ => None,
        })
        .collect();
    if !matches!(literals.as_slice(), [lit] if lit.sig == expected_literal && lit.attrs.is_empty())
    {
        return Err("FAQ literal value type".into());
    }
    let (birth, survival) = literal_counts(literals[0])?;
    let enabled: Vec<_> = f
        .block
        .stmts
        .iter()
        .filter_map(|stmt| local(stmt, "enabled"))
        .collect();
    let expected_enabled: Expr = syn::parse_quote!(
        request
            .controls
            .and_then(|controls| controls.faq_marked)
            .unwrap_or(true)
    );
    if !matches!(enabled.as_slice(), [value] if **value == expected_enabled) {
        return Err("FAQ automatic request default changed".into());
    }
    let position = f.block.stmts.iter().position(|s| matches!(s,Stmt::Expr(Expr::ForLoop(l),None) if matches!(l.pat.as_ref(),Pat::Ident(i) if i.ident=="iteration"))).ok_or("FAQ loop location")?;
    let Some(Stmt::Local(chart)) = position.checked_sub(1).and_then(|i| f.block.stmts.get(i))
    else {
        return Err("FAQ cache initialization".into());
    };
    if !chart.attrs.is_empty()
        || !matches!(&chart.pat,Pat::Ident(i) if i.attrs.is_empty() && i.ident=="chart" && i.mutability.is_some() && i.by_ref.is_none() && i.subpat.is_none())
        || !matches!(&chart.init,Some(i) if i.diverge.is_none() && path(&i.expr,"None"))
    {
        return Err("FAQ initial cache".into());
    }
    let loops:Vec<_>=f.block.stmts.iter().filter_map(|s|match s {Stmt::Expr(Expr::ForLoop(l),None) if matches!(l.pat.as_ref(),Pat::Ident(i) if i.ident=="iteration")=>Some(l),_=>None}).collect();
    let [loop_] = loops.as_slice() else {
        return Err("FAQ workload repetition loop".into());
    };
    if !loop_.attrs.is_empty() || loop_.label.is_some() {
        return Err("FAQ workload loop attrs".into());
    }
    let admitted: Vec<_> = loop_
        .body
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(i, s)| local(s, "admitted").map(|e| (i, e)))
        .collect();
    let response: Vec<_> = loop_
        .body
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(i, s)| local(s, "response").map(|e| (i, e)))
        .collect();
    let ([(ai, a)], [(ri, r)]) = (admitted.as_slice(), response.as_slice()) else {
        return Err("FAQ workload decision locals".into());
    };
    struct ChartUse(bool);
    impl<'ast> syn::visit::Visit<'ast> for ChartUse {
        fn visit_expr_path(&mut self, p: &'ast syn::ExprPath) {
            if p.qself.is_none() && p.path.is_ident("chart") {
                self.0 = true;
            }
        }
    }
    let mut outside = ChartUse(false);
    for statement in loop_.body.stmts.iter().skip(*ri + 1) {
        syn::visit::Visit::visit_stmt(&mut outside, statement);
    }
    if outside.0 {
        return Err("FAQ cache used after fallback decision".into());
    }
    if *ri != *ai + 2 {
        return Err("FAQ workload decision order".into());
    }
    if !matches!(&loop_.body.stmts[*ai+1],Stmt::Expr(Expr::Binary(b),Some(_)) if b.attrs.is_empty() && matches!(b.op,syn::BinOp::BitOrAssign(_)) && path(&b.left,"optimized") && method(&b.right,"admitted","is_some",0).is_some())
    {
        return Err("FAQ optimized marker".into());
    }
    let Expr::If(choice) = a else {
        return Err("FAQ workload enable branch".into());
    };
    let Some((_, otherwise)) = &choice.else_branch else {
        return Err("FAQ workload disabled branch".into());
    };
    let Expr::Block(other) = otherwise.as_ref() else {
        return Err("FAQ workload disabled block".into());
    };
    if !choice.attrs.is_empty()
        || !path(&choice.cond, "enabled")
        || other.label.is_some()
        || !other.attrs.is_empty()
        || !matches!(other.block.stmts.as_slice(),[Stmt::Expr(e,None)] if path(e,"None"))
    {
        return Err("FAQ workload enabled guard".into());
    }
    let [Stmt::Expr(candidate, None)] = choice.then_branch.stmts.as_slice() else {
        return Err("FAQ workload candidate block".into());
    };
    if !method(candidate, "session", "try_faq_four_tick", 3).is_some_and(|m| {
        path(&m.args[0], "origin") && path(&m.args[1], "demand") && path(&m.args[2], "budget")
    }) {
        return Err("FAQ workload candidate call".into());
    }
    let Expr::Match(decision) = r else {
        return Err("FAQ workload match".into());
    };
    if !decision.attrs.is_empty() || !path(&decision.expr, "admitted") || decision.arms.len() != 2 {
        return Err("FAQ workload match shape".into());
    }
    let yes = &decision.arms[0];
    let no = &decision.arms[1];
    if !yes.attrs.is_empty()
        || matches!(yes.pat, Pat::Guard(_))
        || !pattern(&yes.pat, "Some", Some("response"))
        || !path(&yes.body, "response")
        || !no.attrs.is_empty()
        || matches!(no.pat, Pat::Guard(_))
        || !pattern(&no.pat, "None", None)
    {
        return Err("FAQ workload match alternatives".into());
    }
    let Expr::Block(fallback) = no.body.as_ref() else {
        return Err("FAQ workload fallback block".into());
    };
    let [Stmt::Expr(Expr::If(empty), None), Stmt::Expr(literal, None)] =
        fallback.block.stmts.as_slice()
    else {
        return Err("FAQ workload fallback flow".into());
    };
    if !fallback.attrs.is_empty()
        || fallback.label.is_some()
        || !empty.attrs.is_empty()
        || empty.else_branch.is_some()
        || method(&empty.cond, "chart", "is_none", 0).is_none()
    {
        return Err("FAQ workload cache guard".into());
    }
    let [Stmt::Expr(Expr::Assign(assign), Some(_))] = empty.then_branch.stmts.as_slice() else {
        return Err("FAQ workload cache update".into());
    };
    let Some(some) = call(&assign.right, "Some", 1) else {
        return Err("FAQ workload sample option".into());
    };
    let Some(sample) = question(&some.args[0]).and_then(|e| call(e, "sample_chart", 2)) else {
        return Err("FAQ workload sampling".into());
    };
    if !assign.attrs.is_empty()
        || !path(&assign.left, "chart")
        || !reference(&sample.args[0], "session")
        || !path(&sample.args[1], "origin")
    {
        return Err("FAQ workload sample inputs".into());
    }
    let Some(Expr::MethodCall(ok)) = question(literal) else {
        return Err("FAQ workload literal result".into());
    };
    if !ok.attrs.is_empty()
        || ok.method != "ok_or"
        || ok.turbofish.is_some()
        || ok.args.len() != 1
        || !matches!(&ok.args[0],Expr::Lit(l) if l.attrs.is_empty() && matches!(&l.lit,syn::Lit::Str(s) if s.value()=="four-tick demand refused"))
    {
        return Err("FAQ workload literal rejection".into());
    }
    let Some(lit) = call(&ok.receiver, "literal", 2) else {
        return Err("FAQ workload literal call".into());
    };
    if !question(&lit.args[0]).is_some_and(|e| error(e, "chart", "chart unavailable"))
        || !path(&lit.args[1], "demand")
    {
        return Err("FAQ workload literal inputs".into());
    }
    // The source's chart field is an Option<[u64; 4]>, hence copying it into
    // literal leaves the cached value available for the next iteration.
    Ok(format!(
        r#"definition rust_literal_rule :: "bool \<Rightarrow> bool list \<Rightarrow> bool" where
  "rust_literal_rule alive ns \<longleftrightarrow> length (filter id ns) = {birth} \<or> (length (filter id ns) = {survival} \<and> alive)"

definition rust_faq_fallback :: "bool \<Rightarrow> 'r option \<Rightarrow> 'c option \<Rightarrow> 'c option \<Rightarrow> ('c \<Rightarrow> 'r option) \<Rightarrow> ('r \<times> 'c option) option" where
  "rust_faq_fallback enabled candidate cached sample literal =
    (case (if enabled then candidate else None) of
       Some r \<Rightarrow> Some (r,cached)
     | None \<Rightarrow> (case (case cached of Some c \<Rightarrow> Some c | None \<Rightarrow> sample) of
          None \<Rightarrow> None | Some c \<Rightarrow> map_option (\<lambda>r. (r,Some c)) (literal c)))"

definition rust_literal_marked_coefficient :: "nat \<Rightarrow> 8 word" where
  "rust_literal_marked_coefficient weight = of_nat ((weight * (weight - 1) div 2) mod 25)"

definition rust_literal_ordered_trace :: "8 word \<Rightarrow> 8 word \<Rightarrow> nat" where
  "rust_literal_ordered_trace c0 c1 =
    (let first = (unat c0 + 2) mod 25; second = (first * unat c1 + 1) mod 25
     in if first = 3 then 1 else if second = 3 then 2 else 0)"

definition rust_literal_transform :: "nat \<Rightarrow> nat \<times> nat \<Rightarrow> nat \<times> nat" where
  "rust_literal_transform frame xy = foldl (\<lambda>(x,y) _. (15-y,x))
    (if frame mod 2 = 1 then (15-fst xy,snd xy) else xy) [0..<frame div 2]"

definition rust_literal_ports :: "nat \<Rightarrow> (nat \<times> nat) list" where
  "rust_literal_ports frame = map (rust_literal_transform frame)
    [(5,4),(9,4),(5,7),(9,7),(5,10),(9,10)]"

definition rust_literal_guard :: "nat \<Rightarrow> nat list \<Rightarrow> (nat \<times> nat) list \<Rightarrow> bool" where
  "rust_literal_guard frame seam marks \<longleftrightarrow>
    frame < 8 \<and> seam = [0,1,2,3,4,5] \<and>
    marks = [rust_literal_transform frame (6,7), rust_literal_transform frame (8,7)]"

definition rust_faq_sample_points :: "(nat \<times> nat) list" where
  "rust_faq_sample_points = concat (map (\<lambda>y. map (\<lambda>x. (x,y)) [0..<16]) [0..<16])"

definition rust_faq_sample_slot :: "nat \<times> nat \<Rightarrow> nat" where
  "rust_faq_sample_slot p = rust_tile_slot 2 (fst p) (snd p)"

definition rust_faq_sample_bit :: "nat \<times> nat \<Rightarrow> nat" where
  "rust_faq_sample_bit p = rust_tile_bit (fst p) (snd p)"

definition rust_faq_sample_write :: "(nat \<times> nat \<Rightarrow> bool) \<Rightarrow> 64 word list \<Rightarrow> nat \<times> nat \<Rightarrow> 64 word list" where
  "rust_faq_sample_write reader words p =
    (if reader p then words[rust_faq_sample_slot p :=
      words ! rust_faq_sample_slot p OR push_bit (rust_faq_sample_bit p) 1] else words)"

definition rust_faq_sample_words :: "(nat \<times> nat \<Rightarrow> bool) \<Rightarrow> 64 word list" where
  "rust_faq_sample_words reader = foldl (rust_faq_sample_write reader) (replicate 4 0) rust_faq_sample_points"

definition rust_literal_initial :: "64 word list \<Rightarrow> nat \<times> nat \<Rightarrow> bool" where
  "rust_literal_initial words p =
    bit (words ! (rust_tile_slot 2 (fst p) (snd p))) (rust_tile_bit (fst p) (snd p))"

definition rust_literal_board :: "nat \<Rightarrow> 64 word list \<Rightarrow> nat \<Rightarrow> (int \<times> int \<Rightarrow> bool)" where
  "rust_literal_board frame words assignment =
    (let initialized = rust_literal_initial words;
         overridden = foldl (\<lambda>b (p,k). b(p := bit assignment k)) initialized
           (zip (rust_literal_ports frame) [0..<6])
     in (\<lambda>(x,y). if 0 \<le> x \<and> x < 16 \<and> 0 \<le> y \<and> y < 16
          then overridden (nat x,nat y) else False))"

definition rust_literal_admitted :: "nat \<Rightarrow> bool" where
  "rust_literal_admitted a \<longleftrightarrow> (2 \<le> length (filter (bit a) [0..<6]) \<and> length (filter (bit a) [0..<6]) \<le> 4)"

definition rust_literal_lane_write :: "(nat \<Rightarrow> (nat \<times> nat \<times> (8 word \<times> 8 word))) \<Rightarrow> (nat \<times> nat \<times> (8 word \<times> 8 word)) list \<Rightarrow> nat \<Rightarrow> (nat \<times> nat \<times> (8 word \<times> 8 word)) list" where
  "rust_literal_lane_write value out a =
    (if rust_literal_admitted a then out[a := value a] else out)"

definition rust_literal_response_arrays :: "(nat \<Rightarrow> (nat \<times> nat \<times> (8 word \<times> 8 word))) \<Rightarrow> (nat \<times> nat \<times> (8 word \<times> 8 word)) list" where
  "rust_literal_response_arrays value = foldl (rust_literal_lane_write value)
    (replicate 64 (255,255,(0,0))) [0..<64]"

definition rust_literal_checked_result :: "nat \<Rightarrow> nat list \<Rightarrow> (nat \<times> nat) list \<Rightarrow> (nat \<Rightarrow> (nat \<times> nat \<times> (8 word \<times> 8 word))) \<Rightarrow> (nat \<times> nat \<times> (8 word \<times> 8 word)) list option" where
  "rust_literal_checked_result frame seam marks value =
    (if rust_literal_guard frame seam marks then Some (rust_literal_response_arrays value) else None)"
"#
    ))
}
