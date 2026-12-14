//! Reuse the FAQ scalar stencil and packing checks for the physical cost oracle.
use syn::{Expr, Item, Stmt, parse_quote, visit_mut::VisitMut};

fn literal(file: &syn::File, visibility: syn::Visibility) -> Result<&syn::ItemFn, String> {
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "literal" => Some(f),
        _ => None,
    });
    let f = functions.next().ok_or("missing literal")?;
    if functions.next().is_some() || !f.attrs.is_empty() || f.vis != visibility {
        return Err("ambiguous or conditional literal".into());
    }
    Ok(f)
}

fn body(statement: &Stmt) -> Result<&syn::ExprForLoop, String> {
    match statement {
        Stmt::Expr(Expr::ForLoop(f), None) if f.attrs.is_empty() && f.label.is_none() => Ok(f),
        _ => Err("unsupported literal loop".into()),
    }
}

// The two donors use the same chart under demand and demand.chart respectively.
struct CostChart;
impl VisitMut for CostChart {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if *expr == parse_quote!(demand) {
            *expr = parse_quote!(demand.chart);
        } else {
            syn::visit_mut::visit_expr_mut(self, expr);
        }
    }
}

fn assignment(values: &Expr) -> Result<String, String> {
    let Expr::Array(items) = values else {
        return Err("inlet array".into());
    };
    if !items.attrs.is_empty() || items.elems.len() != 6 {
        return Err("six physical port values required".into());
    }
    let mut terms = Vec::new();
    for (port, expr) in items.elems.iter().enumerate() {
        let weight = 1_u8 << port;
        if *expr == parse_quote!(false) {
            continue;
        }
        if *expr == parse_quote!(true) {
            terms.push(weight.to_string());
            continue;
        }
        let patterns: [(Expr, u8); 6] = [
            (parse_quote!(index & 1 != 0), 0),
            (parse_quote!(index & 2 != 0), 1),
            (parse_quote!(row & 1 != 0), 3),
            (parse_quote!(row & 2 != 0), 4),
            (parse_quote!(col & 1 != 0), 1),
            (parse_quote!(col & 2 != 0), 2),
        ];
        let (_, bit) = patterns
            .iter()
            .find(|(e, _)| e == expr)
            .ok_or("unsupported lane bit")?;
        terms.push(format!("(if bit i {bit} then {weight} else 0)"));
    }
    terms.push("0".into());
    Ok(terms.join(" + "))
}

pub fn translate(source: &str, faq: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let other = syn::parse_file(faq).map_err(|e| e.to_string())?;
    check_selection(&file)?;
    let f = literal(&file, syn::Visibility::Inherited)?;
    let reference = literal(&other, parse_quote!(pub(in crate::hashlife)))?;
    // Reject even common changes to the stencil unless the shared importer
    // supports them. Its HOL definitions are installed before this projection.
    super::faq_fallback::literal_counts(reference)?;
    if f.sig != parse_quote!(fn literal(words: [u64;4], demand: CostDemand) -> Option<[[u64;2];2]>)
    {
        return Err("cost oracle signature".into());
    }
    let [header @ .., latent, factors, lanes, iteration, returned] = f.block.stmts.as_slice()
    else {
        return Err("physical oracle schedule".into());
    };
    let mut expected = reference.block.stmts[..5].to_vec();
    for stmt in &mut expected {
        CostChart.visit_stmt_mut(stmt);
    }
    let outer = body(iteration)?;
    if header != expected
        || *latent != parse_quote!(let latent = transform((6,6));)
        || *factors != parse_quote!(let mut factors = [[0_u64;2];2];)
        || *lanes != parse_quote!(let lanes = if demand.carry_sector { 4 } else { 32 };)
        || *outer.pat != parse_quote!(index)
        || *outer.expr != parse_quote!(0..lanes)
        || *returned != Stmt::Expr(parse_quote!(Some(factors)), None)
    {
        return Err("chart guard, latent transform or publication".into());
    }
    let [
        row,
        col,
        Stmt::Local(inlet),
        init,
        populate,
        ports,
        override_bit,
        ticks,
    ] = outer.body.stmts.as_slice()
    else {
        return Err("physical inlet schedule".into());
    };
    let reference_lane = &body(&reference.block.stmts[6])?.body.stmts;
    let mut expected_rows = reference_lane[2].clone();
    struct RenameRow;
    impl VisitMut for RenameRow {
        fn visit_ident_mut(&mut self, name: &mut syn::Ident) {
            if name == "row" {
                *name = parse_quote!(line);
            }
        }
    }
    RenameRow.visit_stmt_mut(&mut expected_rows);
    if *row != parse_quote!(let row = index / 8;)
        || *col != parse_quote!(let col = (index / 2) % 4;)
        || *init != reference_lane[1]
        || *populate != expected_rows
        || *ports
            != parse_quote! { for (position, value) in ports.into_iter().zip(inlet) {
                board[position.1][position.0] = value;
            } }
        || *override_bit
            != parse_quote! { if !demand.carry_sector {
                board[latent.1][latent.0] = index & 1 != 0;
            } }
    {
        return Err("literal packing or override".into());
    }
    let expr = &*inlet.init.as_ref().ok_or("inlet initializer")?.expr;
    if Stmt::Local(inlet.clone()) != parse_quote!(let inlet = #expr;) {
        return Err("inlet binding".into());
    }
    let Expr::If(branch) = expr else {
        return Err("inlet sector".into());
    };
    let [Stmt::Expr(yes, None)] = branch.then_branch.stmts.as_slice() else {
        return Err("carry input".into());
    };
    let Some((_, other)) = &branch.else_branch else {
        return Err("ordinary input".into());
    };
    let Expr::Block(block) = other.as_ref() else {
        return Err("ordinary block".into());
    };
    let [Stmt::Expr(no, None)] = block.block.stmts.as_slice() else {
        return Err("ordinary input".into());
    };
    if *expr != parse_quote!(if demand.carry_sector { #yes } else { #no }) {
        return Err("sector guard".into());
    }
    let mut stencil = body(&reference_lane[5])?.clone();
    stencil.body.stmts[3] = parse_quote! {
        if tick == 2 || tick == 4 {
            for (i,(x,y)) in marks.into_iter().enumerate() {
                factors[tick / 2 - 1][i] |= u64::from(board[y][x]) << index;
            }
        }
    };
    if *body(ticks)? != stencil {
        return Err("literal Life step or mark write".into());
    }
    let carry = assignment(yes)?;
    let latent = assignment(no)?;
    Ok(format!(
        r#"definition rust_monge_public_choice :: "bool \<Rightarrow> 'a option \<Rightarrow> 'b option \<Rightarrow> 'b option \<Rightarrow> ('b \<Rightarrow> 'c option) \<Rightarrow> ('c \<Rightarrow> 'a option) \<Rightarrow> 'a option" where
  "rust_monge_public_choice requested result chart sample literal exact =
    (case (if requested then result else None) of
       Some v \<Rightarrow> Some v
     | None \<Rightarrow> Option.bind (case chart of Some w \<Rightarrow> Some w | None \<Rightarrow> sample)
         (\<lambda>w. Option.bind (literal w) exact))"
definition rust_monge_iteration where
  "rust_monge_iteration requested sample literal exact state reply =
    Option.bind state (\<lambda>(chart,previous).
      map_option (\<lambda>value.
        (if requested \<and> reply \<noteq> None then chart else
           (case chart of Some w \<Rightarrow> Some w | None \<Rightarrow> sample), Some value))
        (rust_monge_public_choice requested reply chart sample literal exact))"
definition rust_monge_replay where
  "rust_monge_replay requested sample literal exact replies =
    foldl (rust_monge_iteration requested sample literal exact) (Some (None,None)) replies"
definition rust_monge_assignment :: "bool \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_monge_assignment carry i = (if carry then {carry} else {latent})"
definition rust_monge_literal_factor :: "bool \<Rightarrow> (nat \<Rightarrow> bool) \<Rightarrow> 64 word" where
  "rust_monge_literal_factor carry observed =
    foldl (OR) 0 (map (\<lambda>i. if observed i then push_bit i 1 else 0)
      [0..<(if carry then 4 else 32)])"
definition rust_monge_literal_board where
  "rust_monge_literal_board carry frame words i =
    (let b = rust_literal_board frame words (rust_monge_assignment carry i)
     in if carry then b else b(map_prod int int (rust_literal_transform frame (6,6)) := bit i 0))"
"#
    ))
}

// Check the request-local state, iteration and final extraction. The callbacks
// remain fallible. An existing chart bypasses sampling on a later miss.
fn check_selection(file: &syn::File) -> Result<(), String> {
    let mut functions = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "measure" => Some(f),
        _ => None,
    });
    let measure = functions.next().ok_or("missing cost workload")?;
    if functions.next().is_some() || !measure.attrs.is_empty() {
        return Err("ambiguous or conditional cost workload".into());
    }
    let mut loops = measure
        .block
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(index, s)| {
            body(s)
                .ok()
                .filter(|f| *f.expr == parse_quote!(0..repetitions.max(1)))
                .map(|f| (index, f))
        });
    let (index, iteration) = loops.next().ok_or("missing cost selection")?;
    let declarations: syn::Block = parse_quote!({
        let mut chart = None;
        let mut result = None;
        let mut optimized = false;
        let mut successful = 0_u32;
        let (mut reads, mut factors, mut probes, mut work) = (0, 0, 0, 0);
    });
    let start = index
        .checked_sub(declarations.stmts.len())
        .ok_or("missing chart initialization")?;
    let published: Stmt = parse_quote!(let result = result.ok_or("missing result")?;);
    if measure.block.stmts[start..index] != declarations.stmts
        || measure.block.stmts.get(index + 1) != Some(&published)
    {
        return Err("cost chart lifetime or final publication".into());
    }
    let [admitted, Stmt::Local(value), publish] = iteration.body.stmts.as_slice() else {
        return Err("cost selection structure".into());
    };
    let expr = &*value.init.as_ref().ok_or("cost initializer")?.expr;
    let Expr::Match(choice) = expr else {
        return Err("cost choice".into());
    };
    let [hit, miss] = choice.arms.as_slice() else {
        return Err("cost choice arms".into());
    };
    if loops.next().is_some()
        || *iteration.pat != parse_quote!(_)
        || *admitted
            != parse_quote! { let admitted = requested.then(|| session.try_monge_four_tick(requested, true, origin, demand, budget)).flatten(); }
        || Stmt::Local(value.clone()) != parse_quote!(let value = #expr;)
        || !choice.attrs.is_empty()
        || *choice.expr != parse_quote!(admitted)
        || *hit
            != parse_quote! { Some(value) => {
                     optimized |= value.certified;
                     successful += u32::from(value.certified);
                     reads += value.source_reads;
                     factors += value.life_factors;
                     probes += value.probes;
                     work += value.work_bound;
                     value
            } }
        || *miss
            != parse_quote! { None => {
                if chart.is_none() {
                    chart = Some(super::faq_four_tick::sample_chart(&session, origin)?);
                }
                let output = literal(chart.ok_or("chart unavailable")?, demand).ok_or("demand refused")?;
                monge_four_tick::exact_result(demand, output).ok_or("invalid ordering")?
            } }
        || *publish != parse_quote!(result = Some(value);)
    {
        return Err("changed solver selection, literal fallback or publication".into());
    }
    Ok(())
}
