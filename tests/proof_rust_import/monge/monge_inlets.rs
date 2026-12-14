//! Decode the packed inlet assignments at the two actual observe calls.
use super::monge_schedule::binding;
use syn::{Expr, Item, Stmt, parse_quote, visit_mut::VisitMut};

fn normalize_order(function: &syn::ItemFn) -> Result<syn::ItemFn, String> {
    let Some(syn::FnArg::Typed(input)) = function.sig.inputs.first() else {
        return Err("order argument".into());
    };
    let syn::Pat::Ident(input) = &*input.pat else {
        return Err("order argument pattern".into());
    };
    let [Stmt::Local(local), Stmt::Expr(Expr::ForLoop(loop_), _), ..] =
        function.block.stmts.as_slice()
    else {
        return Err("order loop shape".into());
    };
    let syn::Pat::Ident(local) = &local.pat else {
        return Err("order bitmap pattern".into());
    };
    let syn::Pat::Ident(item) = &*loop_.pat else {
        return Err("order item pattern".into());
    };
    let names = [
        input.ident.to_string(),
        local.ident.to_string(),
        item.ident.to_string(),
    ];
    if names
        .iter()
        .any(|name| matches!(name.as_str(), "u8" | "valid_order"))
        || names[0] == names[1]
        || names[0] == names[2]
        || names[1] == names[2]
    {
        return Err("shadowed or reserved order binding".into());
    }
    struct Rename([String; 3]);
    impl VisitMut for Rename {
        fn visit_ident_mut(&mut self, ident: &mut syn::Ident) {
            if let Some(index) = self.0.iter().position(|name| *ident == name.as_str()) {
                *ident = syn::Ident::new(["order", "used", "item"][index], ident.span());
            }
        }
    }
    let mut normalized = function.clone();
    Rename(names).visit_item_fn_mut(&mut normalized);
    Ok(normalized)
}

fn word(e: &Expr) -> Result<u64, String> {
    if *e == parse_quote!(u64::MAX) {
        return Ok(u64::MAX);
    }
    if let Expr::Lit(l) = e
        && l.attrs.is_empty()
        && let syn::Lit::Int(i) = &l.lit
        && matches!(i.suffix(), "" | "u64")
    {
        return i.base10_parse().map_err(|e| e.to_string());
    }
    Err("unsupported inlet mask".into())
}

fn masks(stmt: &Stmt) -> Result<String, String> {
    let Stmt::Local(l) = stmt else {
        return Err("missing inlet binding".into());
    };
    let (name, Expr::Array(a)) = binding(l, false)? else {
        return Err("inlet array".into());
    };
    if name != "ports" || !a.attrs.is_empty() || a.elems.len() != 6 {
        return Err("expected six ports".into());
    }
    Ok(a.elems
        .iter()
        .map(|e| word(e).map(|n| n.to_string()))
        .collect::<Result<Vec<_>, _>>()?
        .join(", "))
}

fn observation(stmt: &Stmt, values: &Stmt, carry: bool) -> Result<(), String> {
    let latent: Expr = if carry {
        parse_quote!(None)
    } else {
        parse_quote!(Some(((6, 6), latent)))
    };
    let mask: Expr = if carry {
        parse_quote!(0xf)
    } else {
        parse_quote!(u64::from(u32::MAX))
    };
    if *stmt
        != parse_quote!(let observation = faq_four_tick::observe(demand.chart, budget, ports, #latent, read)?;)
        || *values
            != parse_quote!(let values = observation.values.map(|row| row.map(|mask| mask & #mask));)
    {
        return Err("changed physical inlet, latent position or output mask".into());
    }
    Ok(())
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut fs = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == "solve" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("missing Monge solve")?;
    if fs.next().is_some()
        || !super::monge::experimental_cfg(&f.attrs)
        || file.attrs.iter().any(|a| !a.path().is_ident("doc"))
    {
        return Err("ambiguous Monge solve".into());
    }
    let [
        guard,
        Stmt::Expr(Expr::If(branch), None),
        ports,
        Stmt::Local(latent),
        observe,
        values,
        result,
        reads,
        factors,
        work,
        returned,
    ] = f.block.stmts.as_slice()
    else {
        return Err("unexpected solve body".into());
    };
    let [
        carry_guard,
        carry_ports,
        carry_observe,
        carry_values,
        carry_result,
        carry_reads,
        carry_factors,
        carry_work,
        carry_returned,
    ] = branch.then_branch.stmts.as_slice()
    else {
        return Err("unexpected carry body".into());
    };
    let (name, expr) = binding(latent, false)?;
    if name != "latent"
        || !branch.attrs.is_empty()
        || branch.else_branch.is_some()
        || *branch.cond != parse_quote!(demand.carry_sector)
    {
        return Err("changed sector".into());
    }
    if *guard
        != parse_quote! {
            if !valid_order(demand.rows) || !valid_order(demand.columns) { return None; }
        }
        || *carry_guard
            != parse_quote! {
                if demand.rows != [0, 1, 2, 3] || demand.columns != [0, 1, 2, 3] { return None; }
            }
        || *result
            != parse_quote! {
                let mut result = summarize(demand, values, guarded).or_else(|| summarize(demand, values, false))?;
            }
        || *carry_result
            != parse_quote! {
                let mut result = summarize_carry(demand, values, guarded).or_else(|| summarize_carry(demand, values, false))?;
            }
        || *reads != parse_quote!(result.source_reads = observation.source_reads;)
        || *factors != parse_quote!(result.life_factors = observation.factors;)
        || *work != parse_quote!(result.work_bound = observation.work_bound;)
        || *returned != syn::Stmt::Expr(parse_quote!(Some(result)), None)
        || *carry_reads != *reads
        || *carry_factors != *factors
        || *carry_work != *work
        || *carry_returned != parse_quote!(return Some(result);)
    {
        return Err("changed Monge caller guard, fallback, or publication".into());
    }
    observation(observe, values, false)?;
    observation(carry_observe, carry_values, true)?;
    let ordinary = masks(ports)?;
    let carried = masks(carry_ports)?;
    let latent = word(expr)?;
    Ok(format!(
        r#"definition rust_monge_ports :: "bool \<Rightarrow> 64 word list" where
  "rust_monge_ports carry = (if carry then [{carried}] else [{ordinary}])"
definition rust_monge_latent :: "bool \<Rightarrow> ((nat \<times> nat) \<times> 64 word) option" where
  "rust_monge_latent carry = (if carry then None else Some ((6,6),{latent}))"
"#
    ))
}

// Extract the two accepted summary forms. Mutating a selected field,
// closure, carry time, fallback or tie comparison must break import.
fn summary<'a>(file: &'a syn::File, name: &str) -> Result<&'a [Stmt], String> {
    let mut matches = file.items.iter().filter_map(|it| match it {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = matches.next().ok_or("missing summary")?;
    if name == "summarize" {
        super::monge::guarded_rows(f)?;
    }
    let id = &f.sig.ident;
    let mut sig = f.sig.clone();
    if sig.inputs.trailing_punct() {
        sig.inputs.pop_punct();
    }
    if matches.next().is_some()
        || !super::monge::experimental_cfg(&f.attrs)
        || sig
            != parse_quote!(fn #id(demand:CostDemand,factors:[[u64;2];2],require_monge:bool)->Option<CostResult>)
    {
        return Err("unsupported Monge result signature".into());
    }
    let Some(Stmt::Expr(Expr::Call(call), None)) = f.block.stmts.last() else {
        return Err("missing result".into());
    };
    let Some(Expr::Struct(value)) = call.args.first() else {
        return Err("missing result structure".into());
    };
    if !call.attrs.is_empty()
        || call.args.len() != 1
        || *call.func != parse_quote!(Some)
        || !value.attrs.is_empty()
        || !value.path.is_ident("CostResult")
        || value.rest.is_some()
        || value.qself.is_some()
    {
        return Err("unsupported result constructor".into());
    }
    let carry = name == "summarize_carry";
    let fields: [(&str, Expr); 6] = [
        ("min_cost", parse_quote!(minimum)),
        ("witnesses", parse_quote!(witnesses)),
        ("factors", parse_quote!(factors)),
        ("certified", parse_quote!(require_monge)),
        (
            "row_minima",
            if carry {
                parse_quote!([0; 4])
            } else {
                parse_quote!(rows.map(|index| demand.columns[usize::from(index)]))
            },
        ),
        (
            "carry_minors",
            if carry {
                parse_quote!(Some(minors))
            } else {
                parse_quote!(None)
            },
        ),
    ];
    for (key, expr) in fields {
        if !value.fields.iter().any(|f| {
            f.attrs.is_empty()
                && matches!(&f.member,syn::Member::Named(n) if n==key)
                && f.expr == expr
        }) {
            return Err(format!("changed Monge result field {key}"));
        }
    }
    Ok(&f.block.stmts)
}

fn carry_minor(expr: &Expr) -> Result<String, String> {
    let term = |e: &Expr| -> Result<String, String> {
        let Expr::Try(t) = e else {
            return Err("unchecked carry cost".into());
        };
        let Expr::Call(c) = &*t.expr else {
            return Err("carry cost".into());
        };
        if !c.attrs.is_empty()
            || !t.attrs.is_empty()
            || *c.func != parse_quote!(cost)
            || c.args.len() != 1
        {
            return Err("carry operands".into());
        }
        let i = word(&c.args[0])?;
        if i >= 4 {
            return Err("carry shift".into());
        }
        Ok(format!("int (cost {i})"))
    };
    let mut current = expr;
    let mut operators = Vec::with_capacity(3);
    for _ in 0..3 {
        let Expr::Binary(b) = current else {
            return Err("missing carry minor operand".into());
        };
        if !b.attrs.is_empty() {
            return Err("configured minor".into());
        }
        let sign = match b.op {
            syn::BinOp::Add(_) => "+",
            syn::BinOp::Sub(_) => "-",
            _ => return Err("carry minor operator".into()),
        };
        operators.push((sign, term(&b.right)?));
        current = &b.left;
    }
    Ok(operators
        .into_iter()
        .rev()
        .fold(term(current)?, |lhs, (sign, rhs)| {
            format!("({lhs} {sign} {rhs})")
        }))
}

pub fn summaries(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut exact = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "exact_result" => Some(f),
        _ => None,
    });
    let expected_exact: syn::ItemFn = parse_quote! {
        #[cfg(any(test, feature = "experimental-future"))]
        pub(in crate::hashlife) fn exact_result(
            demand: CostDemand,
            factors: [[u64; 2]; 2],
        ) -> Option<CostResult> {
            if demand.carry_sector {
                summarize_carry(demand, factors, false)
            } else {
                summarize(demand, factors, false)
            }
        }
    };
    if exact.next() != Some(&expected_exact) || exact.next().is_some() {
        return Err("changed exact fallback".into());
    }
    // This is a fail-closed lowering of this exact bitmap loop to a set of
    // seen indices. Its bitmap-to-set interpretation is part of the trusted
    // importer; the HOL invariant checks the resulting finite loop.
    let mut orders = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "valid_order" => Some(f),
        _ => None,
    });
    let order = orders.next().ok_or("missing order validator")?;
    let expected: syn::ItemFn = parse_quote! {
        #[cfg(any(test, feature = "experimental-future"))]
        fn valid_order(order: [u8; 4]) -> bool {
            let mut used = 0_u8;
            for item in order {
                if item >= 4 || used & (1 << item) != 0 { return false; }
                used |= 1 << item;
            }
            true
        }
    };
    if orders.next().is_some() || normalize_order(order)? != expected {
        return Err("unsupported order validator".into());
    }
    let [
        order,
        weights,
        Stmt::Local(minor),
        minors,
        guard,
        costs,
        minimum,
        flags,
        _,
    ] = summary(&file, "summarize_carry")?
    else {
        return Err("carry summary shape".into());
    };
    let (name, Expr::Closure(c)) = binding(minor, false)? else {
        return Err("minor closure".into());
    };
    let Expr::Block(body) = &*c.body else {
        return Err("minor body".into());
    };
    let [cost, Stmt::Expr(Expr::Call(v), None)] = body.block.stmts.as_slice() else {
        return Err("minor evaluation".into());
    };
    if name != "minor"
        || *order
            != parse_quote!(
                if demand.rows != [0, 1, 2, 3] || demand.columns != [0, 1, 2, 3] {
                    return None;
                }
            )
        || *weights != parse_quote!(let weights=demand.chart.weights;)
        || !c.attrs.is_empty()
        || c.capture.is_some()
        || c.asyncness.is_some()
        || c.constness.is_some()
        || c.lifetimes.is_some()
        || !matches!(c.output, syn::ReturnType::Default)
        || c.inputs.len() != 1
        || !matches!(&c.inputs[0], syn::Pat::Type(t) if t.attrs.is_empty() && *t.pat == parse_quote!(time) && *t.ty == parse_quote!(usize))
        || !body.attrs.is_empty()
        || body.label.is_some()
        || !v.attrs.is_empty()
        || v.args.len() != 1
        || *v.func != parse_quote!(Some)
        || *cost
            != parse_quote!(let cost=|i|i16::try_from(completion_cost(factors[time],weights,i)).ok();)
        || *minors != parse_quote!(let minors=[minor(0)?,minor(1)?];)
        || *guard
            != parse_quote!(if require_monge && minors[1] > 0 {
                return None;
            })
        || *costs
            != parse_quote!(let costs=std::array::from_fn::<_,4,_>(|i|completion_cost(factors[1],weights,i));)
        || *minimum != parse_quote!(let minimum=*costs.iter().min()?;)
        || *flags
            != parse_quote!(let witnesses=costs.into_iter().enumerate().fold(0_u32,|mask,(index,cost)|{mask | (u32::from(cost==minimum)<<index)});)
    {
        return Err("changed carry guard or witness fold".into());
    }
    let curvature = carry_minor(&v.args[0])?;
    let [
        order,
        out,
        weights,
        cell,
        _,
        _,
        Stmt::Local(rows),
        min,
        _,
        _,
        _,
    ] = summary(&file, "summarize")?
    else {
        return Err("ordinary summary shape".into());
    };
    if *order
        != parse_quote!(
            if !valid_order(demand.rows) || !valid_order(demand.columns) {
                return None;
            }
        )
        || *out != parse_quote!(let output=factors[1];)
        || *weights != parse_quote!(let weights=demand.chart.weights;)
        || binding(rows, false)?.0 != "rows"
        || *cell
            != parse_quote!(let cell=|row:usize,col:usize|{
            let a=usize::from(demand.rows[row]);
            let b=usize::from(demand.columns[col]);
            eliminate(completion_cost(output,weights,lane(a,b,0)),completion_cost(output,weights,lane(a,b,1)),).0
        };)
        || *min
            != parse_quote!(let minimum=rows.into_iter().enumerate().map(|(row,col)|cell(row,usize::from(col))).min()?;)
    {
        return Err("changed ordered receiver projection".into());
    }
    Ok(format!(
        r#"fun rust_monge_order_loop :: "nat list \<Rightarrow> nat set \<Rightarrow> bool" where
  "rust_monge_order_loop [] used = True"
| "rust_monge_order_loop (item # rest) used =
    (item < 4 \<and> item \<notin> used \<and> rust_monge_order_loop rest (insert item used))"
definition rust_monge_valid_order :: "nat list \<Rightarrow> bool" where
  "rust_monge_valid_order order = (length order = 4 \<and> rust_monge_order_loop order {{}})"
definition rust_monge_caller :: "bool \<Rightarrow> nat list \<Rightarrow> nat list \<Rightarrow> 'a option \<Rightarrow> ('a \<Rightarrow> bool \<Rightarrow> 'b option) \<Rightarrow> 'b option" where
  "rust_monge_caller carry rows cols observation summarize =
    (if \<not> rust_monge_valid_order rows \<or> \<not> rust_monge_valid_order cols \<or>
      (carry \<and> (rows \<noteq> [0,1,2,3] \<or> cols \<noteq> [0,1,2,3])) then None
     else case observation of None \<Rightarrow> None | Some values \<Rightarrow> rust_monge_attempt carry (summarize values))"
definition rust_monge_exact :: "bool \<Rightarrow> (bool \<Rightarrow> 'a option) \<Rightarrow> (bool \<Rightarrow> 'a option) \<Rightarrow> 'a option" where
  "rust_monge_exact carry small full = (if carry then small False else full False)"
definition rust_monge_minor :: "(nat \<Rightarrow> nat) \<Rightarrow> int" where
  "rust_monge_minor cost = {curvature}"
definition rust_monge_carry_summary :: "(nat \<Rightarrow> nat) \<Rightarrow> bool \<Rightarrow> (nat \<times> nat set) option" where
  "rust_monge_carry_summary cost guard =
    (if guard \<and> rust_monge_minor cost > 0 then None else
       let m = Min (cost ` {{0..<4}}) in Some (m, {{i. i < 4 \<and> cost i = m}}))"
definition rust_monge_cell :: "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_monge_cell cost rows cols r c =
    (let k = (rows r * 4 + cols c) * 2 in fst (rust_monge_eliminate (cost k) (cost (k+1))))"
definition rust_monge_row_cost :: "(nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> nat list \<Rightarrow> nat" where
  "rust_monge_row_cost cell winners = Min ((\<lambda>r. cell r (winners ! r)) ` {{0..<4}})"
definition rust_monge_summary :: "(nat \<Rightarrow> nat) \<Rightarrow> nat list \<Rightarrow> nat list \<Rightarrow> bool \<Rightarrow> (nat \<times> nat set \<times> nat list \<times> bool) option" where
  "rust_monge_summary cost rows cols guard =
    (if \<not> rust_monge_valid_order rows \<or> \<not> rust_monge_valid_order cols then None else
      let cell = rust_monge_cell cost ((!) rows) ((!) cols);
          scan = (\<lambda>r lo hi. fst (rust_monge_scan cell r lo hi))
      in if guard \<and> \<not> rust_monge_certify cell then None else
         let selected = (if guard then rust_monge_schedule scan else rust_monge_full scan)
         in Some (rust_monge_row_cost cell selected, rust_monge_witnesses cost,
                   map ((!) cols) selected, guard))"
"#
    ))
}
