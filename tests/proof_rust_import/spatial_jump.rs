//! Source-linked eligibility and same-exponent payload for spatial projection.
use syn::{Expr, ImplItem, Item, Stmt, parse_quote, visit::Visit};
fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut found = file.items.iter().filter_map(|item| match item { Item::Impl(i) if i.trait_.is_none() && matches!(i.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine")) => Some(&i.items), _ => None }).flatten().filter_map(|item| match item { ImplItem::Fn(f) if f.sig.ident == name => Some(f), _ => None });
    let f = found.next().ok_or_else(|| format!("missing {name}"))?;
    if found.next().is_some() {
        return Err(format!("ambiguous {name}"));
    }
    Ok(f)
}
#[derive(Default)]
struct Loops<'a> {
    found: Vec<&'a syn::ExprForLoop>,
}
impl<'ast> Visit<'ast> for Loops<'ast> {
    fn visit_expr_for_loop(&mut self, f: &'ast syn::ExprForLoop) {
        if *f.expr == parse_quote!(batch[..batch_len].iter().enumerate()) {
            self.found.push(f);
        }
        syn::visit::visit_expr_for_loop(self, f);
    }
}
pub fn translate(discovery: &str, spatial: &str) -> Result<String, String> {
    let discovery = syn::parse_file(discovery).map_err(|e| e.to_string())?;
    let spatial = syn::parse_file(spatial).map_err(|e| e.to_string())?;
    let advance = method(&discovery, "advance_power_of_two_recursive_in_scope")?;
    if !advance
        .block
        .stmts
        .contains(&parse_quote!(let level = self.node_columns.level(root_node) as usize;))
    {
        return Err("root level provenance".into());
    }
    let mut loops = Loops::default();
    loops.visit_block(&advance.block);
    if loops.found.len() != 1 {
        return Err("discovery lane loop".into());
    }
    let statements = &loops.found[0].body.stmts;
    if !statements.contains(&parse_quote!(let discovered_step_exp = canonical_task.step_exp;))
        || !statements.contains(
            &parse_quote!(let discovered_level = self.node_columns.level(discovered_node);),
        )
        || !statements.contains(&parse_quote!(assert!(discovered_level >= 2);))
    {
        return Err("discovered level or exponent provenance".into());
    }
    let expected_guard: Stmt = parse_quote!(if cfg!(feature = "spatial-jump")
        && level >= 16
        && discovered_step_exp <= discovered_level - 3
    {
        if !projected[..projected_count]
            .iter()
            .any(|item| item.key == canonical_task)
        {
            projected[projected_count] = discovered;
            projected_count += 1;
        }
        continue;
    });
    let i = statements
        .iter()
        .position(|s| *s == expected_guard)
        .ok_or("spatial eligibility")?;
    let Some(Stmt::Expr(Expr::If(zero), None)) = i.checked_sub(1).and_then(|n| statements.get(n))
    else {
        return Err("preceding zero exponent fallback".into());
    };
    if *zero.cond != parse_quote!(discovered_step_exp == 0)
        || zero.else_branch.is_some()
        || zero.then_branch.stmts.last() != Some(&parse_quote!(continue;))
    {
        return Err("zero exponent does not bypass projection".into());
    }
    let Some(Stmt::Expr(Expr::If(fallback), None)) = statements.get(i + 1) else {
        return Err("missing regular recursive fallback".into());
    };
    let Expr::Unary(neg) = fallback.cond.as_ref() else {
        return Err("fallback guard".into());
    };
    let Expr::MethodCall(push) = neg.expr.as_ref() else {
        return Err("fallback push".into());
    };
    if !matches!(neg.op, syn::UnOp::Not(_))
        || *push.receiver != parse_quote!(self)
        || push.method != "try_push_transient"
        || push.args.len() != 2
        || push.args[0] != parse_quote!(&mut parent_records)
        || fallback.else_branch.is_some()
        || fallback.then_branch.stmts != [parse_quote!(return self.dead_leaf;)]
    {
        return Err("fallback push guard".into());
    }
    let Expr::Struct(record) = &push.args[1] else {
        return Err("fallback record".into());
    };
    let expected_record: Expr = parse_quote!(RecursiveParentBatchRecord {
        discovered,
        next_exp: discovered_step_exp - 1,
        canonical_structural: canonical_task.structural,
        canonical_fingerprint: canonical_task.structural.fingerprint(),
        overlaps: [NodeId::ZERO; 9],
        child_arena_start: 0,
        child_arena_len: 0,
    });
    if *record
        != match expected_record {
            Expr::Struct(r) => r,
            _ => unreachable!(),
        }
    {
        return Err("regular recursive fallback changed".into());
    }
    let helper = method(&spatial, "schedule_spatial_batch")?;
    let expected: syn::Block = parse_quote!({
        debug_assert!(candidates.is_empty());
        #[cfg(all(test, feature = "spatial-jump"))]
        PROJECTED.set(PROJECTED.get() + projected.len());
        let Some(records) = self.build_step0_provisional_records_staged(projected) else {
            return false;
        };
        for mut record in records.into_iter().take(projected.len()) {
            let task_id = state.tasks.len();
            record.payload = SimdProvisionalPayload::PhaseOne {
                source_task_id: task_id, // Preserve source punctuation.
                next_exp: record.cache_key.step_exp,
            };
            if !self.try_push_transient(state.tasks, None)
                || !self.try_push_transient(state.task_keys, None)
                || !self.try_push_transient(candidates, record)
            {
                return false;
            }
            self.stats.scheduler.scheduler_tasks += 1;
        }
        self.flush_recursive_kernel_candidates(false, candidates, state);
        !self.allocation_failed()
    });
    if *helper.block != expected {
        return Err("same-exponent spatial helper".into());
    }
    Ok(r#"definition rust_spatial_eligible :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_spatial_eligible feature root_level discovered_level exponent = (feature \<and> root_level \<ge> 16 \<and> exponent \<le> discovered_level - 3)"
definition rust_spatial_child_exp :: "nat \<Rightarrow> nat" where "rust_spatial_child_exp exponent = exponent"
"#.into())
}
