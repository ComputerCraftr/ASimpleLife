//! Source-linked eligibility and same-exponent payload for spatial projection.
use super::spatial_method::method;
use syn::{Expr, Stmt, parse_quote, visit::Visit};
#[derive(Default)]
struct Loops<'a> {
    found: Vec<&'a syn::ExprForLoop>,
}
impl<'ast> Visit<'ast> for Loops<'ast> {
    fn visit_expr_for_loop(&mut self, f: &'ast syn::ExprForLoop) {
        if *f.pat == parse_quote!((lane, discovered_task))
            && *f.expr == parse_quote!(batch[..batch_len].iter().enumerate())
        {
            self.found.push(f);
        }
        syn::visit::visit_expr_for_loop(self, f);
    }
}
#[derive(Default)]
struct ProjectedLocals<'a> {
    found: Vec<&'a syn::Local>,
}
impl<'ast> Visit<'ast> for ProjectedLocals<'ast> {
    fn visit_local(&mut self, local: &'ast syn::Local) {
        if local.pat == parse_quote!(mut projected) {
            self.found.push(local);
        }
        syn::visit::visit_local(self, local);
    }
}
pub fn translate(discovery: &str, spatial: &str, arena: &str) -> Result<String, String> {
    let discovery = syn::parse_file(discovery).map_err(|e| e.to_string())?;
    let spatial = syn::parse_file(spatial).map_err(|e| e.to_string())?;
    let arena = syn::parse_file(arena).map_err(|e| e.to_string())?;
    let advance = method(&discovery, "advance_power_of_two_recursive_in_scope")?;
    if !advance
        .block
        .stmts
        .contains(&parse_quote!(let level = self.node_columns.level(root_node) as usize;))
    {
        return Err("root level provenance".into());
    }
    let generic: syn::Generics = parse_quote!(<const SPATIAL: bool>);
    if advance.sig.generics != generic {
        return Err("spatial const specialization".into());
    }
    let caller = method(&arena, "advance_power_of_two_recursive_impl")?;
    let expected_caller: syn::Block = parse_quote!({
        self.with_transient_allocation_scope(|engine| {
            if engine.future_state.h2_guard_enabled()
                && let Some(result) = engine.try_h2_empty_crop(root_node, root_step_exp)
            {
                return result;
            }
            if let Some(result) = engine.cached_jump_result((root_node, root_step_exp)) {
                if engine.poll_advance_cancellation() {
                    return engine.dead_leaf;
                }
                return result;
            }
            if engine.poll_advance_cancellation() {
                return engine.dead_leaf;
            }
            #[cfg(all(feature = "authoritative-d4", feature = "packed-leaf"))]
            if let Some(result) = engine.try_periodic_dense_empty(root_node, root_step_exp) {
                return result;
            }
            if cfg!(feature = "spatial-jump") && engine.node_columns.level(root_node) >= 16 {
                engine.advance_power_of_two_recursive_in_scope::<true>(root_node, root_step_exp)
            } else {
                engine.advance_power_of_two_recursive_in_scope::<false>(root_node, root_step_exp)
            }
        })
    });
    if caller.block != expected_caller {
        return Err("spatial specialization call site".into());
    }
    let mut projected_locals = ProjectedLocals::default();
    projected_locals.visit_block(&advance.block);
    let expected: Stmt = parse_quote!(let mut projected = [batch[0]; SIMD_BATCH_LANES];);
    let Stmt::Local(expected_local) = expected else {
        return Err("expected a buffer declaration".into());
    };
    if projected_locals.found.as_slice() != [&expected_local] {
        return Err("projected buffer eligibility".into());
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
    let expected_guard: Stmt =
        parse_quote!(if SPATIAL && discovered_step_exp <= discovered_level - 3 {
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
    let expected_record: Expr = parse_quote!(RecursiveParentBatchRecord {
        discovered,
        next_exp: discovered_step_exp - 1,
        overlaps: [NodeId::ZERO; 9],
        child_arena_start: 0,
        child_arena_len: 0,
    });
    if push.args[1] != expected_record {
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
        for (mut record, task) in records.into_iter().zip(projected.iter()) {
            record.physical_to_owner = self.step0_physical_to_owner(*task);
            #[cfg(feature = "future-memory-audit")]
            if task.key.symmetry_admitted {
                self.stats.scheduler.frames.projected_physical_lanes += 1;
                self.stats.scheduler.frames.projected_nonidentity_lanes +=
                    usize::from(record.physical_to_owner != Symmetry::Identity);
            }
            #[cfg(all(test, feature = "spatial-jump"))]
            if task.key.symmetry_admitted && record.physical_to_owner != Symmetry::Identity {
                PROJECTED_PHYSICAL.set(PROJECTED_PHYSICAL.get() + 1);
            }
            let Some(task_id) = self.claim_recursive_task_slot(state.tasks, state.task_keys) else {
                return false;
            };
            record.payload = SimdProvisionalPayload::PhaseOne {
                source_task_id: task_id, // Preserve source punctuation.
                next_exp: record.cache_key.step_exp,
            };
            if !self.try_push_transient(candidates, record) {
                return false;
            }
            #[cfg(any(test, feature = "experimental-future"))]
            {
                self.stats.scheduler.frames.projected_lanes += 1;
            }
            self.stats.scheduler.scheduler_tasks += 1;
        }
        self.flush_recursive_kernel_candidates(false, candidates, state);
        !self.allocation_failed()
    });
    if helper.block != expected {
        return Err("same-exponent spatial helper".into());
    }
    Ok(r#"definition rust_spatial_eligible :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_spatial_eligible feature root_level discovered_level exponent = (feature \<and> root_level \<ge> 16 \<and> exponent \<le> discovered_level - 3)"
definition rust_spatial_child_exp :: "nat \<Rightarrow> nat" where "rust_spatial_child_exp exponent = exponent"
"#.into())
}
