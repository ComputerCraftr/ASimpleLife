//! Exact retry control projection; garbage collection and the scheduler are opaque.
use super::gc_reserved::method;
use syn::{
    Expr, Stmt, parse_quote,
    visit::{self, Visit},
};

#[derive(Debug, Default)]
struct BindingAudit {
    bindings: [usize; 3],
    uses: [usize; 3],
    writes: usize,
    bad: bool,
}

fn tracked(name: &str) -> Option<usize> {
    ["step_exp", "desired_step_exp", "retry_step_cap"]
        .iter()
        .position(|item| *item == name)
}

impl<'ast> Visit<'ast> for BindingAudit {
    fn visit_pat_ident(&mut self, pat: &'ast syn::PatIdent) {
        if let Some(index) = tracked(&pat.ident.to_string()) {
            self.bindings[index] += 1;
        }
        visit::visit_pat_ident(self, pat);
    }
    fn visit_expr_assign(&mut self, expr: &'ast syn::ExprAssign) {
        if matches!(expr.left.as_ref(), Expr::Path(path) if path.path.is_ident("retry_step_cap")) {
            self.writes += 1;
            let expected: Expr =
                parse_quote!(retry_step_cap = self.pressure_retry_next_cap(step_exp));
            self.bad |= !matches!(expected, Expr::Assign(ref assignment) if expr == assignment);
        } else if matches!(expr.left.as_ref(), Expr::Path(path) if path.path.get_ident().is_some_and(|name| tracked(&name.to_string()).is_some()))
        {
            self.bad = true;
        }
        visit::visit_expr_assign(self, expr);
    }
    fn visit_expr_binary(&mut self, expr: &'ast syn::ExprBinary) {
        if matches!(
            expr.op,
            syn::BinOp::AddAssign(_)
                | syn::BinOp::SubAssign(_)
                | syn::BinOp::MulAssign(_)
                | syn::BinOp::DivAssign(_)
                | syn::BinOp::RemAssign(_)
                | syn::BinOp::BitXorAssign(_)
                | syn::BinOp::BitAndAssign(_)
                | syn::BinOp::BitOrAssign(_)
                | syn::BinOp::ShlAssign(_)
                | syn::BinOp::ShrAssign(_)
        ) && matches!(expr.left.as_ref(), Expr::Path(path) if path.path.get_ident().is_some_and(|name| tracked(&name.to_string()).is_some()))
        {
            self.bad = true;
        }
        visit::visit_expr_binary(self, expr);
    }
    fn visit_expr_path(&mut self, expr: &'ast syn::ExprPath) {
        if let Some(index) = expr
            .path
            .get_ident()
            .and_then(|id| tracked(&id.to_string()))
        {
            self.uses[index] += 1;
        }
        visit::visit_expr_path(self, expr);
    }
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        // Pin both opaque macros. Neither can mutate a retry binding.
        let expected: syn::Macro = parse_quote!(matches!(
            error,
            HashLifeAdvanceError::AllocationFailed { .. }
        ));
        let completion: syn::Macro = parse_quote!(debug_assert!(
            stop_after_segment || self.current_generation == requested_generation
        ));
        self.bad |= *mac != expected && *mac != completion;
    }
}

fn one_position(stmts: &[Stmt], expected: &Stmt) -> Result<usize, String> {
    let positions: Vec<_> = stmts
        .iter()
        .enumerate()
        .filter_map(|(i, item)| (item == expected).then_some(i))
        .collect();
    if let [position] = positions.as_slice() {
        Ok(*position)
    } else {
        Err("missing or duplicate retry statement".into())
    }
}

pub fn translate(retry: &str, session: &str) -> Result<String, String> {
    let retry = syn::parse_file(retry).map_err(|e| e.to_string())?;
    let session = syn::parse_file(session).map_err(|e| e.to_string())?;
    let module: syn::Item = parse_quote!(
        #[cfg(feature = "pressure-jump-backoff")]
        mod pressure_retry;
    );
    if !session.items.contains(&module) {
        return Err("retry feature gate".into());
    }
    let cap: syn::Block = parse_quote!({
        self.engine.allocation_lifetime.pressure_retries = self
            .engine
            .allocation_lifetime
            .pressure_retries
            .saturating_add(1);
        previous - 1
    });
    if method(&retry, "HashLifeSession", "pressure_retry_next_cap")? != cap.stmts {
        return Err("retry cap".into());
    }
    let admission: syn::Block = parse_quote!({
        self.engine.allocation_lifetime.pressure_denied
            && self.engine.at_gc_safepoint()
            && self.current_root.is_some()
            && self.engine.retained_roots.len() <= 1
    });
    if method(&retry, "HashLifeSession", "pressure_retry_is_admitted")? != admission.stmts {
        return Err("retry admission".into());
    }
    let cancelled: syn::Block = parse_quote!({
        self.engine
            .advance_cancellation
            .as_ref()
            .is_some_and(|tokens| {
                tokens
                    .iter()
                    .any(|token| token.load(std::sync::atomic::Ordering::Relaxed))
            })
            .then_some(HashLifeAdvanceError::Cancelled {
                starting_generation,
                requested_delta,
                completed_generations: self.current_generation - starting_generation,
                reached_generation: self.current_generation,
            })
    });
    if method(&retry, "HashLifeSession", "pressure_retry_cancellation")? != cancelled.stmts {
        return Err("retry cancellation".into());
    }
    let reclaim: syn::Block = parse_quote!({
        debug_assert!(self.engine.at_gc_safepoint());
        self.engine.active_jump_results.release_storage();
        self.engine.release_optional_cache_storage();
        if let Some(root) = self.current_root {
            self.engine.record_retained_root(root);
        } else {
            self.engine.retained_roots.clear();
        }
        let epoch = self.engine.arena_epoch;
        self.engine
            .maybe_garbage_collect_with_budget("root_changed", self.limits.hard_memory_bytes);
        self.current_root = self.engine.retained_roots.last().copied();
        if self.engine.arena_epoch != epoch {
            self.previous_root = self.current_root;
            self.checkpoint_epoch = self.checkpoint_epoch.wrapping_add(1);
            self.clear_cached_samples();
        }
        self.memory_budget.sync_retained(self.allocated_bytes());
    });
    if method(&retry, "HashLifeSession", "reclaim_failed_jump")? != reclaim.stmts {
        return Err("retry reclamation".into());
    }
    let inner = method(&session, "HashLifeSession", "advance_root_impl")?;
    let mut audit = BindingAudit::default();
    for stmt in inner {
        audit.visit_stmt(stmt);
    }
    if audit.bad || audit.bindings != [1, 2, 1] || audit.writes != 1 || audit.uses != [8, 3, 2] {
        return Err(format!("retry bindings or writes changed {audit:?}"));
    }
    let initial: Stmt = parse_quote!(#[cfg(feature = "pressure-jump-backoff")] let mut retry_step_cap = MAX_COORD_STEP_EXP;);
    if !inner.contains(&initial) {
        return Err("retry initial cap".into());
    }
    let Some(Stmt::Expr(Expr::While(loop_body), None)) = inner
        .iter()
        .find(|s| matches!(s, Stmt::Expr(Expr::While(_), None)))
    else {
        return Err("retry loop".into());
    };
    let cap: Stmt = parse_quote!(#[cfg(feature = "pressure-jump-backoff")] let desired_step_exp = desired_step_exp.min(retry_step_cap););
    let actual_step: Stmt =
        parse_quote!(let step_exp = desired_step_exp.min(level.saturating_sub(2)););
    if !loop_body.body.stmts.contains(&actual_step) {
        return Err("retry actual step".into());
    }
    if !loop_body.body.stmts.contains(&cap) {
        return Err("retry clamp".into());
    }
    let branch: Stmt = parse_quote!(if let Some(error) =
        self.take_segment_allocation_error(saved_segment, starting_generation, generations)
    {
        #[cfg(feature = "pressure-jump-backoff")]
        if !stop_after_segment
            && step_exp > 0
            && self.pressure_retry_is_admitted()
            && matches!(error, HashLifeAdvanceError::AllocationFailed { .. })
        {
            if let Some(cancelled) =
                self.pressure_retry_cancellation(starting_generation, generations)
            {
                return Err(cancelled);
            }
            #[cfg(feature = "future-memory-audit")]
            progress.report(self, "denied", segment_generation, step_exp);
            self.reclaim_failed_jump();
            #[cfg(feature = "future-memory-audit")]
            progress.report(self, "reclaimed", segment_generation, step_exp);
            if let Some(cancelled) =
                self.pressure_retry_cancellation(starting_generation, generations)
            {
                return Err(cancelled);
            }
            retry_step_cap = self.pressure_retry_next_cap(step_exp);
            continue;
        }
        return Err(error);
    });
    if !loop_body.body.stmts.contains(&branch) {
        return Err("retry transition".into());
    }
    let base: Stmt =
        parse_quote!(let desired_step_exp = remaining.trailing_zeros().min(MAX_COORD_STEP_EXP););
    let loop_stmts = &loop_body.body.stmts;
    let indices = [
        one_position(loop_stmts, &base)?,
        one_position(loop_stmts, &cap)?,
        one_position(loop_stmts, &actual_step)?,
        one_position(loop_stmts, &branch)?,
    ];
    if !indices.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err("retry statement order".into());
    }
    let initial_pos = one_position(inner, &initial)?;
    let loop_pos = inner
        .iter()
        .position(|s| matches!(s, Stmt::Expr(Expr::While(_), None)))
        .ok_or("missing retry loop")?;
    if initial_pos >= loop_pos {
        return Err("retry initial order".into());
    }
    Ok(r#"definition rust_backoff_admit :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_backoff_admit stop positive denied safe root unique = (\<not> stop \<and> positive \<and> denied \<and> safe \<and> root \<and> unique)"
definition rust_backoff_next :: "nat \<Rightarrow> nat" where "rust_backoff_next previous = previous - 1"
definition rust_backoff_step :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_backoff_step desired cap level = min (min desired cap) (level - 2)"
definition rust_retry_reload ::
  "nat list \<Rightarrow> 64 word \<Rightarrow> 64 word \<Rightarrow> 64 word \<Rightarrow> nat option \<Rightarrow> 'a option \<Rightarrow> 'b option
    \<Rightarrow> nat option \<times> nat option \<times> 64 word \<times> 'a option \<times> 'b option" where
  "rust_retry_reload retained old_epoch new_epoch checkpoint previous bounds sample =
    (let current = (if retained = [] then None else Some (last retained)) in
     if new_epoch \<noteq> old_epoch then (current,current,checkpoint+1,None,None)
     else (current,previous,checkpoint,bounds,sample))"
definition rust_backoff_continue :: "bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_backoff_continue cancelled_before cancelled_after = (\<not> cancelled_before \<and> \<not> cancelled_after)"
"#.to_owned())
}
