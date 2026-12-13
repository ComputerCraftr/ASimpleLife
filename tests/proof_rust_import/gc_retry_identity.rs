//! Source projections for retry admission and retained-root identity.
use super::gc_reserved::method;
use quote::ToTokens;
use syn::{Expr, Item, Stmt, parse_quote};

pub fn translate(
    memory: &str,
    lifetime: &str,
    growth: &str,
    session: &str,
    gc: &str,
) -> Result<String, String> {
    let parse = |s| syn::parse_file(s).map_err(|e| e.to_string());
    let memory = parse(memory)?;
    let lifetime = parse(lifetime)?;
    let growth = parse(growth)?;
    let session = parse(session)?;
    let gc = parse(gc)?;
    let begin = method(&memory, "HashLifeEngine", "begin_allocation_transaction")?;
    let reset: Stmt = parse_quote!(
        #[cfg(feature = "pressure-jump-backoff")]
        {
            self.allocation_lifetime.pressure_denied = false;
        }
    );
    if !begin.contains(&reset) {
        return Err("pressure reset".into());
    }
    let flag: syn::Block = parse_quote!({
        #[cfg(feature = "pressure-jump-backoff")]
        {
            self.allocation_lifetime.pressure_denied = true;
        }
    });
    if method(&lifetime, "HashLifeEngine", "note_budget_denial")? != flag.stmts {
        return Err("pressure flag".into());
    }
    let transient: syn::Block = parse_quote!({
        if self.allocation_failed() {
            return false;
        }
        let retained = wide_allocated_bytes(self.allocated_bytes());
        let Some(projected) = retained
            .checked_add(self.allocation_transient_reserved)
            .and_then(|used| used.checked_add(bytes))
        else {
            return self.reject_allocation(u128::MAX);
        };
        if projected > self.allocation_hard_limit {
            if !self.scheduler_active {
                self.note_budget_denial();
                return self.reject_allocation(bytes);
            }
            if !self.ensure_mandatory_reservation(bytes) {
                self.note_budget_denial();
                return false;
            }
        }
        self.record_reservation_bound(bytes);
        self.allocation_transient_reserved += bytes;
        true
    });
    if method(&memory, "HashLifeEngine", "reserve_transient_bytes")? != transient.stmts {
        return Err("transient budget provenance".into());
    }
    let mandatory_guards: [(&str, Expr); 2] = [
        (
            "prepare_mandatory_node_growth_inner",
            parse_quote!(candidate),
        ),
        (
            "prepare_mandatory_shape_batch_growth",
            parse_quote!(reservation.bytes),
        ),
    ];
    for (name, bytes) in mandatory_guards {
        let guard: Stmt = parse_quote!(if !self.ensure_mandatory_reservation(#bytes) {
            self.note_budget_denial();
            return false;
        });
        if !method(&memory, "HashLifeEngine", name)?.contains(&guard) {
            return Err(format!("{name} budget provenance"));
        }
    }
    let active_guard: Stmt = parse_quote!(if !permitted
        && !self.ensure_mandatory_reservation(required_bytes)
    {
        self.note_budget_denial();
        return false;
    });
    let active = method(&memory, "HashLifeEngine", "record_active_jump_result")?;
    let Some(Stmt::Expr(Expr::If(nonzero), None)) = active.iter().find(|stmt| matches!(stmt, Stmt::Expr(Expr::If(i), None) if *i.cond == parse_quote!(required_bytes != 0))) else {
        return Err("active budget provenance".into());
    };
    if !nonzero.then_branch.stmts.contains(&active_guard) {
        return Err("active budget guard".into());
    }
    let transform_guard: Stmt = parse_quote!(
        #[cfg(feature = "resumable-gc")]
        if !self.ensure_mandatory_reservation(growth.bytes) {
            #[cfg(feature = "pressure-jump-backoff")]
            {
                self.allocation_lifetime.pressure_denied = true;
            }
            return false;
        }
    );
    if !method(
        &growth,
        "HashLifeEngine",
        "prepare_mandatory_transform_growth",
    )?
    .contains(&transform_guard)
    {
        return Err("transform budget provenance".into());
    }
    let rejects: Vec<_> = memory.items.iter().filter_map(|i| match i { Item::Impl(i) if matches!(i.self_ty.as_ref(), syn::Type::Path(p) if p.path.is_ident("HashLifeEngine")) => Some(i), _ => None }).flat_map(|i| &i.items).filter_map(|i| match i { syn::ImplItem::Fn(f) if f.sig.ident == "reject_allocation" => Some(f), _ => None }).collect();
    if rejects.len() != 1
        || rejects[0].block.stmts.last() != Some(&Stmt::Expr(parse_quote!(false), None))
        || rejects[0]
            .block
            .to_token_stream()
            .to_string()
            .contains("pressure_denied")
    {
        return Err("ordinary allocator rejection".into());
    }
    let root: syn::Block = parse_quote!({
        if let Some(retained) = self.retained_roots.first_mut() {
            *retained = root;
        } else {
            self.retained_roots.push(root);
        }
    });
    if method(&gc, "HashLifeEngine", "record_retained_root")? != root.stmts {
        return Err("retained root publication".into());
    }
    let remaps: Vec<_> = gc
        .items
        .iter()
        .filter_map(|i| match i {
            Item::Fn(f) if f.sig.ident == "remap_root_list" => Some(f),
            _ => None,
        })
        .collect();
    let expected: syn::Block = parse_quote!({
        let mut read = 0_usize;
        let mut written = 0_usize;
        while read < roots.len() {
            let started = std::time::Instant::now();
            let end = read.saturating_add(GC_SLICE_UNITS).min(roots.len());
            let units = end - read;
            while read < end {
                if let Some(root) = columns.remap(roots[read]) {
                    roots[written] = root;
                    written += 1;
                }
                read += 1;
            }
            stats.gc_engine_slice_count += 1;
            stats.gc_engine_slice_max_units = stats.gc_engine_slice_max_units.max(units);
            stats.record_slice_elapsed(started);
            if read < roots.len() {
                std::thread::yield_now();
            }
        }
        roots.truncate(written);
    });
    if remaps.len() != 1 || *remaps[0].block != expected {
        return Err("root remap loop".into());
    }
    let compact = method(&gc, "HashLifeEngine", "compact_marked_nodes")?;
    let remap_retained: Stmt = parse_quote!(remap_root_list(
        &self.node_columns,
        &mut self.retained_roots,
        &mut self.stats.gc,
    ););
    if !compact.contains(&remap_retained) {
        return Err("missing retained root remap".into());
    }
    let inner = method(&session, "HashLifeSession", "advance_root_impl")?;
    let Some(Stmt::Expr(Expr::While(body), None)) = inner
        .iter()
        .find(|s| matches!(s, Stmt::Expr(Expr::While(_), None)))
    else {
        return Err("advance loop".into());
    };
    let gate: Stmt = parse_quote!(if self
        .allocation_gate
        .check(HashLifeAllocationClass::ArenaGrowth, 1)
        .is_err()
    {
        return Err(HashLifeAdvanceError::AllocationFailed {
            starting_generation,
            requested_delta: generations,
            completed_generations: self.current_generation - starting_generation,
            reached_generation: self.current_generation,
            requested_bytes: 1,
        });
    });
    let transaction: Stmt =
        parse_quote!(self.engine.begin_allocation_transaction(self.limits.hard_memory_bytes););
    let position = |needle: &Stmt| body.body.stmts.iter().position(|s| s == needle);
    if !matches!((position(&gate),position(&transaction)), (Some(a),Some(b)) if a < b) {
        return Err("injected gate ordering".into());
    }
    let memory_text = memory.to_token_stream().to_string();
    let growth_text = growth.to_token_stream().to_string();
    // Reject new writers or calls in the pinned modules; classification of
    // every individual call site is a separate obligation.
    if memory_text.matches("note_budget_denial").count() != 5
        || growth_text.matches("pressure_denied").count() != 1
    {
        return Err("pressure writer inventory".into());
    }
    Ok(r#"definition rust_retry_publish_root :: "'a \<Rightarrow> 'a list" where
  "rust_retry_publish_root root = [root]"
definition rust_retry_remap_root :: "('a \<Rightarrow> 'b option) \<Rightarrow> 'a \<Rightarrow> 'b list" where
  "rust_retry_remap_root remap root = (case remap root of None \<Rightarrow> [] | Some newroot \<Rightarrow> [newroot])"
definition rust_retry_gate :: "bool \<Rightarrow> bool" where "rust_retry_gate injected = (\<not> injected)"
definition rust_retry_flag :: "bool \<Rightarrow> bool" where "rust_retry_flag budget_denial = budget_denial"
definition rust_retry_budget_recorded :: "bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_retry_budget_recorded over_limit preflight_refused = (over_limit \<or> preflight_refused)"
"#.to_owned())
}
