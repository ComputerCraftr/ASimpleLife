//! Soft-pressure polling after the scheduler decides against an active collection.
//! Only the two dense trim features together with resumable GC are modelled.
use super::gc_reserved::{method, method_with_attrs};
use syn::{Expr, Stmt, parse_quote, visit::Visit};

// Consume operands in order. The last trim operand mutates storage and
// must be called exactly once, only after both short-circuit guards.
fn guard(e: &Expr, atoms: &[(Expr, &str)]) -> Result<String, String> {
    let Some(((expected, name), prefix)) = atoms.split_last() else {
        return Err("empty poll guard".into());
    };
    if prefix.is_empty() && e == expected {
        return Ok((*name).into());
    }
    if let Expr::Binary(b) = e
        && b.attrs.is_empty()
        && matches!(b.op, syn::BinOp::And(_))
        && b.right.as_ref() == expected
    {
        return Ok(format!("({} \\<and> {name})", guard(&b.left, prefix)?));
    }
    Err("unrecognized soft-pressure poll operand or order".into())
}

// Bind the projection to the complete ordered active-pressure guard and poll.
// The resulting HOL relation does not itself establish the accounting bounds.
fn active_skip(advance: &syn::File) -> Result<(), String> {
    let expected: syn::Block = parse_quote!({
        let before = self.allocated_bytes();
        let allocated = super::memory::wide_allocated_bytes(before);
        let near_hard_limit = allocated >= hard_memory_bytes.saturating_sub(hard_memory_bytes / 5);
        let changed = self.node_count() != self.last_collection.nodes
            || self.retained_roots.last().copied() != current_root
            || self.last_collection.needs_repack
            || self.canonical_caches.shapes.len() > self.node_count();
        if near_hard_limit && !changed && self.at_gc_safepoint() {
            let started = std::time::Instant::now();
            self.release_optional_cache_storage();
            #[cfg(all(feature = "pressure-dense-active", feature = "pressure-shape-trim"))]
            self.trim_idle_active_storage();
            let after = self.allocated_bytes();
            if after < before {
                #[cfg(feature = "resumable-gc")]
                self.record_active_reclaim(before, after);
                self.stats.gc.gc_runs += 1;
                self.stats.gc.gc_reason = "pressure_cache_release";
                self.stats.gc.gc_elapsed_ns += started.elapsed().as_nanos();
            }
            return current_root;
        }
        let urgent = near_hard_limit && (changed || allocated > hard_memory_bytes);
        let active_gc_needed = urgent
            || (allocated >= soft_memory_bytes
                && should_run_active_hashlife_gc(self.node_count(), self.last_collection.nodes));
        #[cfg(feature = "resumable-gc")]
        if changed {
            let skip_discarded_slice = active_gc_needed
                && self.at_gc_safepoint()
                && self.retained_roots.len() <= 1
                && self.last_collection.pending_mark.is_none()
                && self.node_columns.capacity() / 64 > super::gc::GC_SLICE_UNITS
                && (!urgent || {
                    let mandatory_bytes = (self.intern.allocated_bytes() as u128)
                        .saturating_add(self.canonical_shape_rows_allocated_bytes() as u128)
                        .saturating_add(
                            self.canonical_caches.shape_intern.allocated_bytes() as u128
                        );
                    mandatory_bytes >= hard_memory_bytes.saturating_sub(hard_memory_bytes / 5)
                });
            if !skip_discarded_slice {
                let _ = self.poll_incremental_mark();
            }
        }
    });
    let body = method(advance, "HashLifeEngine", "maybe_collect_active_run")?;
    // The guard must precede the idle branch, with no other direct poll
    // references (including UFCS) or opaque macro calls in this method.
    #[derive(Default)]
    struct Calls {
        polls: usize,
        opaque: bool,
    }
    impl<'ast> Visit<'ast> for Calls {
        fn visit_ident(&mut self, id: &'ast syn::Ident) {
            self.polls += usize::from(id == "poll_incremental_mark");
        }
        fn visit_macro(&mut self, _: &'ast syn::Macro) {
            self.opaque = true;
        }
    }
    let mut calls = Calls::default();
    for stmt in body {
        calls.visit_stmt(stmt);
    }
    // A matching interior window could be unreachable after an earlier return.
    let adjacent = matches!(
        body.strip_prefix(expected.stmts.as_slice()),
        Some([Stmt::Expr(Expr::If(idle), None), ..]) if *idle.cond == parse_quote!(!active_gc_needed)
    );
    if !adjacent || calls.polls != 1 || calls.opaque {
        return Err("changed or ambiguous active-pressure mark dispatch".into());
    }
    Ok(())
}

pub fn translate(advance: &str, release: &str, report: &str) -> Result<String, String> {
    let parse = |text: &str| syn::parse_file(text).map_err(|e| e.to_string());
    let report = parse(report)?;
    let observe: syn::Block = parse_quote!({
        if units != 0 {
            self.count += 1;
            self.max_units = self.max_units.max(units);
            self.max_elapsed_ns = self.max_elapsed_ns.max(elapsed_ns);
        }
    });
    if method(&report, "SliceReport", "observe")? != observe.stmts {
        return Err("changed slice charge".into());
    }
    let release = parse(release)?;
    let features: syn::Attribute = parse_quote!(#[cfg(all(feature = "pressure-dense-active", feature = "pressure-shape-trim"))]);
    let wrapper: syn::Block = parse_quote!({
        debug_assert!(self.at_gc_safepoint());
        let before = self.active_jump_results.allocated_bytes();
        let report = self.active_jump_results.trim_idle_storage();
        self.stats.gc.record_cache_slices(report);
        let freed = before.saturating_sub(self.active_jump_results.allocated_bytes());
        self.stats.gc.gc_cache_bytes_released =
            self.stats.gc.gc_cache_bytes_released.saturating_add(freed);
        report.count != 0
    });
    if method_with_attrs(
        &release,
        "HashLifeEngine",
        "trim_idle_active_storage",
        &[features],
    )? != wrapper.stmts
    {
        return Err("changed idle slice accounting".into());
    }
    let advance = parse(advance)?;
    active_skip(&advance)?;
    let mut branches = method(&advance, "HashLifeEngine", "maybe_collect_active_run")?
        .iter()
        .filter_map(|s| match s {
            Stmt::Expr(Expr::If(i), None) if *i.cond == parse_quote!(!active_gc_needed) => Some(i),
            _ => None,
        });
    let (Some(branch), None) = (branches.next(), branches.next()) else {
        return Err("missing or ambiguous soft-pressure branch".into());
    };
    let [Stmt::Local(binding), _, Stmt::Expr(Expr::If(poll), None), _] =
        branch.then_branch.stmts.as_slice()
    else {
        return Err("changed soft-pressure body".into());
    };
    let trim = &binding.init.as_ref().ok_or("missing trim guard")?.expr;
    let test = &poll.cond;
    let expected: Expr = parse_quote!(if !active_gc_needed {
        #[cfg(all(feature = "pressure-dense-active", feature = "pressure-shape-trim"))]
        let idle_trimmed = #trim;
        #[cfg(all(feature = "resumable-gc", not(all(feature = "pressure-dense-active", feature = "pressure-shape-trim"))))]
        let idle_trimmed = false;
        #[cfg(feature = "resumable-gc")]
        if #test {
            let _ = self.poll_incremental_cache_reclamation();
        }
        return current_root;
    });
    if Expr::If(branch.clone()) != expected {
        return Err("changed cache reclamation dispatch".into());
    }
    let charged = guard(
        trim,
        &[
            (parse_quote!(self.at_gc_safepoint()), "safe"),
            (
                parse_quote!(self.active_jump_results.idle_trim_pending()),
                "pending",
            ),
            (parse_quote!(self.trim_idle_active_storage()), "(count > 0)"),
        ],
    )?;
    let eligible = guard(
        test,
        &[
            (parse_quote!(!idle_trimmed), "(\\<not> trimmed)"),
            (parse_quote!(!changed), "(\\<not> changed)"),
            (parse_quote!(allocated >= soft_memory_bytes), "pressure"),
        ],
    )?;
    Ok(format!(
        r#"definition rust_idle_poll :: "bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_idle_poll safe pending units changed pressure =
    (let count = (if units = 0 then 0 else 1 :: nat);
         trimmed = {charged}
     in {eligible})"

definition rust_active_skip :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_active_skip changed needed safe roots fresh words budget urgent mandatory threshold =
    (changed \<and> needed \<and> safe \<and> roots \<le> 1 \<and> fresh \<and>
      words > budget \<and> (\<not> urgent \<or> mandatory \<ge> threshold))"
"#
    ))
}
