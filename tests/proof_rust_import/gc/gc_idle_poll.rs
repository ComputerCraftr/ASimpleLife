//! Soft-pressure polling after the scheduler decides against an active collection.
//! Only the two dense trim features together with resumable GC are modelled.
use super::gc_reserved::{method, method_item_with_attrs, method_with_attrs};
use syn::{Expr, Stmt, parse_quote};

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
    // SliceReport is Copy. A by-value receiver would charge only a temporary.
    let observer = method_item_with_attrs(&report, "SliceReport", "observe", &[])?;
    let signature: syn::Signature =
        parse_quote!(fn observe(&mut self, units: usize, elapsed_ns: u128));
    if observer.sig != signature || observer.block != observe {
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
"#
    ))
}
