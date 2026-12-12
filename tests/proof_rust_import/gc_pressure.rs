//! Guarded mandatory-space and resident-presence source projection.
use syn::{Expr, ImplItem, Item, Stmt, parse_quote};

fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut matches = file.items.iter().filter_map(|item| match item {
        Item::Impl(i) if i.trait_.is_none() && matches!(i.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine")) => Some(&i.items), _ => None,
    }).flatten().filter_map(|item| match item { ImplItem::Fn(f) if f.sig.ident == name => Some(f), _ => None });
    let f = matches.next().ok_or_else(|| format!("missing {name}"))?;
    if matches.next().is_some() {
        return Err(format!("ambiguous {name}"));
    }
    Ok(f)
}

pub fn translate(mandatory: &str, discovery: &str) -> Result<String, String> {
    let mandatory = syn::parse_file(mandatory).map_err(|e| e.to_string())?;
    let discovery = syn::parse_file(discovery).map_err(|e| e.to_string())?;
    let expected: syn::Block = parse_quote!({
        let retained = wide_allocated_bytes(self.allocated_bytes());
        let transient = self.allocation_transient_reserved;
        let limit = self.allocation_hard_limit;
        let fits = |retained: u128| {
            retained
                .checked_add(transient)
                .and_then(|used| used.checked_add(bytes))
                .is_some_and(|projected| projected <= limit)
        };
        if fits(retained) {
            return true;
        }
        let releasable = self.canonical_caches.releasable_mapping_bytes();
        let canonical_sufficient =
            releasable != 0 && retained.checked_sub(releasable).is_some_and(fits);
        #[cfg(feature = "pressure-result-reclaim")]
        let result_sufficient = {
            let result_bytes = self.result_caches.allocated_bytes() as u128;
            result_bytes != 0
                && retained
                    .checked_sub(releasable)
                    .and_then(|after| after.checked_sub(result_bytes))
                    .is_some_and(fits)
        };
        #[cfg(not(feature = "pressure-result-reclaim"))]
        let result_sufficient = false;
        if !canonical_sufficient && !result_sufficient {
            return self.reject_allocation(bytes);
        }
        if releasable != 0 {
            self.canonical_caches
                .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage, false);
        }
        #[cfg(feature = "pressure-result-reclaim")]
        if !canonical_sufficient {
            self.result_caches
                .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage);
            if self.scheduler_active {
                self.result_caches.suppress_resident_jump_cache = true;
            }
        }
        if !fits(wide_allocated_bytes(self.allocated_bytes())) {
            return self.reject_allocation(bytes);
        }
        true
    });
    if method(&mandatory, "ensure_mandatory_reservation")?.block != expected {
        return Err("mandatory preflight changed".into());
    }
    let body = &method(&discovery, "probe_jump_cache_presence_batch")?
        .block
        .stmts;
    if body.len() != 13
        || body[0] != parse_quote!(let mut present = [false; N];)
        || body[1]
            != parse_quote!(if active_lanes == 0 {
                return present;
            })
        || body[2] != parse_quote!(let mut fingerprints = [0_u64; N];)
        || body[7]
            != parse_quote!(let (cached, probe_accounting) = Self::probe_table_many(&self.result_caches.jump, keys, &fingerprints, active_lanes);)
        || body[8] != parse_quote!(self.record_kernel_accounting(probe_accounting);)
        || body[9] != parse_quote!(let mut hit_count = 0usize;)
        || body[12] != Stmt::Expr(parse_quote!(present), None)
    {
        return Err("presence source and return".into());
    }
    let loops: Vec<_> = body
        .iter()
        .filter_map(|s| match s {
            Stmt::Expr(Expr::ForLoop(f), None) if *f.expr == parse_quote!(0..active_lanes) => {
                Some(f)
            }
            _ => None,
        })
        .collect();
    if loops.len() != 2 {
        return Err("presence loops".into());
    }
    let first = loops[0];
    if *first.pat != parse_quote!(lane)
        || first.body.stmts != [parse_quote!(fingerprints[lane] = keys[lane].fingerprint();)]
    {
        return Err("presence fingerprints".into());
    }
    let last = loops[1];
    let expected_lane: syn::Block = parse_quote!({
        #[cfg(feature = "pressure-result-reclaim")]
        if self.poll_advance_cancellation() {
            return present;
        }
        #[cfg(feature = "pressure-result-reclaim")]
        {
            let active = self
                .active_jump_results
                .get_with_fingerprint(&keys[lane], fingerprints[lane])
                .is_some();
            present[lane] = if let Some(entry) = cached[lane] {
                active || self.record_active_jump_result(keys[lane], fingerprints[lane], entry)
            } else {
                active
            };
        }
        #[cfg(not(feature = "pressure-result-reclaim"))]
        {
            present[lane] = cached[lane].is_some()
                || self
                    .active_jump_results
                    .get_with_fingerprint(&keys[lane], fingerprints[lane])
                    .is_some();
        }
        if !present[lane]
            && let Some(entry) = self.lookup_known_future_jump_result(keys[lane])
        {
            present[lane] = self.record_active_jump_result(keys[lane], fingerprints[lane], entry);
            if present[lane] {
                self.stats.scheduler.certified.completed_hits += 1;
            }
        }
        hit_count += usize::from(present[lane]);
    });
    if last.body != expected_lane || *last.pat != parse_quote!(lane) {
        return Err("resident presence/pinning changed".into());
    }
    Ok(r#"definition rust_pressure_fits :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_pressure_fits retained transient bytes limit word_limit = (retained + transient + bytes \<le> word_limit \<and> retained + transient + bytes \<le> limit)"
definition rust_pressure_preflight :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_pressure_preflight retained transient bytes limit word_limit releasable result_bytes enabled after =
   (if rust_pressure_fits retained transient bytes limit word_limit then True
    else if \<not> ((releasable \<noteq> 0 \<and> releasable \<le> retained \<and> rust_pressure_fits (retained - releasable) transient bytes limit word_limit) \<or>
        (enabled \<and> result_bytes \<noteq> 0 \<and> releasable + result_bytes \<le> retained \<and> rust_pressure_fits (retained - releasable - result_bytes) transient bytes limit word_limit)) then False
    else rust_pressure_fits after transient bytes limit word_limit)"
definition rust_pressure_release :: "'a \<Rightarrow> 'b option \<Rightarrow> ('a \<times> 'b option)" where
  "rust_pressure_release active resident = (active,None)"
definition rust_pressure_present :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_pressure_present active resident pin_ok future_pin_ok = (active \<or> (resident \<and> pin_ok) \<or> future_pin_ok)"
"#.into())
}
