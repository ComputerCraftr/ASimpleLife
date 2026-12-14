//! Guarded mandatory-space and resident-presence source projection.
use syn::{Expr, ImplItem, Item, Stmt, parse_quote};

pub(super) fn method<'a>(
    file: &'a syn::File,
    owner: &str,
    name: &str,
) -> Result<&'a syn::ImplItemFn, String> {
    let mut found = None;
    for item in &file.items {
        if let Item::Impl(item) = item
            && item.trait_.is_none()
            && matches!(item.self_ty.as_ref(), syn::Type::Path(path) if path.qself.is_none() && path.path.is_ident(owner))
        {
            for member in &item.items {
                if let ImplItem::Fn(function) = member
                    && function.sig.ident == name
                    && (!item.attrs.is_empty() || found.replace(function).is_some())
                {
                    return Err(format!("ambiguous or configured {name}"));
                }
            }
        }
    }
    let function = found.ok_or_else(|| format!("missing {name}"))?;
    let attrs: Vec<_> = function
        .attrs
        .iter()
        .filter(|attr| !attr.path().is_ident("doc"))
        .collect();
    let expected: Vec<syn::Attribute> =
        if matches!(name, "ensure_mandatory_reservation" | "reject_allocation") {
            vec![parse_quote!(#[cfg_attr(feature = "future-memory-audit", track_caller)])]
        } else {
            vec![]
        };
    if attrs.into_iter().ne(expected.iter()) {
        return Err(format!("configured {name}"));
    }
    Ok(function)
}

pub fn translate(
    mandatory: &str,
    discovery: &str,
    lifecycle: &str,
    memory: &str,
) -> Result<String, String> {
    let mandatory = syn::parse_file(mandatory).map_err(|e| e.to_string())?;
    let discovery = syn::parse_file(discovery).map_err(|e| e.to_string())?;
    let lifecycle = syn::parse_file(lifecycle).map_err(|e| e.to_string())?;
    let memory = syn::parse_file(memory).map_err(|e| e.to_string())?;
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
        let secondary = self.result_caches.releasable_secondary_bytes();
        let secondary_sufficient = secondary != 0
            && retained
                .checked_sub(releasable)
                .and_then(|after| after.checked_sub(secondary))
                .is_some_and(fits);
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
        if !canonical_sufficient && !secondary_sufficient && !result_sufficient {
            return self.reject_allocation(bytes);
        }
        if releasable != 0 {
            self.canonical_caches
                .apply_lifecycle(CacheStorageLifecycle::ReleaseStorage, false);
        }
        if !canonical_sufficient && secondary_sufficient {
            self.result_caches.release_secondary_storage();
        }
        #[cfg(feature = "pressure-result-reclaim")]
        if !canonical_sufficient && !secondary_sufficient {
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
    let mandatory_method = method(&mandatory, "HashLifeEngine", "ensure_mandatory_reservation")?;
    let mandatory_signature: syn::Signature =
        parse_quote!(fn ensure_mandatory_reservation(&mut self, bytes: u128) -> bool);
    if mandatory_method.sig != mandatory_signature || mandatory_method.block != expected {
        return Err("mandatory preflight changed".into());
    }
    let active = method(&memory, "HashLifeEngine", "record_active_jump_result")?;
    let active_signature: syn::Signature = parse_quote!(fn record_active_jump_result(
        &mut self, key: super::CanonicalJumpKey, fingerprint: u64, value: super::PackedSymmetryKey,
    ) -> bool);
    let active_statements = &active.block.stmts;
    if active.sig != active_signature
        || active_statements.len() != 7
        || active_statements[0]
            != parse_quote!(if self.allocation_failed() {
                return false;
            })
        || active_statements[1]
            != parse_quote!(let required_bytes = match self.active_jump_results.reservation_bytes_for_insert_with_fingerprint(&key, fingerprint) {
            Ok(bytes) => bytes, Err(_) => return self.reject_allocation(u128::MAX),
        };)
    {
        return Err("active reservation header".into());
    }
    let Stmt::Expr(Expr::If(growth), None) = &active_statements[2] else {
        return Err("active growth".into());
    };
    if *growth.cond != parse_quote!(required_bytes != 0)
        || growth.else_branch.is_some()
        || growth.then_branch.stmts.len() != 14
        || growth.then_branch.stmts[0]
            != parse_quote!(let retained = wide_allocated_bytes(self.allocated_bytes());)
        || growth.then_branch.stmts[1]
            != parse_quote!(let permitted = retained.checked_add(self.allocation_transient_reserved).and_then(|used| used.checked_add(required_bytes)).is_some_and(|projected| projected <= self.allocation_hard_limit);)
        || growth.then_branch.stmts[2]
            != parse_quote!(
                if !permitted && !self.ensure_mandatory_reservation(required_bytes) {
                    self.note_budget_denial();
                    return false;
                }
            )
        || growth.then_branch.stmts[3]
            != parse_quote!(self.record_reservation_bound(required_bytes);)
        || growth.then_branch.stmts[4]
            != parse_quote!(let before = wide_allocated_bytes(self.allocated_bytes());)
        || growth.then_branch.stmts[5]
            != parse_quote!(#[cfg(not(feature = "pressure-sharded-active"))] let old = wide_allocated_bytes(self.active_jump_results.allocated_bytes());)
        || growth.then_branch.stmts[6]
            != parse_quote!(#[cfg(feature = "pressure-sharded-active")] let old = wide_allocated_bytes(self.active_jump_results.allocated_bytes_for(fingerprint));)
        || growth.then_branch.stmts[7]
            != parse_quote!(#[cfg(not(feature = "pressure-sharded-active"))] let (reserved, receipt) = self.active_jump_results.try_reserve_metered(1);)
        || growth.then_branch.stmts[8]
            != parse_quote!(#[cfg(feature = "pressure-sharded-active")] let (reserved, receipt) = self.active_jump_results.try_reserve_for_metered(fingerprint, 1);)
        || growth.then_branch.stmts[9] != parse_quote!(self.record_probe_table_receipt(receipt);)
        || growth.then_branch.stmts[10]
            != parse_quote!(#[cfg(not(feature = "pressure-sharded-active"))] let new = wide_allocated_bytes(self.active_jump_results.allocated_bytes());)
        || growth.then_branch.stmts[11]
            != parse_quote!(#[cfg(feature = "pressure-sharded-active")] let new = wide_allocated_bytes(self.active_jump_results.allocated_bytes_for(fingerprint));)
        || growth.then_branch.stmts[12]
            != parse_quote!(self.record_retained_replacement(before, old, new);)
        || growth.then_branch.stmts[13]
            != parse_quote!(if reserved.is_err() {
                return self.reject_allocation(required_bytes.max(1));
            })
    {
        return Err("active growth preflight".into());
    }
    if active_statements[3]
        != parse_quote!(
            #[cfg(feature = "pressure-dense-active")]
            if required_bytes == 0 {
                self.record_probe_table_receipt(crate::probe_table::ProbeWorkReceipt {
                    key_equality_complete: false,
                    ..Default::default()
                });
            }
        )
    {
        return Err("active work receipt".into());
    }
    if active_statements[4]
        != parse_quote!(let result = self.active_jump_results.try_insert_with_fingerprint(key, fingerprint, value);)
        || active_statements[5]
            != parse_quote!(if result.is_err() {
                return self.reject_allocation(required_bytes.max(1));
            })
        || active_statements[6] != Stmt::Expr(parse_quote!(true), None)
    {
        return Err("active publication".into());
    }
    let secondary_bytes: syn::Block = parse_quote!({
        [
            self.root.allocated_bytes(),
            self.overlap.allocated_bytes(),
            self.oriented.allocated_bytes(),
            self.materialized_packed.allocated_bytes(),
            self.structural_fast_path.allocated_bytes(),
            self.packed_structural_fast_path.allocated_bytes(),
            self.shells.allocated_bytes(),
            self.bounds.allocated_bytes(),
        ]
        .into_iter()
        .map(|bytes| bytes as u128)
        .sum()
    });
    let secondary_release: syn::Block = parse_quote!({
        self.root.release_storage();
        self.overlap.release_storage();
        self.oriented.release_storage();
        self.materialized_packed.release_storage();
        self.structural_fast_path.release_storage();
        self.packed_structural_fast_path.release_storage();
        self.shells.release_storage();
        self.bounds.release_storage();
    });
    let bytes_method = method(&lifecycle, "ResultCaches", "releasable_secondary_bytes")?;
    let release_method = method(&lifecycle, "ResultCaches", "release_secondary_storage")?;
    let bytes_signature: syn::Signature =
        parse_quote!(fn releasable_secondary_bytes(&self) -> u128);
    let release_signature: syn::Signature = parse_quote!(fn release_secondary_storage(&mut self));
    if bytes_method.sig != bytes_signature
        || release_method.sig != release_signature
        || bytes_method.block != secondary_bytes
        || release_method.block != secondary_release
    {
        return Err("secondary bytes or non-jump release changed".into());
    }
    let body = &method(
        &discovery,
        "HashLifeEngine",
        "probe_jump_cache_presence_batch",
    )?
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
        #[cfg(feature = "future-memory-audit")]
        {
            let level = (keys[lane].structural.level as usize).min(31);
            let stats = &mut self.stats.result_cache;
            stats.presence_requests_by_level[level] =
                stats.presence_requests_by_level[level].saturating_add(1);
            stats.presence_hits_by_level[level] =
                stats.presence_hits_by_level[level].saturating_add(usize::from(present[lane]));
        }
    });
    if last.body != expected_lane || *last.pat != parse_quote!(lane) {
        return Err("resident presence/pinning changed".into());
    }
    Ok(r#"definition rust_pressure_fits :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_pressure_fits retained transient bytes limit word_limit = (retained + transient + bytes \<le> word_limit \<and> retained + transient + bytes \<le> limit)"
definition rust_pressure_secondary_bytes :: "nat list \<Rightarrow> nat" where
  "rust_pressure_secondary_bytes tables = sum_list tables"
definition rust_pressure_preflight :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_pressure_preflight retained transient bytes limit word_limit releasable secondary result_bytes enabled after =
   (if rust_pressure_fits retained transient bytes limit word_limit then True
    else if \<not> ((releasable \<noteq> 0 \<and> releasable \<le> retained \<and> rust_pressure_fits (retained - releasable) transient bytes limit word_limit) \<or>
        (secondary \<noteq> 0 \<and> releasable + secondary \<le> retained \<and> rust_pressure_fits (retained - releasable - secondary) transient bytes limit word_limit) \<or>
        (enabled \<and> result_bytes \<noteq> 0 \<and> releasable + result_bytes \<le> retained \<and> rust_pressure_fits (retained - releasable - result_bytes) transient bytes limit word_limit)) then False
    else rust_pressure_fits after transient bytes limit word_limit)"
definition rust_pressure_secondary_release :: "'a \<Rightarrow> 'b \<Rightarrow> nat list \<Rightarrow> ('a \<times> 'b \<times> nat list)" where
  "rust_pressure_secondary_release active resident secondary = (active, resident, map (\<lambda>_. 0) secondary)"
definition rust_pressure_present_default :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_pressure_present_default active resident future_pin_ok = (active \<or> resident \<or> future_pin_ok)"
definition rust_pressure_active_admit :: "nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_pressure_active_admit required permitted reclaimed reserve_ok insert_ok =
    ((required = 0 \<or> permitted \<or> reclaimed) \<and> (required = 0 \<or> reserve_ok) \<and> insert_ok)"
definition rust_pressure_release :: "'a \<Rightarrow> 'b option \<Rightarrow> ('a \<times> 'b option)" where
  "rust_pressure_release active resident = (active,None)"
definition rust_pressure_present :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_pressure_present active resident pin_ok future_pin_ok = (active \<or> (resident \<and> pin_ok) \<or> future_pin_ok)"
"#.into())
}

/// Pin active-result publication and the failure check before dependent wakeup.
/// The existing `translate` checks the active insertion and mandatory reclaim
/// paths; table atomicity and callbacks that preserve the failure flag remain
/// assumptions of the accompanying projection.
pub fn translate_publication(results: &str, flush: &str, memory: &str) -> Result<String, String> {
    let results = syn::parse_file(results).map_err(|e| e.to_string())?;
    let flush = syn::parse_file(flush).map_err(|e| e.to_string())?;
    let memory = syn::parse_file(memory).map_err(|e| e.to_string())?;
    let publication = method(&results, "HashLifeEngine", "record_and_publish_jump_entry")?;
    let expected: syn::Block = parse_quote!({
        if self.allocation_failed() {
            return;
        }
        if !self.record_active_jump_result(key, fingerprint, entry) {
            return;
        }
        self.publish_future_jump_entry(key, entry);
        #[cfg(any(test, feature = "experimental-future"))]
        self.publish_parametric_jump_entry(key, entry);
        if !self.should_publish_resident_jump(key) {
            return;
        }
        self.publish_optional_cache(
            |engine| &engine.result_caches.jump,
            |engine| &mut engine.result_caches.jump,
            key,
            fingerprint,
            entry,
        );
    });
    if publication.block != expected {
        return Err("active publication ordering".into());
    }
    let failed = method(&memory, "HashLifeEngine", "allocation_failed")?;
    let failed_body: syn::Block = parse_quote!({ self.allocation_failure.is_some() });
    if failed.block != failed_body {
        return Err("active failure predicate".into());
    }
    let rejected = method(&memory, "HashLifeEngine", "reject_allocation")?;
    let tail = &rejected.block.stmts;
    let set: Stmt = parse_quote!(self.allocation_failure = Some(EngineAllocationFailure::Allocation { requested_bytes }););
    if !tail.ends_with(&[set, Stmt::Expr(parse_quote!(false), None)]) {
        return Err("active rejection must retain failure".into());
    }
    let caller = method(
        &flush,
        "HashLifeEngine",
        "flush_recursive_kernel_candidates",
    )?;
    let route: Stmt = parse_quote!(if is_phase_two {
        self.commit_phase2_provisional_batch(provisional_candidates, &batch_result, state)
    } else {
        self.commit_phase1_provisional_batch(provisional_candidates, &batch_result, state)
    });
    if caller.block.stmts.last() != Some(&route) {
        return Err("recursive phase dispatch".into());
    }
    let flush = method(&flush, "HashLifeEngine", "commit_phase2_provisional_batch")?;
    let expected_loop: Stmt = parse_quote!(for lane in &lanes[..active] {
        let fingerprint = lane.key.fingerprint();
        self.record_and_publish_jump_entry(lane.key, fingerprint, lane.canonical_entry);
        if self.allocation_failed() {
            return;
        }
        notify_dependents(
            self,
            &lane.key,
            state.tasks,
            state.dependents,
            state.dependent_edges,
            state.ready,
        );
        if self.allocation_failed() {
            return;
        }
    });
    let expected_preflight: Stmt = parse_quote!(if self.allocation_failed() {
        return;
    });
    let positions: Vec<_> = flush
        .block
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(i, stmt)| (stmt == &expected_loop).then_some(i))
        .collect();
    if !matches!(positions.as_slice(), [i] if *i > 0 && flush.block.stmts[*i - 1] == expected_preflight)
    {
        return Err("active publication must precede dependent notification".into());
    }
    Ok(r#"definition rust_pressure_delivery :: "bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<times> bool \<times> bool" where
  "rust_pressure_delivery failed_before pin_ok resident_allowed failed_after =
    (if failed_before \<or> \<not> pin_ok then (False,False,False)
     else (True,resident_allowed,\<not> failed_after))"
"#.into())
}

#[cfg(test)]
mod tests {
    use super::translate;

    #[test]
    fn rejects_secondary_accounting_release_and_guard_mutations() -> Result<(), String> {
        let mandatory = include_str!("../../../src/hashlife/memory/mandatory.rs");
        let discovery = include_str!("../../../src/hashlife/scheduler/discovery/arena.rs");
        let lifecycle = include_str!("../../../src/hashlife/cache_lifecycle.rs");
        let memory = include_str!("../../../src/hashlife/memory.rs");
        assert!(translate(mandatory, discovery, lifecycle, memory).is_ok());
        for (before, after) in [
            (
                "after.checked_sub(secondary)",
                "after.checked_add(secondary)",
            ),
            ("secondary != 0", "secondary == 0"),
            (
                "!canonical_sufficient && secondary_sufficient",
                "secondary_sufficient",
            ),
            (
                "!canonical_sufficient && !secondary_sufficient && !result_sufficient",
                "!canonical_sufficient && !result_sufficient",
            ),
        ] {
            let changed = mandatory.replacen(before, after, 1);
            assert_ne!(changed, mandatory);
            assert!(
                translate(&changed, discovery, lifecycle, memory).is_err(),
                "{before}"
            );
        }
        for (before, after) in [
            (
                "self.ensure_mandatory_reservation(required_bytes)",
                "self.ensure_mandatory_reservation(0)",
            ),
            (
                "reservation_bytes_for_insert_with_fingerprint(&key, fingerprint)",
                "reservation_bytes_for_insert_with_fingerprint(&key, 0)",
            ),
            (
                ".try_insert_with_fingerprint(key, fingerprint, value)",
                ".try_insert_with_fingerprint(key, 0, value)",
            ),
        ] {
            let start = memory
                .find("fn record_active_jump_result")
                .ok_or("missing active method")?;
            let changed_tail = memory[start..].replacen(before, after, 1);
            let changed = format!("{}{}", &memory[..start], changed_tail);
            assert_ne!(changed, memory);
            assert!(
                translate(mandatory, discovery, lifecycle, &changed).is_err(),
                "{before}"
            );
        }
        for (before, after) in [
            ("self.root.allocated_bytes()", "self.jump.allocated_bytes()"),
            (
                "self.bounds.release_storage();",
                "self.jump.release_storage();",
            ),
            (
                "self.overlap.release_storage();",
                "self.oriented.release_storage();",
            ),
        ] {
            let changed = lifecycle.replacen(before, after, 1);
            assert_ne!(changed, lifecycle);
            assert!(
                translate(mandatory, discovery, &changed, memory).is_err(),
                "{before}"
            );
        }
        Ok(())
    }
}
