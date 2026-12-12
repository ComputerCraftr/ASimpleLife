//! Source-checked grouped owner probe, miss fallback, and frame adaptation.
use syn::{ImplItem, Item, Stmt, parse_quote, visit::Visit};
fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut fs=file.items.iter().filter_map(|i|match i {Item::Impl(x) if x.trait_.is_none() && matches!(x.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine"))=>Some(&x.items),_=>None}).flatten().filter_map(|i|match i {ImplItem::Fn(f) if f.sig.ident==name=>Some(f),_=>None});
    let f = fs.next().ok_or_else(|| format!("missing {name}"))?;
    if fs.next().is_some() {
        return Err(format!("ambiguous {name}"));
    }
    Ok(f)
}
#[derive(Default)]
struct Statements<'a> {
    all: Vec<&'a Stmt>,
}
impl<'ast> Visit<'ast> for Statements<'ast> {
    fn visit_stmt(&mut self, s: &'ast Stmt) {
        self.all.push(s);
        syn::visit::visit_stmt(self, s)
    }
}
pub fn translate(builders: &str, results: &str) -> Result<String, String> {
    let builders = syn::parse_file(builders).map_err(|e| e.to_string())?;
    let results = syn::parse_file(results).map_err(|e| e.to_string())?;
    let allow = method(&builders, "allow_grouped_owner_probe")?;
    let expected: syn::Block = parse_quote!({
        if !self.should_symmetry_canonicalize_jump_node(node) {
            return false;
        }
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.exhaustive_orientations {
            return false;
        }
        true
    });
    if allow.attrs != [parse_quote!(#[cfg(feature="authoritative-d4")])] || allow.block != expected
    {
        return Err("owner probe guard".into());
    }
    let representative = method(&results, "owned_representative_action")?;
    let rep_expected: syn::Block = parse_quote!({
        let frame = occurrence.frame();
        if frame == Symmetry::Identity {
            return Symmetry::Identity;
        }
        let stabilizer = self.canonical_caches.shapes[occurrence.index()].stabilizer;
        let inverse = frame.inverse();
        if stabilizer == 1 {
            return inverse;
        }
        Symmetry::ALL
            .into_iter()
            .filter(|action| stabilizer & (1 << action.fingerprint_code()) != 0)
            .map(|fixed| inverse.then(fixed))
            .min()
            .or_invariant("stabilizer contains identity")
    });
    if representative.attrs != [parse_quote!(#[cfg(feature="authoritative-d4")])]
        || representative.block != rep_expected
    {
        return Err("owner representative".into());
    }
    let fallback = method(&builders, "fallback_grouped_owner_query")?;
    let fallback_expected: syn::Block = parse_quote!({
        #[cfg(any(test, feature = "future-memory-audit"))]
        {
            self.stats.scheduler.frames.grouped_owned_fallbacks += 1;
        }
        let probe = self.canonical_jump_probe((query.node, query.step_exp));
        if self.allocation_failed() {
            return None;
        }
        self.record_fingerprint_probe(probe.used_cached_fingerprint, 1);
        let (resident, work) = self
            .result_caches
            .jump
            .get_with_fingerprint_metered(&probe.key, probe.fingerprint);
        self.future_state
            .admission
            .record_probe_receipt(crate::hashlife::work::WorkPhase::AdmissionProbing, work);
        let entry = if resident.is_some() {
            resident
        } else {
            let (active, work) = self
                .active_jump_results
                .get_with_fingerprint_metered(&probe.key, probe.fingerprint);
            self.future_state
                .admission
                .record_probe_receipt(crate::hashlife::work::WorkPhase::AdmissionProbing, work);
            active
        };
        Some((probe, entry))
    });
    if fallback.block != fallback_expected {
        return Err("grouped canonical fallback".into());
    }
    let resolve = method(&builders, "resolve_jump_result_query_batch")?;
    let mut nodes = Statements::default();
    nodes.visit_block(&resolve.block);
    let owned: Stmt = parse_quote!(#[cfg(feature="authoritative-d4")]
        let owned = if self.allow_grouped_owner_probe(query.node) {
            self.record_symmetry_gate_decision(query.node);
            let occurrence = self.node_columns.identity_ref(query.node);
            let symmetry = self.owned_representative_action(occurrence);
            let key = CanonicalJumpKey {
                structural: self.canonical_caches.shapes[occurrence.index()].key,
                step_exp: query.step_exp,
                symmetry_admitted: true,
            };
            self.record_fingerprint_probe(symmetry == Symmetry::Identity, 1);
            owned_queries[unique_count] = true;
            #[cfg(any(test,feature="future-memory-audit"))]
            { self.stats.scheduler.frames.grouped_owned_probes += 1; }
            Some((key, symmetry.inverse(), key.fingerprint()))
        } else { None };);
    let no_owned: Stmt = parse_quote!(#[cfg(not(feature="authoritative-d4"))] let owned: Option<(CanonicalJumpKey,Symmetry,u64)> = None;);
    let on_miss: Stmt = parse_quote!(if cached[index].is_none() && owned_queries[index] {
        let Some((probe, entry)) = self.fallback_grouped_owner_query(unique_queries[index].query)
        else {
            return results;
        };
        unique_queries[index].cache_key = probe.key;
        unique_queries[index].fingerprint = probe.fingerprint;
        unique_queries[index].inverse_symmetry = probe.node.symmetry.inverse();
        cached[index] = entry;
    });
    let active: Stmt = parse_quote!(if cached[index].is_none() {
        cached[index] = self
            .active_jump_results
            .get_with_fingerprint(&unique_cache_keys[index], unique_fingerprints[index]);
    });
    let choice: Stmt = parse_quote!(let (cache_key, inverse_symmetry, fingerprint) = if let Some(owned) = owned {
        owned
    } else {
        let jump_probe = self.canonical_jump_probe((query.node, query.step_exp));
        if self.allocation_failed() { return results; }
        self.record_fingerprint_probe(jump_probe.used_cached_fingerprint, 1);
        (jump_probe.key, jump_probe.node.symmetry.inverse(), jump_probe.fingerprint,)
    };);
    let resident: Stmt = parse_quote!(let (mut cached, probe_accounting) = Self::probe_table_many(
        &self.result_caches.jump, // Preserve source punctuation.
        &unique_cache_keys,
        &unique_fingerprints,
        unique_count,
    ););
    let missing: Stmt = parse_quote!(let Some(cached_entry) = cached[index] else {
        self.stats.result_cache.jump_result_cache_misses += 1;
        crate::invariant_failure!("missing HashLife jump result for grouped batch node={:?} step_exp={}",
            unique_queries[index].query.node, // Preserve source punctuation.
            unique_queries[index].query.step_exp,
        );
    };);
    let combined: Stmt =
        parse_quote!(let combined = cached_entry.symmetry.inverse().then(output_symmetry););
    let output: Stmt = parse_quote!(let output_symmetry = unique_queries[index].inverse_symmetry;);
    let materialize: Stmt = parse_quote!(oriented.node = self.materialize_oriented_packed_result(
        oriented.packed, // Preserve source punctuation.
        Symmetry::Identity,
        oriented.symmetry,
    ););
    let top = &resolve.block.stmts;
    let resident_position = top
        .iter()
        .position(|s| *s == resident)
        .ok_or("resident batch probe")?;
    let active_loop: Stmt = parse_quote!(for index in 0..unique_count { #active });
    let fallback_loop: Stmt = parse_quote!(for index in 0..unique_count { #on_miss });
    let results_loop: Stmt = parse_quote!(for lane in 0..active_lanes {
        results[lane] = oriented_results[unique_to_oriented[lane_to_unique[lane]]].node;
    });
    if top.get(resident_position + 1)
        != Some(&parse_quote!(self.record_kernel_accounting(probe_accounting);))
        || top.get(resident_position + 2) != Some(&active_loop)
        || top.get(resident_position + 3) != Some(&fallback_loop)
        || top.get(top.len().saturating_sub(2)) != Some(&results_loop)
        || top.last() != Some(&Stmt::Expr(parse_quote!(results), None))
    {
        return Err("grouped probe ordering and lane output".into());
    }
    for (index, s) in [
        owned,
        no_owned,
        choice,
        resident,
        missing,
        on_miss,
        active,
        combined,
        output,
        materialize,
    ]
    .into_iter()
    .enumerate()
    {
        if !nodes.all.contains(&&s) {
            return Err(format!(
                "grouped probe/adapter dataflow at statement {index}"
            ));
        }
    }
    Ok(r#"definition rust_group_owner_lookup :: "bool \<Rightarrow> 'k \<Rightarrow> nat \<Rightarrow> 'v option \<Rightarrow> ('k \<times> nat \<times> 'v option) option \<Rightarrow> ('k \<times> nat \<times> 'v option) option" where
  "rust_group_owner_lookup allowed owner_key inverse_frame owner_hit fallback =
    (if allowed then case owner_hit of Some value \<Rightarrow> Some (owner_key,inverse_frame,Some value) | None \<Rightarrow> fallback else fallback)"
definition rust_group_adapter :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_group_adapter cached_frame output_frame = rust_d4_composition_table ! (rust_d4_inverse_code cached_frame) ! output_frame"
"#.into())
}
