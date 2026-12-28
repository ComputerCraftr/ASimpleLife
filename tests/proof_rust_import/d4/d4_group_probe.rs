//! Source-checked grouped owner probe, miss fallback, and frame adaptation.
use syn::{ImplItem, Item, parse_quote};
fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut found = None;
    for item in &file.items {
        let Item::Impl(imp) = item else { continue };
        if imp.trait_.is_some()
            || !matches!(imp.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine"))
        {
            continue;
        }
        for item in &imp.items {
            if let ImplItem::Fn(f) = item
                && f.sig.ident == name
                && (!imp.attrs.is_empty() || found.replace(f).is_some())
            {
                return Err(format!("configured or ambiguous {name}"));
            }
        }
    }
    found.ok_or_else(|| format!("missing {name}"))
}
fn check_signature(f: &syn::ImplItemFn, mut expected: syn::Signature) -> Result<(), String> {
    let mut actual = f.sig.clone();
    if actual.inputs.trailing_punct() {
        actual.inputs.pop_punct();
    }
    if expected.inputs.trailing_punct() {
        expected.inputs.pop_punct();
    }
    if actual != expected {
        return Err(format!("changed signature {}", f.sig.ident));
    }
    Ok(())
}
// A closed syntax slice for the dataflow that owns the proof: unlike a byte
// fingerprint this is parsed as Rust AST, so formatting and comments are
// irrelevant while added statements, decoys and reordered effects fail closed.
const RESOLVE_BLOCK: &str = include_str!("fixtures/resolve_block.rs.fixture");

pub fn translate(builders: &str, results: &str) -> Result<String, String> {
    let builders = syn::parse_file(builders).map_err(|e| e.to_string())?;
    let results = syn::parse_file(results).map_err(|e| e.to_string())?;
    let allow = method(&builders, "allow_grouped_owner_probe")?;
    check_signature(
        allow,
        parse_quote!(fn allow_grouped_owner_probe(&self, node: NodeId) -> bool),
    )?;
    let expected: syn::Block = parse_quote!({
        #[cfg(any(test, feature = "experimental-future"))]
        if self.future_state.experimental.exhaustive_orientations {
            return false;
        }
        self.should_symmetry_canonicalize_jump_node(node)
    });
    if allow.attrs != [parse_quote!(#[cfg(feature="authoritative-d4")])] || allow.block != expected
    {
        return Err("owner probe guard".into());
    }
    let representative = method(&results, "owned_representative_action")?;
    check_signature(
        representative,
        parse_quote!(fn owned_representative_action(&self, occurrence: CanonicalNodeRef) -> Symmetry),
    )?;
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
    check_signature(
        fallback,
        parse_quote!(fn fallback_grouped_owner_query(&mut self, query: JumpQuery) -> Option<(CanonicalJumpProbe, Option<PackedSymmetryKey>)>),
    )?;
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
    if !fallback.attrs.is_empty() || fallback.block != fallback_expected {
        return Err("grouped canonical fallback".into());
    }
    let resolve = method(&builders, "resolve_jump_result_query_batch")?;
    check_signature(
        resolve,
        parse_quote!(fn resolve_jump_result_query_batch<const N: usize>(&mut self, queries: [JumpQuery; N], active_lanes: usize) -> [NodeId; N]),
    )?;
    let expected_resolve: syn::Block = syn::parse_str(RESOLVE_BLOCK).map_err(|e| e.to_string())?;
    if !resolve.attrs.is_empty() || resolve.block != expected_resolve {
        return Err("grouped lookup control/dataflow changed".into());
    }

    Ok(include_str!("fixtures/rust_group_owner_representative.thy.fixture").into())
}
