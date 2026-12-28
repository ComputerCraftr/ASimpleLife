//! Checked source binding for the disconnected atlas readout caller.
use syn::{ImplItem, Item};

// The source-policy normalizer already handles nested binding scopes and
// shorthand fields; reuse it rather than introducing another visitor.
use super::source_policy_alpha as alpha;

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    super::atlas_arithmetic::check_count(&file)?;
    super::check_rust_namespace(&file, &["u8", "usize", "Option", "Some", "None"])?;
    let mut owners = file.items.iter().filter_map(|item| match item {
        Item::Impl(owner) if matches!(owner.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.segments.last().is_some_and(|s| s.ident == "DisconnectedAtlas")) => Some(owner),
        _ => None,
    });
    let owner = owners.next().ok_or("missing atlas readout owner")?;
    if owners.next().is_some() || owner.trait_.is_some() || !owner.attrs.is_empty() {
        return Err("ambiguous atlas readout owner".into());
    }
    let mut methods = owner.items.iter().filter_map(|item| match item {
        ImplItem::Fn(f) if f.sig.ident == "readout" => Some(f),
        _ => None,
    });
    let method = methods.next().ok_or("missing atlas readout")?;
    let expected: syn::ImplItemFn = syn::parse_quote! {
        pub fn readout(&mut self, shift: u8, weights: [u8; COUNT], prior: u8) -> Option<DisconnectedAtlasReadout> {
            if usize::from(shift) >= COUNT || prior >= 8 || weights.iter().any(|&w| w >= 8)
                || self.session.engine.arena_epoch != self.epoch
                || self.cancelled.is_some_and(|check| check())
                || self.session.engine.poll_advance_cancellation() { return None; }
            let mut marks = [false; COUNT];
            let mut carried = [0; COUNT];
            for (source, (&mark, &weight)) in self.marks.iter().zip(&weights).enumerate() {
                let dest = atlas_destination(source, shift);
                marks[dest] = mark;
                carried[dest] = weight;
            }
            let (forward_first, forward_final) = atlas_trace(marks, carried, prior, false);
            let (reverse_first, reverse_final) = atlas_trace(marks, carried, prior, true);
            if self.cancelled.is_some_and(|check| check()) || self.session.engine.poll_advance_cancellation() { return None; }
            Some(DisconnectedAtlasReadout { marks, weights: carried, forward_first, reverse_first, forward_final, reverse_final, admission_source_reads: self.source_reads, reuse_source_reads: 0, })
        }
    };
    let mut actual_sig = method.sig.clone();
    let mut expected_sig = expected.sig.clone();
    actual_sig.inputs = actual_sig.inputs.into_iter().collect();
    expected_sig.inputs = expected_sig.inputs.into_iter().collect();
    let actual = alpha::alpha_pair(&actual_sig, &method.block);
    let reference = alpha::alpha_pair(&expected_sig, &expected.block);
    if methods.next().is_some()
        || !matches!(method.vis, syn::Visibility::Public(_))
        || method.attrs.iter().any(|a| !a.path().is_ident("doc"))
        || actual.is_none()
        || actual != reference
    {
        return Err("unsupported atlas readout control or publication".into());
    }
    Ok(include_str!("fixtures/rust_atlas_move.thy.fixture").into())
}
