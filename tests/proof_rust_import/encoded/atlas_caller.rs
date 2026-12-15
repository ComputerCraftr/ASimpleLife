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
    Ok(r#"definition rust_atlas_move :: "bool list \<Rightarrow> nat list \<Rightarrow> nat \<Rightarrow> bool list \<times> nat list" where
  "rust_atlas_move marks weights shift = foldl (\<lambda>(placed, carried) source.
     let dest = rust_atlas_destination source shift
     in (placed[dest := marks ! source], carried[dest := weights ! source]))
    (replicate 12 False, replicate 12 0) [0..<12]"

definition rust_atlas_readout :: "bool list \<Rightarrow> nat list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> ((bool list \<times> nat list) \<times> ((nat option \<times> nat) \<times> (nat option \<times> nat)) \<times> nat \<times> nat) option" where
  "rust_atlas_readout marks weights shift prior epoch_ok cancel_before cancel_after reads =
    (if shift \<ge> 12 \<or> prior \<ge> 8 \<or> list_ex (\<lambda>w. w \<ge> 8) weights \<or> \<not> epoch_ok \<or> cancel_before \<or> cancel_after then None
     else let (placed, carried) = rust_atlas_move marks weights shift
          in Some ((placed, carried), (rust_atlas_trace placed carried prior False, rust_atlas_trace placed carried prior True), reads, 0))"
"#.into())
}
