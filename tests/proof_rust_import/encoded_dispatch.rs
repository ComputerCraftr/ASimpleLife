//! Source-pinned bounded extraction of the encoded observation caller.
use syn::{ImplItem, Item, parse_quote};

fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut found = None;
    for item in &file.items {
        let Item::Impl(block) = item else { continue };
        if block.trait_.is_some()
            || !matches!(block.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine"))
        {
            continue;
        }
        for entry in &block.items {
            if let ImplItem::Fn(f) = entry
                && f.sig.ident == name
            {
                if found.replace(f).is_some() {
                    return Err(format!("ambiguous {name}"));
                }
            }
        }
    }
    found.ok_or_else(|| format!("missing {name}"))
}

pub fn render(source: &str, deep_source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let deep = syn::parse_file(deep_source).map_err(|e| e.to_string())?;
    let expected_bound: syn::ItemConst = parse_quote!(
        pub(super) const VALUE_READ_BOUND: usize = 20_000;
    );
    let bounds: Vec<_> = deep
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Const(c) if c.ident == "VALUE_READ_BOUND" => Some(c),
            _ => None,
        })
        .collect();
    if !matches!(bounds.as_slice(), [bound] if **bound == expected_bound) {
        return Err("encoded read bound changed".into());
    }
    let words: syn::ImplItemFn = parse_quote! {
        fn packed_level_five_words(&self, node: NodeId) -> [u64; 16] {
            let mut words = [0_u64; 16];
            for (quadrant, child) in self.node_columns.quadrants(node).into_iter().enumerate() {
                for (local, word) in self.packed_parent_words(child).into_iter().enumerate() {
                    let x = (quadrant % 2) * 2 + local % 2;
                    let y = (quadrant / 2) * 2 + local / 2;
                    words[y * 4 + x] = word;
                }
            }
            words
        }
    };
    let dispatch: syn::ImplItemFn = parse_quote! {
        pub(in crate::hashlife) fn try_through_first_hit(
            &mut self, node: NodeId, demand: through_glider::Demand,
        ) -> Option<(through_glider::FirstHit, bool)> {
            let options = &self.future_state.experimental.constraint_separator;
            if !options.enabled || !options.through_sector
                || options.read_limit < deep_constraint::VALUE_READ_BOUND
                || self.node_columns.level(node) != 5 { return None; }
            if self.poll_advance_cancellation() { return None; }
            let epoch = self.arena_epoch;
            let words = self.packed_level_five_words(node);
            #[cfg(feature = "through-first-hit-masks")]
            let result = through_mask::first_hit_or_fallback(words, demand)?;
            #[cfg(not(feature = "through-first-hit-masks"))]
            let result = (through_glider::first_hit(words, demand)?, false);
            if self.arena_epoch != epoch || self.poll_advance_cancellation() { return None; }
            Some(result)
        }
    };
    for (name, expected) in [
        ("packed_level_five_words", words),
        ("try_through_first_hit", dispatch),
    ] {
        let actual = method(&file, name)?;
        let expected_cfg: syn::Attribute = if name == "packed_level_five_words" {
            parse_quote!(#[cfg(any(test, feature = "experimental-future", feature = "packed-eight-crop"))])
        } else {
            parse_quote!(#[cfg(any(test, feature = "experimental-future"))])
        };
        let non_doc: Vec<_> = actual
            .attrs
            .iter()
            .filter(|a| !a.path().is_ident("doc"))
            .collect();
        if actual.sig != expected.sig
            || actual.vis != expected.vis
            || actual.block != expected.block
            || !matches!(non_doc.as_slice(), [attr] if **attr == expected_cfg)
        {
            return Err(format!("encoded caller changed: {name}"));
        }
    }
    Ok(r#"
definition rust_encoded_tile_slot :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_encoded_tile_slot quadrant local = ((quadrant div 2) * 2 + local div 2) * 4 + (quadrant mod 2) * 2 + local mod 2"
definition rust_encoded_dispatch :: "bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> 'a option \<Rightarrow> 'a option" where
  "rust_encoded_dispatch enabled sector limit level cancelled_before epoch_before epoch_after cancelled_after selected =
    (if \<not> enabled \<or> \<not> sector \<or> limit < 20000 \<or> level \<noteq> 5 \<or> cancelled_before then None
     else case selected of None \<Rightarrow> None | Some value \<Rightarrow>
       if epoch_after \<noteq> epoch_before \<or> cancelled_after then None else Some value)"
"#.to_string())
}
