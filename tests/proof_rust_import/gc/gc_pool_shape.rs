//! Source-checked local shape-tail claim. Overall owner and publication remain separate.
use super::gc_reserved::method_item_with_attrs;
use syn::parse_quote;

pub fn verify_shape_access(source: &str) -> Result<(), String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    verify_shape_access_file(&file)
}

fn verify_shape_access_file(file: &syn::File) -> Result<(), String> {
    let attrs = [parse_quote!(#[cfg(feature = "pooled-loader-scratch")])];
    let visible: syn::Visibility = parse_quote!(pub(in crate::hashlife));
    let read = method_item_with_attrs(file, "NodeColumns", "shape_pool_word", &attrs)?;
    let expected_read: syn::Block = parse_quote!({
        if self.shape_pool_claim != Some(claim)
            || self.pool_epoch != claim.epoch
            || word >= claim.words
        {
            return None;
        }
        Some(Self::pool_word(
            &self.loader_pool,
            claim.offset.checked_add(word)?,
        ))
    });
    if read.sig
        != parse_quote!(fn shape_pool_word(&self, claim: ShapePoolClaim, word: usize,) -> Option<u64>)
        || read.vis != visible
        || read.block != expected_read
    {
        return Err("changed shape pool read guard".into());
    }
    let write = method_item_with_attrs(file, "NodeColumns", "set_shape_pool_word", &attrs)?;
    let expected_write: syn::Block = parse_quote!({
        if self.shape_pool_claim != Some(claim)
            || self.pool_epoch != claim.epoch
            || word >= claim.words
        {
            return None;
        }
        let offset = claim.offset.checked_add(word)?;
        Self::set_pool_word(&mut self.loader_pool, offset, value);
        Some(())
    });
    if write.sig
        != parse_quote!(fn set_shape_pool_word(&mut self, claim: ShapePoolClaim, word: usize, value: u64,) -> Option<()>)
        || write.vis != visible
        || write.block != expected_write
    {
        return Err("changed shape pool write guard".into());
    }
    Ok(())
}

pub fn translate(arena_source: &str) -> Result<String, String> {
    let file = syn::parse_file(arena_source).map_err(|e| e.to_string())?;
    let expected_claim: syn::ItemStruct = parse_quote! {
        #[cfg(feature = "pooled-loader-scratch")]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(in crate::hashlife) struct ShapePoolClaim {
            offset: usize, words: usize, epoch: u64, serial: u64,
        }
    };
    if file
        .items
        .iter()
        .filter(|item| matches!(item, syn::Item::Struct(value) if *value == expected_claim))
        .count()
        != 1
    {
        return Err("changed shape pool claim type".into());
    }
    let attrs = [parse_quote!(#[cfg(feature = "pooled-loader-scratch")])];
    let visible: syn::Visibility = parse_quote!(pub(in crate::hashlife));
    let claim = method_item_with_attrs(&file, "NodeColumns", "claim_shape_pool", &attrs)?;
    let expected: syn::Block = parse_quote!({
        if words == 0 || self.shape_pool_claim.is_some() {
            return None;
        }
        let total = self.loader_pool.len().checked_mul(3)?;
        let offset = self.pool_segment_limit_words()?;
        if self.pool_used_words > offset || words > total.checked_sub(offset)? {
            return None;
        }
        let serial = self.shape_pool_serial.checked_add(1)?;
        let claim = ShapePoolClaim {
            offset,
            words,
            epoch: self.pool_epoch,
            serial,
        };
        self.shape_pool_serial = serial;
        self.shape_pool_claim = Some(claim);
        Some(claim)
    });
    if claim.sig
        != parse_quote!(fn claim_shape_pool(&mut self, words: usize) -> Option<ShapePoolClaim>)
        || claim.vis != visible
        || claim.block != expected
    {
        return Err("changed shape pool claim".into());
    }
    let current = method_item_with_attrs(&file, "NodeColumns", "shape_pool_is_current", &attrs)?;
    let expected_current: syn::Block =
        parse_quote!({ self.shape_pool_claim == Some(claim) && self.pool_epoch == claim.epoch });
    if current.sig != parse_quote!(fn shape_pool_is_current(&self, claim: ShapePoolClaim) -> bool)
        || current.vis != visible
        || current.block != expected_current
    {
        return Err("changed shape pool current guard".into());
    }
    let release = method_item_with_attrs(&file, "NodeColumns", "release_shape_pool", &attrs)?;
    let expected_release: syn::Block = parse_quote!({
        if self.shape_pool_claim != Some(claim) || self.pool_epoch != claim.epoch {
            return false;
        }
        self.shape_pool_claim = None;
        true
    });
    if release.sig != parse_quote!(fn release_shape_pool(&mut self, claim: ShapePoolClaim) -> bool)
        || release.vis != visible
        || release.block != expected_release
    {
        return Err("changed shape pool release".into());
    }
    super::gc_pool_address::translate_segment_limit(arena_source)?;
    verify_shape_access_file(&file)?;
    let mut output = String::new();
    output.push_str(r#"definition rust_gc_shape_claim :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat \<times> nat \<times> nat) option" where
  "rust_gc_shape_claim max_usize used tiles words occupied epoch serial = (case rust_gc_segment_limit max_usize tiles of None \<Rightarrow> None | Some offset \<Rightarrow> if words = 0 \<or> occupied \<or> used > offset \<or> words > tiles * 3 - offset \<or> serial + 1 > 18446744073709551615 then None else Some (offset, words, epoch, serial + 1))"
definition rust_gc_shape_current :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_gc_shape_current same_claim owner_epoch claim_epoch \<longleftrightarrow> same_claim \<and> owner_epoch = claim_epoch"
definition rust_gc_shape_word_offset :: "nat \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_gc_shape_word_offset max_usize same_claim owner_epoch claim_epoch offset words word = (if same_claim \<and> owner_epoch = claim_epoch \<and> word < words \<and> offset + word \<le> max_usize then Some (offset + word) else None)"
"#);
    Ok(output)
}
