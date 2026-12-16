//! Source-linked scalar packed D4 minimum for the single-tile caller.
use syn::{Item, parse_quote};

use super::d4_corner::{check_primitives, function};

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    check_primitives(&file)?;
    let signatures: [(&str, syn::Signature); 2] = [
        ("scalar", parse_quote!(fn scalar(word: u64) -> TileMinimum)),
        (
            "normalize_scalar",
            parse_quote!(fn normalize_scalar(input: &[u64], output: &mut [TileMinimum])),
        ),
    ];
    for (name, signature) in signatures {
        let item = function(&file, name)?;
        if item.sig != signature
            || item.attrs.iter().any(|attr| !attr.path().is_ident("doc"))
            || item.vis != parse_quote!(pub(super))
        {
            return Err(format!("changed packed scalar signature {name}"));
        }
    }
    let scalar: syn::Block = parse_quote!({
        let t = transpose(word);
        let a = mx(word);
        let c = mx(t);
        let words = [
            word,
            c.reverse_bits(),
            word.reverse_bits(),
            c,
            a,
            t.reverse_bits(),
            a.reverse_bits(),
            t,
        ];
        let mut minimum = u64::MAX;
        let mut ties = 0_u8;
        for (i, candidate) in words.into_iter().enumerate() {
            if candidate < minimum {
                minimum = candidate;
                ties = 0;
            }
            if candidate == minimum {
                ties |= 1 << i;
            }
        }
        TileMinimum {
            word: minimum,
            ties,
        }
    });
    let normalize: syn::Block = parse_quote!({
        assert!(output.len() >= input.len());
        for (word, result) in input.iter().zip(output) {
            *result = scalar(*word);
        }
    });
    for (name, expected) in [("scalar", scalar), ("normalize_scalar", normalize)] {
        if function(&file, name)?.block.as_ref() != &expected {
            return Err(format!("changed packed scalar {name}"));
        }
    }
    Ok(r#"definition rust_tile_swap :: "64 word \<Rightarrow> nat \<Rightarrow> 64 word \<Rightarrow> 64 word" where
  "rust_tile_swap w s m = (let x = (w XOR drop_bit s w) AND m in w XOR x XOR push_bit s x)"
definition rust_tile_mx :: "64 word \<Rightarrow> 64 word" where
  "rust_tile_mx w = rust_tile_swap (rust_tile_swap (rust_tile_swap w 1 0x5555555555555555) 4 0x0f0f0f0f0f0f0f0f) 16 0x0000ffff0000ffff"
definition rust_tile_transpose :: "64 word \<Rightarrow> 64 word" where
  "rust_tile_transpose w = rust_tile_swap (rust_tile_swap (rust_tile_swap w 1 0x2222222222222222) 4 0x00f000f000f000f0) 16 0x00000000ffff0000"
definition rust_tile_candidates :: "64 word \<Rightarrow> 64 word list" where
  "rust_tile_candidates w = (let t = rust_tile_transpose w; a = rust_tile_mx w; c = rust_tile_mx t
    in [w, word_reverse c, word_reverse w, c, a, word_reverse t, word_reverse a, t])"
definition rust_tile_scan_step :: "(64 word \<times> 8 word) \<Rightarrow> (nat \<times> 64 word) \<Rightarrow> (64 word \<times> 8 word)" where
  "rust_tile_scan_step state entry = (let i=fst entry; c=snd entry; old=fst state;
       m=(if c < old then c else old);
       bits=(if c < old then 0 else snd state)
     in (m, if c=m then bits OR push_bit i (1::8 word) else bits))"
definition rust_tile_scalar_scan :: "64 word list \<Rightarrow> 64 word \<times> 8 word" where
  "rust_tile_scalar_scan candidates = foldl rust_tile_scan_step (-1,0) (map (\<lambda>i. (i,candidates ! i)) [0..<8])"
"#.into())
}

/// Check that production's one-tile owner dispatch cannot select the two-lane backend.
pub fn translate_dispatch(kernels: &str, shapes: &str) -> Result<(), String> {
    let kernels = syn::parse_file(kernels).map_err(|error| error.to_string())?;
    let shapes = syn::parse_file(shapes).map_err(|error| error.to_string())?;
    let expected_module: syn::ItemMod = parse_quote! {
        #[cfg(any(test, feature = "authoritative-d4"))]
        #[allow(unsafe_code)]
        pub(super) mod d4_tile;
    };
    let mut modules = kernels.items.iter().filter_map(|item| match item {
        Item::Mod(module) if module.ident == "d4_tile" => Some(module),
        _ => None,
    });
    if modules.next() != Some(&expected_module) || modules.next().is_some() {
        return Err("missing or redirected tile kernel".into());
    }
    let mut dispatches = kernels
        .items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Impl(owner)
                if owner.trait_.is_none() && *owner.self_ty == parse_quote!(KernelSet) =>
            {
                Some(&owner.items)
            }
            _ => None,
        })
        .flatten()
        .filter_map(|item| match item {
            syn::ImplItem::Fn(function) if function.sig.ident == "normalize_d4_tiles" => {
                Some(function)
            }
            _ => None,
        });
    let dispatch = dispatches.next().ok_or("missing packed dispatch")?;
    let dispatch_sig: syn::Signature = parse_quote!(fn normalize_d4_tiles(self, input: &[u64], output: &mut [d4_tile::TileMinimum]));
    let expected_dispatch: syn::Block = parse_quote!({
        match self.flavor {
            #[cfg(target_arch = "aarch64")]
            KernelFlavor::Neon if input.len() >= 2 => d4_tile::normalize_neon(input, output),
            _ => d4_tile::normalize_scalar(input, output),
        }
    });
    let cfg: syn::Attribute = parse_quote!(#[cfg(feature = "authoritative-d4")]);
    if dispatches.next().is_some()
        || dispatch.sig != dispatch_sig
        || dispatch.attrs != [cfg]
        || dispatch.block != expected_dispatch
    {
        return Err("changed packed dispatch".into());
    }
    let mut owners = shapes
        .items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Impl(owner)
                if owner.trait_.is_none() && *owner.self_ty == parse_quote!(HashLifeEngine) =>
            {
                Some(&owner.items)
            }
            _ => None,
        })
        .flatten()
        .filter_map(|item| match item {
            syn::ImplItem::Fn(function) if function.sig.ident == "intern_canonical_shape" => {
                Some(function)
            }
            _ => None,
        });
    let owner = owners.next().ok_or("missing packed owner caller")?;
    let expected: syn::Stmt = parse_quote! {
        #[cfg(feature = "authoritative-d4")]
        if (1..=3).contains(&structural.level) {
            use crate::hashlife::kernels::d4_tile::{TileMinimum, expand_shallow_morton};
            let source = self.canonical_key_prefix(structural);
            debug_assert!(source.complete);
            let word = expand_shallow_morton(source.words[0], structural.level);
            let mut minima = [TileMinimum::default(); 1];
            crate::hashlife::kernels::KernelSet::selected().normalize_d4_tiles(&[word], &mut minima);
            return self.intern_d4_packed_minimum(structural, minima[0]);
        }
    };
    let hit: syn::Stmt = parse_quote! {
        if let Some(existing) = self.find_canonical_shape(&structural) {
            return existing;
        }
    };
    if owners.next().is_some() || !owner.block.stmts.starts_with(&[hit, expected]) {
        return Err("changed one-tile owner caller".into());
    }
    Ok(())
}
