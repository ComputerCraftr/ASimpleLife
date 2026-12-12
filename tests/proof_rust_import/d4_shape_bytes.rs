//! Source-linked little-endian CanonicalShapeId representation and adapters.
use quote::ToTokens;
use syn::{ImplItem, Item, parse_quote};
fn tokens<T: ToTokens>(value: &T) -> String {
    value.to_token_stream().to_string()
}
fn check_method(imp: &syn::ItemImpl, name: &str, expected: syn::ImplItemFn) -> Result<(), String> {
    let mut fs = imp.items.iter().filter_map(|item| match item {
        ImplItem::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or_else(|| format!("missing {name}"))?;
    if fs.next().is_some() || *f != expected {
        return Err(format!("unsupported {name}"));
    }
    Ok(())
}
pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let types: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Type(t) if t.ident == "CanonicalShapeWord" => Some(t),
            _ => None,
        })
        .collect();
    let a: syn::ItemType = parse_quote!(
        #[cfg(feature = "authoritative-d4")]
        type CanonicalShapeWord = [u8; 5];
    );
    let b: syn::ItemType = parse_quote!(
        #[cfg(not(feature = "authoritative-d4"))]
        type CanonicalShapeWord = u32;
    );
    if types.len() != 2 || !types.contains(&&a) || !types.contains(&&b) {
        return Err("shape word feature layouts".into());
    }
    let declarations: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Struct(s) if s.ident == "CanonicalShapeId" => Some(s),
            _ => None,
        })
        .collect();
    let structure: syn::ItemStruct = parse_quote!(
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub(super) struct CanonicalShapeId(CanonicalShapeWord);
    );
    if declarations.as_slice() != [&structure] {
        return Err("shape equality/hash representation".into());
    }
    let impls:Vec<_>=file.items.iter().filter_map(|item|match item {Item::Impl(i) if i.trait_.is_none() && matches!(i.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("CanonicalShapeId"))=>Some(i),_=>None}).collect();
    let [imp] = impls.as_slice() else {
        return Err("shape implementation".into());
    };
    if !imp.attrs.is_empty() {
        return Err("configured shape implementation".into());
    }
    for expected in [
        parse_quote!(
            pub(super) const DEAD: Self = Self::from_raw(0);
        ),
        parse_quote!(
            pub(super) const LIVE: Self = Self::from_raw(1);
        ),
        parse_quote!(
            pub(super) const MAX_COUNT: usize = u32::MAX as usize;
        ),
    ] {
        if !imp.items.contains(&expected) {
            return Err("shape bounds/constants".into());
        }
    }
    check_method(
        imp,
        "from_raw",
        parse_quote!(
            pub(super) const fn from_raw(value: u32) -> Self {
                #[cfg(feature = "authoritative-d4")]
                let value = {
                    let [a, b, c, d] = value.to_le_bytes();
                    [a, b, c, d, 0]
                };
                Self(value)
            }
        ),
    )?;
    check_method(
        imp,
        "raw",
        parse_quote!(
            pub(super) const fn raw(self) -> u32 {
                #[cfg(feature = "authoritative-d4")]
                {
                    let [a, b, c, d, _] = self.0;
                    u32::from_le_bytes([a, b, c, d])
                }
                #[cfg(not(feature = "authoritative-d4"))]
                {
                    self.0
                }
            }
        ),
    )?;
    check_method(
        imp,
        "index",
        parse_quote!(
            pub(super) fn index(self) -> usize {
                usize::try_from(self.raw()).or_invariant("canonical shape id exceeds usize")
            }
        ),
    )?;
    check_method(
        imp,
        "frame",
        parse_quote!(
            #[cfg(feature = "authoritative-d4")]
            pub(super) fn frame(self) -> super::Symmetry {
                super::Symmetry::ALL[usize::from(self.0[4])]
            }
        ),
    )?;
    check_method(
        imp,
        "with_frame",
        parse_quote!(
            #[cfg(feature = "authoritative-d4")]
            pub(super) fn with_frame(mut self, frame: super::Symmetry) -> Self {
                self.0[4] = frame as u8;
                self
            }
        ),
    )?;
    let mut to64 = file.items.iter().filter_map(|item| match item {
        Item::Impl(i)
            if i.trait_
                .as_ref()
                .is_some_and(|(_, p, _)| tokens(p) == "From < CanonicalShapeId >")
                && matches!(i.self_ty.as_ref(),syn::Type::Path(p) if p.path.is_ident("u64")) =>
        {
            Some(i)
        }
        _ => None,
    });
    let to64_item = to64.next().ok_or("shape u64 adapter")?;
    if to64.next().is_some() || !to64_item.attrs.is_empty() {
        return Err("ambiguous shape u64 adapter".into());
    }
    let to64 = to64_item;
    check_method(
        to64,
        "from",
        parse_quote!(
            fn from(value: CanonicalShapeId) -> Self {
                #[cfg(feature = "authoritative-d4")]
                {
                    let [a, b, c, d, frame] = value.0;
                    u64::from_le_bytes([a, b, c, d, frame, 0, 0, 0])
                }
                #[cfg(not(feature = "authoritative-d4"))]
                {
                    value.0.into()
                }
            }
        ),
    )?;
    let mut from_usize=file.items.iter().filter_map(|item|match item {Item::Impl(i) if i.trait_.as_ref().is_some_and(|(_,p,_)|tokens(p)=="TryFrom < usize >") && matches!(i.self_ty.as_ref(),syn::Type::Path(p) if p.path.is_ident("CanonicalShapeId"))=>Some(i),_=>None});
    let from_usize_item = from_usize.next().ok_or("shape usize conversion")?;
    if from_usize.next().is_some() || !from_usize_item.attrs.is_empty() {
        return Err("ambiguous shape usize conversion".into());
    }
    let from_usize = from_usize_item;
    let expected_error: syn::ImplItem = parse_quote!(
        type Error = std::num::TryFromIntError;
    );
    if !from_usize.items.contains(&expected_error) {
        return Err("shape conversion error".into());
    }
    check_method(
        from_usize,
        "try_from",
        parse_quote!(
            fn try_from(value: usize) -> Result<Self, Self::Error> {
                u32::try_from(value).map(Self::from_raw)
            }
        ),
    )?;
    Ok(r#"definition rust_shape_new_bytes :: "32 word \<Rightarrow> 8 word list" where
  "rust_shape_new_bytes orbit = [ucast orbit, ucast (drop_bit 8 orbit), ucast (drop_bit 16 orbit), ucast (drop_bit 24 orbit), 0]"
definition rust_shape_raw_bytes :: "8 word list \<Rightarrow> 32 word" where
  "rust_shape_raw_bytes xs = ((ucast (xs ! 0) :: 32 word) OR push_bit 8 (ucast (xs ! 1)) OR push_bit 16 (ucast (xs ! 2)) OR push_bit 24 (ucast (xs ! 3)))"
definition rust_shape_replace_frame :: "8 word list \<Rightarrow> 8 word \<Rightarrow> 8 word list" where
  "rust_shape_replace_frame xs frame = xs[4 := frame]"
definition rust_shape_frame_code :: "8 word list \<Rightarrow> nat option" where
  "rust_shape_frame_code xs = (if unat (xs ! 4) < 8 then Some (rust_d4_all ! unat (xs ! 4)) else None)"
definition rust_shape_index :: "nat \<Rightarrow> 8 word list \<Rightarrow> nat option" where
  "rust_shape_index usize_bits xs = (if unat (rust_shape_raw_bytes xs) < 2^usize_bits then Some (unat (rust_shape_raw_bytes xs)) else None)"
definition rust_shape_legacy_raw :: "32 word \<Rightarrow> 32 word" where
  "rust_shape_legacy_raw orbit = orbit"
definition rust_shape_legacy_widen :: "32 word \<Rightarrow> 64 word" where
  "rust_shape_legacy_widen orbit = ucast orbit"
definition rust_shape_widen :: "8 word list \<Rightarrow> 64 word" where
  "rust_shape_widen xs = ((ucast (xs ! 0) :: 64 word) OR push_bit 8 (ucast (xs ! 1)) OR push_bit 16 (ucast (xs ! 2)) OR push_bit 24 (ucast (xs ! 3)) OR push_bit 32 (ucast (xs ! 4)))"
"#.into())
}
