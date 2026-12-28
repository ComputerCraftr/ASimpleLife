//! Closed typed syntax import of active answer packing and lookup.
use syn::{ImplItem, Item, parse_quote};

const KEY_CONVERSION: &str = include_str!("fixtures/key_conversion.rs.fixture");

const KEY_PROBE: &str = include_str!("fixtures/key_probe.rs.fixture");

const ANSWER_METHODS: &str = include_str!("fixtures/answer_methods.rs.fixture");

const DENSE_LOOKUP: &str = r###"fn lookup(&self, key: &ActiveKey, fingerprint: u64) -> Option<u32> {
        self.tables[Self::shard(fingerprint)].get_matching_fingerprint(fingerprint, |id| {
            let row = &self.rows[id as usize];
            load_fingerprint(row.fingerprint) == fingerprint && row.key() == *key
        })
    }"###;

const DENSE_GET: &str = r###"pub(in crate::hashlife) fn get_with_fingerprint(
        &self,
        key: &CanonicalJumpKey,
        fingerprint: u64,
    ) -> Option<PackedSymmetryKey> {
        self.lookup(&active_key(key), fingerprint)
            .map(|id| self.rows[id as usize].value())
    }"###;

const DENSE_INSERT: &str = include_str!("fixtures/dense_insert.rs.fixture");

fn trait_impl<'a>(
    file: &'a syn::File,
    trait_path: &str,
    owner: &str,
) -> Result<&'a syn::ItemImpl, String> {
    let expected_path: syn::Path = syn::parse_str(trait_path).map_err(|error| error.to_string())?;
    let mut matches = file.items.iter().filter_map(|item| match item {
        Item::Impl(i)
            if i.trait_.as_ref().is_some_and(|(p, _)| *p == expected_path)
                && super::d4_composition::named_type(&i.self_ty, owner) =>
        {
            Some(i)
        }
        _ => None,
    });
    let result = matches
        .next()
        .ok_or_else(|| format!("missing impl {trait_path}"))?;
    if matches.next().is_some() {
        return Err(format!("ambiguous impl {trait_path}"));
    }
    Ok(result)
}
fn verify_impl(
    actual: &syn::ItemImpl,
    source: &str,
    cfg: Option<syn::Attribute>,
) -> Result<(), String> {
    let mut normalized = actual.clone();
    let expected_attrs: Vec<_> = cfg.into_iter().collect();
    if normalized.attrs != expected_attrs {
        return Err("unsupported implementation cfg".into());
    }
    normalized.attrs.clear();
    let expected: syn::ItemImpl =
        syn::parse_str(source).map_err(|e| format!("expected impl: {e}"))?;
    if normalized != expected {
        return Err("active answer implementation changed".into());
    }
    Ok(())
}
fn verify_method(file: &syn::File, name: &str, source: &str) -> Result<(), String> {
    let mut matches = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(i)
                if i.trait_.is_none()
                    && super::d4_composition::named_type(&i.self_ty, "DenseActive")
                    && i.attrs.is_empty() =>
            {
                Some(&i.items)
            }
            _ => None,
        })
        .flatten()
        .filter_map(|item| match item {
            ImplItem::Fn(f) if f.sig.ident == name => Some(f),
            _ => None,
        });
    let actual = matches.next().ok_or_else(|| format!("missing {name}"))?;
    let expected: syn::ImplItemFn =
        syn::parse_str(source).map_err(|e| format!("expected {name}: {e}"))?;
    if matches.next().is_some() || *actual != expected {
        return Err(format!("changed {name}"));
    }
    Ok(())
}
fn check_item(file: &syn::File, expected: Item) -> Result<(), String> {
    if file.items.iter().filter(|item| **item == expected).count() != 1 {
        return Err("missing or ambiguous representation item".into());
    }
    Ok(())
}
pub fn translate(active: &str, dense: &str, manifest: &str) -> Result<String, String> {
    let active = syn::parse_file(active).map_err(|e| e.to_string())?;
    let dense = syn::parse_file(dense).map_err(|e| e.to_string())?;
    let cargo: toml::Value =
        toml::from_str(manifest).map_err(|e: toml::de::Error| e.to_string())?;
    for (feature, dep) in [
        ("pressure-flat-answer", "pressure-compact-answer"),
        ("pressure-compact-answer", "pressure-dense-active"),
        ("pressure-dense-active", "pressure-compact-active"),
    ] {
        let deps = cargo
            .get("features")
            .and_then(|x| x.get(feature))
            .and_then(toml::Value::as_array)
            .ok_or("missing feature implication")?;
        if !deps.iter().any(|x| x.as_str() == Some(dep)) {
            return Err(format!("missing {feature} dependency"));
        }
    }
    for (file, name, expected_count) in [(&active, "ActiveKey", 1usize), (&dense, "Answer", 2)] {
        if file
            .items
            .iter()
            .filter(|item| matches!(item,Item::Struct(s) if s.ident==name))
            .count()
            != expected_count
        {
            return Err(format!("ambiguous {name} representation"));
        }
    }
    for name in ["store_fingerprint", "load_fingerprint"] {
        if dense
            .items
            .iter()
            .filter(|item| matches!(item,Item::Fn(f) if f.sig.ident==name))
            .count()
            != 2
        {
            return Err(format!("ambiguous {name} feature variant"));
        }
    }
    if dense
        .items
        .iter()
        .filter(|item| matches!(item,Item::Type(t) if t.ident=="StoredFingerprint"))
        .count()
        != 2
    {
        return Err("ambiguous fingerprint representation".into());
    }
    check_item(
        &active,
        parse_quote!(
            #[cfg(not(feature = "pressure-compact-active"))]
            type ActiveKey = CanonicalJumpKey;
        ),
    )?;
    check_item(
        &active,
        parse_quote!(
            #[cfg(feature = "pressure-compact-active")]
            #[derive(Clone, Copy, Debug, Eq, PartialEq)]
            struct ActiveKey {
                children: [u32; 4],
                level: u32,
                step_exp: u32,
                #[cfg(feature = "authoritative-d4")]
                frames: u16,
                symmetry_admitted: bool,
            }
        ),
    )?;
    verify_impl(
        trait_impl(&active, "From < CanonicalJumpKey >", "ActiveKey")?,
        KEY_CONVERSION,
        Some(parse_quote!(#[cfg(feature="pressure-compact-active")])),
    )?;
    verify_impl(
        trait_impl(&active, "ProbeKey", "ActiveKey")?,
        KEY_PROBE,
        Some(parse_quote!(#[cfg(feature="pressure-compact-active")])),
    )?;
    for expected in [
        parse_quote!(
            #[cfg(feature = "pressure-compact-answer")]
            type StoredFingerprint = [u32; 2];
        ),
        parse_quote!(
            #[cfg(not(feature = "pressure-compact-answer"))]
            type StoredFingerprint = u64;
        ),
        parse_quote!(
            #[cfg(not(feature = "pressure-flat-answer"))]
            #[derive(Debug, Copy, Clone)]
            struct Answer {
                key: ActiveKey,
                fingerprint: StoredFingerprint,
                value: PackedSymmetryKey,
            }
        ),
        parse_quote!(
            #[cfg(feature = "pressure-flat-answer")]
            #[derive(Debug, Copy, Clone)]
            struct Answer {
                fingerprint: StoredFingerprint,
                children: [u32; 4],
                level: u32,
                step_exp: u32,
                result_children: [super::super::NodeId; 4],
                result_level: u32,
                flags: u16,
            }
        ),
        parse_quote!(
            #[cfg(feature = "pressure-compact-answer")]
            fn store_fingerprint(value: u64) -> StoredFingerprint {
                let bytes = value.to_le_bytes();
                [
                    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                    u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
                ]
            }
        ),
        parse_quote!(
            #[cfg(not(feature = "pressure-compact-answer"))]
            fn store_fingerprint(value: u64) -> StoredFingerprint {
                value
            }
        ),
        parse_quote!(
            #[cfg(feature = "pressure-compact-answer")]
            fn load_fingerprint(value: StoredFingerprint) -> u64 {
                u64::from(value[0]) | (u64::from(value[1]) << 32)
            }
        ),
        parse_quote!(
            #[cfg(not(feature = "pressure-compact-answer"))]
            fn load_fingerprint(value: StoredFingerprint) -> u64 {
                value
            }
        ),
    ] {
        check_item(&dense, expected)?;
    }
    let mut answer = dense.items.iter().filter_map(|item| match item {
        Item::Impl(i)
            if i.trait_.is_none() && super::d4_composition::named_type(&i.self_ty, "Answer") =>
        {
            Some(i)
        }
        _ => None,
    });
    let answer_item = answer.next().ok_or("missing answer methods")?;
    if answer.next().is_some() {
        return Err("ambiguous answer methods".into());
    }
    verify_impl(answer_item, ANSWER_METHODS, None)?;
    verify_method(&dense, "lookup", DENSE_LOOKUP)?;
    verify_method(&dense, "get_with_fingerprint", DENSE_GET)?;
    verify_method(&dense, "try_insert_with_fingerprint", DENSE_INSERT)?;
    Ok(include_str!("fixtures/rust_flat_answer.thy.fixture").into())
}
