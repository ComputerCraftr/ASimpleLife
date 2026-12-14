//! Closed typed syntax import of active answer packing and lookup.
use syn::{ImplItem, Item, parse_quote};

const KEY_CONVERSION: &str = r###"impl From<CanonicalJumpKey> for ActiveKey {
    fn from(key: CanonicalJumpKey) -> Self {
        Self {
            children: key.structural.children.map(super::CanonicalNodeRef::raw),
            level: key.structural.level,
            step_exp: key.step_exp,
            #[cfg(feature = "authoritative-d4")]
            frames: key
                .structural
                .children
                .iter()
                .enumerate()
                .fold(0, |bits, (i, child)| {
                    bits | (u16::from(child.frame() as u8) << (i * 3))
                }),
            symmetry_admitted: key.symmetry_admitted,
        }
    }
}"###;

const KEY_PROBE: &str = r###"impl ProbeKey for ActiveKey {
    // ActiveIndex always uses the explicit original jump fingerprint, including
    // for rehashing. This hash is only a fallback for generic table operations.
    fn fingerprint(&self) -> u64 {
        let mut hash = u64::from(self.level) ^ (u64::from(self.step_exp) << 32);
        for child in self.children {
            hash = hash.rotate_left(11) ^ u64::from(child);
        }
        #[cfg(feature = "authoritative-d4")]
        {
            hash ^= u64::from(self.frames);
        }
        hash ^ u64::from(self.symmetry_admitted)
    }

    fn equality_receipt(&self, other: &Self) -> crate::probe_table::ProbeKeyEqualityReceipt {
        if self.step_exp != other.step_exp {
            return super::fixed_key_equality(false, 1);
        }
        if self.symmetry_admitted != other.symmetry_admitted {
            return super::fixed_key_equality(false, 2);
        }
        if self.level != other.level {
            return super::fixed_key_equality(false, 3);
        }
        for i in 0..4 {
            let equal = self.children[i] == other.children[i];
            #[cfg(feature = "authoritative-d4")]
            let equal = equal && ((self.frames ^ other.frames) >> (3 * i)) & 7 == 0;
            if !equal {
                return super::fixed_key_equality(false, 4 + i as u128);
            }
        }
        super::fixed_key_equality(true, 7)
    }
}"###;

const ANSWER_METHODS: &str = r###"impl Answer {
    fn new(key: ActiveKey, fingerprint: u64, value: PackedSymmetryKey) -> Self {
        #[cfg(not(feature = "pressure-flat-answer"))]
        {
            Self {
                key,
                fingerprint: store_fingerprint(fingerprint),
                value,
            }
        }
        #[cfg(feature = "pressure-flat-answer")]
        {
            #[cfg(feature = "authoritative-d4")]
            let frames = key.frames;
            #[cfg(not(feature = "authoritative-d4"))]
            let frames = 0;
            Self {
                fingerprint: store_fingerprint(fingerprint),
                children: key.children,
                level: key.level,
                step_exp: key.step_exp,
                result_children: value.packed.children,
                result_level: value.packed.level,
                flags: frames
                    | (u16::from(key.symmetry_admitted) << 12)
                    | ((value.symmetry as u16) << 13),
            }
        }
    }

    fn key(self) -> ActiveKey {
        #[cfg(not(feature = "pressure-flat-answer"))]
        {
            self.key
        }
        #[cfg(feature = "pressure-flat-answer")]
        {
            ActiveKey {
                children: self.children,
                level: self.level,
                step_exp: self.step_exp,
                #[cfg(feature = "authoritative-d4")]
                frames: self.flags & 0x0fff,
                symmetry_admitted: self.flags & 0x1000 != 0,
            }
        }
    }

    fn value(self) -> PackedSymmetryKey {
        #[cfg(not(feature = "pressure-flat-answer"))]
        {
            self.value
        }
        #[cfg(feature = "pressure-flat-answer")]
        {
            PackedSymmetryKey {
                packed: super::super::PackedNodeKey::new(self.result_level, self.result_children),
                symmetry: super::super::Symmetry::ALL[usize::from(self.flags >> 13)],
            }
        }
    }

    fn replace_value(&mut self, value: PackedSymmetryKey) -> PackedSymmetryKey {
        let previous = self.value();
        #[cfg(not(feature = "pressure-flat-answer"))]
        {
            self.value = value;
        }
        #[cfg(feature = "pressure-flat-answer")]
        {
            self.result_children = value.packed.children;
            self.result_level = value.packed.level;
            self.flags = (self.flags & 0x1fff) | ((value.symmetry as u16) << 13);
        }
        previous
    }
}"###;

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

const DENSE_INSERT: &str = r###"pub(in crate::hashlife) fn try_insert_with_fingerprint(
        &mut self,
        key: CanonicalJumpKey,
        fingerprint: u64,
        value: PackedSymmetryKey,
    ) -> Result<Option<PackedSymmetryKey>, ProbeReserveError> {
        let key = active_key(&key);
        if let Some(id) = self.lookup(&key, fingerprint) {
            return Ok(Some(self.rows[id as usize].replace_value(value)));
        }
        let table = &self.tables[Self::shard(fingerprint)];
        if self.rows.len() == self.rows.capacity() || table.len() >= table.capacity() {
            return Err(ProbeReserveError::Full);
        }
        let id = u32::try_from(self.rows.len()).map_err(|_| ProbeReserveError::CapacityOverflow)?;
        self.rows.push(Answer::new(key, fingerprint, value));
        if let Err(err) = self.tables[Self::shard(fingerprint)].insert_reserved(id, fingerprint) {
            self.rows.pop();
            return Err(err);
        }
        Ok(None)
    }"###;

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
    Ok(r#"record rust_flat_answer =
  flat_children :: "32 word list"
  flat_level :: "32 word"
  flat_exponent :: "32 word"
  flat_fingerprint :: "64 word"
  flat_result_children :: "32 word list"
  flat_result_level :: "32 word"
  flat_flags :: "16 word"
definition rust_flat_flags :: "16 word \<Rightarrow> bool \<Rightarrow> 16 word \<Rightarrow> 16 word" where
  "rust_flat_flags frames admitted symmetry = (frames OR (if admitted then 4096 else 0) OR push_bit 13 symmetry)"
definition rust_flat_pack_frames :: "16 word \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> 16 word \<Rightarrow> 16 word" where
  "rust_flat_pack_frames a b c d = (a OR push_bit 3 b OR push_bit 6 c OR push_bit 9 d)"
definition rust_flat_new :: "32 word list \<Rightarrow> 32 word \<Rightarrow> 32 word \<Rightarrow> 16 word \<Rightarrow> bool \<Rightarrow> 64 word \<Rightarrow> 32 word list \<Rightarrow> 32 word \<Rightarrow> 16 word \<Rightarrow> rust_flat_answer" where
  "rust_flat_new children level exponent frames admitted fingerprint result_children result_level symmetry =
    \<lparr>flat_children=children,flat_level=level,flat_exponent=exponent,flat_fingerprint=fingerprint,
      flat_result_children=result_children,flat_result_level=result_level,flat_flags=rust_flat_flags frames admitted symmetry\<rparr>"
definition rust_flat_key :: "rust_flat_answer \<Rightarrow> (32 word list \<times> 32 word \<times> 32 word \<times> 16 word \<times> bool)" where
  "rust_flat_key row = (flat_children row, flat_level row, flat_exponent row, flat_flags row AND 4095, flat_flags row AND 4096 \<noteq> 0)"
definition rust_flat_value :: "rust_flat_answer \<Rightarrow> (32 word list \<times> 32 word \<times> nat)" where
  "rust_flat_value row = (flat_result_children row, flat_result_level row, unat (drop_bit 13 (flat_flags row)))"
definition rust_flat_replace :: "rust_flat_answer \<Rightarrow> 32 word list \<Rightarrow> 32 word \<Rightarrow> 16 word \<Rightarrow> rust_flat_answer" where
  "rust_flat_replace row children level symmetry = row\<lparr>flat_result_children := children, flat_result_level := level, flat_flags := (flat_flags row AND 8191) OR push_bit 13 symmetry\<rparr>"
definition rust_flat_fingerprint_store :: "64 word \<Rightarrow> (32 word \<times> 32 word)" where
  "rust_flat_fingerprint_store w = (ucast w, ucast (drop_bit 32 w))"
definition rust_flat_fingerprint_load :: "(32 word \<times> 32 word) \<Rightarrow> 64 word" where
  "rust_flat_fingerprint_load p = ((ucast (fst p) :: 64 word) OR push_bit 32 (ucast (snd p)))"
"#.into())
}
