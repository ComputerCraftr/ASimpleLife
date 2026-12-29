//! Source-linked transactional reuse of one canonical shape row.
use syn::parse_quote;

fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let mut methods = file
        .items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Impl(owner)
                if owner.attrs.is_empty()
                    && owner.generics == syn::Generics::default()
                    && owner.trait_.is_none()
                    && *owner.self_ty == parse_quote!(HashLifeEngine) =>
            {
                Some(&owner.items)
            }
            _ => None,
        })
        .flatten()
        .filter_map(|item| match item {
            syn::ImplItem::Fn(method) if method.sig.ident == name => Some(method),
            _ => None,
        });
    let result = methods.next().ok_or("missing shape method")?;
    if methods.next().is_some() {
        return Err("ambiguous shape method".into());
    }
    Ok(result)
}

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    let method = method(&file, "claim_free_shape")?;
    let signature: syn::Signature = parse_quote!(
        fn claim_free_shape(
            &mut self,
            meta: CanonicalShapeMeta,
            id: CanonicalNodeRef,
            publish: impl FnOnce(&mut Self, CanonicalStructKey, CanonicalNodeRef,)
                -> Result<(), crate::probe_table::ProbeReserveError>,
        ) -> Result<(), crate::probe_table::ProbeReserveError>
    );
    let cfg: syn::Attribute = parse_quote!(#[cfg(feature = "resumable-gc")]);
    let visibility: syn::Visibility = parse_quote!(pub(super));
    if method.sig != signature || method.attrs != [cfg] || method.vis != visibility {
        return Err("changed shape reuse contract".into());
    }
    let expected: syn::Block = parse_quote!({
        let old = self.canonical_caches.shapes[id.index()];
        let next = old.key.children[0];
        self.canonical_caches.shapes[id.index()] = meta;
        if let Err(error) = publish(self, meta.key, id) {
            self.canonical_caches.shapes[id.index()] = old;
            return Err(error);
        }
        self.canonical_caches.free_shape_head = (next != CanonicalNodeRef::DEAD).then_some(next);
        self.canonical_caches.free_shape_count -= 1;
        self.canonical_caches.shape_reuse_revision =
            self.canonical_caches.shape_reuse_revision.saturating_add(1);
        Ok(())
    });
    if method.block != expected {
        return Err("changed transactional shape reuse".into());
    }
    Ok(include_str!("fixtures/rust_packet_shape_reuse.thy.fixture").into())
}

fn check_prefix_constructor(file: &syn::File) -> Result<(), String> {
    let methods: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Impl(owner)
                if owner.attrs.is_empty()
                    && owner.generics == syn::Generics::default()
                    && owner.trait_.is_none()
                    && *owner.self_ty == parse_quote!(HashLifeEngine) =>
            {
                Some(&owner.items)
            }
            _ => None,
        })
        .flatten()
        .filter_map(|item| match item {
            syn::ImplItem::Fn(method)
                if method.sig.ident == "canonical_key_prefix"
                    && method
                        .attrs
                        .iter()
                        .any(|a| *a == parse_quote!(#[cfg(feature = "authoritative-d4")])) =>
            {
                Some(method)
            }
            _ => None,
        })
        .collect();
    let [key] = methods.as_slice() else {
        return Err("missing authoritative prefix constructor".into());
    };
    let expected: syn::ImplItemFn = parse_quote! {
        #[cfg(feature = "authoritative-d4")]
        pub(super) fn canonical_key_prefix(&self, key: CanonicalStructKey) -> SemanticPrefix {
            if key.level == 0 { return SemanticPrefix::leaf(key.children[0] != CanonicalShapeId::DEAD); }
            self.physical_parent_prefix(key.level, key.children)
        }
    };
    if *key != &expected {
        return Err("changed authoritative prefix constructor".into());
    }
    let parent = method(file, "physical_parent_prefix")?;
    let expected: syn::ImplItemFn = parse_quote! {
        #[cfg(feature = "authoritative-d4")]
        fn physical_parent_prefix(
            &self,
            level: u32,
            children: [CanonicalNodeRef; 4],
        ) -> SemanticPrefix {
            match level {
                1..=3 => SemanticPrefix::parent(children.map(|child| self.canonical_prefix(child))),
                4 => {
                    let left = self.canonical_prefix(children[0]);
                    let right = self.canonical_prefix(children[1]);
                    SemanticPrefix { words: [left.words[0], right.words[0]], bit_len: 128, complete: false, }
                }
                _ => SemanticPrefix { complete: false, ..self.canonical_prefix(children[0]) },
            }
        }
    };
    if parent != &expected {
        return Err("changed physical prefix constructor".into());
    }
    Ok(())
}

/// Check append publication and its free-row branch in the actual owner.
pub fn translate_append(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    check_prefix_constructor(&file)?;
    let method = method(&file, "insert_owned_shape")?;
    let signature: syn::Signature = parse_quote!(
        fn insert_owned_shape(&mut self, meta: CanonicalShapeMeta,) -> Option<CanonicalNodeRef>
    );
    let visibility: syn::Visibility = parse_quote!(pub(in crate::hashlife));
    if !method.attrs.is_empty() || method.sig != signature || method.vis != visibility {
        return Err("changed shape insertion contract".into());
    }
    let expected: syn::Block = parse_quote!({
        #[cfg(feature = "resumable-gc")]
        self.invalidate_incremental_mark_authority();
        #[cfg(feature = "resumable-gc")]
        if let Some(id) = self.canonical_caches.free_shape_head {
            if self
                .claim_free_shape(meta, id, |engine, key, id| {
                    engine.insert_shape_index(key, id)
                })
                .is_err()
            {
                if !self.poll_advance_cancellation() {
                    self.reject_allocation(u128::MAX);
                }
                return None;
            }
            return Some(id);
        }
        let Ok(id) = CanonicalNodeRef::try_from(self.canonical_caches.shapes.len()) else {
            self.reject_canonical_reference_exhaustion();
            return None;
        };
        self.canonical_caches.shapes.push(meta);
        if self.insert_shape_index(meta.key, id).is_err() {
            self.canonical_caches.shapes.pop();
            if !self.poll_advance_cancellation() {
                self.reject_allocation(u128::MAX);
            }
            return None;
        }
        Some(id)
    });
    if method.block != expected {
        return Err("changed shape insertion or rollback".into());
    }
    Ok(include_str!("fixtures/rust_packet_shape_append.thy.fixture").into())
}
