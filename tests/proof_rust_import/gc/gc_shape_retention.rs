//! Exact syntax pin for the grouped shape lookup and bounded retaining scan.
use super::gc_reserved::method_item_with_attrs;
use syn::parse_quote;

fn check_revision_paths(file: &syn::File) -> Result<(), String> {
    let checks: [(&str, Vec<syn::Attribute>, syn::ImplItemFn); 4] = [
        (
            "touch",
            vec![],
            parse_quote! {
                fn touch(&mut self) { self.revision = self.revision.saturating_add(1); }
            },
        ),
        (
            "revision",
            vec![parse_quote!(#[cfg(feature = "reserved-gc-step")])],
            parse_quote! {
                pub(crate) fn revision(&self) -> Option<u64> {
                    (self.revision != u64::MAX).then_some(self.revision)
                }
            },
        ),
        (
            "set_control",
            vec![],
            parse_quote! {
                fn set_control(&mut self, index: usize, value: u8) {
                    self.touch();
                    self.controls[index / GROUP_WIDTH].0[index % GROUP_WIDTH] = value;
                }
            },
        ),
        (
            "prepared_is_current",
            vec![parse_quote!(#[cfg(feature = "reserved-gc-step")])],
            parse_quote! {
                pub(crate) fn prepared_is_current(&self, vacancy: PreparedVacancy) -> bool {
                    self.revision() == Some(vacancy.revision)
                        && vacancy.index < self.handles.len()
                        && matches!(self.control(vacancy.index), EMPTY | DELETED)
                }
            },
        ),
    ];
    for (name, attrs, expected) in checks {
        let actual = method_item_with_attrs(file, "ShapeHandleTable", name, &attrs)?;
        if actual.sig != expected.sig
            || actual.vis != expected.vis
            || actual.block != expected.block
        {
            return Err(format!("shape revision path changed: {name}"));
        }
    }
    Ok(())
}

pub fn translate(source: &str, controls: &str, reclaim: &str) -> Result<String, String> {
    let reclaim = syn::parse_file(reclaim).map_err(|e| e.to_string())?;
    let expected_owner: syn::ItemStruct = parse_quote!(
        pub struct HashLifeShapeReclamation<'a> {
            session: &'a mut HashLifeSession,
            state: ShapeReclaimCursor,
        }
    );
    let owners: Vec<_> = reclaim
        .items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Struct(owner) if owner.ident == expected_owner.ident => Some(owner),
            _ => None,
        })
        .collect();
    if owners.len() != 1
        || owners[0].vis != expected_owner.vis
        || owners[0].generics != expected_owner.generics
        || owners[0].fields != expected_owner.fields
    {
        return Err("borrowed shape reclaim owner changed".into());
    }
    let controls = syn::parse_file(controls).map_err(|e| e.to_string())?;
    for expected in [
        parse_quote!(
            const GROUP_WIDTH: usize = 16;
        ),
        parse_quote!(
            const EMPTY: u8 = 0x80;
        ),
        parse_quote!(
            const DELETED: u8 = 0xfe;
        ),
    ] {
        let expected: syn::ItemConst = expected;
        if controls
            .items
            .iter()
            .filter(|item| matches!(item, syn::Item::Const(value) if value == &expected))
            .count()
            != 1
        {
            return Err(format!(
                "shape control constant changed: {}",
                expected.ident
            ));
        }
    }
    let expected_tag: syn::ItemFn = parse_quote!(
        #[inline]
        fn tag(hash: u64) -> u8 {
            ((hash >> 57) as u8) & 0x7f
        }
    );
    let tags: Vec<_> = controls
        .items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == "tag" => Some(function),
            _ => None,
        })
        .collect();
    if tags.len() != 1 || tags[0] != &expected_tag {
        return Err("shape lookup tag changed".into());
    }
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    check_revision_paths(&file)?;
    let checks: [(&str, Vec<syn::Attribute>, syn::Block); 3] = [
        (
            "probe_group",
            vec![parse_quote!(#[inline])],
            parse_quote!({
                let controls = self.controls[group];
                let mut candidates = controls.matching(tag(fingerprint));
                while candidates != 0 {
                    let index = group * GROUP_WIDTH + candidates.trailing_zeros() as usize;
                    let value = self.handle(index);
                    if equal(value) {
                        return Some(Some(value));
                    }
                    candidates &= candidates - 1;
                }
                (controls.matching(EMPTY) != 0).then_some(None)
            }),
        ),
        (
            "get_matching_fingerprint",
            vec![],
            parse_quote!({
                if self.controls.is_empty() {
                    return None;
                }
                let mut group = group_index(fingerprint, self.controls.len());
                for _ in 0..self.controls.len() {
                    if let Some(result) = self.probe_group(group, fingerprint, &mut equal) {
                        return result;
                    }
                    group = (group + 1) & (self.controls.len() - 1);
                }
                None
            }),
        ),
        (
            "retain_for_gc_bounded",
            vec![parse_quote!(#[cfg(feature = "resumable-gc")])],
            parse_quote!({
                loop {
                    if cursor.remaining == 0 && cursor.shape_cleanup_pending {
                        if *budget < 32 {
                            return false;
                        }
                        *budget -= 32;
                        receipt.add(control_compare, 2 * GROUP_WIDTH as u128);
                        let controls = self.controls[cursor.active_group];
                        cursor.shape_cleanup_mask = if controls.matching(EMPTY) != 0 {
                            controls.matching(DELETED)
                        } else {
                            0
                        };
                        cursor.shape_cleanup_pending = false;
                    }
                    while cursor.shape_cleanup_mask != 0 {
                        if *budget < 4 {
                            return false;
                        }
                        *budget -= 4;
                        let lane = cursor.shape_cleanup_mask.trailing_zeros() as usize;
                        cursor.shape_cleanup_mask &= cursor.shape_cleanup_mask - 1;
                        self.set_control(cursor.active_group * GROUP_WIDTH + lane, EMPTY);
                        self.deleted -= 1;
                        #[cfg(feature = "future-memory-audit")]
                        {
                            cursor.reclaimed_tombstones =
                                cursor.reclaimed_tombstones.saturating_add(1);
                        }
                        receipt.add(|p| &mut p.word_store_64, 1);
                        receipt.add(arithmetic, 1);
                    }
                    if cursor.remaining == 0 {
                        if cursor.next_group >= self.controls.len() {
                            return true;
                        }
                        if *budget < 32 {
                            return false;
                        }
                        let controls = self.controls[cursor.next_group];
                        cursor.shape_cleanup_pending = controls.matching(DELETED) != 0;
                        cursor.active_group = cursor.next_group;
                        cursor.next_group += 1;
                        cursor.remaining = self.controls[cursor.active_group].occupied();
                        *budget -= 32;
                        receipt.add(control_compare, GROUP_WIDTH as u128);
                        receipt.add(load64, 2);
                        receipt.add(boolean, 4);
                        receipt.add(arithmetic, 2);
                        continue;
                    }
                    if *budget < 32 {
                        return false;
                    }
                    let lane = cursor.remaining.trailing_zeros() as usize;
                    cursor.remaining &= cursor.remaining - 1;
                    let index = cursor.active_group * GROUP_WIDTH + lane;
                    let value = self.handle(index);
                    *budget -= 32;
                    receipt.add(load64, 1);
                    receipt.add(compare, 1);
                    receipt.key_equality_complete = false;
                    if !keep(value) {
                        self.set_control(index, DELETED);
                        cursor.shape_cleanup_pending = true;
                        self.len -= 1;
                        self.deleted += 1;
                        receipt.add(|p| &mut p.word_store_64, 2);
                        receipt.add(arithmetic, 2);
                    }
                }
            }),
        ),
    ];
    for (name, attrs, body) in checks {
        let function = method_item_with_attrs(&file, "ShapeHandleTable", name, &attrs)?;
        let expected_signature: syn::Signature = match name {
            "probe_group" => {
                parse_quote!(fn probe_group(&self, group: usize, fingerprint: u64, equal: &mut impl FnMut(u32) -> bool,) -> Option<Option<u32>>)
            }
            "get_matching_fingerprint" => {
                parse_quote!(fn get_matching_fingerprint(&self, fingerprint: u64, mut equal: impl FnMut(u32) -> bool,) -> Option<u32>)
            }
            "retain_for_gc_bounded" => {
                parse_quote!(fn retain_for_gc_bounded(&mut self, cursor: &mut ProbeRetainCursor, budget: &mut usize, receipt: &mut ProbeWorkReceipt, mut keep: impl FnMut(u32) -> bool,) -> bool)
            }
            _ => return Err("unexpected shape function".into()),
        };
        let visibility: syn::Visibility = if name == "probe_group" {
            syn::Visibility::Inherited
        } else {
            parse_quote!(pub(crate))
        };
        if function.vis != visibility
            || function.sig != expected_signature
            || function.block != body
        {
            return Err(format!("shape retention/lookup body changed: {name}"));
        }
    }
    Ok(concat!(
        include_str!("fixtures/rust_shape_cleanup_mask.thy.fixture"),
        "\n",
        include_str!("fixtures/rust_shape_revision.thy.fixture"),
        "\n"
    )
    .into())
}
