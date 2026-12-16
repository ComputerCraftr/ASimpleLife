//! Exact syntax pin for the grouped shape lookup and bounded retaining scan.
use super::gc_reserved::method_item_with_attrs;
use syn::parse_quote;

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
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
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
    Ok(r#"
text \<open>One group of the source-checked retain and probe loops. The bit-mask
representation and exclusive owner are premises of the subsequent refinement.\<close>
definition rust_shape_cleanup_mask :: "nat set \<Rightarrow> nat set \<Rightarrow> nat set" where
  "rust_shape_cleanup_mask empty_lanes deleted = (if empty_lanes = {} then {} else deleted)"
definition rust_shape_cleanup_empty :: "nat set \<Rightarrow> nat \<Rightarrow> nat set" where
  "rust_shape_cleanup_empty empty_lanes lane = insert lane empty_lanes"
definition rust_shape_cleanup_deleted :: "nat set \<Rightarrow> nat \<Rightarrow> nat set" where
  "rust_shape_cleanup_deleted deleted lane = deleted - {lane}"
definition rust_shape_probe :: "nat set \<Rightarrow> nat set \<Rightarrow> nat set \<times> bool" where
  "rust_shape_probe matches empty_lanes = (matches, empty_lanes \<noteq> {})"
definition rust_shape_group_result :: "nat set \<Rightarrow> nat set \<Rightarrow> nat set \<Rightarrow> nat option option" where
  "rust_shape_group_result candidates hits empty_lanes =
    (if candidates \<inter> hits \<noteq> {} then Some (Some (Min (candidates \<inter> hits)))
     else if empty_lanes \<noteq> {} then Some None else None)"
fun rust_shape_lookup_groups :: "nat option option list \<Rightarrow> nat option" where
  "rust_shape_lookup_groups [] = None"
| "rust_shape_lookup_groups (r # rs) = (case r of None \<Rightarrow> rust_shape_lookup_groups rs | Some result \<Rightarrow> result)"
definition rust_shape_return_cursor :: "bool \<Rightarrow> 'a option \<Rightarrow> 'a option" where
  "rust_shape_return_cursor shape_phase cursor = (if shape_phase then None else cursor)"
definition rust_shape_cleanup_cost :: nat where "rust_shape_cleanup_cost = 4"
definition rust_shape_matching :: "nat list \<Rightarrow> nat \<Rightarrow> nat set" where
  "rust_shape_matching controls byte = {i. i < length controls \<and> controls ! i = byte}"
definition rust_shape_clear_lane :: "nat list \<Rightarrow> nat \<Rightarrow> nat list" where
  "rust_shape_clear_lane controls lane = controls[lane := 128]"

"#.into())
}
