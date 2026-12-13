//! Closed AST import for physical stabilizer transport and guarded result reuse.
use syn::{ImplItem, ImplItemFn, Item};

const EXPECTED_STABILIZER: &str = r###"fn shape_stabilizer(&self, shape: CanonicalNodeRef) -> u8 {
        #[cfg(not(feature = "authoritative-d4"))]
        {
            self.canonical_caches.shapes[shape.index()].stabilizer
        }
        #[cfg(feature = "authoritative-d4")]
        {
            let stabilizer = self.canonical_caches.shapes[shape.index()].stabilizer;
            let frame = shape.frame();
            if frame == Symmetry::Identity || stabilizer == 1 || stabilizer == u8::MAX {
                return stabilizer;
            }
            let mut result = 0;
            for fixed in Symmetry::ALL {
                if stabilizer & (1 << fixed.fingerprint_code()) != 0 {
                    let physical = frame.inverse().then(fixed).then(frame);
                    result |= 1 << physical.fingerprint_code();
                }
            }
            result
        }
    }"###;
const EXPECTED_REUSE: &str = r###"fn oriented_packed_result(
        &mut self,
        packed: PackedNodeKey,
        cached_result_symmetry: Symmetry,
        output_symmetry: Symmetry,
    ) -> PackedNodeKey {
        let combined = cached_result_symmetry.inverse().then(output_symmetry);
        self.future_state.admission.record_phase_work(
            WorkPhase::Adaptation,
            PrimitiveWorkV1 {
                logical_compare: 1,
                word_load_64: 2,
                ..PrimitiveWorkV1::default()
            },
        );
        if combined == Symmetry::Identity {
            packed
        } else {
            // A live authoritative occurrence carries an exact stabilizer in
            // its physical frame. A fixing action needs no realized transform.
            #[cfg(all(feature = "authoritative-d4", not(feature = "compact-node-index")))]
            if let Some(node) = self.find_node(&packed) {
                let occurrence = self.node_columns.identity_ref(node);
                if self.shape_stabilizer(occurrence) & (1 << (combined as u8)) != 0 {
                    return packed;
                }
            }
            let cache_key = PackedSymmetryKey {
                packed,
                symmetry: combined,
            };
            self.stats.result_cache.oriented_result_cache_lookups += 1;
            let (cached, receipt) = self.result_caches.oriented.get_metered(&cache_key);
            self.future_state
                .admission
                .record_probe_receipt(WorkPhase::Adaptation, receipt);
            if let Some(oriented_packed) = cached {
                self.stats.result_cache.oriented_result_cache_hits += 1;
                oriented_packed
            } else {
                self.stats.result_cache.oriented_result_cache_misses += 1;
                #[cfg(all(feature = "authoritative-d4", feature = "compact-node-index"))]
                {
                    let (cached_node, cached_receipt) = self.result_caches.materialized_packed.get_metered(&packed);
                    self.future_state.admission.record_probe_receipt(WorkPhase::Adaptation, cached_receipt);
                    if let Some(node) = cached_node.or_else(|| self.find_node(&packed)) {
                        let occurrence = self.node_columns.identity_ref(node);
                        if self.shape_stabilizer(occurrence) & (1 << (combined as u8)) != 0 {
                            return packed;
                        }
                    }
                }
                self.stats.transform.packed_inverse_transform_hits += 1;
                self.stats
                    .canonical_fallback
                    .oriented_transform_root_reconstructions += 1;
                let transformed = self.transform_packed_node_key(packed, combined);
                if self.allocation_failed() {
                    return packed;
                }
                let oriented_packed = self.packed_root_from_transform_id(transformed);
                self.publish_optional_cache(
                    |engine| &engine.result_caches.oriented,
                    |engine| &mut engine.result_caches.oriented,
                    cache_key,
                    cache_key.fingerprint(),
                    oriented_packed,
                );
                oriented_packed
            }
        }
    }"###;
const EXPECTED_INVERSE: &str = r###"const fn inverse(self) -> Self {
        match self {
            Self::Identity => Self::Identity,
            Self::Rotate90 => Self::Rotate270,
            Self::Rotate180 => Self::Rotate180,
            Self::Rotate270 => Self::Rotate90,
            Self::MirrorX => Self::MirrorX,
            Self::MirrorXRotate90 => Self::MirrorXRotate90,
            Self::MirrorXRotate180 => Self::MirrorXRotate180,
            Self::MirrorXRotate270 => Self::MirrorXRotate270,
        }
    }"###;

fn method<'a>(file: &'a syn::File, owner: &str, name: &str) -> Result<&'a ImplItemFn, String> {
    let found: Vec<_> = file.items.iter().filter_map(|item| match item {
        Item::Impl(imp) if imp.trait_.is_none()
            && matches!(imp.self_ty.as_ref(), syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident(owner)) => Some(imp),
        _ => None,
    }).flat_map(|imp| imp.items.iter()).filter_map(|item| match item {
        ImplItem::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    }).collect();
    let [f] = found.as_slice() else {
        return Err(format!("ambiguous {owner}::{name}"));
    };
    if f.attrs
        .iter()
        .any(|a| !a.path().is_ident("doc") && !a.path().is_ident("inline"))
    {
        return Err(format!("configured {name}"));
    }
    Ok(f)
}

fn verify(source: &str, owner: &str, name: &str, expected: &str) -> Result<(), String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let actual = method(&file, owner, name)?;
    let expected: ImplItemFn = syn::parse_str(expected).map_err(|e| e.to_string())?;
    if actual.sig != expected.sig || actual.block != expected.block {
        return Err(format!("unsupported {name} AST"));
    }
    Ok(())
}

pub fn translate(adapters: &str, results: &str, symmetry: &str) -> Result<String, String> {
    verify(
        adapters,
        "HashLifeEngine",
        "shape_stabilizer",
        EXPECTED_STABILIZER,
    )?;
    verify(
        results,
        "HashLifeEngine",
        "oriented_packed_result",
        EXPECTED_REUSE,
    )?;
    verify(symmetry, "D4Symmetry", "inverse", EXPECTED_INVERSE)?;
    Ok(r#"
definition rust_d4_inverse_code :: "nat \<Rightarrow> nat" where
  "rust_d4_inverse_code i = [0,3,2,1,4,5,6,7] ! i"

definition rust_d4_physical_members :: "nat \<Rightarrow> nat \<Rightarrow> nat set" where
  "rust_d4_physical_members stabs frame =
    (if frame = 0 \<or> stabs = 1 \<or> stabs = 255 then set (filter (\<lambda>i. (stabs div (2^i)) mod 2 = 1) [0..<8])
     else (\<lambda>fixed. rust_d4_composition_table ! (rust_d4_composition_table ! (rust_d4_inverse_code frame) ! fixed) ! frame) ` set (filter (\<lambda>i. (stabs div (2^i)) mod 2 = 1) [0..<8]))"

definition rust_d4_reuse_allowed :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_d4_reuse_allowed live stabs frame action \<longleftrightarrow>
    action = 0 \<or> (live \<and> action \<in> rust_d4_physical_members stabs frame)"
"#.into())
}
