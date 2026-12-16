//! Checked assembly of the split arena source for existing method projections.
//! Module ownership, feature guards and aliases are authenticated before any
//! impl is made visible to the existing importers.
use sha2::{Digest, Sha256};
use std::fmt::Write;
use syn::{Item, parse_quote};

pub fn assemble(
    arena: &str,
    pooled: &str,
    storage: &str,
    compaction: &str,
) -> Result<String, String> {
    let mut hashes = Vec::new();
    for source in [arena, pooled, storage, compaction] {
        let mut actual = String::new();
        for byte in Sha256::digest(source.replace("\r\n", "\n").as_bytes()) {
            write!(&mut actual, "{byte:02x}").map_err(|error| error.to_string())?;
        }
        hashes.push(actual);
    }
    let fixed_tail = [
        "a0249d7db908fc799bc18a96685783b9a39fe0b40a34403c555befce4cb1bd33",
        "ce46dec60adae10a88f58472104809ffb4603bc04a823cb832035f1c48739479",
    ];
    let old_pair = [
        "71353f2943edb7bcad23ccd3da349a706ef465c4e1c62ebac3f440ad79336084",
        "28e7bb10fc5a7a5f8a477e61ca54c825cd6b13119f51d7777cf97853c40d5326",
    ];
    let new_pair = [
        "9cbd89e2b5a93fe483adac3c4aceddc7ee69719f13b09809c142ce510c8a8569",
        "44ed0df736efe9335020dbea3b19b9e392ef2011efde18f49f4e0ff3b35684e6",
    ];
    if hashes[2..] != fixed_tail || (hashes[..2] != old_pair && hashes[..2] != new_pair) {
        return Err("unreviewed split arena donor".into());
    }
    let inlined = hashes[..2] == new_pair;
    let mut parent = syn::parse_file(arena).map_err(|e| e.to_string())?;
    if inlined {
        let key: syn::Block = parse_quote!({
            let level = self.level(node);
            if level == 0 {
                return PackedNodeKey::new(
                    0,
                    [
                        NodeId::from(self.population_stat(node).lo != 0),
                        NodeId::ZERO,
                        NodeId::ZERO,
                        NodeId::ZERO,
                    ],
                );
            }
            PackedNodeKey::new(level, self.quadrants(node))
        });
        let fingerprint: syn::Block = parse_quote!({
            let key = self.packed_key(node);
            #[cfg(feature = "compact-arena-fingerprint")]
            if key.level != 0 {
                return (
                    key,
                    hash_u64_words_with_level(key.level, key.children.map(u64::from)),
                );
            }
            (key, self.fingerprint(node))
        });
        let quadrants: syn::Block = parse_quote!({
            #[cfg(feature = "future-memory-audit")]
            self.note_quadrant_read();
            [
                self.child_for_quadrant(node, 0),
                self.child_for_quadrant(node, 1),
                self.child_for_quadrant(node, 2),
                self.child_for_quadrant(node, 3),
            ]
        });
        if super::gc_reserved::method(&parent, "NodeColumns", "packed_key")? != key.stmts
            || super::gc_reserved::method(&parent, "NodeColumns", "packed_key_and_fingerprint")?
                != fingerprint.stmts
            || super::gc_reserved::method(&parent, "NodeColumns", "quadrants")? != quadrants.stmts
        {
            return Err("packed key or fingerprint binding changed".into());
        }
    }
    let expected: [Item; 7] = [
        parse_quote!(
            mod compaction;
        ),
        parse_quote!(
            #[cfg(feature = "reserved-gc-step")]
            mod pooled_access;
        ),
        parse_quote!(
            mod storage;
        ),
        parse_quote!(
            #[cfg(not(feature = "pooled-loader-scratch"))]
            type ByteColumn = Box<[u8]>;
        ),
        parse_quote!(
            #[cfg(not(feature = "pooled-loader-scratch"))]
            type ChildColumn = Box<[NodeId]>;
        ),
        parse_quote!(
            #[cfg(not(feature = "pooled-loader-scratch"))]
            type PopulationColumn = Box<[u64]>;
        ),
        parse_quote!(
            #[cfg(not(feature = "pooled-loader-scratch"))]
            type U32Column = Box<[u32]>;
        ),
    ];
    for item in expected {
        if parent
            .items
            .iter()
            .filter(|actual| **actual == item)
            .count()
            != 1
        {
            return Err("split arena module or alias changed".into());
        }
    }
    for (index, source) in [pooled, storage, compaction].into_iter().enumerate() {
        let mut module = syn::parse_file(source).map_err(|e| e.to_string())?;
        if inlined && index == 0 {
            let mut found = 0;
            for item in &mut module.items {
                if let Item::Impl(owner) = item {
                    for item in &mut owner.items {
                        if let syn::ImplItem::Fn(method) = item {
                            let expected = match method.sig.ident.to_string().as_str() {
                                "pool_word" | "set_pool_word" => {
                                    Some(parse_quote!(#[inline(never)]))
                                }
                                "set_population_word"
                                | "population_word"
                                | "child_word"
                                | "set_child_word"
                                | "byte_word"
                                | "set_byte_word"
                                | "u32_word"
                                | "set_u32_word" => Some(parse_quote!(#[inline])),
                                _ => None,
                            };
                            if let Some(expected) = expected {
                                let Some(index) = method.attrs.iter().position(|a| *a == expected)
                                else {
                                    return Err("pooled inline hint changed".into());
                                };
                                method.attrs.remove(index);
                                found += 1;
                            }
                        }
                    }
                }
            }
            if found != 10 {
                return Err("pooled inline hint count changed".into());
            }
        }
        parent.items.extend(
            module
                .items
                .into_iter()
                .filter(|item| matches!(item, Item::Impl(_))),
        );
    }
    Ok(quote::quote!(#parent).to_string())
}
