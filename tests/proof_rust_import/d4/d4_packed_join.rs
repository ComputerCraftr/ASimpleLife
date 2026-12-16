//! Source checks for the packed tile's physical child construction.
use syn::{ImplItem, Item, parse_quote};

fn method<'a>(file: &'a syn::File, name: &str) -> Result<&'a syn::ImplItemFn, String> {
    let methods: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Impl(owner) if *owner.self_ty == parse_quote!(HashLifeEngine) => {
                Some(&owner.items)
            }
            _ => None,
        })
        .flatten()
        .filter_map(|item| match item {
            ImplItem::Fn(function) if function.sig.ident == name => Some(function),
            _ => None,
        })
        .collect();
    match methods.as_slice() {
        [function] => Ok(function),
        _ => Err(format!("missing or ambiguous packed join method {name}")),
    }
}

pub fn translate(parent: &str, node: &str, store: &str) -> Result<String, String> {
    let parent = syn::parse_file(parent).map_err(|e| e.to_string())?;
    let node = syn::parse_file(node).map_err(|e| e.to_string())?;
    let store = syn::parse_file(store).map_err(|e| e.to_string())?;
    let constructor = super::d4_corner::function(&parent, "intern_morton_tile")?;
    let expected: syn::ItemFn = parse_quote! {
        #[cfg(feature = "authoritative-d4")]
        fn intern_morton_tile(
            engine: &mut HashLifeEngine,
            morton: u64,
            minimum: crate::hashlife::kernels::d4_tile::TileMinimum,
            low_nodes: &mut [Option<NodeId>; 16],
        ) -> NodeId {
            let mut digits = morton.reverse_bits();
            let mut children = [engine.dead_leaf; 4];
            for quadrant in &mut children {
                let mut pieces = [engine.dead_leaf; 4];
                for piece in &mut pieces {
                    let bits = digits.to_le_bytes()[0] & 15;
                    digits >>= 4;
                    let slot = &mut low_nodes[usize::from(bits)];
                    *piece = if let Some(id) = *slot {
                        #[cfg(any(test, feature = "future-memory-audit"))]
                        { engine.stats.scheduler.frames.packed_nibble_reuses += 1; }
                        id
                    } else {
                        let id = engine.intern_level_one_mask(bits);
                        if engine.allocation_failed() { return engine.dead_leaf; }
                        *slot = Some(id);
                        id
                    };
                }
                let [nw, ne, sw, se] = pieces;
                *quadrant = engine.join(nw, ne, sw, se);
                if engine.allocation_failed() { return engine.dead_leaf; }
            }
            engine.join_packed_tile8(children, morton, minimum)
        }
    };
    if constructor.sig != expected.sig
        || constructor.block != expected.block
        || constructor
            .attrs
            .iter()
            .filter(|a| !a.path().is_ident("doc"))
            .collect::<Vec<_>>()
            != expected.attrs.iter().collect::<Vec<_>>()
        || constructor.vis != expected.vis
    {
        return Err("packed Morton physical construction changed".into());
    }
    let leaf: syn::Block = parse_quote!({
        debug_assert!(bits < 16);
        let leaves = [self.dead_leaf, self.live_leaf];
        let children = [0, 1, 2, 3].map(|shift| leaves[usize::from((bits >> shift) & 1)]);
        self.intern_parent(PackedNodeKey::new(1, children))
    });
    let leaf_method = method(&node, "intern_level_one_mask")?;
    let leaf_signature: syn::ImplItemFn = parse_quote! {
        #[cfg(any(feature = "packed-leaf", feature = "authoritative-d4"))]
        pub(in crate::hashlife) fn intern_level_one_mask(&mut self, bits: u8) -> NodeId {}
    };
    if leaf_method.block != leaf
        || leaf_method.sig != leaf_signature.sig
        || leaf_method.attrs != leaf_signature.attrs
        || leaf_method.vis != leaf_signature.vis
    {
        return Err("packed level-one physical leaf order changed".into());
    }
    let join: syn::Block = parse_quote!({
        #[cfg(feature = "resumable-gc")]
        self.invalidate_incremental_mark_authority();
        let key = PackedNodeKey::new(3, children);
        if let Some(existing) = self.find_node(&key) {
            return existing;
        }
        let population = super::PopulationStat::sum(
            children.map(|child| self.node_columns.population_stat(child)),
        );
        let Ok(reusable) = self.prepare_mandatory_node_for_children(children) else {
            return self.dead_leaf;
        };
        let structural = self.canonical_parent_key(
            3,
            children.map(|child| self.node_columns.identity_ref(child)),
        );
        let identity = self.intern_d4_packed_tile(structural, morton, minimum);
        if self.allocation_failed() {
            return self.dead_leaf;
        }
        let node = self.push_node_with_identity(3, population, children, identity, reusable);
        self.insert_node_index(key, node)
            .or_invariant("reserved tile index insertion failed");
        node
    });
    let join_method = method(&node, "join_packed_tile8")?;
    let join_signature: syn::ImplItemFn = parse_quote! {
        #[cfg(feature = "authoritative-d4")]
        pub(in crate::hashlife) fn join_packed_tile8(
            &mut self, children: [NodeId; 4], morton: u64,
            minimum: super::kernels::d4_tile::TileMinimum,
        ) -> NodeId {}
    };
    if join_method.block != join
        || join_method.sig != join_signature.sig
        || join_method.attrs != join_signature.attrs
        || join_method.vis != join_signature.vis
    {
        return Err("packed parent lookup, failure or publication changed".into());
    }
    let owner: syn::Block = parse_quote!({
        debug_assert_eq!(key.level, 3);
        debug_assert_eq!(self.canonical_key_prefix(key).words[0], source);
        if let Some(existing) = self.find_canonical_shape(&key) {
            return existing;
        }
        self.intern_d4_packed_minimum(key, minimum)
    });
    let owner_method = method(&store, "intern_d4_packed_tile")?;
    let owner_signature: syn::ImplItemFn = parse_quote! {
        pub(in crate::hashlife) fn intern_d4_packed_tile(
            &mut self, key: CanonicalStructKey, source: u64,
            minimum: crate::hashlife::kernels::d4_tile::TileMinimum,
        ) -> CanonicalNodeRef {}
    };
    if owner_method.block != owner
        || owner_method.sig != owner_signature.sig
        || owner_method.vis != owner_signature.vis
        || owner_method.attrs.iter().any(|a| !a.path().is_ident("doc"))
    {
        return Err("packed canonical owner lookup or debug assertion changed".into());
    }
    Ok(r#"definition rust_packed_join_digit :: "64 word \<Rightarrow> nat \<Rightarrow> 64 word" where
  "rust_packed_join_digit word index = drop_bit (4 * index) (word_reverse word) AND 15"
definition rust_packed_join_leaf :: "64 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_packed_join_leaf word quadrant piece leaf \<longleftrightarrow>
    bit (rust_packed_join_digit word (4 * quadrant + piece)) leaf"
"#.into())
}
