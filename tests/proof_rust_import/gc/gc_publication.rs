//! Source binding for successful append and recycled-slot publication.
//! Reserved capacity, valid children, live ownership and cancellation are separate.
use super::gc_reserved::method_item_with_attrs;
use syn::parse_quote;

pub fn translate(engine: &str, storage: &str) -> Result<String, String> {
    let engine = syn::parse_file(engine).map_err(|e| e.to_string())?;
    let storage = syn::parse_file(storage).map_err(|e| e.to_string())?;
    let dispatch =
        method_item_with_attrs(&engine, "HashLifeEngine", "push_node_with_identity", &[])?;
    let expected: syn::Block = parse_quote!({
        let node_id = reusable.unwrap_or_else(|| {
            NodeId::try_from(self.node_count())
                .or_invariant("HashLife node arena exceeded u32 capacity")
        });
        if level != 0 {
            debug_assert!(
                children.into_iter().all(|child| child.precedes(node_id)),
                "HashLife arena topology requires every child id to precede its parent"
            );
        }
        #[cfg(feature = "resumable-gc")]
        if let Some(reused) = reusable {
            self.node_columns.commit_reusable_node(
                reused,
                level,
                population,
                children,
                identity_ref,
            );
            return reused;
        }
        self.node_columns
            .push(level, population, children, identity_ref);
        node_id
    });
    if dispatch.block != expected
        || dispatch.sig
            != parse_quote!(fn push_node_with_identity(&mut self, level: u32, population: PopulationStat, children: [NodeId; 4], identity_ref: CanonicalNodeRef, reusable: Option<NodeId>,) -> NodeId)
    {
        return Err("node publication dispatch changed".into());
    }
    let append = method_item_with_attrs(&storage, "NodeColumns", "push", &[])?;
    let expected: syn::Block = parse_quote!({
        debug_assert!(
            self.len < self.capacity(),
            "node segment must be reserved before push"
        );
        let index = self.len;
        self.len += 1;
        self.write_node(index, level, population, children, identity_ref);
        #[cfg(all(feature = "resumable-gc", not(feature = "pooled-loader-scratch")))]
        {
            let (segment, row) = self.location_mut(index);
            segment.generations[row] = 1;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_u32_word(index, true, 1);
    });
    if append.block != expected
        || append.sig
            != parse_quote!(fn push(&mut self, level: u32, population: PopulationStat, children: [NodeId; 4], identity_ref: CanonicalNodeRef,))
    {
        return Err("node append publication changed".into());
    }
    Ok(concat!(
        include_str!("fixtures/rust_gc_publication_route.thy.fixture"),
        "\n"
    )
    .into())
}
