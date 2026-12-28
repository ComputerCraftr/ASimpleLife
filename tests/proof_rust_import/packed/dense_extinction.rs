//! Exact typed guard and physical-child descent for the periodic dense shortcut.
use super::spatial_method::method;
use syn::{Item, parse_quote};

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut predicates = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "periodic_dense_extinction" => Some(f),
        _ => None,
    });
    let mut predicate = predicates
        .next()
        .ok_or("missing periodic predicate")?
        .clone();
    let mut dispatch = method(&file, "try_periodic_dense_empty")?.clone();
    for attrs in [&mut predicate.attrs, &mut dispatch.attrs] {
        attrs.retain(|a| !a.path().is_ident("doc"));
    }
    let expected: syn::ItemFn = parse_quote! {
        #[cfg(all(feature = "authoritative-d4", feature = "packed-leaf"))]
        fn periodic_dense_extinction(bits: u64) -> bool {
            let holes = !bits;
            let one = ((holes << 1) & 0xfefe_fefe_fefe_fefe) | ((holes >> 7) & 0x0101_0101_0101_0101);
            let two = ((holes << 2) & 0xfcfc_fcfc_fcfc_fcfc) | ((holes >> 6) & 0x0303_0303_0303_0303);
            holes & (one | two) == 0
        }
    };
    let caller: syn::ImplItemFn = parse_quote! {
        #[cfg(all(feature = "authoritative-d4", feature = "packed-leaf"))]
        #[inline(never)]
        pub(super) fn try_periodic_dense_empty(
            &mut self,
            node: NodeId,
            step_exp: u32,
        ) -> Option<NodeId> {
            #[cfg(any(test, feature = "experimental-future"))]
            if self.future_state.experimental.profile
                != crate::hashlife::future::runtime::ExecutionProfile::Interface8
            {
                return None;
            }
            let level = self.node_columns.level(node);
            if level < 4 || step_exp == 0 || step_exp > level - 2 {
                return None;
            }
            let area = 1_u128.checked_shl(level.checked_mul(2)?)?;
            if self.node_columns.population(node) < (area >> 2) * 3 {
                return None;
            }
            let mut tile = node;
            for _ in 3..level {
                let children = self.node_columns.quadrants(tile);
                if children[1..].iter().any(|child| *child != children[0]) {
                    return None;
                }
                tile = children[0];
            }
            if !periodic_dense_extinction(self.packed_level_three_word(tile)) {
                return None;
            }
            Some(self.materialize_empty_crop(level - 1, true))
        }
    };
    let publish: syn::ImplItemFn = parse_quote! {
        fn materialize_empty_crop(&mut self, level: u32, dense: bool) -> NodeId {
            if self.poll_advance_cancellation() {
                return self.dead_leaf;
            }
            let empty = self.empty(level);
            if self.poll_advance_cancellation() {
                return self.dead_leaf;
            }
            if dense {
                #[cfg(all(
                    any(test, feature = "experimental-future"),
                    feature = "authoritative-d4",
                    feature = "packed-leaf"
                ))]
                {
                    self.stats.scheduler.frames.periodic_dense_empty_hits += 1;
                }
            } else {
                self.stats.scheduler.h2_guard.hits += 1;
            }
            empty
        }
    };
    if method(&file, "materialize_empty_crop")? != &publish {
        return Err("changed empty crop allocation or cancellation".into());
    }
    if predicates.next().is_some() || predicate != expected || dispatch != caller {
        return Err("changed periodic guard or physical descent".into());
    }
    Ok(concat!(
        include_str!("fixtures/rust_dense_publish.thy.fixture"),
        "\n"
    )
    .into())
}
