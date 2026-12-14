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
    Ok(r#"
definition rust_dense_publish :: "bool \<Rightarrow> bool \<Rightarrow> (nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_dense_publish before after empty_at dead level =
    (if before then dead else let result = empty_at level in if after then dead else result)"

definition rust_dense_one :: "64 word \<Rightarrow> 64 word" where
  "rust_dense_one h = (push_bit 1 h AND 0xfefefefefefefefe) OR (drop_bit (8-1) h AND 0x0101010101010101)"
definition rust_dense_two :: "64 word \<Rightarrow> 64 word" where
  "rust_dense_two h = (push_bit 2 h AND 0xfcfcfcfcfcfcfcfc) OR (drop_bit (8-2) h AND 0x0303030303030303)"
definition rust_periodic_dense :: "64 word \<Rightarrow> bool" where
  "rust_periodic_dense w = ((NOT w) AND (rust_dense_one (NOT w) OR rust_dense_two (NOT w)) = 0)"

fun rust_dense_descent :: "(nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_dense_descent child 0 node = Some node"
| "rust_dense_descent child (Suc depth) node =
    (if child node 1 = child node 0 \<and> child node 2 = child node 0 \<and> child node 3 = child node 0
     then rust_dense_descent child depth (child node 0) else None)"

definition rust_dense_result :: "bool \<Rightarrow> (nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> 64 word) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "rust_dense_result interface8 child pack root population level k =
    (if \<not> interface8 \<or> level < 4 \<or> k = 0 \<or> k > level - 2 \<or> level * 2 \<ge> 128 \<or>
      population < (2 ^ (level * 2) div 4) * 3 then None
     else case rust_dense_descent child (level-3) root of None \<Rightarrow> None
       | Some leaf \<Rightarrow> if rust_periodic_dense (pack leaf) then Some (level-1) else None)"

"#.into())
}
